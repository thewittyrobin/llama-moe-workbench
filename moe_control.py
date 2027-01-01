#!/usr/bin/env python3
"""
Universal Auto-Adaptive LLM MoE Control Panel & Live Thinking/Screenshot Tap Proxy.
Zero external dependencies (Python 3 standard library only).

Features:
- Auto-detects any 1/2/N NVIDIA GPU rig, PCIe speed order, RAM/Swap, and binary capabilities.
- Works with systemd --user OR standalone managed subprocess mode (no systemd required).
- Live host-VRAM probing + 8-attempt multi-knob self-healing on OOM / `failed to allocate compute pp buffers`
  (tensor-split balance -> prefill-ubatch trim -> MoE CPU offload bump -> MoE cache trim -> GPU->CPU vision fallback).
- Custom multi-slot KV controls (`--parallel 1..8`, `--kv-unified`, `--no-cache-idle-slots`, per-slot cap).
- Single-window live monitor & transparent tap proxy (`:18088 -> :18081`) that even upgrades
  non-streaming (`stream: false`) requests to SSE upstream so you watch live thinking tokens,
  screenshots, replies, and tool calls in real time.
"""
import argparse
import base64
import hashlib
import datetime
import http.client
import json
import math
import os
import re
import hmac
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import hw_detect as hw
import setup_wizard as wiz

ROOT_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = ROOT_DIR / "snapshots"
TUNED_PATH = ROOT_DIR / "tuned_tiers.json"
STATE_PATH = ROOT_DIR / "control_state.json"
PROXY_SETTINGS_PATH = ROOT_DIR / "proxy_settings.json"

CFG = hw.load_config()
INI_PATH = Path(hw.expand(CFG["ini_path"]))
SERVICE_NAME = CFG["service_name"]
SERVICE_PATH = Path.home() / ".config/systemd/user" / SERVICE_NAME
ROUTER_HOST = CFG.get("router_host", "127.0.0.1")
ROUTER_PORT = int(CFG.get("router_port", 18081))
ROUTER_URL = f"http://{ROUTER_HOST}:{ROUTER_PORT}"
UI_PORT = int(CFG.get("ui_port", 8788))
TAP_PORT = int(CFG.get("tap_port", 18088))

CSRF_TOKEN = secrets.token_urlsafe(32)
ALLOW_REMOTE = False
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
TAP_ALLOWED_PREFIXES = ("/v1/", "/health", "/models", "/props", "/tokenize", "/detokenize")
MAX_UI_BODY_BYTES = 1 * 1024 * 1024      # 1 MiB
MAX_TAP_BODY_BYTES = 64 * 1024 * 1024    # 64 MiB (multimodal screenshots)


def _is_loopback_host(host_hdr):
    if ALLOW_REMOTE:
        return True
    if not host_hdr:
        return False
    h = host_hdr.strip().lower()
    if h.startswith("[::1]"):
        return h == "[::1]" or h.startswith("[::1]:")
    host_only = h.split(":", 1)[0]
    return host_only in ALLOWED_HOSTS


def _origin_ok(headers, port):
    if ALLOW_REMOTE:
        return True
    for hk in ("Origin", "Referer"):
        val = headers.get(hk)
        if not val:
            continue
        u = urlparse(val)
        if u.scheme not in ("http", "https"):
            return False
        if (u.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
            return False
        if u.port and u.port != port:
            return False
    return True


def _sanitize_single_line(val, field_name):
    s = str(val or "").strip()
    if any(ch in s for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Invalid control character in {field_name}")
    return s


def _validate_gguf_path(path_str, field_name, required=False):
    s = _sanitize_single_line(path_str, field_name)
    if not s:
        if required:
            raise ValueError(f"Missing required {field_name}")
        return ""
    p = Path(hw.expand(s)).resolve()
    if p.suffix.lower() != ".gguf":
        raise ValueError(f"{field_name} must end in .gguf")
    if not p.is_file():
        raise ValueError(f"{field_name} not found: {p}")
    return str(p)


def use_systemd():
    mode = str(CFG.get("process_mode", "auto")).lower()
    if mode == "subprocess":
        return False
    if mode == "systemd":
        return True
    return hw.has_systemd_user() and SERVICE_PATH.parent.exists()


class RouterManager:
    """Manages llama-server / bel-server via systemd --user OR direct subprocess."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.logs = deque(maxlen=400)
        self.last_cmd = []
        self.last_env = {}

    def _reader(self, p):
        try:
            for ln in iter(p.stdout.readline, ""):
                with self.lock:
                    self.logs.append(ln.rstrip())
        except Exception:
            pass

    def status(self):
        if use_systemd():
            try:
                return subprocess.run(
                    ["systemctl", "--user", "is-active", SERVICE_NAME],
                    capture_output=True, text=True, timeout=3,
                ).stdout.strip() or "inactive"
            except Exception:
                return "unavailable"
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return "active"
        try:
            with urllib.request.urlopen(f"{ROUTER_URL}/models", timeout=1.5) as r:
                if r.status == 200:
                    return "active (external)"
        except Exception:
            pass
        return "inactive"

    def stop(self):
        if use_systemd():
            subprocess.run(["systemctl", "--user", "stop", SERVICE_NAME], check=False)
            return
        with self.lock:
            p = self.proc
            self.proc = None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def start_or_restart(self, plan=None):
        if use_systemd():
            subprocess.run(["systemctl", "--user", "reset-failed", SERVICE_NAME], check=False)
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
            subprocess.run(["systemctl", "--user", "restart", SERVICE_NAME], check=True)
            return
        self.stop()
        if plan is not None:
            env = os.environ.copy()
            if plan.get("cuda_visible_devices"):
                env["CUDA_VISIBLE_DEVICES"] = plan["cuda_visible_devices"]
            if plan.get("layer_major") and plan.get("caps", {}).get("is_betelgeuse"):
                env["BEL_LAYER_MAJOR"] = "1"
                env["BEL_MTMD_KEEP_PREFILL"] = "1"
            cmd = [
                plan["binary"], "--models-preset", str(INI_PATH),
                "--models-max", "1", "--host", ROUTER_HOST,
                "--port", str(ROUTER_PORT), "--no-webui",
            ]
            self.last_cmd = cmd
            self.last_env = env
        if not self.last_cmd:
            raise RuntimeError("No router command configured yet; click Apply first.")
        p = subprocess.Popen(
            self.last_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, env=self.last_env,
        )
        with self.lock:
            self.proc = p
        threading.Thread(target=self._reader, args=(p,), daemon=True).start()

    def tail_logs(self, n=100, since_epoch=None):
        if use_systemd():
            cmd = ["journalctl", "--user", "-u", SERVICE_NAME, "--no-pager"]
            if since_epoch is not None:
                cmd.extend(["--since", f"@{int(since_epoch)}"])
            else:
                cmd.extend(["-n", str(n)])
            try:
                return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
            except Exception:
                return ""
        with self.lock:
            return "\n".join(list(self.logs)[-n:])

    def service_info(self):
        if use_systemd() and SERVICE_PATH.exists():
            txt = SERVICE_PATH.read_text(encoding="utf-8", errors="ignore")
            bin_m = re.search(r"^ExecStart=(\S+)", txt, re.M)
            env_m = re.search(r'^Environment="?CUDA_VISIBLE_DEVICES=([^"\s]+)"?', txt, re.M)
            lm_on = bool(re.search(r'^Environment="?BEL_LAYER_MAJOR=1"?', txt, re.M))
            return {
                "mode": "systemd",
                "binary": bin_m.group(1) if bin_m else "",
                "cuda_visible_devices": env_m.group(1) if env_m else "(default)",
                "layer_major": lm_on,
            }
        return {
            "mode": "subprocess",
            "binary": self.last_cmd[3] if len(self.last_cmd) > 3 and self.last_cmd[0] == "nice" else (self.last_cmd[0] if self.last_cmd else ""),
            "cuda_visible_devices": self.last_env.get("CUDA_VISIBLE_DEVICES", "(default)"),
            "layer_major": self.last_env.get("BEL_LAYER_MAJOR") == "1",
        }


ROUTER = RouterManager()


def http_json(path, payload=None, timeout=15):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{ROUTER_URL}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_router_models():
    try:
        return [
            {"id": m.get("id"), "status": m.get("status", {}).get("value", "unknown")}
            for m in http_json("/models", timeout=3).get("data", [])
        ]
    except Exception:
        return []


def get_loaded_child_info():
    try:
        data = http_json("/models", timeout=3)
        for item in data.get("data", []):
            st = item.get("status", {})
            if st.get("value") == "loaded":
                args = st.get("args") or []
                port = None
                for i, a in enumerate(args):
                    if a == "--port" and i + 1 < len(args):
                        try:
                            p = int(args[i + 1])
                            if p > 0:
                                port = p
                        except Exception:
                            pass
                return {"id": item.get("id"), "port": port}
    except Exception:
        pass
    return {"id": None, "port": None}


def get_child_slots(child_port=None):
    port = child_port if child_port is not None else get_loaded_child_info().get("port")
    if not port:
        return []
    try:
        with urllib.request.urlopen(f"http://{ROUTER_HOST}:{port}/slots", timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                out = []
                for s in data:
                    if not isinstance(s, dict):
                        continue
                    nt = s.get("next_token") or []
                    nt0 = nt[0] if isinstance(nt, list) and nt else (nt if isinstance(nt, dict) else {})
                    out.append({
                        "id": s.get("id", 0),
                        "is_processing": bool(s.get("is_processing")),
                        "n_ctx": s.get("n_ctx", 0),
                        "id_task": s.get("id_task", -1),
                        "n_decoded": nt0.get("n_decoded", 0),
                        "n_remain": nt0.get("n_remain", 0),
                        "n_prompt_tokens": s.get("n_prompt_tokens", 0),
                        "n_context_tokens": s.get("n_context_tokens", 0),
                    })
                return out
    except Exception:
        pass
    return []


def is_router_busy():
    return any(s.get("is_processing") for s in get_child_slots())


def get_router_events(n=120):
    raw = ROUTER.tail_logs(n=n)
    keep = ("prompt processing", "prompt eval time", "eval time", "n_gen =", "draft acceptance",
            "Failed to read connection", "cancel task", "partial truncate", "select:", "release:",
            "ERROR", " E ", " W ", "layer-major", "prefill_layer_major", "prefill phase")
    return [ln for ln in raw.splitlines() if any(k in ln for k in keep)][-50:]




def parse_live_speeds(n=260):
    """Parse real-time prefill, decode (tg_3s), per-slot, and MTP metrics from router logs."""
    raw = ROUTER.tail_logs(n=n)
    pp_hist = []
    tg_hist = []
    timeline = []
    pp_prev = {}
    slot_speeds = {}
    last_pp = None
    last_pp_prog = 0.0
    last_pp_toks = 0
    last_tg = None
    last_mtp = None
    last_phase = "idle"

    re_pp_live = re.compile(r"id\s+(\d+).*?prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+).*?/\s*([\d.]+)\s*tokens per second")
    re_pp_done = re.compile(r"id\s+(\d+).*?prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?,\s*([\d.]+)\s*tokens per second")
    re_tg_live = re.compile(r"id\s+(\d+).*?n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s,\s*tg_3s\s*=\s*([\d.]+)\s*t/s")
    re_tg_done = re.compile(r"id\s+(\d+).*?eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?,\s*([\d.]+)\s*tokens per second")
    re_mtp     = re.compile(r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len\s*=\s*([\d.]+)")
    re_lm_prog = re.compile(r"prefill_layer_major:\s*progress\s*([\d.]+)%\s*\((\d+)/(\d+)\s*tok\)\s*stage=(\S+)\s*layer=(\d+)/(\d+)\s*t=([\d.]+)s\s*\(([\d.]+)\s*t/s\)")
    re_lm_done = re.compile(r"prefill_layer_major:\s*done\s*tokens=(\d+)\s*in\s*([\d.]+)\s*ms\s*\(([\d.]+)\s*t/s\)")
    last_lm_stage = ""

    for ln in raw.splitlines():
        m = re_lm_prog.search(ln)
        if m:
            pct, eff, tot_t, stg, li, ln_tot, el_s, tps = float(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6)), float(m.group(7)), float(m.group(8))
            last_pp, last_pp_prog, last_pp_toks, last_phase = tps, pct / 100.0, eff, "prefill"
            last_lm_stage = f"{stg} L{li}/{ln_tot}"
            timeline.append({"kind": "pp", "slot": "LM", "tps": round(tps, 1), "avg": round(tps, 1), "toks": eff, "prog": round(pct, 1)})
            slot_speeds["LM"] = {"mode": "pp", "tps": round(tps, 1), "toks": eff, "prog": round(pct), "stage": last_lm_stage}
            continue
        m = re_lm_done.search(ln)
        if m:
            nt, ms, tps = int(m.group(1)), float(m.group(2)), float(m.group(3))
            last_pp, last_pp_prog, last_pp_toks, last_lm_stage = tps, 1.0, nt, ""
            pp_hist.append({"slot": "LM", "toks": nt, "tps": round(tps, 1), "ms": round(ms, 0)})
            timeline.append({"kind": "pp", "slot": "LM", "tps": round(tps, 1), "avg": round(tps, 1), "toks": nt, "prog": 100.0})
            slot_speeds.pop("LM", None)
            continue
        m = re_pp_live.search(ln)
        if m:
            sid, nt, prog, tps = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
            tm = re.search(r"t\s*=\s*([\d.]+)\s*s", ln)
            cur_t = float(tm.group(1)) if tm else 0.0
            prev = pp_prev.get(sid)
            inst_tps = tps
            if prev and cur_t > prev[0] and nt > prev[1]:
                inst_tps = (nt - prev[1]) / (cur_t - prev[0])
            if prev is None or nt < prev[1]:
                pp_prev[sid] = (cur_t, nt)
            else:
                pp_prev[sid] = (cur_t, nt)
            inst_tps = max(0.0, min(5000.0, inst_tps))
            timeline.append({"kind": "pp", "slot": f"S{sid}", "tps": round(inst_tps, 1), "avg": round(tps, 1), "toks": nt, "prog": round(prog*100, 1)})
            last_pp, last_pp_prog, last_pp_toks, last_phase = inst_tps, prog, nt, "prefill"
            slot_speeds[f"S{sid}"] = {"mode": "pp", "tps": round(inst_tps, 1), "avg_tps": round(tps, 1), "toks": nt, "prog": round(prog * 100)}
            continue
        m = re_pp_done.search(ln)
        if m:
            sid, ms, nt, tps = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
            if nt >= 16:
                pp_hist.append({"slot": f"S{sid}", "toks": nt, "tps": round(tps, 1), "ms": round(ms, 0)})
            last_pp, last_pp_prog, last_pp_toks = tps, 1.0, nt
            continue
        m = re_tg_live.search(ln)
        if m:
            sid, ng, tg_avg, tg_3s = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
            last_tg, last_phase = tg_3s, "decode"
            tg_hist.append({"slot": f"S{sid}", "tps": round(tg_3s, 1), "avg": round(tg_avg, 1), "n": ng})
            timeline.append({"kind": "tg", "slot": f"S{sid}", "tps": round(tg_3s, 1), "avg": round(tg_avg, 1), "toks": ng})
            slot_speeds[f"S{sid}"] = {"mode": "tg", "tps": round(tg_3s, 1), "toks": ng}
            continue
        m = re_tg_done.search(ln)
        if m:
            sid, ms, nt, tps = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
            last_tg = tps
            if nt >= 4:
                tg_hist.append({"slot": f"S{sid}", "tps": round(tps, 1), "avg": round(tps, 1), "n": nt})
            slot_speeds[f"S{sid}"] = {"mode": "idle", "tps": round(tps, 1), "toks": nt}
            continue
        m = re_mtp.search(ln)
        if m:
            last_mtp = {
                "pct": round(float(m.group(1)) * 100.0, 1),
                "accepted": int(m.group(2)),
                "generated": int(m.group(3)),
                "mean_len": round(float(m.group(4)), 2),
            }

    return {
        "phase": last_phase,
        "pp_tps": round(last_pp, 1) if last_pp is not None else 0.0,
        "pp_prog": round(last_pp_prog * 100.0, 1),
        "pp_toks": last_pp_toks,
        "tg_tps": round(last_tg, 1) if last_tg is not None else 0.0,
        "mtp": last_mtp,
        "pp_hist": pp_hist[-14:],
        "tg_hist": tg_hist[-40:],
        "timeline": timeline[-120:],
        "slot_speeds": slot_speeds,
        "lm_stage": last_lm_stage,
    }


def resolve_plan(req, live_gpus=None):
    gpus = live_gpus if live_gpus is not None else hw.detect_gpus()
    topos = hw.recommend_topologies(gpus)
    engine = req.get("engine", "betelgeuse")
    binary = hw.expand(CFG["binaries"].get(engine) or CFG["binaries"].get("stock") or "")
    caps = hw.probe_binary_caps(binary)
    ctx = max(4096, int(req.get("ctx") or 131072))

    model_id = req.get("model_id", next(iter(CFG["models"].keys()), "default-model"))
    if model_id == "__custom__":
        model_id = re.sub(r"[^A-Za-z0-9._-]+", "-", (req.get("custom_id") or "custom-model").strip()) or "custom-model"
        md = {}
        model_path = hw.expand(req.get("custom_model") or "")
        lora_path = hw.expand(req.get("custom_lora") or "")
        mmproj_path = hw.expand(req.get("custom_mmproj") or "")
    else:
        md = CFG["models"].get(model_id, {})
        model_path = hw.expand(req.get("custom_model") or md.get("model", ""))
        lora_path = hw.expand(req.get("custom_lora") if req.get("custom_model") else md.get("lora", ""))
        mmproj_path = hw.expand(req.get("custom_mmproj") or md.get("mmproj", ""))

    use_host_kv = ctx >= 524288 and caps["kv_host"]
    topo_key = "primary_only" if (use_host_kv or "multi_best_first" not in topos) else "multi_best_first"
    topo = topos.get(topo_key, {"cuda_env": "", "order": []})

    kv_k = "q4_0" if use_host_kv else "q8_0"
    kv_v = "q4_0" if (use_host_kv or ctx >= 131072) else "q8_0"
    cache = (2048 if ctx >= 131072 else (1536 if ctx >= 65536 else 0)) if (req.get("moe_cache", True) and caps["moe_cache"]) else 0

    model_gb = hw.estimate_model_size_gb(model_path)
    active_gpu_idxs = set(topo["order"])
    total_free_gb = sum(g["free_mib"] for g in gpus if (not active_gpu_idxs or g["index"] in active_gpu_idxs)) / 1024.0
    ncmoe = hw.estimate_initial_ncmoe(model_gb, total_free_gb, ctx, kv_k, kv_v, cache)

    use_mtp = bool(req.get("mtp", ctx <= 262144 and not use_host_kv)) and ctx <= 262144 and not use_host_kv
    pub = (1024 if use_host_kv else (512 if ctx >= 262144 else 1024)) if caps["prefill_ubatch"] else 0
    batch = max(512 if ctx >= 262144 else 1024, pub if use_mtp else 0)
    ubatch = 512 if use_host_kv else (128 if ctx >= 131072 else 256)
    kv_host = (8192 if ctx >= 1048576 else 6144) if use_host_kv else 0
    load_mode = "dio" if caps["load_mode_dio"] else ("mmap" if caps["load_mode"] else "")
    layer_major = bool(req.get("layer_major", True)) and caps["is_betelgeuse"]

    n_parallel = max(1, min(8, int(req.get("parallel", 1) or 1)))
    kv_unified = bool(req.get("kv_unified", True)) and n_parallel > 1 and caps["kv_unified"]
    kv_per_slot = int(req.get("kv_per_slot", 0) or 0) if (kv_unified and caps["kv_unified_per_slot"]) else 0

    split_parts = hw.compute_initial_split(gpus, topo["order"]) if len(topo["order"]) >= 2 else []
    mmproj_dev_win = None

    tuned_win = None
    if TUNED_PATH.exists():
        try:
            tdict = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
            keys_to_try = [f"{model_id}:{ctx}"]
            for cm in wiz.load_catalog().get("models", []):
                if cm["id"] == model_id:
                    for al in (cm.get("aliases") or []):
                        keys_to_try.append(f"{al}:{ctx}")
            for tk in keys_to_try:
                cand = (tdict.get(tk) or {}).get("config")
                if cand:
                    tuned_win = cand
                    break
            if tuned_win:
                ncmoe = int(tuned_win.get("ncmoe", ncmoe))
                cache = int(tuned_win.get("cache", cache)) if (req.get("moe_cache", True) and caps["moe_cache"]) else 0
                pub = int(tuned_win.get("pub", pub)) if caps["prefill_ubatch"] else 0
                kv_k = tuned_win.get("kv", kv_k)
                kv_v = tuned_win.get("kv_v", kv_v)
                kv_host = int(tuned_win.get("kv_host_mib", kv_host))
                load_mode = tuned_win.get("load_mode", load_mode)
                mmproj_dev_win = tuned_win.get("mmproj_dev")
                if tuned_win.get("split_parts"):
                    split_parts = [float(x) for x in tuned_win["split_parts"]]
                elif tuned_win.get("g0") is not None and not use_host_kv:
                    g0 = float(tuned_win["g0"])
                    topo_w = tuned_win.get("topology", "")
                    split_parts = [round(19.0 - g0, 2), round(g0, 2)] if topo_w == "dual_rev" else [round(g0, 2), round(19.0 - g0, 2)]
                if use_mtp and pub > batch:
                    batch = pub
        except Exception:
            pass

    # Live-VRAM deficit adjustment: account for active external GPU load (other GPU apps, games, browsers)
    # so stale idle tuned_tiers.json settings never cause avoidable Attempt-1 OOMs!
    if gpus and topo.get("order"):
        by_idx = {g["index"]: g for g in gpus}
        prim = by_idx.get(topo["order"][0])
        if prim and prim.get("total_mib", 0) > 0:
            # Normal Wayland/Plasma/browser idle overhead on primary display GPU ~1800 MiB
            ext_excess_mib = max(0, int(prim.get("used_mib", 0)) - 1800)
            if ext_excess_mib >= 300:
                rem = ext_excess_mib
                if cache > 1024 and rem > 0:
                    for target_c in (2048, 1536, 1024):
                        if cache > target_c and rem >= 256:
                            saved = cache - target_c
                            cache = target_c
                            rem = max(0, rem - saved)
                if rem >= 400 and ncmoe < 34:
                    extra_l = min(34 - ncmoe, max(1, int(math.ceil(rem / 520.0))))
                    ncmoe += extra_l

    # NVML-offline fallback: preserve existing CUDA_VISIBLE_DEVICES from systemd unit so we NEVER drop to --split-mode none!
    cuda_env_override = ""
    if not gpus and use_systemd() and SERVICE_PATH.exists():
        try:
            stxt = SERVICE_PATH.read_text(encoding="utf-8", errors="ignore")
            cm = re.search(r'^Environment="?CUDA_VISIBLE_DEVICES=([^"\s]+)"?', stxt, re.M)
            if cm:
                cuda_env_override = cm.group(1)
        except Exception:
            pass

    # Dynamic GPU Vision placement: pick GPU with more free headroom, fallback to CPU
    vision_mode = req.get("vision_mode", "auto")
    mmproj_dev = ""
    if vision_mode != "off" and mmproj_path:
        if vision_mode == "cpu" or not gpus:
            mmproj_dev = "CPU"
        elif vision_mode.startswith("CUDA"):
            mmproj_dev = vision_mode
        elif mmproj_dev_win and (gpus or cuda_env_override):
            mmproj_dev = mmproj_dev_win
        elif use_host_kv and len(gpus) >= 2 and caps["mmproj_device"]:
            mmproj_dev = "CUDA1"
        elif len(gpus) >= 2 and caps["mmproj_device"]:
            # Prefer secondary GPU (CUDA1) if it has >= 1200 MiB free, else CUDA0 if >= 1400 MiB free
            by_idx = {g["index"]: g for g in gpus}
            order = topos.get("multi_best_first", {}).get("order", [g["index"] for g in gpus])
            f0 = by_idx.get(order[0], {}).get("free_mib", 0)
            f1 = by_idx.get(order[1], {}).get("free_mib", 0)
            mmproj_dev = "CUDA1" if f1 >= 1200 else ("CUDA0" if f0 >= 1400 else "CPU")
        elif gpus and gpus[0].get("free_mib", 0) >= 1600:
            mmproj_dev = "CUDA0"
        else:
            mmproj_dev = "CPU"

    cuda_env = cuda_env_override or (topos["multi_best_first"]["cuda_env"] if (mmproj_dev == "CUDA1" and "multi_best_first" in topos) else topo["cuda_env"])
    if not mmproj_dev_win and vision_mode == "auto" and not gpus and mmproj_path:
        mmproj_dev = "CPU"
    ot_expr, entropy_ot = hw.build_override_tensor(ncmoe, model_path, md.get("high_entropy_layers"))

    return {
        "engine": engine, "binary": binary, "caps": caps, "topology": topo_key,
        "cuda_visible_devices": cuda_env, "gpu_order": topo["order"],
        "model_id": model_id, "model": model_path, "model_gb": model_gb,
        "lora": lora_path, "mmproj": mmproj_path if vision_mode != "off" else "",
        "mmproj_dev": mmproj_dev, "image_max_tokens": int(req.get("image_max_tokens", 1024) or 0),
        "ctx": ctx, "kv": kv_k, "kv_v": kv_v, "batch": batch, "ubatch": ubatch,
        "ncmoe": ncmoe, "override_tensor": ot_expr, "entropy_ot": entropy_ot,
        "high_entropy_layers": md.get("high_entropy_layers") or [],
        "cache_mib": cache, "pub": pub, "kv_host_mib": kv_host, "load_mode": load_mode,
        "mtp": use_mtp, "layer_major": layer_major,
        "parallel": n_parallel, "kv_unified": kv_unified, "kv_per_slot": kv_per_slot,
        "split_parts": split_parts, "threads": hw.recommended_threads(False),
        "idle_seconds": int(req.get("idle_seconds", 1800)),
        "compaction_ctx": int((ctx * 0.78) // 2000 * 2000),
    }


def backup_files():
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    ini_bak = SNAPSHOT_DIR / f"models.bak-{ts}.ini"
    svc_bak = SNAPSHOT_DIR / f"router.bak-{ts}.service"
    if INI_PATH.exists():
        shutil.copy2(INI_PATH, ini_bak)
    if use_systemd() and SERVICE_PATH.exists():
        shutil.copy2(SERVICE_PATH, svc_bak)
    for pat in ("models.bak-*.ini", "router.bak-*.service"):
        for old in sorted(SNAPSHOT_DIR.glob(pat))[:-10]:
            old.unlink(missing_ok=True)
    return ini_bak, svc_bak


def save_last_good():
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if INI_PATH.exists():
        shutil.copy2(INI_PATH, SNAPSHOT_DIR / "models.last-good.ini")
    if use_systemd() and SERVICE_PATH.exists():
        shutil.copy2(SERVICE_PATH, SNAPSHOT_DIR / "router.last-good.service")


def _upsert_ini_section(in_lines, sec_name, updates, removes):
    out, in_sec, seen, found = [], False, set(), False

    def flush():
        blanks = []
        while out and out[-1].strip() == "":
            blanks.append(out.pop())
        for k, v in updates.items():
            if k not in seen:
                out.append(f"{k} = {v}")
        out.extend(reversed(blanks))

    for ln in in_lines:
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_sec:
                flush()
            in_sec = (s == f"[{sec_name}]")
            if in_sec:
                found = True
            out.append(ln)
            continue
        if in_sec and "=" in ln:
            k = ln.split("=", 1)[0].strip()
            if k in removes:
                continue
            if k in updates:
                out.append(f"{k} = {updates[k]}")
                seen.add(k)
                continue
        out.append(ln)
    if in_sec:
        flush()
    if not found:
        if out and out[-1].strip() != "":
            out.append("")
        out.append(f"[{sec_name}]")
        for k, v in updates.items():
            out.append(f"{k} = {v}")
    return out


def _chmod_600(path):
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def write_plan_files(plan):
    # Strict anti-injection validation before writing systemd unit or INI
    model_id = _sanitize_single_line(plan["model_id"], "model_id")
    if not re.match(r"^[A-Za-z0-9._-]{1,80}$", model_id):
        raise ValueError("Invalid model_id characters")
    plan["model_id"] = model_id
    plan["model"] = _validate_gguf_path(plan["model"], "model", required=True)
    plan["lora"] = _validate_gguf_path(plan.get("lora", ""), "lora", required=False)
    plan["mmproj"] = _validate_gguf_path(plan.get("mmproj", ""), "mmproj", required=False)

    # Lock binary strictly to configured/detected binaries (never arbitrary HTTP input)
    allowed_bins = {str(Path(hw.expand(v)).resolve()) for v in CFG.get("binaries", {}).values() if v and Path(hw.expand(v)).exists()}
    bin_resolved = str(Path(hw.expand(plan["binary"])).resolve())
    if allowed_bins and bin_resolved not in allowed_bins:
        raise ValueError("Refusing to launch unconfigured binary path")
    plan["binary"] = bin_resolved

    if plan["mtp"] and plan["pub"] > plan["batch"]:
        plan["batch"] = plan["pub"]
    ot_expr, entropy_ot = hw.build_override_tensor(plan["ncmoe"], plan["model"], plan.get("high_entropy_layers"))
    plan["override_tensor"] = ot_expr
    plan["entropy_ot"] = entropy_ot

    if use_systemd():
        env_lines = ""
        if plan["cuda_visible_devices"]:
            cdev = _sanitize_single_line(plan["cuda_visible_devices"], "cuda_visible_devices")
            if not re.match(r"^[0-9,]+$", cdev):
                raise ValueError("Invalid CUDA_VISIBLE_DEVICES format")
            env_lines += f'Environment="CUDA_VISIBLE_DEVICES={cdev}"\n'
        if plan["layer_major"] and plan["caps"]["is_betelgeuse"]:
            env_lines += 'Environment="BEL_LAYER_MAJOR=1"\nEnvironment="BEL_MTMD_KEEP_PREFILL=1"\n'
        SERVICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        SERVICE_PATH.write_text(
            "[Unit]\nDescription=LLM MoE Router (Managed by llama-moe-workbench)\nAfter=network-online.target\n\n"
            "[Service]\nType=simple\n"
            f"{env_lines}"
            f"ExecStart={plan['binary']} --models-preset {INI_PATH} --models-max 1 --host {ROUTER_HOST} --port {ROUTER_PORT} --no-webui\n"
            "Nice=0\n" + ("MemorySwapMax=0\n" if hw.read_system_memory().get("ram_total_mb", 0) >= 24576 else "") + "Restart=always\nRestartSec=3\n\n"
            "[Install]\nWantedBy=default.target\n",
            encoding="utf-8",
        )
        _chmod_600(SERVICE_PATH)

    INI_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = INI_PATH.read_text(encoding="utf-8").splitlines() if INI_PATH.exists() else ["version = 1", "", "[*]"]
    threads = max(2, int(plan.get("threads", hw.recommended_threads(False))))

    g_upd = {
        "n-gpu-layers": "999", "main-gpu": "0", "flash-attn": "on",
        "threads": str(threads), "threads-batch": str(threads),
        "parallel": str(plan["parallel"]), "jinja": "true",
        "sleep-idle-seconds": str(plan["idle_seconds"]),
    }
    g_rem = set()
    if plan["parallel"] > 1:
        g_upd["no-cont-batching"] = "true"
    else:
        g_rem.add("no-cont-batching")
    if plan["kv_unified"] and plan["parallel"] > 1:
        g_upd["kv-unified"] = "true"
        if plan["caps"]["no_cache_idle_slots"]:
            g_upd["no-cache-idle-slots"] = "true"
            g_upd["cache-ram"] = "0"
            g_rem.add("cache-idle-slots")
        if plan["kv_per_slot"] > 0 and plan["caps"]["kv_unified_per_slot"]:
            g_upd["kv-unified-per-slot"] = str(plan["kv_per_slot"])
        else:
            g_rem.add("kv-unified-per-slot")
    else:
        g_rem.update({"kv-unified", "kv-unified-per-slot", "no-cache-idle-slots", "cache-ram"})
    lines = _upsert_ini_section(lines, "*", g_upd, g_rem)

    m_upd = {
        "model": plan["model"], "ctx-size": str(plan["ctx"]),
        "cache-type-k": plan["kv"], "cache-type-v": plan["kv_v"],
        "batch-size": str(plan["batch"]), "ubatch-size": str(plan["ubatch"]),
        "override-tensor": plan["override_tensor"],
        "temp": "1.0", "top-p": "0.95", "top-k": "20", "min-p": "0.0",
    }
    m_rem = {
        "load-mode", "lazy-mode", "split-mode", "tensor-split", "lora", "n-cpu-moe",
        "moe-cache-mib", "moe-cache-cpu-share", "prefill-min-tokens", "prefill-ubatch",
        "kv-host-mib", "kv-hot-mib", "cache-ram", "fit", "spec-type", "spec-draft-n-max",
        "spec-draft-sampling", "spec-draft-p-min", "cache-type-k-draft", "cache-type-v-draft",
        "mmproj", "mmproj-offload", "mmproj-device", "no-mmproj-offload", "image-max-tokens",
    }
    if plan["caps"]["load_mode"] and plan["load_mode"]:
        m_upd["load-mode"] = plan["load_mode"]; m_rem.discard("load-mode")
    if plan["caps"]["lazy_mode"]:
        m_upd["lazy-mode"] = "on"; m_rem.discard("lazy-mode")
    if plan["split_parts"]:
        m_upd["split-mode"] = "layer"; m_rem.discard("split-mode")
        m_upd["tensor-split"] = ",".join(f"{x:.2f}" for x in plan["split_parts"]); m_rem.discard("tensor-split")
    elif plan["mmproj_dev"] == "CUDA1":
        m_upd["split-mode"] = "layer"; m_rem.discard("split-mode")
        m_upd["tensor-split"] = "19.00,0.01"; m_rem.discard("tensor-split")
    else:
        m_upd["split-mode"] = "none"; m_rem.discard("split-mode")
    if plan["lora"]:
        m_upd["lora"] = plan["lora"]; m_rem.discard("lora")
    if plan["ncmoe"] > 0 and not plan["entropy_ot"]:
        m_upd["n-cpu-moe"] = str(plan["ncmoe"]); m_rem.discard("n-cpu-moe")
    if plan["cache_mib"] > 0 and plan["caps"]["moe_cache"]:
        m_upd["moe-cache-mib"] = str(plan["cache_mib"]); m_rem.discard("moe-cache-mib")
        m_upd["moe-cache-cpu-share"] = "0.60"; m_rem.discard("moe-cache-cpu-share")
    if plan["pub"] > 0 and plan["caps"]["prefill_ubatch"]:
        m_upd["prefill-min-tokens"] = "1024"; m_rem.discard("prefill-min-tokens")
        m_upd["prefill-ubatch"] = str(plan["pub"]); m_rem.discard("prefill-ubatch")
    if plan["kv_host_mib"] > 0 and plan["caps"]["kv_host"]:
        m_upd["kv-host-mib"] = str(plan["kv_host_mib"]); m_rem.discard("kv-host-mib")
        m_upd["kv-hot-mib"] = "96"; m_rem.discard("kv-hot-mib")
        m_upd["cache-ram"] = "0"; m_rem.discard("cache-ram")
        if plan["caps"]["fit"]:
            m_upd["fit"] = "off"; m_rem.discard("fit")
    if plan["mtp"]:
        m_upd["spec-type"] = "draft-mtp"; m_rem.discard("spec-type")
        m_upd["spec-draft-n-max"] = "2"; m_rem.discard("spec-draft-n-max")
        if plan["caps"]["spec_probabilistic"]:
            m_upd["spec-draft-sampling"] = "probabilistic"; m_rem.discard("spec-draft-sampling")
            m_upd["spec-draft-p-min"] = "0"; m_rem.discard("spec-draft-p-min")
        if plan["caps"]["draft_kv_types"]:
            m_upd["cache-type-k-draft"] = "q4_0"; m_rem.discard("cache-type-k-draft")
            m_upd["cache-type-v-draft"] = "q4_0"; m_rem.discard("cache-type-v-draft")
    if plan["mmproj"]:
        m_upd["mmproj"] = plan["mmproj"]; m_rem.discard("mmproj")
        if plan["mmproj_dev"] and plan["mmproj_dev"].startswith("CUDA"):
            m_upd["mmproj-offload"] = "true"; m_rem.discard("mmproj-offload")
            if plan["caps"]["mmproj_device"]:
                m_upd["mmproj-device"] = plan["mmproj_dev"]; m_rem.discard("mmproj-device")
        else:
            m_upd["no-mmproj-offload"] = "true"; m_rem.discard("no-mmproj-offload")
        if plan["image_max_tokens"] > 0 and plan["caps"]["image_max_tokens"]:
            m_upd["image-max-tokens"] = str(plan["image_max_tokens"]); m_rem.discard("image-max-tokens")

    # Preserve all sibling model sections already present in models.ini!
    lines = _upsert_ini_section(lines, model_id, m_upd, m_rem)
    INI_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _chmod_600(INI_PATH)

def _get_router_pid_tree():
    """Dynamically discover THIS managed router's MainPID and all descendant PIDs (zero hardcoded names)."""
    main_pid = None
    if use_systemd():
        try:
            out = subprocess.run(
                ["systemctl", "--user", "show", "-p", "MainPID", "--value", SERVICE_NAME],
                capture_output=True, text=True, timeout=3, check=False,
            ).stdout.strip()
            if out.isdigit() and int(out) > 0:
                main_pid = int(out)
        except Exception:
            pass
    else:
        with ROUTER.lock:
            if ROUTER.proc and ROUTER.proc.poll() is None:
                main_pid = int(ROUTER.proc.pid)

    if not main_pid:
        return []

    # BFS through /proc/<pid>/task/*/children (falls back to pgrep -P) to capture exact child tree
    seen, stack = [], [main_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.append(pid)
        kids = []
        try:
            for ch_f in Path(f"/proc/{pid}/task").glob("*/children"):
                kids.extend(int(x) for x in ch_f.read_text(encoding="utf-8", errors="ignore").split() if x.isdigit())
        except Exception:
            pass
        if not kids:
            try:
                out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, timeout=2, check=False).stdout
                kids = [int(x) for x in out.split() if x.isdigit()]
            except Exception:
                pass
        for k in kids:
            if k not in seen:
                stack.append(k)
    return seen


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_all_and_freeze(freeze_proxy=True, kill_agents=True):
    """Universal emergency stop: freeze Tap Proxy, abort all active upstream sockets, and stop/kill only our router PID tree."""
    notes = []
    # 1. Freeze immediately (0ms): blocks all new inference traffic & auto-heal
    if freeze_proxy:
        TAP.set_frozen(True)
        notes.append("Proxy frozen")

    # 2. Snapshot exact managed router PID tree before stopping
    pids = _get_router_pid_tree()

    # 3. Run socket aborts + child SIGTERM + service stop in PARALLEL (no blocking sleep before stopping GPU)
    n_aborted = [0]
    def _abort_sockets():
        if kill_agents:
            n_aborted[0] = TAP.abort_all_connections()
        try: wiz.WIZARD.cancel()
        except Exception: pass
        try: wiz.BENCH.cancel()
        except Exception: pass

    def _stop_router():
        for pid in reversed(pids):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        try:
            ROUTER.stop()
        except Exception as ex:
            notes.append(f"Router stop warning: {ex}")

    t_sock = threading.Thread(target=_abort_sockets, daemon=True)
    t_stop = threading.Thread(target=_stop_router, daemon=True)
    t_sock.start(); t_stop.start()
    t_sock.join(timeout=1.5)

    # Brief grace window (~0.5s), then hard SIGKILL ONLY survivors from our exact discovered PID snapshot
    deadline = time.monotonic() + 0.5
    while pids and time.monotonic() < deadline:
        if not any(_pid_alive(p) for p in pids):
            break
        time.sleep(0.05)

    killed_hard = 0
    for pid in reversed(pids):
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
                killed_hard += 1
            except OSError:
                pass
    t_stop.join(timeout=2.0)

    if kill_agents:
        notes.append(f"Aborted {n_aborted[0]} active stream(s)")
    if pids:
        notes.append(f"Stopped PIDs {pids}" + (f" (SIGKILL x{killed_hard})" if killed_hard else ""))
    else:
        notes.append("Router already stopped")

    with WORKER.lock:
        WORKER.phase = "FROZEN — stopped, aborted & unloaded" if freeze_proxy else "Stopped"
    WORKER.log("FREEZE & KILL ALL: " + " | ".join(notes))
    return notes


def read_ini_prefs(model_id):
    """Read existing ctx, parallel, kv-unified, vision prefs from models.ini so auto-heal preserves user intent."""
    prefs = {"model_id": model_id, "ctx": 262144, "parallel": 2, "kv_unified": True, "vision_mode": "auto", "layer_major": True, "moe_cache": True, "mtp": True, "verify_load": True, "force": True}
    if not INI_PATH.exists():
        return prefs
    try:
        sec = ""
        for raw in INI_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith(";"):
                continue
            if s.startswith("[") and s.endswith("]"):
                sec = s[1:-1].strip()
                continue
            if "=" not in s:
                continue
            k, v = [x.strip() for x in s.split("=", 1)]
            if sec == "*":
                if k == "parallel":
                    prefs["parallel"] = max(1, min(8, int(v)))
                elif k == "kv-unified":
                    prefs["kv_unified"] = v.lower() in ("true", "1", "on", "yes")
            elif sec == model_id:
                if k == "ctx-size":
                    prefs["ctx"] = max(4096, int(v))
                elif k == "mmproj-device" and v.startswith("CUDA"):
                    prefs["vision_mode"] = v
                elif k == "no-mmproj-offload" and v.lower() in ("true", "1", "on"):
                    prefs["vision_mode"] = "cpu"
    except Exception:
        pass
    return prefs


class ControlWorker:
    """Live host-VRAM probing + 8-attempt multi-knob self-healing apply worker."""

    def __init__(self):
        self.lock = threading.Lock()
        self.heal_lock = threading.Lock()
        self.busy = False
        self.phase = "Idle"
        self.logs = deque(maxlen=250)
        self.last_result = None

    def log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {msg}")

    def _wait_router_up(self):
        for _ in range(30):
            if get_router_models():
                return True
            time.sleep(0.5)
        return False

    def _try_load(self, model_id):
        since_ts = int(time.time()) - 1
        try:
            http_json("/models/load", {"model": model_id}, timeout=15)
        except Exception as ex:
            return False, f"load request failed: {ex}"
        saw_loading = False
        t0 = time.time()
        while time.time() - t0 < 160:
            for m in get_router_models():
                if m["id"] == model_id:
                    st = m["status"]
                    if st == "loaded":
                        return True, ""
                    if st == "loading":
                        saw_loading = True
                    elif st == "unloaded":
                        logs = ROUTER.tail_logs(n=120, since_epoch=since_ts)
                        if saw_loading or "exited with status" in logs or "failed to allocate" in logs or (time.time() - t0) >= 6:
                            return False, logs
            time.sleep(1.0)
        return False, ROUTER.tail_logs(n=120, since_epoch=since_ts)

    def _sanity_check(self, model_id):
        try:
            res = http_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                    "max_tokens": 32, "temperature": 0.0,
                },
                timeout=90,
            )
            ch = (res.get("choices") or [{}])[0].get("message", {})
            txt = (ch.get("content") or "") + (ch.get("reasoning_content") or "")
            return bool(txt.strip()), res.get("timings", {})
        except Exception:
            return False, {}

    def _escalate_vram(self, plan, reason, oom_dev=None, oom_mib=0.0):
        # 1. Trim moe-cache-mib first (instant 512-768 MiB freed on CUDA0 with minimal speed loss)
        if plan["cache_mib"] > 1024:
            old = plan["cache_mib"]
            plan["cache_mib"] = 2048 if old > 2048 else (1536 if old > 1536 else 1024)
            self.log(f"{reason}: trimming moe-cache-mib {old}->{plan['cache_mib']}M.")
            return True
        # 2. If the OOM matches mmproj (~500-1150 MiB) on the exact device holding mmproj, offload mmproj to CPU
        if oom_dev is not None and 500.0 <= oom_mib <= 1150.0 and plan.get("mmproj_dev") == f"CUDA{oom_dev}":
            old = plan["mmproj_dev"]
            plan["mmproj_dev"] = "CPU"
            self.log(f"{reason}: mmproj OOM ({oom_mib:.0f} MiB) on {old} -> falling back mmproj to CPU.")
            return True
        # 3. Trim prefill-ubatch from 1024 -> 512 on large contexts
        if plan["pub"] > 512 and plan["ctx"] >= 131072:
            old = plan["pub"]
            plan["pub"] = 512
            if plan["batch"] > 512:
                plan["batch"] = 512
            self.log(f"{reason}: trimming prefill-ubatch {old}->512.")
            return True
        # 4. Offload +2 MoE layers to CPU (~1.1 GiB freed)
        if plan["ncmoe"] < 34:
            old = plan["ncmoe"]
            plan["ncmoe"] = min(34, old + 2)
            self.log(f"{reason}: bumping MoE CPU offload ncmoe {old}->{plan['ncmoe']}.")
            return True
        # 5. Drop remaining moe-cache-mib to 0
        if plan["cache_mib"] > 0:
            old = plan["cache_mib"]
            plan["cache_mib"] = 0
            self.log(f"{reason}: disabling moe-cache-mib {old}->0M.")
            return True
        # 6. Trim prefill-ubatch to 256
        if plan["pub"] > 256:
            old = plan["pub"]
            plan["pub"] = 256
            if plan["batch"] > 256:
                plan["batch"] = 256
            self.log(f"{reason}: trimming prefill-ubatch {old}->256.")
            return True
        # 7. Final safety valve: fall back GPU vision to CPU
        if plan.get("mmproj_dev", "").startswith("CUDA"):
            old = plan["mmproj_dev"]
            plan["mmproj_dev"] = "CPU"
            self.log(f"{reason}: falling back mmproj {old}->CPU.")
            return True
        return False

    def auto_heal_sync(self, model_id, trigger_reason="Live VRAM OOM"):
        """Single-flight synchronous auto-heal invoked automatically by the :18088 Tap Proxy on load OOM."""
        if TAP.frozen:
            return False
        with self.heal_lock:
            # Another concurrent request may have just healed and loaded this model while we waited!
            cur = get_loaded_child_info().get("id")
            if cur == model_id and ROUTER.status().startswith("active"):
                return True
            req = read_ini_prefs(model_id)
            if model_id not in CFG.get("models", {}):
                # Fallback to first configured model if caller passed an unknown alias
                first_id = next(iter(CFG.get("models", {}).keys()), "")
                if not first_id:
                    return False
                req = read_ini_prefs(first_id)
            plan = resolve_plan(req)
            if not plan["binary"] or not Path(plan["binary"]).exists() or not plan["model"] or not Path(plan["model"]).exists():
                return False
            with self.lock:
                if self.busy:
                    pass
                else:
                    self.busy = True
                    self.logs.clear()
                    self.phase = f"Auto-healing {plan['model_id']} ({trigger_reason})..."
            # If another UI Apply is already busy, wait for it to finish
            t0 = time.monotonic()
            while True:
                with self.lock:
                    if not self.busy:
                        break
                    # If we initiated this heal, run _worker directly now
                    if self.phase.startswith("Auto-healing "):
                        break
                if time.monotonic() - t0 > 180:
                    return False
                time.sleep(0.5)
            with self.lock:
                run_now = self.busy and self.phase.startswith("Auto-healing ")
            if run_now:
                self.log(f"AUTO-HEAL TRIGGERED ({trigger_reason}) for {plan['model_id']} @ {plan['ctx']:,}")
                self._worker(req, plan)
            with self.lock:
                res = self.last_result or {}
            return bool(res.get("ok"))

    def apply(self, req):
        with self.lock:
            if self.busy:
                return False, "An apply/tune job is already running."
            plan = resolve_plan(req)
            if not plan["binary"] or not Path(plan["binary"]).exists():
                return False, f"Engine binary not found: {plan['binary']}"
            if not plan["model"] or not Path(plan["model"]).exists():
                return False, f"Model GGUF not found: {plan['model']}"
            if not req.get("force", False) and is_router_busy():
                return False, "Router slot is busy. Check 'Force interrupt' to override."
            self.busy = True
            self.logs.clear()
            self.phase = "Starting..."
        threading.Thread(target=self._worker, args=(req, plan), daemon=True).start()
        return True, "Started"

    def _worker(self, req, plan):
        ini_bak, svc_bak = backup_files()
        verify = bool(req.get("verify_load", True))
        min_free_prim = 256 if plan["caps"]["is_betelgeuse"] else 150
        min_free_sec = 150

        try:
            self.log(f"Backed up config -> {ini_bak.name}")
            if not verify:
                write_plan_files(plan)
                ROUTER.start_or_restart(plan)
                if not self._wait_router_up():
                    raise RuntimeError("Router failed to come online.")
                save_last_good()
                self.log("Applied & restarted (load verification skipped).")
                with self.lock:
                    self.phase = f"Applied {plan['model_id']} @ {plan['ctx']:,}"
                    self.last_result = {"ok": True, "plan": plan}
                    self.busy = False
                return

            with self.lock:
                self.phase = "Probing live host VRAM & RAM baseline..."
            ROUTER.stop()
            time.sleep(1.2)
            base_gpus = hw.detect_gpus()
            mem = hw.read_system_memory()
            if base_gpus:
                # Re-resolve plan using true router-stopped free VRAM!
                plan = resolve_plan(req, live_gpus=base_gpus)
                gstr = ", ".join(f"GPU{g['index']}={g['free_mib']}MiB" for g in base_gpus)
                self.log(f"Baseline free VRAM (router stopped): {gstr} | RAM avail={mem['mem_avail_mb']/1024:.1f}GiB, Swap={mem['swap_used_mb']/1024:.1f}GiB")
            else:
                self.log(f"Baseline host state: no NVML GPU telemetry | RAM avail={mem['mem_avail_mb']/1024:.1f}GiB")

            seen = set()
            oom_devs = set()
            split_shifts = 0
            order = plan.get("gpu_order") or []
            for attempt in range(1, 9):
                sig = (tuple(plan["split_parts"]), plan["ncmoe"], plan["cache_mib"], plan["pub"], plan["batch"], plan["mmproj_dev"])
                if sig in seen and not self._escalate_vram(plan, "Avoiding duplicate config"):
                    raise RuntimeError("Exhausted VRAM adaptation knobs.")
                seen.add((tuple(plan["split_parts"]), plan["ncmoe"], plan["cache_mib"], plan["pub"], plan["batch"], plan["mmproj_dev"]))

                with self.lock:
                    self.phase = f"Attempt {attempt}/8: loading {plan['model_id']} (nc={plan['ncmoe']}, pub={plan['pub']}, cache={plan['cache_mib']}M)..."
                self.log(f"[Attempt {attempt}/8] ncmoe={plan['ncmoe']} split={plan['split_parts']} pub={plan['pub']} cache={plan['cache_mib']}M vision={plan['mmproj_dev'] or 'OFF'} np={plan['parallel']}")
                write_plan_files(plan)
                ROUTER.start_or_restart(plan)
                if not self._wait_router_up():
                    raise RuntimeError("Router failed to come online after restart.")

                ok, logs = self._try_load(plan["model_id"])
                if ok:
                    live = {g["index"]: g["free_mib"] for g in hw.detect_gpus()}
                    if live and order:
                        self.log("Loaded cleanly! Free VRAM: " + ", ".join(f"GPU{idx}={live.get(idx, '?')}MiB" for idx in order))
                        f_prim = live.get(order[0], 9999)
                        f_sec  = live.get(order[1], 9999) if len(order) >= 2 else 9999
                        if f_prim < min_free_prim and attempt < 8:
                            if len(order) == 2 and f_sec >= min_free_sec + 350 and plan["split_parts"]:
                                sp = plan["split_parts"]
                                shift = round(max(0.35, min(1.0, ((f_sec - f_prim) / 2.0) / 1024.0 * 0.45)), 2)
                                plan["split_parts"] = [round(max(2.0, sp[0] - shift), 2), round(sp[1] + shift, 2)]
                                self.log(f"Primary GPU free ({f_prim} MiB) < {min_free_prim} MiB floor; shifting split -> {plan['split_parts']}.")
                                continue
                            if self._escalate_vram(plan, f"Primary GPU free ({f_prim} MiB) < {min_free_prim} MiB floor"):
                                continue
                        # Universal multi-GPU VRAM auto-balancer: prevent leaving >1 GiB stranded on one GPU while the other is tight!
                        if len(order) == 2 and len(plan.get("split_parts") or []) == 2 and attempt < 6 and split_shifts < 2:
                            tight_vram = min(f_prim, f_sec)
                            imbalance = abs(f_prim - f_sec)
                            if tight_vram < 700 and imbalance >= 650:
                                sp = plan["split_parts"]
                                delta = round(max(0.25, min(0.90, (imbalance / 2.0) / 1024.0 * 0.42)), 2)
                                if f_prim > f_sec and sp[1] > 2.0:
                                    plan["split_parts"] = [round(sp[0] + delta, 2), round(max(1.5, sp[1] - delta), 2)]
                                    split_shifts += 1
                                    self.log(f"Auto-balancing lopsided VRAM (GPU{order[0]}={f_prim}M vs GPU{order[1]}={f_sec}M): shifting split -> {plan['split_parts']}.")
                                    continue
                                elif f_sec > f_prim and sp[0] > 4.0:
                                    plan["split_parts"] = [round(max(2.0, sp[0] - delta), 2), round(sp[1] + delta, 2)]
                                    split_shifts += 1
                                    self.log(f"Auto-balancing lopsided VRAM (GPU{order[0]}={f_prim}M vs GPU{order[1]}={f_sec}M): shifting split -> {plan['split_parts']}.")
                                    continue

                    with self.lock:
                        self.phase = "Running live inference sanity check..."
                    passed, timings = self._sanity_check(plan["model_id"])
                    if not passed:
                        if attempt < 8 and self._escalate_vram(plan, "Sanity completion failed"):
                            continue
                        raise RuntimeError("Model loaded, but sanity completion failed.")

                    save_last_good()
                    st = {
                        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "plan": plan, "gpu_free_mib": live,
                        "decode_tps": round(timings.get("predicted_per_second", 0.0), 1),
                    }
                    STATE_PATH.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
                    if TUNED_PATH.exists() and plan.get("split_parts"):
                        try:
                            td = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
                            keys = [f"{plan['model_id']}:{plan['ctx']}"]
                            for cm in wiz.load_catalog().get("models", []):
                                if cm["id"] == plan["model_id"]:
                                    keys.extend(f"{al}:{plan['ctx']}" for al in (cm.get("aliases") or []))
                            changed_td = False
                            for tk in keys:
                                if tk in td and isinstance(td[tk].get("config"), dict):
                                    td[tk]["config"]["split_parts"] = list(plan["split_parts"])
                                    changed_td = True
                            if changed_td:
                                _tmp_td = TUNED_PATH.with_suffix(".json.tmp")
                                _tmp_td.write_text(json.dumps(td, indent=2) + "\n", encoding="utf-8")
                                os.replace(_tmp_td, TUNED_PATH)
                        except Exception:
                            pass
                    self.log(f"SUCCESS! {plan['model_id']} LIVE @ {plan['ctx']:,} ({plan['kv']}/{plan['kv_v']}) | Sanity={st['decode_tps']} t/s")
                    with self.lock:
                        self.phase = f"LIVE: {plan['model_id']} @ {plan['ctx']:,}"
                        self.last_result = {"ok": True, "state": st}
                        self.busy = False
                    return

                is_pp_err = bool(re.search(r"failed to allocate compute (pp|tg)?\s*buffers?", logs, re.I))
                m = re.search(r"allocating\s+([\d.]+)\s+MiB\s+on\s+device\s+(\d+)", logs)
                m2 = re.search(r"failed to allocate CUDA(\d+)", logs)
                is_oom = is_pp_err or bool(m or m2) or ("out of memory" in logs.lower())

                if attempt < 8 and is_oom:
                    dev = int(m.group(2)) if m else (int(m2.group(1)) if m2 else None)
                    mib = float(m.group(1)) if m else 0.0
                    if dev is not None:
                        oom_devs.add(dev)
                    # Only shift tensor-split if ONLY 1 GPU has OOM'd and we haven't shifted >= 2 times;
                    # if both GPUs are tight (or this is a primary-GPU cache/mmproj OOM), shrink total VRAM instead!
                    if dev is not None and len(oom_devs) == 1 and split_shifts < 2 and len(order) == 2 and len(plan["split_parts"]) == 2 and not (dev == 0 and plan["cache_mib"] > 1536):
                        step = max(0.35, min(1.0, (max(mib, 384.0) / 1024.0) * 0.6))
                        sp = plan["split_parts"]
                        if dev == 0 and sp[0] > 4.0:
                            plan["split_parts"] = [round(sp[0] - step, 2), round(sp[1] + step, 2)]
                            split_shifts += 1
                            self.log(f"CUDA0 OOM ({mib:.0f} MiB): shifting split -> {plan['split_parts']}.")
                            continue
                        if dev == 1 and sp[1] > 2.0:
                            plan["split_parts"] = [round(sp[0] + step, 2), round(sp[1] - step, 2)]
                            split_shifts += 1
                            self.log(f"CUDA1 OOM ({mib:.0f} MiB): shifting split -> {plan['split_parts']}.")
                            continue
                    if self._escalate_vram(plan, f"GPU{dev if dev is not None else '?'} OOM ({mib:.0f} MiB)", oom_dev=dev, oom_mib=mib):
                        continue

                errs = [ln.strip() for ln in logs.splitlines() if " E " in ln or "CUDA" in ln or "failed to" in ln][-4:]
                raise RuntimeError("Load failed: " + (" | ".join(errs) if errs else "check router logs"))

            raise RuntimeError("Exhausted auto-tune attempts.")
        except Exception as ex:
            self.log(f"ERROR: {ex}")
            self.log("Rolling back to pre-apply backup...")
            if ini_bak.exists():
                shutil.copy2(ini_bak, INI_PATH)
            if use_systemd() and svc_bak.exists():
                shutil.copy2(svc_bak, SERVICE_PATH)
            try:
                ROUTER.start_or_restart()
            except Exception:
                pass
            with self.lock:
                self.phase = f"Rolled back: {ex}"
                self.last_result = {"ok": False, "error": str(ex)}
                self.busy = False

    def rollback(self):
        with self.lock:
            if self.busy:
                return False, "Wait for current job to finish."
        ini_src = SNAPSHOT_DIR / "models.last-good.ini"
        if not ini_src.exists():
            return False, "No last-good snapshot found yet."
        shutil.copy2(ini_src, INI_PATH)
        svc_src = SNAPSHOT_DIR / "router.last-good.service"
        if use_systemd() and svc_src.exists():
            shutil.copy2(svc_src, SERVICE_PATH)
        try:
            ROUTER.start_or_restart()
        except Exception:
            pass
        self.log("Rolled back to models.last-good.ini.")
        return True, "Restored last-good snapshot"

    def snapshot(self):
        with self.lock:
            return {"busy": self.busy, "phase": self.phase, "logs": list(self.logs), "last_result": self.last_result}


WORKER = ControlWorker()


# ==============================================================================
# Live Single-Window Thinking / Screenshot / Tool-Call Tap Proxy
# ==============================================================================
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host",
}


class TapStore:
    def __init__(self, max_traces=30, max_images=260):
        self.lock = threading.RLock()
        self.traces = deque(maxlen=max_traces)
        self.by_id = {}
        self.images = {}
        self.img_order = deque(maxlen=max_images)
        self.seq = 0
        self.active_count = 0
        self.paused = False
        self.app_ctx = {}
        self.max_images_kept = int(CFG.get('max_images_kept', 4))
        self.app_trim_drop = {}  # app_id -> sticky count of oldest images omitted
        self.trim_slack = 8      # allow +8 new images before advancing trim boundary (preserves KV cache!)
        self.pin_loaded_model = bool(CFG.get('pin_loaded_model', True))
        self.auto_heal_oom = bool(CFG.get('auto_heal_oom', True))
        self.frozen = False
        self.active_conns = set()
        self.conn_by_tid = {}
        self.cancel_by_tid = {}
        self.queue_mode = str(CFG.get('queue_mode', 'sequential'))  # parallel | sequential | orchestrator
        self.orchestrator_app_id = str(CFG.get('orchestrator_app_id', ''))
        self.worker_grace_s = float(CFG.get('worker_grace_s', 1.5))
        self.sticky_lease_s = float(CFG.get('sticky_lease_s', 12.0))
        self.sticky_min_tokens = int(CFG.get('sticky_min_tokens', 16384))
        self.aux_endpoint = str(CFG.get('aux_endpoint', '') or '').rstrip('/')
        self.aux_model = str(CFG.get('aux_model', '') or '')
        self.aux_max_est_tokens = int(CFG.get('aux_max_est_tokens', 12000))
        self.sched_cond = threading.Condition(self.lock)
        self.running_tids = {}     # tid -> app_id
        self.queued_tids = []      # list of (tid, app_id)
        self.last_worker_end = 0.0
        self.last_slot_session = ""
        self.last_slot_app = ""
        self.last_slot_tokens = 0
        self.last_slot_end = 0.0
        self._backend_slots_cache = (0.0, 2)
        self.evictions = deque(maxlen=40)
        self._pinned_cache = (0.0, None)
        self._load_persisted_settings()

    def _load_persisted_settings(self):
        if not PROXY_SETTINGS_PATH.exists():
            return
        try:
            s = json.loads(PROXY_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(s, dict):
                if s.get("queue_mode") in ("parallel", "sequential", "orchestrator"):
                    self.queue_mode = s["queue_mode"]
                if "orchestrator_app_id" in s:
                    self.orchestrator_app_id = str(s["orchestrator_app_id"] or "").strip()[:32]
                if "worker_grace_s" in s:
                    self.worker_grace_s = max(0.0, min(15.0, float(s["worker_grace_s"])))
                if "sticky_lease_s" in s:
                    self.sticky_lease_s = max(0.0, min(60.0, float(s["sticky_lease_s"])))
                if "pin_loaded_model" in s:
                    self.pin_loaded_model = bool(s["pin_loaded_model"])
                if "auto_heal_oom" in s:
                    self.auto_heal_oom = bool(s["auto_heal_oom"])
                if "max_images_kept" in s:
                    v = int(s["max_images_kept"])
                    self.max_images_kept = 0 if v <= 0 else min(100, v)
        except Exception:
            pass

    def save_persisted_settings(self):
        with self.lock:
            obj = {
                "queue_mode": self.queue_mode,
                "orchestrator_app_id": self.orchestrator_app_id,
                "worker_grace_s": self.worker_grace_s,
                "sticky_lease_s": self.sticky_lease_s,
                "pin_loaded_model": self.pin_loaded_model,
                "auto_heal_oom": self.auto_heal_oom,
                "max_images_kept": self.max_images_kept,
            }
        try:
            tmp = PROXY_SETTINGS_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp, 0o600)
            os.replace(tmp, PROXY_SETTINGS_PATH)
        except Exception:
            pass

    def _store_data_url(self, url):
        if not isinstance(url, str):
            return None
        if url.startswith("data:") and ";base64," in url:
            try:
                head, b64 = url.split(";base64,", 1)
                mime = head[5:] or "image/png"
                raw = base64.b64decode(b64)
                img_id = f"img_{uuid.uuid4().hex[:10]}"
                with self.lock:
                    if len(self.img_order) == self.img_order.maxlen:
                        self.images.pop(self.img_order.popleft(), None)
                    self.images[img_id] = (mime, raw)
                    self.img_order.append(img_id)
                return {"url": f"/api/trace/img/{img_id}", "bytes": len(raw), "mime": mime}
            except Exception:
                return {"url": "", "bytes": 0, "mime": "image/decode-error"}
        return {"url": url, "bytes": 0, "mime": "remote"}

    def get_image(self, img_id):
        with self.lock:
            return self.images.get(img_id)

    def clear(self):
        with self.lock:
            self.traces.clear()
            self.by_id.clear()
            self.images.clear()
            self.img_order.clear()
            self.app_ctx.clear()
            self.app_trim_drop.clear()


    def set_max_images(self, val):
        with self.lock:
            v = int(val)
            self.max_images_kept = 0 if v <= 0 else min(100, v)
            self.app_trim_drop.clear()
            return self.max_images_kept

    def set_pin_loaded_model(self, val):
        with self.lock:
            self.pin_loaded_model = bool(val)
            return self.pin_loaded_model

    def set_auto_heal_oom(self, val):
        with self.lock:
            self.auto_heal_oom = bool(val)
            return self.auto_heal_oom

    def set_frozen(self, val):
        with self.sched_cond:
            self.frozen = bool(val)
            if self.frozen:
                for ev in self.cancel_by_tid.values():
                    ev.set()
            self.sched_cond.notify_all()
            return self.frozen

    def set_queue_settings(self, queue_mode=None, orchestrator_app_id=None, worker_grace_s=None, sticky_lease_s=None):
        with self.sched_cond:
            if queue_mode in ("parallel", "sequential", "orchestrator"):
                self.queue_mode = queue_mode
            if orchestrator_app_id is not None:
                self.orchestrator_app_id = str(orchestrator_app_id or "").strip()[:32]
            if worker_grace_s is not None:
                self.worker_grace_s = max(0.0, min(15.0, float(worker_grace_s)))
            if sticky_lease_s is not None:
                self.sticky_lease_s = max(0.0, min(60.0, float(sticky_lease_s)))
            self.sched_cond.notify_all()
            return {
                "queue_mode": self.queue_mode,
                "orchestrator_app_id": self.orchestrator_app_id,
                "worker_grace_s": self.worker_grace_s,
                "sticky_lease_s": self.sticky_lease_s,
            }

    def get_backend_slot_count(self):
        with self.lock:
            ts, cnt = self._backend_slots_cache
        now = time.monotonic()
        if now - ts < 5.0:
            return cnt
        slots = get_child_slots()
        cnt = max(1, len(slots)) if slots else 2
        with self.lock:
            self._backend_slots_cache = (now, cnt)
        return cnt

    def should_route_aux(self, session_id, est_total_tokens):
        if not self.aux_endpoint:
            return False
        if est_total_tokens > self.aux_max_est_tokens:
            return False
        with self.lock:
            if self.last_slot_tokens >= self.sticky_min_tokens and session_id and session_id != self.last_slot_session:
                return True
        return False

    def register_conn(self, conn, tid=None):
        if conn is not None:
            with self.lock:
                self.active_conns.add(conn)
                if tid is not None:
                    self.conn_by_tid[tid] = conn

    def unregister_conn(self, conn, tid=None):
        if conn is not None:
            with self.lock:
                self.active_conns.discard(conn)
                if tid is not None and self.conn_by_tid.get(tid) is conn:
                    self.conn_by_tid.pop(tid, None)

    def _shutdown_conn(self, c):
        try:
            sock = getattr(c, "sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
            c.close()
            return True
        except Exception:
            return False

    def cancel_traces(self, tid=None, app_id=None, all_queued=False):
        """Cancel one specific turn, one client stream, or all queued turns cleanly without touching other slots."""
        to_close = []
        n_marked = 0
        with self.sched_cond:
            target_tids = set()
            if tid is not None:
                target_tids.add(int(tid))
            if app_id:
                for r in self.traces:
                    if r.get("app_id") == app_id and r.get("status") in ("queued", "waiting_workers", "prefill", "thinking", "answering", "tool_call"):
                        target_tids.add(r["id"])
            if all_queued:
                for qtid, _ in list(self.queued_tids):
                    target_tids.add(qtid)
            for t_id in target_tids:
                ev = self.cancel_by_tid.get(t_id)
                if ev is not None:
                    ev.set()
                c = self.conn_by_tid.pop(t_id, None)
                if c is not None:
                    self.active_conns.discard(c)
                    to_close.append(c)
                rec = self.by_id.get(t_id)
                if rec and rec.get("status") in ("queued", "waiting_workers", "prefill", "thinking", "answering", "tool_call"):
                    rec["status"] = "cancelled"
                    rec["error"] = "Cancelled by user"
                    rec["queue_pos"] = 0
                    n_marked += 1
            self.sched_cond.notify_all()
        for c in to_close:
            self._shutdown_conn(c)
        return {"cancelled": max(n_marked, len(to_close)), "sockets_closed": len(to_close)}

    def acquire_turn(self, tid, app_id, session_id="", est_tokens=0):
        """Universal turn scheduler: single-slot auto-serialization, sticky deep-cache lease, same-session coalescing, FIFO, or Orchestrator Yield."""
        if tid is None:
            return True, ""
        cancel_ev = threading.Event()
        to_close = []
        n_slots = self.get_backend_slot_count()
        with self.sched_cond:
            self.cancel_by_tid[tid] = cancel_ev
            eff_mode = "sequential" if (self.queue_mode == "parallel" and n_slots == 1) else self.queue_mode

            # Coalesce superseded queued turns from the exact same session_id (prevents back-to-back identical-offset rollbacks!)
            if n_slots == 1 and session_id:
                for qt, qa in list(self.queued_tids):
                    qrec = self.by_id.get(qt)
                    if qrec and qrec.get("session_id") == session_id:
                        qev = self.cancel_by_tid.get(qt)
                        if qev is not None:
                            qev.set()
                        qrec["status"] = "cancelled"
                        qrec["error"] = "Coalesced (superseded by newer turn from same session)"
                        qrec["queue_pos"] = 0
                        self.queued_tids = [(x, y) for x, y in self.queued_tids if x != qt]

            if eff_mode == "parallel" and not self.frozen:
                self.running_tids[tid] = app_id
                return True, ""

            self.queued_tids.append((tid, app_id))
            try:
                while True:
                    if cancel_ev.is_set():
                        return False, "Cancelled / coalesced"
                    if self.frozen:
                        return False, "Router is frozen"

                    # Sticky deep-cache lease on single-slot backends: protect active >=16K Slot 0 cache from short unrelated hops
                    lease_rem = 0.0
                    if n_slots == 1 and self.sticky_lease_s > 0 and self.last_slot_tokens >= self.sticky_min_tokens:
                        if session_id and self.last_slot_session and session_id != self.last_slot_session:
                            lease_rem = (self.last_slot_end + self.sticky_lease_s) - time.monotonic()
                            # Skip waiting if another same-session turn is already queued (it goes next!)
                            same_sess_waiting = any((self.by_id.get(qt) or {}).get("session_id") == self.last_slot_session for qt, _ in self.queued_tids)
                            if same_sess_waiting:
                                lease_rem = max(lease_rem, 0.5)

                    if eff_mode == "sequential":
                        # Prioritize queued turn matching the warm Slot 0 session if single-slot!
                        next_tid = self.queued_tids[0][0] if self.queued_tids else tid
                        if n_slots == 1 and self.last_slot_session and self.last_slot_tokens >= self.sticky_min_tokens:
                            hit = next((qt for qt, _ in self.queued_tids if (self.by_id.get(qt) or {}).get("session_id") == self.last_slot_session), None)
                            if hit is not None:
                                next_tid = hit
                        if not self.running_tids and next_tid == tid and lease_rem <= 0.0:
                            break
                        pos = next((i + 1 for i, (qt, _) in enumerate(self.queued_tids) if qt == tid), 1)
                        rec = self.by_id.get(tid)
                        if rec:
                            rec["status"] = "waiting_workers" if lease_rem > 0 else "queued"
                            rec["queue_pos"] = pos
                        self.sched_cond.wait(timeout=min(0.5, max(0.05, lease_rem)) if lease_rem > 0 else 0.5)
                        continue

                    orch = self.orchestrator_app_id
                    is_orch = bool(orch) and (app_id == orch)
                    if not is_orch:
                        first_worker = next((qt for qt, qa in self.queued_tids if (not orch) or (qa != orch)), None)
                        if not self.running_tids and first_worker == tid and lease_rem <= 0.0:
                            break
                        pos = next((i + 1 for i, (qt, _) in enumerate(self.queued_tids) if qt == tid), 1)
                        rec = self.by_id.get(tid)
                        if rec:
                            rec["status"] = "waiting_workers" if lease_rem > 0 else "queued"
                            rec["queue_pos"] = pos
                        self.sched_cond.wait(timeout=min(0.5, max(0.05, lease_rem)) if lease_rem > 0 else 0.5)
                    else:
                        any_worker_q = any(qa != orch for _, qa in self.queued_tids)
                        first_orch = next((qt for qt, qa in self.queued_tids if qa == orch), None)
                        grace_rem = (self.last_worker_end + self.worker_grace_s) - time.monotonic() if self.last_worker_end > 0 else 0.0
                        wait_rem = max(grace_rem, lease_rem)
                        if not self.running_tids and not any_worker_q and first_orch == tid and wait_rem <= 0.0:
                            break
                        pos = next((i + 1 for i, (qt, _) in enumerate(self.queued_tids) if qt == tid), 1)
                        rec = self.by_id.get(tid)
                        if rec:
                            rec["status"] = "waiting_workers" if (any_worker_q or any(a != orch for a in self.running_tids.values()) or wait_rem > 0) else "queued"
                            rec["queue_pos"] = pos
                        self.sched_cond.wait(timeout=min(0.5, max(0.05, wait_rem)) if wait_rem > 0 else 0.5)

                # Cache-eviction telemetry when displacing a deep warm session on single-slot backend
                if n_slots == 1 and self.last_slot_tokens >= self.sticky_min_tokens and session_id and self.last_slot_session and session_id != self.last_slot_session:
                    note = f"Evicted {self.last_slot_tokens//1000}K ({self.last_slot_app}/{self.last_slot_session} -> {app_id}/{session_id})"
                    ev_rec = {"at": datetime.datetime.now().strftime("%H:%M:%S"), "tid": tid, "prev_app": self.last_slot_app, "prev_session": self.last_slot_session, "prev_tokens": self.last_slot_tokens, "new_app": app_id, "new_session": session_id, "note": note}
                    self.evictions.append(ev_rec)
                    rec = self.by_id.get(tid)
                    if rec:
                        rec["evicted_note"] = note

                self.running_tids[tid] = app_id
                rec = self.by_id.get(tid)
                if rec:
                    rec["status"] = "prefill"
                    rec["queue_pos"] = 0
                return True, ""
            finally:
                self.queued_tids = [(qt, qa) for qt, qa in self.queued_tids if qt != tid]

    def release_turn(self, tid, app_id):
        if tid is None:
            return
        with self.sched_cond:
            was_running = tid in self.running_tids
            self.running_tids.pop(tid, None)
            self.queued_tids = [(qt, qa) for qt, qa in self.queued_tids if qt != tid]
            self.cancel_by_tid.pop(tid, None)
            self.conn_by_tid.pop(tid, None)
            rec = self.by_id.get(tid)
            if was_running and rec:
                tm = rec.get("timings") or {}
                tot_tok = int(tm.get("cache_n") or 0) + int(tm.get("prompt_n") or 0)
                if tot_tok <= 0:
                    tot_tok = int(rec.get("est_total_tokens") or 0)
                if not rec.get("routed_aux"):
                    self.last_slot_session = rec.get("session_id") or ""
                    self.last_slot_app = app_id
                    self.last_slot_tokens = tot_tok
                    self.last_slot_end = time.monotonic()
            if was_running and self.orchestrator_app_id and app_id and app_id != self.orchestrator_app_id:
                self.last_worker_end = time.monotonic()
            self.sched_cond.notify_all()

    def mark_healed(self, tid, msg="Auto-healed VRAM for live host state"):
        with self.lock:
            rec = self.by_id.get(tid)
            if rec:
                rec["auto_healed"] = True
                rec["status"] = "prefill"
                rec["error"] = ""
                rec["heal_note"] = msg

    def get_pinned_loaded_model(self):
        with self.lock:
            if not self.pin_loaded_model:
                return None
            ts, cached_id = self._pinned_cache
        now = time.monotonic()
        if now - ts < 1.0:
            return cached_id
        loaded_id = get_loaded_child_info().get("id")
        with self.lock:
            self._pinned_cache = (now, loaded_id)
        return loaded_id

    def trim_old_images(self, req_obj):
        """Sticky prefix-preserving trimmer: keeps oldest omitted boundary pinned so the KV cache
        is NOT wiped on every single new screenshot. Only advances when kept images > limit + trim_slack."""
        limit = self.max_images_kept
        if limit <= 0:
            return req_obj, 0
        msgs = req_obj.get("messages")
        if not isinstance(msgs, list):
            return req_obj, 0

        # Fingerprint app/conversation stream
        tools_obj = req_obj.get("tools") or []
        first_txt = ""
        for m in msgs[:2]:
            c = m.get("content")
            if isinstance(c, str) and c:
                first_txt = c[:400]; break
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                        first_txt = part["text"][:400]; break
                if first_txt:
                    break
        app_id = hashlib.sha1((first_txt + "|" + str(len(tools_obj))).encode("utf-8", errors="ignore")).hexdigest()[:6]

        locs = []
        for mi, m in enumerate(msgs):
            c = m.get("content")
            if isinstance(c, list):
                for pi, part in enumerate(c):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        locs.append((mi, pi))

        n_imgs = len(locs)
        if n_imgs <= limit:
            # New/short conversation: reset sticky drop pointer
            with self.lock:
                self.app_trim_drop.pop(app_id, None)
            return req_obj, 0

        with self.lock:
            sticky_drop = int(self.app_trim_drop.get(app_id, 0))
            if sticky_drop == 0:
                # First trim on this stream: pin boundary at (n_imgs - limit)
                sticky_drop = n_imgs - limit
            elif n_imgs - sticky_drop > limit + self.trim_slack:
                # Batch-advance only once slack (+8 screenshots) is full -> 8 consecutive KV cache hits!
                sticky_drop = n_imgs - limit
            elif sticky_drop >= n_imgs:
                sticky_drop = max(0, n_imgs - limit)
            self.app_trim_drop[app_id] = sticky_drop

        if sticky_drop <= 0:
            return req_obj, 0
        for mi, pi in locs[:sticky_drop]:
            msgs[mi]["content"][pi] = {
                "type": "text",
                "text": "[older screenshot omitted by Tap Proxy to save context & prefill time]",
            }
        return req_obj, sticky_drop
    def set_paused(self, val):
        with self.lock:
            self.paused = bool(val)
            return self.paused

    def start_trace(self, path, req_obj, trimmed_images=0, rerouted_from="", client_hint=""):
        with self.lock:
            if self.paused:
                return None
            self.seq += 1
            tid = self.seq
            self.active_count += 1
        msgs = req_obj.get("messages") or []
        tools_obj = req_obj.get("tools") or []
        parsed, images_meta = [], []
        text_chars = len(json.dumps(tools_obj)) if tools_obj else 0
        for m in msgs:
            role = m.get("role", "?")
            c = m.get("content")
            parts = []
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for part in c:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        u = part.get("image_url")
                        im = self._store_data_url(u.get("url", "") if isinstance(u, dict) else (u or ""))
                        if im:
                            im["msg_role"] = role
                            images_meta.append(im)
                            parts.append(f"[IMAGE {im['mime']} {im['bytes']//1024}KB]")
            if m.get("tool_calls"):
                parts.append("[TOOL_CALLS] " + json.dumps(m["tool_calls"]))
            joined = "\n".join(parts)
            text_chars += len(joined)
            if len(joined) > 6000:
                joined = joined[:3000] + "\n... [truncated] ...\n" + joined[-2500:]
            parsed.append({"role": role, "text": joined})

        per_img_tok = int(CFG.get("image_max_tokens", 1024) or 1024)
        est_img_tok = len(images_meta) * per_img_tok
        est_txt_tok = max(1, int(round(text_chars / 3.8))) if text_chars > 0 else 0
        est_tot_tok = est_img_tok + est_txt_tok
        # Fingerprint app/KV stream by first non-empty system/user prefix
        prefix_raw = (parsed[0]["text"][:400] if parsed else "") + "|" + str(len(tools_obj))
        app_id = hashlib.sha1(prefix_raw.encode("utf-8", errors="ignore")).hexdigest()[:6]
        first_user_txt = next((p_item["text"][:600] for p_item in parsed if p_item.get("role") == "user" and p_item.get("text")), "")
        session_id = hashlib.sha1((app_id + "|" + first_user_txt).encode("utf-8", errors="ignore")).hexdigest()[:6]
        hint = re.sub(r"[^A-Za-z0-9._ /-]+", "", str(client_hint or "")).strip()[:28]
        if hint:
            app_lbl = hint
        elif images_meta:
            app_lbl = f"Vision {app_id[:4]}"
        elif tools_obj:
            app_lbl = f"Agent {app_id[:4]}"
        else:
            app_lbl = f"Client {app_id[:4]}"
        rec = {
            "id": tid, "path": path, "started_at": datetime.datetime.now().strftime("%H:%M:%S"),
            "t0": time.monotonic(), "ttft_s": None, "elapsed_s": 0.0, "status": "prefill",
            "model": req_obj.get("model", ""), "stream": bool(req_obj.get("stream", False)),
            "n_tools": len(tools_obj), "n_messages": len(msgs),
            "images": images_meta, "messages_tail": parsed[-6:],
            "est_img_tokens": est_img_tok, "est_text_tokens": est_txt_tok, "est_total_tokens": est_tot_tok,
            "trimmed_images": int(trimmed_images or 0),
            "rerouted_from": str(rerouted_from or ""),
            "auto_healed": False, "heal_note": "", "queue_pos": 0,
            "app_id": app_id, "session_id": session_id, "app_label": app_lbl, "evicted_note": "", "routed_aux": False,
            "reasoning": "", "content": "", "tool_calls": {}, "timings": {}, "error": "",
        }
        with self.lock:
            if len(self.traces) == self.traces.maxlen:
                self.by_id.pop(self.traces[0]["id"], None)
            self.traces.append(rec)
            self.by_id[tid] = rec
            self.app_ctx[app_id] = {
                "app_id": app_id, "label": app_lbl, "model": rec["model"],
                "n_images": len(images_meta), "est_img_tokens": est_img_tok,
                "est_text_tokens": est_txt_tok, "est_total_tokens": est_tot_tok,
                "updated_at": rec["started_at"],
            }
            if len(self.app_ctx) > 8:
                oldest = next(iter(self.app_ctx))
                self.app_ctx.pop(oldest, None)
        return tid

    def feed_delta(self, tid, obj):
        with self.lock:
            rec = self.by_id.get(tid)
            if not rec:
                return
            now = time.monotonic()
            rec["elapsed_s"] = round(now - rec["t0"], 2)
            if obj.get("timings"):
                rec["timings"] = obj["timings"]
            if obj.get("error"):
                rec["error"] = str(obj["error"])
                rec["status"] = "error"
            for ch in (obj.get("choices") or []):
                d = ch.get("delta") or ch.get("message") or {}
                rc = d.get("reasoning_content")
                if rc:
                    if rec["ttft_s"] is None:
                        rec["ttft_s"] = round(now - rec["t0"], 2)
                    rec["status"] = "thinking"
                    rec["reasoning"] = (rec["reasoning"] + rc)[-40000:]
                ct = d.get("content")
                if ct:
                    if rec["ttft_s"] is None:
                        rec["ttft_s"] = round(now - rec["t0"], 2)
                    in_think = rec.get("_in_think", False)
                    buf = ct
                    out_ct, out_rc = "", ""
                    while buf:
                        if in_think:
                            ei = buf.find("</think>")
                            if ei == -1:
                                out_rc += buf; buf = ""
                            else:
                                out_rc += buf[:ei]; buf = buf[ei + 8:]; in_think = False
                        else:
                            si = buf.find("<think>")
                            if si == -1:
                                out_ct += buf; buf = ""
                            else:
                                out_ct += buf[:si]; buf = buf[si + 7:]; in_think = True
                    rec["_in_think"] = in_think
                    if out_rc:
                        rec["status"] = "thinking"
                        rec["reasoning"] = (rec["reasoning"] + out_rc)[-40000:]
                    if out_ct:
                        if rec["status"] in ("prefill", "thinking") and out_ct.strip():
                            rec["status"] = "answering"
                        rec["content"] = (rec["content"] + out_ct)[-40000:]
                for tc in (d.get("tool_calls") or []):
                    if rec["ttft_s"] is None:
                        rec["ttft_s"] = round(now - rec["t0"], 2)
                    rec["status"] = "tool_call"
                    slot = rec["tool_calls"].setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""

    def finish_trace(self, tid, status="done", err=""):
        with self.lock:
            self.active_count = max(0, self.active_count - 1)
            rec = self.by_id.get(tid)
            if not rec:
                return
            rec["elapsed_s"] = round(time.monotonic() - rec["t0"], 2)
            rec["status"] = status
            if err:
                rec["error"] = err

    def snapshot(self, limit=15):
        with self.lock:
            items = list(self.traces)[-limit:]
            items.reverse()
            out = []
            for r in items:
                c = dict(r)
                if r["status"] in ("queued", "waiting_workers", "prefill", "thinking", "answering", "tool_call"):
                    c["elapsed_s"] = round(time.monotonic() - r["t0"], 2)
                c.pop("t0", None)
                c.pop("_in_think", None)
                c["tool_calls"] = [v for _, v in sorted(r["tool_calls"].items())]
                out.append(c)
            return {"tap_url": f"http://{ROUTER_HOST}:{TAP_PORT}/v1", "active_count": self.active_count, "paused": self.paused, "max_images_kept": self.max_images_kept, "pin_loaded_model": self.pin_loaded_model, "auto_heal_oom": self.auto_heal_oom, "frozen": self.frozen, "queue_mode": self.queue_mode, "orchestrator_app_id": self.orchestrator_app_id, "worker_grace_s": self.worker_grace_s, "sticky_lease_s": self.sticky_lease_s, "backend_slots": self._backend_slots_cache[1], "evictions": list(self.evictions)[-10:], "queued_count": len(self.queued_tids), "running_count": len(self.running_tids), "app_ctx": list(self.app_ctx.values()), "traces": out}


TAP = TapStore()


class TapProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): return

    def _assemble_and_send(self, tid, resp, orig_model):
        asm = {
            "id": "", "object": "chat.completion", "created": int(time.time()), "model": orig_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": None}],
        }
        asm_rc, asm_ct, asm_tcs, buf = [], [], {}, b""
        while True:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(256)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload and payload != b"[DONE]":
                        try:
                            ev = json.loads(payload.decode("utf-8", errors="ignore"))
                            for k in ("id", "created", "model", "system_fingerprint", "usage", "timings"):
                                if ev.get(k) is not None:
                                    asm[k] = ev[k]
                            for ch in (ev.get("choices") or []):
                                if ch.get("finish_reason") is not None:
                                    asm["choices"][0]["finish_reason"] = ch["finish_reason"]
                                d = ch.get("delta") or {}
                                if d.get("role"): asm["choices"][0]["message"]["role"] = d["role"]
                                if d.get("reasoning_content"): asm_rc.append(d["reasoning_content"])
                                if d.get("content"): asm_ct.append(d["content"])
                                for tc in (d.get("tool_calls") or []):
                                    sl = asm_tcs.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                                    if tc.get("id"): sl["id"] = tc["id"]
                                    if tc.get("type"): sl["type"] = tc["type"]
                                    fn = tc.get("function") or {}
                                    sl["function"]["name"] += fn.get("name") or ""
                                    sl["function"]["arguments"] += fn.get("arguments") or ""
                            if tid is not None:
                                TAP.feed_delta(tid, ev)
                        except Exception:
                            pass
        msg = asm["choices"][0]["message"]
        msg["content"] = "".join(asm_ct) if asm_ct else (None if asm_tcs else "")
        if asm_rc: msg["reasoning_content"] = "".join(asm_rc)
        if asm_tcs: msg["tool_calls"] = [asm_tcs[k] for k in sorted(asm_tcs)]
        out_b = json.dumps(asm).encode("utf-8")
        self.send_response(200, "OK")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out_b)))
        self.end_headers()
        self.wfile.write(out_b)
        self.wfile.flush()
        if tid is not None:
            TAP.finish_trace(tid, "done")

    def _reject(self, code, msg):
        eb = json.dumps({"error": {"message": msg}}).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(eb))); self.end_headers(); self.wfile.write(eb)

    def _forward(self):
        if not _is_loopback_host(self.headers.get("Host", "")):
            self._reject(403, "Forbidden: non-loopback Host header (DNS rebinding protection)")
            return
        req_path = urlparse(self.path).path
        if not any(req_path == p.rstrip("/") or req_path.startswith(p) for p in TAP_ALLOWED_PREFIXES):
            self._reject(403, f"Forbidden: endpoint '{req_path}' is not in the inference allowlist")
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length < 0 or length > MAX_TAP_BODY_BYTES:
            self._reject(413, "Payload too large")
            return
        body = self.rfile.read(length) if length > 0 else b""
        is_chat = self.command == "POST" and ("/chat/completions" in self.path or "/completions" in self.path)
        if is_chat and TAP.frozen:
            self._reject(503, "LLM router is FROZEN by user (Freeze & Kill All active). Click Unfreeze in the control panel to resume.")
            return
        tid, client_stream, upgraded, orig_model, send_body = None, False, False, "", body
        if is_chat and body:
            try:
                req_obj = json.loads(body.decode("utf-8"))
                client_stream = bool(req_obj.get("stream", False))
                orig_model = req_obj.get("model", "")
                rerouted_from = ""
                pinned_id = TAP.get_pinned_loaded_model()
                if pinned_id and orig_model and orig_model != pinned_id:
                    rerouted_from = orig_model
                    req_obj["model"] = pinned_id
                req_obj, trimmed_n = TAP.trim_old_images(req_obj)
                raw_title = (self.headers.get("X-Title") or self.headers.get("X-Client-Name") or "").strip()
                raw_ua = (self.headers.get("User-Agent") or "").strip().split(" ", 1)[0].split("/", 1)[0]
                if raw_ua.lower() in ("mozilla", "python-urllib", "python-requests", "curl", "node", "undici", "aiohttp", "httpx", "openai"):
                    raw_ua = ""
                client_hint = raw_title or raw_ua
                tid = TAP.start_trace(self.path, req_obj, trimmed_images=trimmed_n, rerouted_from=rerouted_from, client_hint=client_hint)
                need_reencode = (trimmed_n > 0) or bool(rerouted_from)
                if (not client_stream) and ("/chat/completions" in self.path) and req_obj.get("n", 1) == 1:
                    up = dict(req_obj); up["stream"] = True
                    send_body = json.dumps(up).encode("utf-8")
                    upgraded = True
                elif need_reencode:
                    send_body = json.dumps(req_obj).encode("utf-8")
            except Exception:
                pass
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP and k.lower() != "accept-encoding"}
        hdrs["Accept-Encoding"] = "identity"
        hdrs["Connection"] = "close"
        if send_body:
            hdrs["Content-Length"] = str(len(send_body))

        conn = None
        trace_app_id, trace_session_id, trace_est_tok = "", "", 0
        if tid is not None:
            with TAP.lock:
                _r = TAP.by_id.get(tid) or {}
                trace_app_id = _r.get("app_id", "")
                trace_session_id = _r.get("session_id", "")
                trace_est_tok = int(_r.get("est_total_tokens") or 0)
        turn_acquired = False
        up_host, up_port, up_path = ROUTER_HOST, ROUTER_PORT, self.path
        routed_aux = False
        if is_chat and tid is not None and TAP.should_route_aux(trace_session_id, trace_est_tok):
            au = urlparse(TAP.aux_endpoint)
            if au.hostname and au.port:
                up_host, up_port = au.hostname, au.port
                routed_aux = True
                if TAP.aux_model and "req_obj" in locals():
                    aux_req = dict(req_obj); aux_req["model"] = TAP.aux_model
                    if upgraded: aux_req["stream"] = True
                    send_body = json.dumps(aux_req).encode("utf-8")
                    hdrs["Content-Length"] = str(len(send_body))
                with TAP.lock:
                    if tid in TAP.by_id:
                        TAP.by_id[tid]["routed_aux"] = True
        try:
            if is_chat and tid is not None and not routed_aux:
                ok_turn, turn_reason = TAP.acquire_turn(tid, trace_app_id, trace_session_id, trace_est_tok)
                if not ok_turn:
                    TAP.finish_trace(tid, "cancelled", turn_reason)
                    self._reject(503, turn_reason)
                    return
                turn_acquired = True

            def _open_upstream():
                c = http.client.HTTPConnection(up_host, up_port, timeout=600)
                TAP.register_conn(c, tid)
                c.request(self.command, up_path, body=send_body if send_body else None, headers=hdrs)
                return c, c.getresponse()

            def _is_oom_or_load_fail(status_code, err_bytes):
                if status_code < 500:
                    return False
                low = (err_bytes or b"").decode("utf-8", "ignore").lower()
                if any(k in low for k in ("failed to load", "out of memory", "cudamalloc", "failed to allocate")):
                    return True
                tlog = ROUTER.tail_logs(35).lower()
                return any(k in tlog for k in ("out of memory", "cudamalloc", "failed to allocate", "failed to load"))

            target_model_id = (req_obj.get("model") if is_chat and body and "req_obj" in locals() else "") or orig_model
            try:
                conn, resp = _open_upstream()
            except (ConnectionRefusedError, OSError) as conn_ex:
                if is_chat and TAP.auto_heal_oom and target_model_id:
                    if tid is not None:
                        TAP.mark_healed(tid, f"Router offline; auto-starting & fitting {target_model_id} to live VRAM...")
                    if WORKER.auto_heal_sync(target_model_id, "Router offline on request"):
                        if tid is not None:
                            TAP.mark_healed(tid, f"Auto-started & fitted {target_model_id} to live VRAM")
                        conn, resp = _open_upstream()
                    else:
                        raise conn_ex
                else:
                    raise conn_ex

            if is_chat and TAP.auto_heal_oom and resp.status >= 500 and target_model_id:
                raw_err = resp.read()
                conn.close(); conn = None
                if _is_oom_or_load_fail(resp.status, raw_err):
                    if tid is not None:
                        TAP.mark_healed(tid, f"Caught VRAM OOM on {target_model_id}; auto-adapting to live GPU load...")
                    if WORKER.auto_heal_sync(target_model_id, "Upstream HTTP 500 / VRAM OOM"):
                        if tid is not None:
                            TAP.mark_healed(tid, f"Auto-healed VRAM for {target_model_id} & retried cleanly")
                        conn, resp = _open_upstream()
                    else:
                        self.send_response(resp.status, resp.reason)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw_err)))
                        self.end_headers()
                        if raw_err:
                            self.wfile.write(raw_err); self.wfile.flush()
                        if tid is not None:
                            TAP.finish_trace(tid, "error", f"HTTP {resp.status} (auto-heal failed)")
                        return
                else:
                    self.send_response(resp.status, resp.reason)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_err)))
                    self.end_headers()
                    if raw_err:
                        self.wfile.write(raw_err); self.wfile.flush()
                    if tid is not None:
                        TAP.finish_trace(tid, "error", f"HTTP {resp.status}")
                    return
            ctype = resp.getheader("Content-Type", "")
            got_sse = "text/event-stream" in ctype.lower()
            if upgraded and resp.status == 200 and got_sse:
                self._assemble_and_send(tid, resp, orig_model)
                return
            sse = got_sse or (client_stream and resp.status == 200)
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            if sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                buf = b""
                while True:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(256)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                    if tid is not None:
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            line = line.strip()
                            if line.startswith(b"data:"):
                                payload = line[5:].strip()
                                if payload and payload != b"[DONE]":
                                    try:
                                        TAP.feed_delta(tid, json.loads(payload.decode("utf-8", errors="ignore")))
                                    except Exception:
                                        pass
                self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                if tid is not None:
                    TAP.finish_trace(tid, "done" if resp.status < 400 else "error")
            else:
                raw = resp.read()
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw); self.wfile.flush()
                if tid is not None:
                    if raw:
                        try: TAP.feed_delta(tid, json.loads(raw.decode("utf-8", errors="ignore")))
                        except Exception: pass
                    TAP.finish_trace(tid, "done" if resp.status < 400 else "error", "" if resp.status < 400 else f"HTTP {resp.status}")
        except (BrokenPipeError, ConnectionResetError):
            if tid is not None: TAP.finish_trace(tid, "cancelled", "Client closed connection")
        except Exception as ex:
            if tid is not None: TAP.finish_trace(tid, "error", str(ex))
            try:
                eb = json.dumps({"error": {"message": f"Tap proxy error: {ex}"}}).encode("utf-8")
                self.send_response(502); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(eb))); self.end_headers(); self.wfile.write(eb)
            except Exception:
                pass
        finally:
            if conn:
                TAP.unregister_conn(conn, tid)
                try: conn.close()
                except Exception: pass
            if turn_acquired or (is_chat and tid is not None):
                TAP.release_turn(tid, trace_app_id)

    def do_GET(self): self._forward()
    def do_POST(self): self._forward()
    def do_DELETE(self): self._forward()
    def do_OPTIONS(self): self._forward()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>llama-moe-workbench — Auto-Adaptive Control Panel</title>
<style>
  :root{--bg:#0e1117;--card:#161b24;--c2:#1d2331;--b:#2a3245;--t:#e6eaf3;--m:#95a0ba;--a:#5b8cff;--g:#38c172;--am:#f5b942;--r:#ef5350;--pane-h:300px}
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--t);font-size:14px;line-height:1.4}
  body.mode-easy .adv-only{display:none!important}
  body.mode-adv .easy-only{display:none!important}
  header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;padding:12px 20px;background:var(--card);border-bottom:1px solid var(--b)}
  h1{margin:0;font-size:17px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;background:var(--c2);border:1px solid var(--b)}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--m)} .dot.green{background:var(--g)} .dot.amber{background:var(--am)} .dot.red{background:var(--r)}
  .mode-switch{display:inline-flex;background:#0b0e14;border:1px solid var(--b);border-radius:999px;padding:2px}
  .mode-switch button{border:0;background:transparent;color:var(--m);padding:4px 12px;border-radius:999px;font-size:12px;font-weight:700;cursor:pointer}
  .mode-switch button.active{background:var(--a);color:#fff}
  .banner{margin:12px 20px 0;padding:11px 14px;border-radius:9px;background:#16223d;border:1px solid #35549c;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;font-size:13px}
  .warn-banner{margin:10px 20px 0;padding:9px 14px;border-radius:8px;background:#332610;border:1px solid #7d5d1e;color:#ffd982;font-size:12.5px}
  .gpu-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:12px;padding:12px 20px 0}
  .wrap{padding:12px 20px 0}
  .main{display:grid;grid-template-columns:460px 1fr;gap:14px;padding:12px 20px 26px}
  body.mode-easy .main{grid-template-columns:1fr;max-width:980px;margin:0 auto}
  @media(max-width:980px){.main{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--b);border-radius:11px;padding:15px}
  .card h2{margin:0 0 10px;font-size:12px;text-transform:uppercase;letter-spacing:.7px;color:var(--m);display:flex;align-items:center;gap:6px}
  .bar-bg{width:100%;height:8px;background:#0c0f16;border-radius:6px;overflow:hidden;margin:5px 0 6px}
  .bar-fill{height:100%;background:var(--g);transition:width .3s} .bar-fill.amber{background:var(--am)} .bar-fill.red{background:var(--r)}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px} .field{margin-bottom:11px}
  .preset-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:9px;margin-bottom:12px}
  .preset{text-align:left;padding:11px;border-radius:9px;border:1px solid var(--b);background:var(--c2);color:var(--t);cursor:pointer;transition:border-color .15s,background .15s}
  .preset:hover{border-color:var(--a)} .preset.active{border-color:var(--a);background:#1a2847}
  .preset strong{display:block;font-size:13px;margin-bottom:3px} .preset span{font-size:11.5px;color:var(--m);line-height:1.35;display:block}
  label{display:inline-flex;align-items:center;gap:5px;font-weight:600;font-size:12px;margin-bottom:4px;color:#cfd6ea}
  .hint{font-size:11.5px;color:var(--m);margin-top:3px;line-height:1.4}
  select,input[type=text]{width:100%;padding:8px 10px;border-radius:7px;border:1px solid var(--b);background:#0c1018;color:var(--t);font-size:13px}
  .ctx-grid{display:grid;grid-template-columns:repeat(6,1fr);gap:6px} @media(max-width:560px){.ctx-grid{grid-template-columns:repeat(3,1fr)}}
  .ctx-btn{padding:9px 4px;border-radius:7px;border:1px solid var(--b);background:var(--c2);color:var(--t);font-weight:700;cursor:pointer;font-size:12.5px}
  .ctx-btn.active,.sz-btn.active,button.primary{background:var(--a);border-color:var(--a);color:#fff}
  .toggle-row{display:flex;align-items:center;justify-content:space-between;padding:8px 10px;border-radius:7px;background:var(--c2);border:1px solid var(--b);margin-bottom:7px}
  .toggle-row label{margin:0;font-size:13px;cursor:pointer}
  button{cursor:pointer;border:1px solid var(--b);background:var(--c2);color:var(--t);padding:7px 12px;border-radius:7px;font-size:12.5px;font-weight:600}
  button:hover{border-color:var(--a)} button.green{background:#1e6b43;border-color:var(--g);color:#fff} button.danger{background:#6b2222;border-color:var(--r);color:#fff}
  button:disabled{opacity:.45;cursor:not-allowed}
  .flex-between{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
  .plan-box,.log-box{background:#090b10;border:1px solid var(--b);border-radius:8px;padding:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;white-space:pre-wrap;line-height:1.45}
  .plan-box{color:#b9d1ff} .log-box{color:#c7d2ea;height:250px;overflow-y:auto}
  .endpoint-box{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-top:11px;padding:10px 12px;border-radius:8px;background:#0c111b;border:1px dashed #3a5285;font-size:12.5px}
  .mon-wrap.expanded{position:fixed;inset:0;z-index:9990;padding:12px;background:rgba(8,10,15,.97);overflow-y:auto}
  .mon-wrap.expanded>.card{min-height:calc(100vh - 24px);display:flex;flex-direction:column}
  .turn-bar{display:flex;gap:6px;overflow-x:auto;padding:4px 0 8px;margin-bottom:6px;border-bottom:1px solid var(--b)}
  .turn-pill{display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;font-size:11.5px;font-family:ui-monospace,monospace;background:var(--c2);border:1px solid var(--b);color:var(--m);cursor:pointer;white-space:nowrap}
  .turn-pill.active{background:#1e2b4a;border-color:var(--a);color:#fff}
  .ptag{padding:1px 5px;border-radius:4px;font-size:10px;font-weight:700;letter-spacing:.2px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14)}
  .tdot{width:7px;height:7px;border-radius:50%;background:var(--m)} .tdot.live{background:var(--am)} .tdot.think{background:#5b8cff} .tdot.ok{background:var(--g)} .tdot.err{background:var(--r)}
  .badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;text-transform:uppercase}
  .badge.prefill{background:#3b3114;color:var(--am)} .badge.queued,.badge.waiting_workers{background:#2d1f47;color:#c4b5fd}
  .x-kill{border:0;background:rgba(239,83,80,.2);color:#ff9b9b;border-radius:999px;padding:0 5px;font-size:10.5px;line-height:1.4;cursor:pointer;margin-left:3px} .x-kill:hover{background:#ef5350;color:#fff}
  .orch-btn{border:1px solid #334155;background:#0e1526;color:#94a3b8;border-radius:999px;padding:1px 6px;font-size:10px;cursor:pointer} .orch-btn.on{background:#3b2b0d;border-color:#f5b942;color:#fde68a} .badge.thinking{background:#1e2854;color:#8cb4ff} .badge.answering,.badge.tool_call{background:#153c2c;color:var(--g)} .badge.done{background:var(--c2);color:var(--m)} .badge.cancelled,.badge.error{background:#461919;color:#ff8a8a}
  .trace-item{background:#0c0f17;border:1px solid var(--b);border-radius:8px;padding:10px}
  .trace-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px} @media(max-width:900px){.trace-grid{grid-template-columns:1fr}}
  .trace-pane{background:#080a0f;border:1px solid #202636;border-radius:6px;padding:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;height:var(--pane-h);min-height:110px;max-height:85vh;resize:vertical;overflow-y:auto;white-space:pre-wrap;word-break:break-word;line-height:1.5}
  .trace-pane.think{color:#9fc0ff;border-color:#2c4070} .trace-pane.ans{color:#b8f2cf;border-color:#214e3a}
  .shot-strip{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px} .shot-thumb{max-height:140px;border-radius:6px;border:1px solid var(--b);background:#000}
  .slot-pill{display:inline-flex;align-items:center;gap:8px;padding:4px 10px;border-radius:7px;background:var(--c2);border:1px solid var(--b);font-family:ui-monospace,monospace;font-size:12px}

  .tabs{display:flex;gap:8px;padding:10px 20px 0;border-bottom:1px solid var(--b);background:#121620}
  .tab-btn{border:0;border-bottom:2px solid transparent;border-radius:6px 6px 0 0;background:transparent;color:var(--m);padding:8px 14px;font-size:13px;font-weight:700;cursor:pointer}
  .tab-btn.active{color:#fff;border-bottom-color:var(--a);background:var(--card)}
  .tab-pane{display:none} .tab-pane.active{display:block}
  .tbl{width:100%;border-collapse:collapse;font-size:12px;font-family:ui-monospace,monospace}
  .tbl th,.tbl td{padding:7px 8px;border-bottom:1px solid var(--b);text-align:left}
  .tbl th{color:var(--m);cursor:pointer;user-select:none} .tbl tr:hover{background:#1b2130}
  .mcard-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
  .mcard{background:var(--c2);border:1px solid var(--b);border-radius:9px;padding:12px}
  .pbar{width:100%;height:10px;background:#0b0e14;border-radius:6px;overflow:hidden;margin:6px 0}
  .pbar>div{height:100%;background:var(--a);transition:width .3s}

  /* Custom informational tooltips (hover or click/focus) */
  [data-tip]{position:relative}
  .qtip{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;background:#263047;color:#9eb6e8;font-size:10px;font-weight:800;cursor:help;border:1px solid #3c4d73;flex-shrink:0}
  #tip-float{position:fixed;z-index:10060;max-width:310px;padding:9px 11px;border-radius:8px;background:#0a0d14;border:1px solid #4f7cff;color:#eef3ff;font-size:12px;line-height:1.45;box-shadow:0 10px 28px rgba(0,0,0,.72);pointer-events:none;opacity:0;visibility:hidden;transition:opacity .1s}
  #tip-float.show{opacity:1;visibility:visible}

    .bchart-wrap{background:#0b101b;border:1px solid var(--b);border-radius:10px;padding:10px;margin-bottom:12px}
  .bchart-svg-box{position:relative;width:100%;height:clamp(280px,42vh,440px);background:#080c14;border:1px solid #1c273d;border-radius:8px;overflow:hidden}
  .bchart-tip{position:absolute;z-index:25;pointer-events:none;display:none;min-width:225px;max-width:290px;background:rgba(8,12,20,.97);border:1px solid #22d3ee;border-radius:8px;padding:9px 10px;font-size:11.5px;box-shadow:0 10px 28px rgba(0,0,0,.7)}
  .bchart-tip.show{display:block}
  .bchart-sel{margin-top:8px;padding:8px 11px;border-radius:8px;background:#101728;border:1px solid #2b3c60;display:none;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12px}
  .bchart-sel.show{display:flex}




  .live-hero{margin:10px 20px 0;padding:10px 15px;border-radius:10px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:13.5px;border:1px solid #2d374e;background:#141a26;transition:all .2s ease}
  .live-hero.is-live{background:linear-gradient(90deg,#0f3524 0%,#12282a 100%);border-color:#10b981;box-shadow:0 0 18px rgba(16,185,129,.22)}
  .live-hero.is-frozen{background:linear-gradient(90deg,#3d0f18 0%,#16263d 100%);border-color:#ef5350;box-shadow:0 0 20px rgba(239,83,80,.35)}
  .live-hero.is-frozen .live-hero-dot{background:#ef5350;box-shadow:0 0 10px #ef5350}
  .live-hero.is-frozen .live-badge{background:#ef5350;color:#fff}
  .live-hero.is-loading{background:linear-gradient(90deg,#3b2b0d 0%,#262014 100%);border-color:#f59e0b;box-shadow:0 0 18px rgba(245,158,11,.22)}
  .live-hero-dot{width:11px;height:11px;border-radius:50%;background:#64748b;flex-shrink:0}
  .live-hero.is-live .live-hero-dot{background:#34d399;box-shadow:0 0 10px #34d399}
  .live-hero.is-loading .live-hero-dot{background:#f5b942;box-shadow:0 0 10px #f5b942}
  .live-badge{padding:3px 9px;border-radius:6px;font-family:ui-monospace,monospace;font-size:11px;font-weight:800;letter-spacing:.6px;background:#263042;color:#cbd5e1}
  .live-hero.is-live .live-badge{background:#10b981;color:#05140e}
  .live-hero.is-loading .live-badge{background:#f59e0b;color:#1a1204}
  .cache-hit-pill{padding:2px 8px;border-radius:999px;font-family:ui-monospace,monospace;font-size:10.5px;font-weight:700;background:#102f28;color:#6ee7b7;border:1px solid #10b981}

  /* Live Speed Visualizer */
  .spd-card{background:#0b101b;border:1px solid #222e46;border-radius:10px;padding:11px 13px;margin:8px 0 4px}
  .spd-easy-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px} @media(max-width:720px){.spd-easy-grid{grid-template-columns:1fr}}
  .spd-row-head{display:flex;justify-content:space-between;align-items:baseline;font-size:12px;margin-bottom:4px;gap:8px}
  .spd-track{width:100%;height:11px;background:#070a11;border:1px solid #1e283d;border-radius:999px;overflow:hidden}
  .spd-fill{height:100%;border-radius:999px;transition:width .35s ease,background .3s ease}
  .spd-adv-grid{display:grid;grid-template-columns:1.35fr 1fr;gap:12px;margin-top:10px} @media(max-width:860px){.spd-adv-grid{grid-template-columns:1fr}}
  .spd-gbox{background:#070a11;border:1px solid #1c273d;border-radius:8px;padding:8px}
  .spd-tag{display:inline-flex;align-items:center;padding:1px 7px;border-radius:999px;font-size:10.5px;font-weight:700;font-family:ui-monospace,monospace}

  /* 3D Cover-Flow / Rolodex Screenshot Carousel */
  .rolo-shell{margin-top:8px;background:#070a11;border:1px solid #222e46;border-radius:9px;padding:8px 10px}
  .rolo-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:11.5px}
  .rolo-stage{position:relative;height:205px;perspective:1100px;overflow:hidden;border-radius:7px;background:radial-gradient(ellipse at center,#121a2d 0%,#060910 75%);border:1px solid #1a2336;user-select:none}
  .rolo-card{position:absolute;left:50%;top:50%;height:178px;max-width:68%;border-radius:7px;border:1.5px solid #334155;background:#000;box-shadow:0 10px 26px rgba(0,0,0,.72);overflow:hidden;cursor:pointer;transition:transform .28s cubic-bezier(.22,.8,.28,1),opacity .26s ease,border-color .2s;transform-origin:center center}
  .rolo-card.center{border-color:#22d3ee;box-shadow:0 12px 32px rgba(0,0,0,.85),0 0 18px rgba(34,211,238,.28)}
  .rolo-card img{display:block;height:100%;width:auto;max-width:100%;object-fit:contain;background:#000}
  .rolo-badge{position:absolute;bottom:4px;right:5px;background:rgba(6,9,16,.84);color:#e2e8f0;font-family:ui-monospace,monospace;font-size:10px;padding:1px 6px;border-radius:4px;border:1px solid #334155}
  .rolo-nav{display:flex;align-items:center;gap:6px;margin-top:6px;flex-wrap:wrap}
  .rolo-nav input[type=range]{flex:1;min-width:100px;accent-color:#22d3ee;cursor:pointer}
  .rolo-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:7px;max-height:360px;overflow-y:auto;padding:4px}
  .rolo-grid a{display:block;position:relative;border-radius:6px;overflow:hidden;border:1px solid var(--b);background:#000}
  .rolo-grid img{display:block;width:100%;height:96px;object-fit:cover}
  .ctx-meter{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:6px;font-size:11px;font-family:ui-monospace,monospace}
  .ctx-bar{display:inline-flex;width:110px;height:8px;border-radius:999px;overflow:hidden;background:#090d16;border:1px solid #2a344c}
  .ctx-bar .seg-img{background:#22d3ee;height:100%} .ctx-bar .seg-txt{background:#10b981;height:100%}
  .turn-legend{display:flex;gap:11px;flex-wrap:wrap;align-items:center;font-size:10.5px;color:var(--m);margin:6px 0 2px}
  .app-ctx-strip{display:flex;gap:7px;flex-wrap:wrap;margin-top:6px}
  .app-ctx-chip{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:7px;background:#121826;border:1px solid #2b3854;font-family:ui-monospace,monospace;font-size:10.5px;color:#dbe5f5}

  /* Interactive Cross-Tab Spotlight Cutout Tour */
  #tour-shield{position:fixed;inset:0;z-index:10010;display:none;background:transparent;cursor:pointer}
  #tour-spot{position:fixed;z-index:10015;display:none;pointer-events:none;border-radius:10px;border:2px solid #5b8cff;box-shadow:0 0 0 9999px rgba(6,8,13,.76),0 0 26px rgba(91,140,255,.6);transition:left .24s ease,top .24s ease,width .24s ease,height .24s ease}
  #tour-card{position:fixed;z-index:10025;display:none;width:min(410px,calc(100vw - 24px));background:var(--card);border:1px solid #4c73c4;border-radius:12px;padding:16px;box-shadow:0 16px 44px rgba(0,0,0,.78);transition:left .22s ease,top .22s ease}
  #tour-card h3{margin:0 0 6px;font-size:16px;color:#fff}
  .tour-tab-tag{display:inline-block;padding:2px 8px;border-radius:999px;font-size:10.5px;font-weight:700;background:#1e2d52;color:#9bc0ff;margin-left:6px}
  .step-dots{display:flex;gap:5px;margin:10px 0 12px}
  .step-dots span{height:4px;flex:1;border-radius:4px;background:#262e42} .step-dots span.on{background:var(--a)}
</style></head>
<body class="mode-easy">
<header>
  <h1>llama-moe-workbench <span style="font-weight:400;color:var(--m);font-size:12.5px">— Universal MoE Control</span></h1>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
    <div class="mode-switch" data-tip="Easy Mode hides technical flags and configures 90% automatically from your GPUs & RAM. Advanced Mode shows every tuning knob, plan preview, and raw log.">
      <button id="m-easy" class="active" onclick="setMode('easy')" data-tip="Easy Mode: hides low-level tuning knobs and keeps one-click presets, live monitor, and automatic VRAM sizing.">Easy</button>
      <button id="m-adv" onclick="setMode('adv')" data-tip="Advanced Mode: exposes every engine, multi-slot KV, vision, worker-grace, plan preview, raw log, and CSV/JSON export control.">Advanced</button>
    </div>
    <button onclick="openTour(0)" data-tip="Start the interactive spotlight tour — dims the page, cuts out a clear window around each exact feature, and switches tabs automatically for Easy or Advanced mode.">? Guide</button>
    <span class="pill" data-tip="Whether your llama-server / bel-server router backend is currently running."><span class="dot" id="dot-svc"></span><span id="txt-svc">Router: ...</span></span>
    <span class="pill" data-tip="Which GGUF model is currently loaded into GPU VRAM right now."><span class="dot" id="dot-model"></span><span id="txt-model">Idle</span></span>
    <span class="pill adv-only" id="pill-env" data-tip="Process manager mode (systemd or direct subprocess) and active CUDA_VISIBLE_DEVICES GPU order.">Mode: ...</span>
    <span class="pill" id="pill-ram" data-tip="Available system RAM and current swap usage. Keeping swap low avoids slowdowns and desktop freezes.">RAM: ...</span>
  </div>
</header>

<nav class="tabs">
  <button class="tab-btn active" id="tb-ctrl" onclick="showTab('ctrl')" data-tip="Live GPU/RAM telemetry, Single-Window Thinking & Screenshot Monitor, and Auto-Adaptive Router Control.">🎛 Control &amp; Monitor</button>
  <button class="tab-btn" id="tb-wiz" onclick="showTab('wiz')" data-tip="One-click hardware/storage audit, model downloader (Standard / Uncensored / Custom), patched bel-server builder, and crash-resumable batch auto-tuner.">🚀 Setup Wizard</button>
  <button class="tab-btn" id="tb-res" onclick="showTab('res')" data-tip="View all measured model speeds — Quick Breakdown cards in Easy Mode, or full sortable matrix + CSV/JSON export in Advanced Mode.">📊 Benchmark Results</button>
</nav>

<div class="tab-pane active" id="pane-ctrl">

<div class="live-hero" id="live-hero" data-tip="Live status of your local LLM server. Green = model is loaded in GPU VRAM and ready to answer immediately; Amber = currently loading; Gray = idle / unloaded.">
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
    <span class="live-hero-dot"></span>
    <span class="live-badge" id="live-hero-badge">UNLOADED</span>
    <strong id="live-hero-title" style="color:#fff;font-size:14px">Checking router status...</strong>
    <span id="live-hero-sub" style="color:#cbd5e1;font-size:12px"></span>
  </div>
  <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">
    <span class="cache-hit-pill" id="live-hero-cache" style="display:none" data-tip="Percentage of the latest turn's prompt served instantly from KV cache instead of re-reading from scratch."></span>
    <button class="danger" id="live-hero-kill" onclick="freezeAndKillAll()" style="background:#991b1b;border-color:#ff6b6b;padding:4px 10px;font-size:12px" data-tip="Universal Emergency Stop: freezes the Tap Proxy so nothing can auto-restart the router, aborts all active proxy streams, and stops/unloads the managed router PID tree.">🛑 Freeze &amp; Kill All</button>
    <button class="green" id="live-hero-unfreeze" onclick="unfreezeProxy()" style="display:none;padding:4px 10px;font-size:12px" data-tip="Unfreeze the Tap Proxy so connected client apps and auto-heal can run again.">▶ Unfreeze</button>
    <button class="green" id="live-hero-load" onclick="showTab('ctrl');document.getElementById('btn-apply').scrollIntoView({behavior:'smooth',block:'center'})" style="display:none;padding:4px 10px;font-size:12px" data-tip="Jump down to model selection and Auto-Configure & Start.">Load a Model</button>
  </div>
</div>

<div class="banner" id="welcome-banner">
  <div><strong>New here?</strong> You're in <strong>Easy Mode</strong> — pick a model &amp; preset below, click <strong>Auto-Configure &amp; Start</strong>, and this tool automatically tunes GPU splits, memory, and retries OOMs for you.</div>
  <div style="display:flex;gap:6px">
    <button onclick="openTour(0)" data-tip="Launch the interactive step-by-step Spotlight Tour.">Take 1-Min Tour</button>
    <button onclick="dismissWelcome()" data-tip="Hide this welcome banner (you can reopen the tour anytime via ? Guide).">Got it</button>
  </div>
</div>

<div id="hw-top-zone"><div class="warn-banner" id="hw-warn" style="display:none"></div>

<section class="gpu-grid" id="gpu-grid">
  <div class="card" id="ctrl-card" data-tip="Quick actions to start, restart, stop, or undo your last configuration change.">
    <h2>Router Controls <span class="qtip" data-tip="Start, restart, or stop the local AI server. Rollback restores your last known working settings.">?</span></h2>
    <div style="display:flex;flex-wrap:wrap;gap:7px">
      <button class="green" onclick="svcAction('start')" data-tip="Start the local AI router server using your active config.">▶ Start</button>
      <button onclick="svcAction('restart')" data-tip="Restart the router server cleanly (briefly interrupts any active chat).">↻ Restart</button>
      <button class="danger" onclick="svcAction('stop')" data-tip="Stop the router server and immediately free all GPU VRAM and RAM.">■ Stop</button>
      <button class="danger" id="btn-freeze-kill" onclick="freezeAndKillAll()" style="background:#991b1b;border-color:#ff6b6b" data-tip="Universal Emergency Stop: freezes the Tap Proxy so nothing can auto-restart the router, aborts all active proxy streams, and stops/unloads the managed router PID tree to free GPU VRAM immediately.">🛑 Freeze &amp; Kill All</button>
      <button class="green" id="btn-unfreeze" onclick="unfreezeProxy()" style="display:none" data-tip="Unfreeze the Tap Proxy so connected clients can reach the router again.">▶ Unfreeze</button>
      <button class="adv-only" onclick="rollback()" data-tip="Restore the last verified working configuration snapshot and restart the router.">↩ Rollback</button>
    </div>
    <div class="hint adv-only" id="active-bin" style="margin-top:8px">Binary: ...</div>
  </div>
</section></div><!-- /hw-top-zone -->

<section class="wrap mon-wrap" id="mon-section">
  <div class="card">
    <div class="flex-between">
      <div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap">
        <h2 style="margin:0">Live Thinking &amp; Screenshot Monitor <span class="qtip" data-tip="Shows incoming prompts, screenshots, live thinking tokens, replies, and tool calls in one clean window. Works even for clients that send stream:false.">?</span></h2>
        <span class="slot-pill" id="slot-pill" data-tip="Live state of each KV cache slot (S0, S1, ...). Shows IDLE vs PROC (generating tokens) and how many tokens each app currently holds cached.">Slots: ...</span>
      </div>
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center">
        <button class="sz-btn" data-sz="200px" onclick="setPaneSize('200px')" data-tip="Compact pane height (200px).">S</button>
        <button class="sz-btn active" data-sz="300px" onclick="setPaneSize('300px')" data-tip="Medium pane height (300px).">M</button>
        <button class="sz-btn" data-sz="560px" onclick="setPaneSize('560px')" data-tip="Tall pane height (560px).">L</button>
        <button id="btn-expand" onclick="toggleExpand()" data-tip="Expand the monitor to fill the entire browser window (press Esc to close).">⛶ Expand</button>
        <select id="c-max-img" onchange="setMaxImages(this.value)" style="width:auto;padding:5px 7px;font-size:11.5px;border-radius:7px" data-tip="Tap Proxy Screenshot Trimmer: keeps only the newest N screenshots in conversation history so agent loops never snowball 50+ old images into a 20-minute prefill. Set All to disable."><option value="4" selected>Keep: Last 4 img</option><option value="6">Keep: Last 6 img</option><option value="2">Keep: Last 2 img</option><option value="1">Keep: Last 1 img</option><option value="0">Keep: All img (off)</option></select>
        <select id="c-qmode" onchange="setQueueMode(this.value)" style="width:auto;padding:5px 7px;font-size:11.5px;border-radius:7px" data-tip="Multi-Agent Scheduling Mode: Parallel lets multiple clients run simultaneously; Sequential (FIFO) runs strictly 1 request at a time; Orchestrator Yield holds your chosen ★ Orchestrator stream until all worker streams finish."><option value="parallel">Queue: Parallel</option><option value="sequential">Queue: Sequential (1 at a time)</option><option value="orchestrator">Queue: Orchestrator Yield</option></select>
        <select id="c-wgrace" class="adv-only" onchange="setWorkerGrace(this.value)" style="width:auto;padding:5px 7px;font-size:11.5px;border-radius:7px" data-tip="Worker Grace Window (Orchestrator Yield mode): brief pause after a worker finishes before handing the turn back to the ★ Orchestrator, so multi-step worker loops do not get interrupted mid-action."><option value="0">Grace: 0s</option><option value="1.5" selected>Grace: 1.5s</option><option value="3">Grace: 3s</option><option value="5">Grace: 5s</option></select>
        <select id="c-lease" class="adv-only" onchange="setStickyLease(this.value)" style="width:auto;padding:5px 7px;font-size:11.5px;border-radius:7px" data-tip="Sticky Deep-Cache Lease (single-slot backends): protects a warm >=16K conversation slot for N seconds after each turn so short unrelated sessions do not immediately evict it."><option value="0">Lease: Off</option><option value="6">Lease: 6s</option><option value="12" selected>Lease: 12s</option><option value="20">Lease: 20s</option></select>
        <button class="adv-only" id="btn-cancel-q" onclick="cancelAllQueued()" style="display:none" data-tip="Cancel every turn currently waiting in the Tap Proxy queue without interrupting the turn actively running on the GPU.">✕ Cancel Queued</button>
        <button id="btn-auto-heal" class="active" onclick="toggleAutoHeal()" data-tip="Autonomous OOM Self-Healing: if another GPU process (app, game, or browser) is using VRAM and causes a load OOM or offline error on a client request, automatically probes live GPU headroom, adapts cache/offload, reloads the model, and transparently retries the request.">🩹 Auto-Heal: ON</button>
        <button id="btn-pin-model" class="active" onclick="togglePinModel()" data-tip="Anti-Ping-Pong Lock (recommended with --models-max 1): if a tool, subagent, or old session requests a different model while one is already loaded in VRAM, transparently route it to the loaded model instead of triggering a 19s LRU eviction and wiping your KV cache.">🔒 Pin Model: ON</button>
        <button id="btn-pause" onclick="togglePause()" data-tip="Privacy Mode: pause capturing prompts, thoughts, and screenshots into RAM while keeping the proxy forwarding traffic.">⏸ Pause Capture</button>
        <button onclick="clearTraces()" data-tip="Clear captured turns and screenshot thumbnails from the monitor.">Clear</button>
      </div>
    </div>
    <div class="spd-card" id="spd-card">
      <div class="flex-between" style="margin-bottom:7px">
        <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">
          <strong style="font-size:11.5px;text-transform:uppercase;letter-spacing:.6px;color:var(--m)">Live Speeds</strong>
          <span class="qtip" data-tip="Live speed gauges parsed directly from bel-server / llama-server timing logs. Easy Mode shows Reading & Typing bars; Advanced Mode adds rolling SVG line/bar graphs, per-slot speeds, and MTP acceptance.">?</span>
          <span class="hint" id="spd-summary" style="margin:0">Waiting for timing data...</span>
        </div>
        <div id="spd-slots" style="display:flex;gap:5px;flex-wrap:wrap"></div>
      </div>
      <div class="spd-easy-grid">
        <div data-tip="Reading (Prefill) speed: how fast the AI absorbs your prompt, files, and screenshots before replying. 1,000+ t/s is blazing fast (huge files take only seconds).">
          <div class="spd-row-head">
            <span><strong style="color:#22d3ee">Reading (Prefill)</strong> <span class="spd-tag" id="spd-pp-tag">—</span></span>
            <span class="mono" id="spd-pp-val" style="color:#67e8f9;font-weight:700">0 t/s</span>
          </div>
          <div class="spd-track"><div class="spd-fill" id="spd-pp-bar" style="width:0%;background:linear-gradient(90deg,#0284c7,#22d3ee)"></div></div>
          <div class="hint" id="spd-pp-note" style="margin-top:3px">Scales to 1,800 t/s · ready</div>
        </div>
        <div data-tip="Typing (Decode) speed: how fast the AI writes its thoughts & reply. Humans read ~4 words/s (~5–6 t/s); 40+ t/s feels instantaneous.">
          <div class="spd-row-head">
            <span><strong style="color:#10b981">Typing (Decode)</strong> <span class="spd-tag" id="spd-tg-tag">—</span></span>
            <span class="mono" id="spd-tg-val" style="color:#6ee7b7;font-weight:700">0 t/s</span>
          </div>
          <div class="spd-track"><div class="spd-fill" id="spd-tg-bar" style="width:0%;background:linear-gradient(90deg,#059669,#34d399)"></div></div>
          <div class="hint" id="spd-tg-note" style="margin-top:3px">Scales to 100 t/s · ready</div>
        </div>
      </div>
      <div class="adv-only">
        <div class="spd-gbox" style="margin-top:10px" data-tip="High-DPI real-time timeline of instantaneous Reading/Prefill bursts (cyan) and rolling Typing/Decode speeds (emerald). Hover anywhere along the chart for exact values.">
          <div class="flex-between" style="font-size:10.5px;color:var(--m);margin-bottom:4px">
            <span>HIGH-DPI LIVE SPEED TIMELINE (instantaneous Prefill vs Decode · last 120 samples)</span>
            <span class="mono" id="spd-hd-readout">hover chart to inspect</span>
          </div>
          <div style="position:relative;width:100%;height:180px">
            <canvas id="spd-hd-canvas" style="width:100%;height:180px;display:block;border-radius:6px;background:#05080f"></canvas>
          </div>
          <div class="flex-between" style="font-size:10px;color:var(--m);margin-top:4px">
            <span><span style="display:inline-block;width:9px;height:3px;background:#22d3ee;vertical-align:middle;margin-right:4px"></span>Prefill Δt/s (left axis) &nbsp; <span style="display:inline-block;width:9px;height:3px;background:#10b981;vertical-align:middle;margin-right:4px"></span>Decode tg_3s (right axis)</span>
            <span class="mono" id="spd-hd-count">0 samples</span>
          </div>
        </div>
        <div class="spd-adv-grid">
          <div class="spd-gbox" data-tip="Rolling line graph of recent Typing (Decode) speed samples (tg_3s, tokens/sec). Dashed line marks the 40 t/s fast-interactive benchmark.">
            <div class="flex-between" style="font-size:10.5px;color:var(--m);margin-bottom:4px">
              <span>DECODE SPEED HISTORY (tg_3s, last 40 samples)</span>
              <span class="mono" id="spd-tg-stats">avg — · peak —</span>
            </div>
            <svg id="spd-tg-svg" width="100%" height="92" viewBox="0 0 420 92" preserveAspectRatio="none"></svg>
          </div>
          <div class="spd-gbox" data-tip="Bar chart of recent Reading (Prefill) bursts (tokens/sec). Hover individual bars for exact token count and duration.">
            <div class="flex-between" style="font-size:10.5px;color:var(--m);margin-bottom:4px">
              <span>PREFILL BURSTS (t/s)</span>
              <span class="mono" id="spd-pp-stats">last 14 bursts</span>
            </div>
            <svg id="spd-pp-svg" width="100%" height="92" viewBox="0 0 320 92" preserveAspectRatio="none"></svg>
          </div>
        </div>
        <div id="spd-mtp-row" class="flex-between" style="margin-top:8px;font-size:11.5px;gap:10px;display:none" data-tip="Multi-Token Prediction (MTP) draft acceptance rate: higher % means more drafted tokens were accepted per GPU step (bigger decode speedup).">
          <span style="white-space:nowrap;color:#c4b5fd;font-weight:600">MTP Speculative Acceptance: <span class="mono" id="spd-mtp-val">—</span></span>
          <div class="spd-track" style="flex:1;height:8px"><div class="spd-fill" id="spd-mtp-bar" style="width:0%;background:linear-gradient(90deg,#7c3aed,#c4b5fd)"></div></div>
        </div>
      </div>
    </div>
    <div class="app-ctx-strip" id="app-ctx-strip"></div>
    <div class="turn-legend" data-tip="Each pill below is one request sent through the Tap Proxy. Click any pill to inspect it, or click ✕ on any active/queued pill to cancel just that turn."><span><strong style="color:#cbd5e1">Turns:</strong></span><span><span class="tdot think" style="display:inline-block;vertical-align:middle;margin-right:3px"></span>Thinking</span><span><span class="tdot live" style="display:inline-block;vertical-align:middle;margin-right:3px"></span>Working</span><span><span class="tdot ok" style="display:inline-block;vertical-align:middle;margin-right:3px"></span>Done</span><span><span class="tdot err" style="display:inline-block;vertical-align:middle;margin-right:3px"></span>Cancelled/Err</span><span>🖼 = Images attached</span><span>· Hover any pill for context breakdown</span></div>
    <div class="turn-bar" id="turn-bar" style="margin-top:4px"><span class="hint">No turns captured yet on the Tap Proxy.</span></div>
    <div id="single-view"><div class="hint" style="padding:6px 0">Connect any OpenAI-compatible chat, coding, or vision client to the Tap Proxy URL below to watch thoughts &amp; screenshots stream live.</div></div>
    <div class="flex-between" style="margin-top:7px">
      <label style="font-weight:500;font-size:12px;color:var(--m);cursor:pointer" data-tip="Automatically jump to each newest incoming request as it starts. Turn off when inspecting an older turn."><input type="checkbox" id="c-autofollow" checked style="width:auto;margin:0"/> Auto-follow newest turn</label>
      <span class="hint" data-tip="Tip: drag the bottom-right corner of the Thinking or Reply box to resize it vertically.">Drag pane corner to resize</span>
    </div>
    <details class="adv-only" style="margin-top:8px"><summary style="cursor:pointer;font-size:12px;color:var(--m);font-weight:600" data-tip="Filtered live timing, slot routing, prefill speed, and error events from the backend server.">Live Router Timing &amp; Slot Events</summary><div class="trace-pane" id="events-box" style="margin-top:6px;height:130px;color:#d6dce8"></div></details>
  </div>
</section>

<div class="main">
  <div class="card">
    <h2>1. Choose Model &amp; Context <span class="qtip" data-tip="Select a configured model from config.local.json or choose 'Custom GGUF Path' to paste any model file path on disk.">?</span></h2>
    <div id="model-zone"><div class="field"><select id="c-model" data-tip="The GGUF model to load. Split models should point to the 00001-of-0000X.gguf shard."></select></div>
    <div id="custom-wrap" style="display:none">
      <div class="field"><label>Model ID <span class="qtip" data-tip="Friendly model ID shown in your client app.">?</span></label><input type="text" id="c-custom-id" value="custom-moe"/></div>
      <div class="field"><label>GGUF Path <span class="qtip" data-tip="Full path to the .gguf file (first shard if split).">?</span></label><input type="text" id="c-custom-model" placeholder="/path/to/model-00001-of-00002.gguf"/></div>
      <div class="field"><label>LoRA Path (optional) <span class="qtip" data-tip="Optional LoRA adapter .gguf applied at runtime. Leave blank for base/merged models.">?</span></label><input type="text" id="c-custom-lora" placeholder="optional"/></div>
      <div class="field"><label>Vision mmproj GGUF (optional) <span class="qtip" data-tip="Optional multimodal projector .gguf (e.g. mmproj-BF16.gguf or Q8_0) to let the model read screenshots and images.">?</span></label><input type="text" id="c-custom-mmproj" placeholder="optional"/></div>
    </div>

    <div class="field">
      <label>Memory Window (Context Size) <span class="qtip" data-tip="How much conversation, code, and files the model can remember at once. Bigger windows use more VRAM and RAM. 128K–256K is the sweet spot for most coding setups.">?</span></label>
      <div class="ctx-grid">
        <button class="ctx-btn" data-ctx="32768" data-tip="32K tokens (~24,000 words). Lowest VRAM and fastest speed for short chats.">32K</button>
        <button class="ctx-btn" data-ctx="65536" data-tip="64K tokens (~48,000 words). Fast with comfortable room for medium chats.">64K</button>
        <button class="ctx-btn active" data-ctx="131072" data-tip="128K tokens (~96,000 words). Great default balance for coding & long chats.">128K</button>
        <button class="ctx-btn" data-ctx="262144" data-tip="256K tokens (~190,000 words). Ideal for large codebases & long agent sessions.">256K</button>
        <button class="ctx-btn" data-ctx="524288" data-tip="512K tokens. Very deep context; automatically uses host-RAM KV on Betelgeuse if available.">512K</button>
        <button class="ctx-btn" data-ctx="1048576" data-tip="1M tokens. Maximum context length; uses host-RAM KV and disables speculative MTP.">1M</button>
      </div>
    </div>

    </div><!-- /model-zone -->
    <div class="easy-only">
      <h2 style="margin-top:12px">2. Pick a One-Click Mode <span class="qtip" data-tip="Presets automatically pick the best KV cache slot count, memory sharing, vision placement, and speedup flags for how you use the AI.">?</span></h2>
      <div class="preset-grid">
        <button class="preset active" id="pre-single" onclick="applyPreset('single')" data-tip="Best when using one client app at a time. Enables maximum cold prompt-reading speed.">
          <strong>⚡ Fast Single-App</strong><span>Max speed for one chat or coding agent at a time.</span>
        </button>
        <button class="preset" id="pre-multi" onclick="applyPreset('multi')" data-tip="Keeps 2 independent KV caches hot in one shared VRAM pool (--parallel 2 --kv-unified --no-cache-idle-slots) so switching between two client apps is instant.">
          <strong>🧩 Two Apps Hot (Shared KV)</strong><span>Instant switching between coding agent + vision/chat app.</span>
        </button>
        <button class="preset" id="pre-deep" onclick="applyPreset('deep')" data-tip="Sets 512K context with conservative VRAM usage and GPU vision on the idle secondary GPU (if present).">
          <strong>📚 Deep Research (512K)</strong><span>Huge document memory window with automatic RAM-KV spillover.</span>
        </button>
      </div>
    </div>

    <div class="adv-only" id="adv-knobs">
      <h2 style="margin-top:12px">2. Engine, Vision &amp; Multi-Slot KV <span class="qtip" data-tip="Fine-grained backend controls. Leave defaults if unsure — the self-healing loader automatically adjusts tight VRAM values.">?</span></h2>
      <div class="row">
        <div><label>Engine <span class="qtip" data-tip="Betelgeuse (bel-server) unlocks MoE VRAM caching, host-RAM KV, Direct I/O pinning, and Layer-Major prefill. Stock llama-server works for standard models.">?</span></label><select id="c-engine" data-tip="Select which local inference engine binary to run (configured in config.local.json)."><option value="betelgeuse">Auto — Betelgeuse (bel-server)</option><option value="stock">Fallback — Stock llama-server</option></select></div>
        <div><label>Vision Offload <span class="qtip" data-tip="Auto GPU picks whichever GPU has the most free VRAM (~4–6s per screenshot vs ~21s on CPU) and safely falls back to CPU if memory is tight.">?</span></label><select id="c-vision" data-tip="Choose which GPU runs the multimodal vision projector (or CPU/Off). Auto GPU picks the GPU with the most free VRAM."><option value="auto">Auto GPU (most free VRAM)</option><option value="CUDA1">Force CUDA1 (secondary)</option><option value="CUDA0">Force CUDA0 (primary)</option><option value="cpu">Force CPU (0 VRAM)</option><option value="off">Off (text only)</option></select></div>
      </div>
      <div class="row">
        <div><label>KV Cache Slots (<code>-np</code>) <span class="qtip" data-tip="How many apps stay hot in VRAM simultaneously. Apps are routed automatically by prompt prefix similarity — no manual slot IDs needed.">?</span></label><select id="c-parallel" data-tip="Number of concurrent KV cache slots. Use 2+ for multiple hot client apps; multi-slot automatically disables mixed continuous batching to prevent decode stalls."><option value="1" selected>1 Slot (max cold pp)</option><option value="2">2 Slots (dual-app hot KV)</option><option value="3">3 Slots</option><option value="4">4 Slots</option><option value="5">5 Slots</option><option value="8">8 Slots</option></select></div>
        <div><label>Per-Slot Cap <span class="qtip" data-tip="Optional hard token limit per slot so one huge chat cannot starve other apps. Dynamic lets apps share fluidly.">?</span></label><select id="c-kv-cap" data-tip="Optional maximum tokens per slot under Unified KV so one huge thread cannot starve other slots."><option value="0" selected>Dynamic (recommended)</option><option value="32768">32K max/slot</option><option value="65536">64K max/slot</option><option value="131072">128K max/slot</option></select></div>
      </div>
      <div class="toggle-row" data-tip="Lets multiple slots dynamically share one context pool instead of splitting it 50/50. Automatically enables --no-cache-idle-slots so idle apps are not wiped."><label for="c-kvu">Unified Shared KV Pool (<code>--kv-unified</code>)</label><input type="checkbox" id="c-kvu" checked/></div>
      <div class="toggle-row" data-tip="Processes large prompts layer-by-layer on Betelgeuse so offloaded CPU MoE layers are uploaded once instead of per chunk — up to 3–10× faster prompt reading."><label for="c-lm">Layer-Major Prefill (<code>BEL_LAYER_MAJOR=1</code>)</label><input type="checkbox" id="c-lm" checked/></div>
      <div class="toggle-row" data-tip="Caches the most frequently used CPU-offloaded MoE experts inside GPU VRAM to speed up generation."><label for="c-cache">GPU MoE Expert Cache (<code>--moe-cache-mib</code>)</label><input type="checkbox" id="c-cache" checked/></div>
      <div class="toggle-row" data-tip="Uses the model's built-in Multi-Token Prediction (MTP) head with lossless probabilistic sampling for ~1.5–2.2× faster token generation."><label for="c-mtp">Speculative MTP (32K–256K)</label><input type="checkbox" id="c-mtp" checked/></div>
      <div class="toggle-row" data-tip="Probes live free VRAM before starting and automatically retries with adjusted split, prefill-ubatch, offload, cache, or CPU vision if an OOM occurs."><label for="c-verify">Auto-detect VRAM &amp; self-heal OOMs</label><input type="checkbox" id="c-verify" checked/></div>
      <div class="toggle-row" data-tip="Allow applying a new config even if a chat request is currently running."><label for="c-force">Force interrupt if busy</label><input type="checkbox" id="c-force"/></div>
    </div>

    <button class="primary" id="btn-apply" style="width:100%;padding:12px;margin-top:8px;font-size:14px" onclick="applyConfig()" data-tip="Writes the config, measures live free VRAM, starts the model, automatically retries if VRAM is tight, and runs a quick sanity check.">⚡ Auto-Configure &amp; Start Server</button>
    <div style="display:flex;gap:7px;margin-top:7px">
      <button id="btn-quick-test" style="flex:1" onclick="runQuickSelectedTest()" data-tip="Runs ONE fast isolated speed test (~30–45s) using your exact selected Model, Engine, and Context size (e.g. 512K) on the sandbox port — no compiling, no multi-candidate sweep. Saves directly to Benchmark Results.">⏱ Quick Test Selected</button>
      <button class="danger" id="btn-stop-test-ctrl" onclick="stopBenchTest()" style="display:none" data-tip="Immediately kills the entire active Quick Test / Auto-Sweep process group.">■ Stop Test</button>
    </div>
    <div id="phase-easy" class="hint easy-only" style="margin-top:8px;text-align:center;color:var(--am)">Ready</div>

    <div class="endpoint-box" data-tip="Paste this URL as the OpenAI-compatible Base URL in any client app (API key blank). Routing through this Tap Proxy lets the Live Monitor show thoughts & screenshots.">
      <div><strong>Connect your AI app to:</strong> <code id="tap-url-box" style="color:var(--a);font-size:13px">http://127.0.0.1:18088/v1</code> <span class="hint">(plain http://, no API key)</span></div>
      <button onclick="copyTap()" id="btn-copy" data-tip="Copy the Tap Proxy OpenAI-compatible Base URL to your clipboard.">Copy URL</button>
    </div>
  </div>

  <div class="adv-only" style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <div class="flex-between"><h2 style="margin:0">Automated Plan Preview <span class="qtip" data-tip="Exact hardware-adapted flags that will be written to models.ini and launched when you click Auto-Configure & Start.">?</span></h2><span id="phase-txt" style="font-size:12px;color:var(--am)">Idle</span></div>
      <div class="plan-box" id="plan-box" style="margin-top:8px">Loading...</div>
    </div>
    <div class="card">
      <div class="flex-between"><h2 style="margin:0">Auto-Tune Log &amp; Router Logs <span class="qtip" data-tip="Switch between the self-healing tuner's step-by-step decisions and raw llama-server/bel-server logs.">?</span></h2><div><button onclick="setLogMode('apply')" data-tip="Show the 8-attempt self-healing tuner log.">Auto-Tune</button> <button onclick="setLogMode('router')" data-tip="Show raw llama-server / bel-server journal logs.">Router Logs</button></div></div>
      <div class="log-box" id="log-box" style="margin-top:8px"></div>
    </div>
  </div>
</div>

</div><!-- /pane-ctrl -->

<div class="tab-pane" id="pane-wiz">
  <div class="wrap" style="padding-bottom:24px;max-width:1100px;margin:0 auto">
    <div class="banner" id="wiz-resume-bar" style="margin:0 0 12px;display:none">
      <div id="wiz-resume-txt"></div>
      <div style="display:flex;gap:6px"><button class="primary" onclick="startWizard(true)" data-tip="Resume the interrupted Setup Wizard from its last saved checkpoint.">▶ Resume Where I Left Off</button><button onclick="document.getElementById('wiz-resume-bar').style.display='none'" data-tip="Dismiss the saved checkpoint banner and configure a fresh run.">Start Fresh</button></div>
    </div>

    <div class="card" id="wiz-card-hw" style="margin-bottom:12px">
      <div class="flex-between">
        <h2 style="margin:0">1. Pre-Flight Hardware, Storage &amp; Toolchain Doctor <span class="qtip" data-tip="Checks GPUs, VRAM, RAM, drive type (NVMe vs HDD), free disk space, and CUDA build tools before downloading anything.">?</span></h2>
        <div style="display:flex;gap:6px">
          <button onclick="loadWizard(true)" data-tip="Re-scan hardware and run a 1-second Hugging Face speed test for an accurate download ETA.">↻ Re-Scan + Speed Test</button>
          <button onclick="installAutostart()" id="btn-autostart" data-tip="Install a lightweight systemd --user service so this dashboard and Tap Proxy automatically start when you log in.">⚙ Auto-Start on Login</button>
        </div>
      </div>
      <div id="wiz-hw-summary" class="plan-box" style="margin-top:8px">Scanning hardware &amp; storage...</div>
      <div id="wiz-warns" class="warn-banner" style="margin:8px 0 0;display:none"></div>
    </div>

    <div class="card" id="wiz-card-models" style="margin-bottom:12px">
      <h2>2. Choose Models (Censored / Uncensored / Both / Custom) &amp; Engine <span class="qtip" data-tip="Pick which models to download & benchmark up front. Already-downloaded GGUFs are verified and skipped automatically.">?</span></h2>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px">
        <button onclick="pickCat('uncensored')" data-tip="Select recommended uncensored models that fit your hardware.">Uncensored</button>
        <button onclick="pickCat('standard')" data-tip="Select standard (official stock) models that fit your hardware.">Standard (Stock)</button>
        <button onclick="pickCat('both')" data-tip="Select both top uncensored and stock models that fit your hardware & disk.">Both</button>
        <button onclick="pickCat('none')" data-tip="Uncheck all selected models.">Clear Selection</button>
      </div>
      <div class="mcard-grid" id="wiz-models"></div>

      <div class="row" style="margin-top:12px">
        <div><label>Models Storage Folder <span class="qtip" data-tip="Where GGUF files will be downloaded. Put this on an NVMe or SATA SSD for best speed.">?</span></label><input type="text" id="w-mdir" value="~/llama_models" onchange="loadWizard(false)"/></div>
        <div><label>Engine Source <span class="qtip" data-tip="Build our patched Betelgeuse fork (workbench-tuned, recommended), official Betelgeuse, stock llama.cpp, or reuse your existing binary.">?</span></label>
          <select id="w-eng" onchange="refreshWizEta()" data-tip="Choose whether to reuse your existing server binary or clone and compile a fresh engine natively for your GPUs.">
            <option value="existing">Use Existing Configured Binary (fastest)</option>
            <option value="betelgeuse_tuned">Build Patched Betelgeuse (workbench-tuned · recommended)</option>
            <option value="betelgeuse_upstream">Build Official Betelgeuse (main)</option>
            <option value="llama_cpp">Build Stock llama.cpp</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>Custom GGUF URL or Local Path (optional) <span class="qtip" data-tip="Paste any direct Hugging Face .gguf URL or local file path to include in download & auto-tuning.">?</span></label><input type="text" id="w-custom" placeholder="https://huggingface.co/.../model.gguf or /path/to/model.gguf" oninput="refreshWizEta()"/></div>
        <div><label>Vision Projector <span class="qtip" data-tip="Q8_0 (0.59 GiB) is near-lossless and saves 275 MiB VRAM; BF16 (0.86 GiB) is full precision.">?</span></label>
          <select id="w-mmproj" onchange="refreshWizEta()" data-tip="Choose the optional multimodal vision projector precision to download alongside your models.">
            <option value="qwen4-mmproj-q8">Qwen4 Vision Q8_0 (0.59 GiB · recommended)</option>
            <option value="qwen4-mmproj-bf16">Qwen4 Vision BF16 (0.86 GiB)</option>
            <option value="">None (Text Only)</option>
          </select>
        </div>
      </div>
      <div class="toggle-row" data-tip="Runs moe_sweeper.py across every selected model right after download so all models are pre-tuned before you chat. Safe to pause/resume anytime."><label for="w-sweep">Auto-tune all selected models immediately after setup (64K, 128K, 256K)</label><input type="checkbox" id="w-sweep" checked onchange="refreshWizEta()"/></div>

      <div id="wiz-eta" class="warn-banner" style="margin:10px 0">Select at least one model to see storage &amp; time estimate.</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="primary" id="btn-wiz-go" style="flex:1;padding:11px" onclick="startWizard(false)" data-tip="Begins resumable download, optional build, and zero-swap auto-tuning. Progress is checkpointed after every step.">🚀 Start One-Click Setup &amp; Auto-Tune</button>
        <button class="danger" id="btn-wiz-stop" onclick="cancelWizard()" style="display:none" data-tip="Safely pauses the wizard and saves checkpoint so you can resume later.">■ Pause / Cancel</button>
      </div>
      <div class="pbar"><div id="wiz-pbar" style="width:0%"></div></div>
      <div class="hint" id="wiz-phase">Idle</div>
      <div class="log-box" id="wiz-log" style="margin-top:8px;height:180px"></div>
    </div>
  </div>
</div>

<div class="tab-pane" id="pane-res">
  <div class="wrap" style="padding-bottom:24px;max-width:1280px;margin:0 auto">
    <div class="card" id="res-card">
      <div class="flex-between" style="margin-bottom:10px">
        <h2 style="margin:0">Benchmark Landscape &amp; Results <span class="qtip" data-tip="Visual point chart of every tested model on your hardware. Hover any dot for speed, VRAM, swap, KV, and intelligence/Hugging Face metrics — click a dot to load that exact config.">?</span></h2>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <span class="pill" style="font-size:11px;border-color:#3b588f;color:#9bc0ff" data-tip="Offline by default: this app makes zero background internet requests. It only connects to huggingface.co when you explicitly click Fetch HF Metrics.">🔒 Offline by default · Manual Internet Fetch</span>
          <button onclick="fetchHfMetrics()" id="btn-hf-fetch" data-tip="Uses the internet (huggingface.co ONLY when clicked) to fetch live downloads, likes, license, and published model-card benchmarks (MMLU-Pro, GPQA, SWE-bench, LiveCodeBench, IFEval).">🌐 Fetch HF Metrics</button>
          <button onclick="loadBenchmarks()" data-tip="Reload local benchmark results from tuned_tiers.json & cache (offline, instant).">↻ Refresh</button>
          <a class="adv-only" href="/api/benchmarks/export.csv" download="benchmark_results.csv"><button data-tip="Download all measured benchmark rows as a CSV spreadsheet.">⬇ CSV</button></a>
          <a class="adv-only" href="/api/benchmarks/export.json" download="benchmark_results.json"><button data-tip="Download full benchmark + intelligence report as JSON.">⬇ JSON</button></a>
        </div>
      </div>

      <!-- Interactive Inline SVG Point Chart -->
      <div class="bchart-wrap" id="bchart-wrap">
        <div class="flex-between" style="margin-bottom:8px;gap:6px">
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center">
            <span class="hint" style="margin:0;color:#22d3ee;font-weight:700">CHART:</span>
            <button class="active" data-bpre="read-write" onclick="setBenchPreset('read-write',this)" data-tip="Y = Reading / Prefill speed (t/s), X = Typing / Decode speed (t/s). Top-right is fastest overall.">Reading vs Typing</button>
            <button data-bpre="intel-speed" onclick="setBenchPreset('intel-speed',this)" data-tip="Y = Intelligence Index (0–100), X = Typing / Decode speed (t/s). Top-right is smartest AND fastest.">Intel vs Speed</button>
            <button data-bpre="code-speed" onclick="setBenchPreset('code-speed',this)" data-tip="Y = Coding Score, X = Decode speed (t/s).">Coding vs Speed</button>
            <button data-bpre="ctx-speed" onclick="setBenchPreset('ctx-speed',this)" data-tip="Shows how each model holds speed across 32K–1M context lengths.">Speed vs Context</button>
          </div>
          <div class="adv-only" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;font-size:11.5px">
            <label style="margin:0;font-weight:500">X:<select id="bx-axis" style="width:auto;padding:3px 6px;margin-left:3px" onchange="renderBenchChart()" data-tip="Select the metric plotted on the horizontal (X) axis.">
              <option value="dec_tps" selected>Decode t/s</option><option value="pp_tps">Prefill t/s</option>
              <option value="ctx">Context (K)</option><option value="min_free_vram">Min Free VRAM</option>
              <option value="intel_index">Intel Index</option><option value="coding_score">Coding Score</option>
            </select></label>
            <label style="margin:0;font-weight:500">Y:<select id="by-axis" style="width:auto;padding:3px 6px;margin-left:3px" onchange="renderBenchChart()" data-tip="Select the metric plotted on the vertical (Y) axis.">
              <option value="pp_tps" selected>Prefill / Reading t/s</option><option value="dec_tps">Decode t/s</option>
              <option value="intel_index">Intel Index</option><option value="coding_score">Coding Score</option>
              <option value="reasoning_score">Reasoning Score</option><option value="agentic_score">Agentic Score</option>
            </select></label>
            <button id="btn-blabels" class="active" onclick="toggleBenchLabels()" style="padding:3px 8px" data-tip="Show or hide collision-avoiding point labels on the chart.">Labels: ON</button>
          </div>
        </div>
        <div class="bchart-svg-box" id="bchart-box">
          <svg id="bchart-svg" width="100%" height="100%"></svg>
          <div class="bchart-tip" id="bchart-tip"></div>
        </div>
        <div class="flex-between" style="margin-top:6px;font-size:11px;color:var(--m)">
          <div id="bchart-legend" style="display:flex;gap:12px;flex-wrap:wrap"></div>
          <div id="bchart-stats" style="font-family:ui-monospace,monospace"></div>
        </div>
        <div class="bchart-sel" id="bchart-sel"></div>
      </div>

      <div class="card" style="background:#101624;border-color:#2b3b5e;margin-bottom:12px;padding:12px" data-tip="Pick the exact Model, Engine, Context Window, and Test Mode you want to benchmark — Quick 1-Pass takes ~30–45s with no compiling or multi-candidate looping.">
        <div class="flex-between" style="margin-bottom:8px">
          <strong style="font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:#9bc0ff">Run Targeted Test (Exact Model · Engine · Context)</strong>
          <button class="danger" id="btn-stop-test-res" onclick="stopBenchTest()" style="display:none;padding:4px 10px;font-size:12px" data-tip="Immediately kills the entire active test/sweep process group.">■ Stop Test</button>
        </div>
        <div style="display:grid;grid-template-columns:2fr 1.2fr 1fr 1.3fr auto;gap:8px;align-items:end">
          <div><label>Model</label><select id="t-model" data-tip="Choose which configured model to test (no re-downloading)."></select></div>
          <div><label>Engine</label><select id="t-engine" data-tip="Choose which configured server binary to benchmark."></select></div>
          <div><label>Context</label><select id="t-ctx" data-tip="Exact context length to test (32K up to 1M)."><option value="32768">32K</option><option value="65536">64K</option><option value="131072">128K</option><option value="262144" selected>256K</option><option value="524288">512K</option><option value="1048576">1M</option></select></div>
          <div><label>Mode</label><select id="t-mode" data-tip="Quick 1-Pass runs ONE exact test (~30–45s) and saves it. Multi-Candidate Auto-Sweep searches multiple VRAM/split combos (5–15 min)."><option value="quick" selected>Quick 1-Pass (~30s)</option><option value="sweep">Full Auto-Sweep</option></select></div>
          <button class="primary" id="btn-launch-test" onclick="launchCustomTest()" style="height:36px" data-tip="Launch the exact selected test on the isolated sandbox port.">▶ Run</button>
        </div>
      </div>
      <div id="bench-run-bar" class="warn-banner" style="margin:0 0 10px;display:none"><div class="flex-between"><span id="bench-run-phase"></span><button class="danger" onclick="stopBenchTest()" style="padding:3px 9px;font-size:11.5px" data-tip="Stop the active test immediately (process-group kill).">■ Stop Test</button></div><div class="log-box" id="bench-run-log" style="margin-top:6px;height:140px"></div></div>
      <div class="easy-only">
        <div class="mcard-grid" id="res-quick"></div>
      </div>
      <div class="adv-only" style="overflow-x:auto">
        <table class="tbl" id="res-table">
          <thead><tr>
            <th data-tip="Model name / ID.">Model</th><th data-tip="Context window size tested (32K–1M tokens).">Ctx</th><th data-tip="Overall intelligence score (0–100) from catalog / audited evaluations.">Intel</th><th data-tip="Prompt reading speed in tokens per second. Higher = faster file reads & first reply.">Prefill (t/s)</th><th data-tip="Token generation / typing speed in tokens per second. Higher = faster streaming output.">Decode (t/s)</th><th data-tip="Generation speed measured at deep context (117K–132K tokens filled).">Deep Dec</th><th data-tip="Screenshot processing time & assigned GPU device.">Vision</th><th data-tip="Process RAM paged to disk swap. 0 MB is ideal (prevents desktop freezes & slowdowns).">Swap (MB)</th><th data-tip="Free VRAM remaining on GPU 0 / GPU 1 after loading (>= 256 MiB keeps CUDA Graphs on).">G0/G1 Free</th><th data-tip="Key/Value cache precision (e.g. q8_0/q4_0).">KV</th><th data-tip="Number of MoE layers offloaded to CPU RAM (entropy-guided when supported).">Offload</th><th data-tip="Model loading mode (dio = Direct I/O zero page cache; mmap = memory-mapped).">Load</th><th data-tip="Multi-Token Prediction speculative decoding status.">MTP</th>
          </tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<!-- Interactive Cross-Tab Spotlight Tour -->
<div id="tip-float"></div>
<div id="tour-shield" onclick="closeTour(false)"></div>
<div id="tour-spot"></div>
<div id="tour-card">
  <div class="flex-between">
    <div><span style="font-size:11.5px;color:var(--a);font-weight:700" id="tour-step-lbl"></span><span class="tour-tab-tag" id="tour-tab-tag"></span></div>
    <button onclick="closeTour(false)" style="padding:3px 8px" title="Close tour (Esc)">✕</button>
  </div>
  <h3 id="tour-title" style="margin-top:8px"></h3>
  <p id="tour-body" style="color:#d2daed;font-size:13px;line-height:1.5;margin:6px 0 0"></p>
  <div class="step-dots" id="tour-dots"></div>
  <div class="flex-between">
    <button onclick="tourMove(-1)" id="tour-prev" data-tip="Go to the previous walkthrough step (Left Arrow).">← Back</button>
    <button onclick="switchTourMode()" id="tour-mode-hint" data-tip="Switch between Easy Mode and Advanced Mode walkthroughs." style="font-size:11px;color:#9bc0ff;background:transparent;border-color:#2e416b"></button>
    <button class="primary" onclick="tourMove(1)" id="tour-next" data-tip="Go to the next walkthrough step (Right Arrow).">Next →</button>
  </div>
</div>

<script>
let selectedCtx = 131072, logMode = 'apply', selectedTid = null, lastNewestTid = null, tapUrl = '', monTimer = null, tourIdx = 0;
const WB_TOKEN = "__WB_CSRF_TOKEN__";
const api = async (p, o={}) => {
  const opts = Object.assign({}, o);
  opts.headers = Object.assign({"X-Workbench-Token": WB_TOKEN}, o.headers || {});
  return (await fetch(p, opts)).json();
};
const esc = s => String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

const TOUR_EASY = [
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#live-hero', t: 'Live Model Banner & Emergency Freeze', b: 'See at a glance whether a model is LIVE, LOADING, IDLE, or FROZEN, plus the KV cache-hit % pill (e.g. 98% cached). Click 🛑 Freeze & Kill All anytime to instantly freeze the proxy, abort every active stream, and unload GPU VRAM.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#hw-top-zone', t: 'Your Hardware & Server Controls', b: 'Every detected GPU appears here automatically (1 to 8+ GPUs), plus Start / Restart / Stop / Freeze & Kill All. On Linux hosts with >= 24 GiB RAM, the router automatically enables MemorySwapMax=0 and Nice=0 so background apps never swap or starve inference.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#mon-section', t: 'Live Monitor, Speed Bars, Cancel & Queue Control', b: 'Watch live Reading/Typing speed bars, 3D Rolodex screenshots, Thinking, Reply, and tool calls in one clean window. Use Queue Mode (Parallel / Sequential / Orchestrator Yield), click ★ on any client stream to make it the Orchestrator, click ✕ on any active/queued turn to cancel just that turn, or adjust Keep: Last N img, 🔒 Pin Model, and 🩹 Auto-Heal.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#model-zone', t: '1. Pick Your Model & Memory Window', b: 'Choose any configured model (or "Custom GGUF Path...") and pick your memory window — 128K or 256K is ideal for coding and long sessions.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '.preset-grid', t: '2. Choose a One-Click Mode', b: 'Fast Single-App gives maximum single-client speed. Two Apps Hot (Shared KV) keeps 2 independent caches warm with automatic --no-cont-batching so two apps never degrade each other. Deep Research jumps to 512K context.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#btn-apply', t: '3. Auto-Configure & Start', b: 'Measures live free VRAM (accounting for open GPU apps, games, and browsers), configures optimal CPU/GPU MoE share (0.60), and self-heals up to 8 attempts until a live sanity check passes.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '.endpoint-box', t: '4. Connect Any Client Here', b: 'Paste this Tap Proxy URL (plain http://, blank API key) into any OpenAI-compatible chat, coding, or vision app to unlock live thought monitoring, Pin Model, Auto-Heal OOM, sticky screenshot trimming, and Orchestrator scheduling.' },
  { tab: 'wiz',  tabName: 'Setup Wizard Tab',  sel: '#wiz-card-hw', t: '5. Pre-Flight Doctor (NVMe, RAM & Tools)', b: 'Audits GPUs, RAM, free disk space, NVMe vs HDD drive type, and CUDA build tools — plus 1-click Auto-Start on Login.' },
  { tab: 'wiz',  tabName: 'Setup Wizard Tab',  sel: '#wiz-card-models', t: '6. One-Click Download, Build & Tune', b: 'Download verified models with resumable checkpoints, compile your chosen engine natively for your GPUs, and auto-tune safely with thermal and swap watchdogs.' },
  { tab: 'res',  tabName: 'Benchmark Results', sel: '#res-card', t: '7. Interactive Chart & Quick Speed Cards', b: 'Compare Reading vs Typing, Intelligence vs Speed, and swap safety — click any card or dot to load that exact config.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '.mode-switch', t: 'Easy vs. Advanced Mode', b: 'Switch to Advanced Mode anytime for the High-DPI speed timeline, Worker Grace window, full plan preview, raw logs, and CSV/JSON exports.' },
];

const TOUR_ADV = [
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#live-hero', t: 'LIVE Hero, Cache-Hit Pill & Universal Freeze', b: 'Shows live VRAM status, prompt KV cache-hit % (preventing fast cached turns from looking slow), and 🛑 Freeze & Kill All (dynamically aborts active sockets and stops only this router PID tree — never touches sibling servers).' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#mon-section', t: 'Tap Proxy Scheduler, Per-Turn Cancel & High-DPI Timeline', b: 'Controls Queue Mode (Parallel / Sequential FIFO / Orchestrator Yield), Worker Grace window (0–5s), ★ Orchestrator stream selection, per-turn ✕ Cancel, 🩹 Auto-Heal OOM, 🔒 Pin Model, sticky Keep: Last N screenshot trimming, 3D Rolodex carousel, and the High-DPI dual-axis live speed timeline (including live BEL_LAYER_MAJOR progress ticks).' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#adv-knobs', t: 'Engine, Multi-Slot KV, cpu-share & Anti-Collision', b: 'Configure engine binary, auto/pinned GPU vision, --parallel 1–8 slots with automatic --no-cont-batching + --kv-unified + --no-cache-idle-slots, BEL_LAYER_MAJOR=1 + BEL_MTMD_KEEP_PREFILL=1, MoE VRAM cache with 0.60 CPU share, probabilistic MTP, Nice=0, and MemorySwapMax=0.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#plan-box', t: 'Live Automated Plan Preview', b: 'Shows exact flags, CUDA_VISIBLE_DEVICES ordering, entropy-guided -ot expression, KV precision, tensor-split, and safe compaction threshold.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '#log-box', t: 'Auto-Tune Decisions & Raw Router Logs', b: 'Inspect every live-VRAM deficit adjustment, OOM escalation step, and raw backend timing/event log.' },
  { tab: 'wiz',  tabName: 'Setup Wizard Tab',  sel: '#wiz-card-hw', t: 'Pre-Flight Doctor & Crash Recovery', b: 'Checks compute_cap, NVMe vs HDD, free disk + 15 GiB buffer, build tools, and interrupted wizard_state.json recovery.' },
  { tab: 'res',  tabName: 'Benchmark Results', sel: '#res-card', t: 'Interactive SVG Chart, Matrix & Exports', b: 'Plot custom X/Y axes, fetch optional manual Hugging Face model-card metrics, run targeted benchmarks, or export CSV/JSON.' },
  { tab: 'ctrl', tabName: 'Control & Monitor', sel: '.mode-switch', t: 'Switch Back to Easy Mode Anytime', b: 'Return to the clean Easy Mode view whenever you want.' },
];

let tourActive = false, tourStartTab = 'ctrl';
function currentTourSteps(){ return document.body.classList.contains('mode-adv') ? TOUR_ADV : TOUR_EASY; }
function getActiveTab(){
  for(const t of ['ctrl','wiz','res']){
    if(document.getElementById('pane-'+t).classList.contains('active')) return t;
  }
  return 'ctrl';
}

function openTour(i){
  tourStartTab = getActiveTab();
  tourActive = true;
  tourIdx = i || 0;
  document.getElementById('tour-shield').style.display = 'block';
  document.getElementById('tour-spot').style.display = 'block';
  document.getElementById('tour-card').style.display = 'block';
  renderTour();
}
function closeTour(restoreTab){
  tourActive = false;
  document.getElementById('tour-shield').style.display = 'none';
  document.getElementById('tour-spot').style.display = 'none';
  document.getElementById('tour-card').style.display = 'none';
  dismissWelcome();
  if(restoreTab) showTab(tourStartTab);
}
function switchTourMode(){
  const toAdv = !document.body.classList.contains('mode-adv');
  setMode(toAdv ? 'adv' : 'easy');
  tourIdx = 0;
  renderTour();
}
function tourMove(d){
  const steps = currentTourSteps();
  if(tourIdx + d >= steps.length){ closeTour(true); return; }
  tourIdx = Math.max(0, tourIdx + d);
  renderTour();
}
function positionTourBox(){
  if(!tourActive) return;
  const steps = currentTourSteps();
  const s = steps[tourIdx] || steps[0];
  let el = document.querySelector(s.sel);
  if(!el || el.offsetParent === null){
    el = document.querySelector('#pane-' + s.tab + ' .card') || document.querySelector('header');
  }
  const r = el.getBoundingClientRect();
  const pad = 7;
  const sl = Math.max(6, r.left - pad);
  const st = Math.max(6, r.top - pad);
  const sw = Math.min(window.innerWidth - 12, Math.max(40, r.width + pad * 2));
  const sh = Math.min(window.innerHeight - 16, Math.max(40, r.height + pad * 2));
  const spot = document.getElementById('tour-spot');
  spot.style.left = sl + 'px'; spot.style.top = st + 'px';
  spot.style.width = sw + 'px'; spot.style.height = sh + 'px';

  const card = document.getElementById('tour-card');
  const cw = Math.min(410, window.innerWidth - 24);
  const ch = card.offsetHeight || 200;
  let cx = Math.min(window.innerWidth - cw - 12, Math.max(12, sl));
  let cy;
  if(st + sh + 14 + ch <= window.innerHeight - 10){
    cy = st + sh + 14;
  } else if(st - 14 - ch >= 10){
    cy = st - 14 - ch;
  } else {
    cy = Math.max(12, Math.min(window.innerHeight - ch - 12, window.innerHeight - ch - 18));
  }
  card.style.left = cx + 'px';
  card.style.top = cy + 'px';
}
function renderTour(){
  const steps = currentTourSteps();
  if(tourIdx >= steps.length) tourIdx = steps.length - 1;
  const s = steps[tourIdx];
  const isAdv = document.body.classList.contains('mode-adv');

  if(s.tab && getActiveTab() !== s.tab){
    showTab(s.tab);
  }
  document.getElementById('tour-step-lbl').textContent = `STEP ${tourIdx+1} OF ${steps.length}`;
  document.getElementById('tour-tab-tag').textContent = s.tabName;
  document.getElementById('tour-title').textContent = s.t;
  document.getElementById('tour-body').textContent = s.b;
  document.getElementById('tour-dots').innerHTML = steps.map((_,i)=>`<span class="${i<=tourIdx?'on':''}"></span>`).join('');
  document.getElementById('tour-prev').disabled = tourIdx === 0;
  document.getElementById('tour-next').textContent = tourIdx === steps.length - 1 ? 'Finish ✓' : 'Next →';
  document.getElementById('tour-mode-hint').textContent = isAdv ? 'Easy Tour' : 'Advanced Tour';

  setTimeout(() => {
    if(!tourActive) return;
    let el = document.querySelector(s.sel);
    if(el && el.offsetParent !== null){
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    setTimeout(positionTourBox, 120);
    setTimeout(positionTourBox, 380);
  }, 60);
}
window.addEventListener('resize', positionTourBox);
window.addEventListener('scroll', positionTourBox, true);
document.addEventListener('keydown', e => {
  if(!tourActive) return;
  if(e.key === 'ArrowRight') tourMove(1);
  else if(e.key === 'ArrowLeft') tourMove(-1);
});
function dismissWelcome(){ document.getElementById('welcome-banner').style.display='none'; try{localStorage.setItem('wb_welcomed','1');}catch(e){} }
try{ if(localStorage.getItem('wb_welcomed')==='1') document.getElementById('welcome-banner').style.display='none'; }catch(e){}

function setMode(m){
  document.body.classList.toggle('mode-easy', m==='easy');
  document.body.classList.toggle('mode-adv', m==='adv');
  document.getElementById('m-easy').classList.toggle('active', m==='easy');
  document.getElementById('m-adv').classList.toggle('active', m==='adv');
  try{ localStorage.setItem('wb_mode', m); }catch(e){}
}
try{ const sm = localStorage.getItem('wb_mode'); if(sm==='adv') setMode('adv'); }catch(e){}

function applyPreset(name){
  document.querySelectorAll('.preset').forEach(b=>b.classList.remove('active'));
  document.getElementById('pre-'+name).classList.add('active');
  if(name==='single'){
    document.getElementById('c-parallel').value='1'; document.getElementById('c-kvu').checked=false;
    document.getElementById('c-lm').checked=true; document.getElementById('c-mtp').checked=true;
  } else if(name==='multi'){
    document.getElementById('c-parallel').value='2'; document.getElementById('c-kvu').checked=true;
    document.getElementById('c-lm').checked=true; document.getElementById('c-mtp').checked=true;
    if(selectedCtx < 131072) selectCtx(262144);
  } else if(name==='deep'){
    selectCtx(524288);
    document.getElementById('c-parallel').value='1'; document.getElementById('c-kvu').checked=false;
    document.getElementById('c-mtp').checked=false; document.getElementById('c-vision').value='auto';
  }
  refreshPlan();
}
function selectCtx(c){
  selectedCtx = c;
  document.querySelectorAll('.ctx-btn').forEach(x=>x.classList.toggle('active', Number(x.dataset.ctx)===c));
}

// Floating tooltip positioning (viewport-safe, immune to background pane auto-scroll!)
const tipEl = document.getElementById('tip-float');
let _tipHost = null;
function _showTipFor(host){
  if(!host || !host.dataset || !host.dataset.tip){ _hideTip(); return; }
  _tipHost = host;
  tipEl.textContent = host.dataset.tip;
  tipEl.classList.add('show');
  const r = host.getBoundingClientRect();
  const tw = Math.min(310, tipEl.offsetWidth || 260);
  const th = tipEl.offsetHeight || 64;
  let x = Math.min(window.innerWidth - tw - 12, Math.max(10, r.left + Math.min(0, (r.width - tw)/2)));
  if(r.width < 40) x = Math.min(window.innerWidth - tw - 12, Math.max(10, r.left - tw/2 + r.width/2));
  let y = r.bottom + 8;
  if(y + th + 10 > window.innerHeight) y = Math.max(10, r.top - th - 8);
  tipEl.style.left = x + 'px';
  tipEl.style.top = y + 'px';
}
function _hideTip(){ _tipHost = null; tipEl.classList.remove('show'); }
document.addEventListener('pointerover', e => {
  const host = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
  if(host) _showTipFor(host); else _hideTip();
});
document.addEventListener('pointerout', e => {
  const next = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget.closest('[data-tip]') : null;
  if(!next) _hideTip();
});
document.addEventListener('focusin', e => {
  const host = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
  if(host) _showTipFor(host);
});
document.addEventListener('focusout', _hideTip);
window.addEventListener('scroll', _hideTip, { passive: true });
document.addEventListener('scroll', e => {
  // Only hide tooltip if the outer page scrolled, NOT when log/thinking panes auto-scroll!
  if(e.target === document || e.target === document.documentElement || e.target === document.body) _hideTip();
}, true);

function setPaneSize(h){ document.documentElement.style.setProperty('--pane-h',h); try{localStorage.setItem('wb_pane_h',h);}catch(e){} document.querySelectorAll('.sz-btn').forEach(b=>b.classList.toggle('active',b.dataset.sz===h)); document.querySelectorAll('#single-view .trace-pane[data-main="1"]').forEach(el=>el.style.height=''); }
function toggleExpand(f){ const s=document.getElementById('mon-section'), b=document.getElementById('btn-expand'); const ex=typeof f==='boolean'?f:!s.classList.contains('expanded'); s.classList.toggle('expanded',ex); b.textContent=ex?'🗗 Contract':'⛶ Expand'; document.body.style.overflow=ex?'hidden':''; }
document.addEventListener('keydown', e => { if(e.key==='Escape'){ closeTour(false); if(document.getElementById('mon-section').classList.contains('expanded')) toggleExpand(false); } });
try{ const sh=localStorage.getItem('wb_pane_h'); if(sh) setPaneSize(sh); }catch(e){}
function copyTap(){ if(!tapUrl) return; navigator.clipboard?.writeText(tapUrl); const b=document.getElementById('btn-copy'); b.textContent='Copied ✓'; setTimeout(()=>b.textContent='Copy URL',1500); }
async function clearTraces(){ await api('/api/traces/clear',{method:'POST'}); pollMonitor(); }
async function setMaxImages(v){ await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({max_images_kept:Number(v)})}); pollMonitor(); }
async function togglePinModel(){ const cur = !(window._lastMon && window._lastMon.pin_loaded_model === false); await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin_loaded_model: !cur})}); pollMonitor(); }
async function freezeAndKillAll(){
  // Instant visual feedback (zero waiting for the 2s poll!)
  const hb=document.getElementById('live-hero-badge'), ht=document.getElementById('live-hero-title'), hs=document.getElementById('live-hero-sub');
  const hero=document.getElementById('live-hero');
  if(hero){ hero.classList.add('is-frozen'); hero.classList.remove('is-live','is-loading'); }
  if(hb) hb.textContent='FROZEN';
  if(ht) ht.textContent='Stopping & Aborting...';
  if(hs) hs.textContent='Closing active streams and terminating router PID tree...';
  const ppv=document.getElementById('spd-pp-val'), tgv=document.getElementById('spd-tg-val');
  const ppb=document.getElementById('spd-pp-bar'), tgb=document.getElementById('spd-tg-bar');
  const sum=document.getElementById('spd-summary');
  if(ppv) ppv.textContent='—'; if(tgv) tgv.textContent='—';
  if(ppb) ppb.style.width='0%'; if(tgb) tgb.style.width='0%';
  if(sum) sum.textContent='FROZEN — all streams aborted';
  const r = await api('/api/freeze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kill_agents:true})});
  if(!r.ok) alert(r.error||'Freeze failed');
  poll(); pollMonitor();
}
async function unfreezeProxy(){
  const r = await api('/api/unfreeze',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  if(!r.ok) alert(r.error||'Unfreeze failed');
  poll(); pollMonitor();
}
async function setQueueMode(v){ await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({queue_mode:String(v)})}); pollMonitor(); }
async function setStickyLease(v){ await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sticky_lease_s:Number(v)})}); pollMonitor(); }
async function setWorkerGrace(v){ await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({worker_grace_s:Number(v)})}); pollMonitor(); }
async function toggleOrchestrator(appId){
  const cur = (window._lastMon && window._lastMon.orchestrator_app_id) || '';
  const next = cur === appId ? '' : appId;
  const payload = { orchestrator_app_id: next };
  if(next && (!window._lastMon || window._lastMon.queue_mode === 'parallel')) payload.queue_mode = 'orchestrator';
  await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  pollMonitor();
}
async function cancelTrace(tid, ev){
  if(ev){ ev.stopPropagation(); ev.preventDefault(); }
  await api('/api/traces/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:Number(tid)})});
  pollMonitor();
}
async function cancelStream(appId, ev){
  if(ev){ ev.stopPropagation(); ev.preventDefault(); }
  await api('/api/traces/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({app_id:String(appId)})});
  pollMonitor();
}
async function cancelAllQueued(){
  await api('/api/traces/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({all_queued:true})});
  pollMonitor();
}
async function toggleAutoHeal(){ const cur = !(window._lastMon && window._lastMon.auto_heal_oom === false); await api('/api/traces/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({auto_heal_oom: !cur})}); pollMonitor(); }
async function togglePause(){ const r = await api('/api/traces/pause',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({})}); const b=document.getElementById('btn-pause'); if(b) b.textContent = r.paused ? '▶ Resume Capture' : '⏸ Pause Capture'; }
function setLogMode(m){ logMode=m; poll(); }
function updatePaneText(el, txt){ if(el.textContent===txt) return; const st=(el.scrollHeight-el.scrollTop-el.clientHeight)<40; el.textContent=txt; if(st) el.scrollTop=el.scrollHeight; }

function getReq(){
  return {
    model_id: document.getElementById('c-model').value,
    custom_id: document.getElementById('c-custom-id').value,
    custom_model: document.getElementById('c-custom-model').value,
    custom_lora: document.getElementById('c-custom-lora').value,
    custom_mmproj: document.getElementById('c-custom-mmproj').value,
    ctx: selectedCtx, engine: document.getElementById('c-engine').value,
    vision_mode: document.getElementById('c-vision').value,
    parallel: Number(document.getElementById('c-parallel').value),
    kv_unified: document.getElementById('c-kvu').checked,
    kv_per_slot: Number(document.getElementById('c-kv-cap').value),
    layer_major: document.getElementById('c-lm').checked,
    moe_cache: document.getElementById('c-cache').checked,
    mtp: document.getElementById('c-mtp').checked,
    verify_load: document.getElementById('c-verify').checked,
    force: document.getElementById('c-force').checked,
  };
}

async function refreshPlan(){
  document.getElementById('custom-wrap').style.display = document.getElementById('c-model').value === '__custom__' ? 'block' : 'none';
  const np = Number(document.getElementById('c-parallel').value);
  document.getElementById('c-kvu').disabled = np <= 1;
  document.getElementById('c-kv-cap').disabled = np <= 1 || !document.getElementById('c-kvu').checked;
  const p = await api('/api/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(getReq())});
  const splitStr = (p.split_parts && p.split_parts.length) ? `layer | tensor-split = ${p.split_parts.join(',')}` : 'none (single GPU)';
  document.getElementById('plan-box').textContent =
`Binary       : ${p.binary || '(not found — set in config.local.json)'}
Environment  : CUDA_VISIBLE_DEVICES=${p.cuda_visible_devices || '(default)'} | BEL_LAYER_MAJOR=${p.layer_major ? '1' : '0'}
Model        : [${p.model_id}] (${p.model_gb ? p.model_gb + ' GiB' : 'path unset'})
Context / KV : ${p.ctx.toLocaleString()} (${p.kv}/${p.kv_v}) | batch/ubatch = ${p.batch}/${p.ubatch}${p.pub ? ' | prefill-ubatch = ' + p.pub : ''}
Multi-Slot   : parallel = ${p.parallel}${p.kv_unified ? ' | kv-unified + no-cache-idle-slots' + (p.kv_per_slot ? ' | cap=' + p.kv_per_slot.toLocaleString() : ' | dynamic pool') : ''}
GPU Layout   : ${splitStr} | load-mode = ${p.load_mode || 'default'} (lazy=on)
MoE Offload  : ${p.entropy_ot ? 'entropy -ot (' + p.ncmoe + 'L)' : 'n-cpu-moe = ' + p.ncmoe} | moe-cache-mib = ${p.cache_mib}
Features     : Vision=${p.mmproj ? p.mmproj_dev : 'OFF'} | MTP=${p.mtp ? 'ON (probabilistic)' : 'OFF'}
Safe Compaction Threshold: ${p.compaction_ctx.toLocaleString()} tokens`;
}

async function applyConfig(){ logMode='apply'; const r=await api('/api/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(getReq())}); if(!r.ok) alert(r.error||'Apply failed'); }
async function svcAction(action){ const r=await api('/api/service',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action})}); if(!r.ok) alert(r.error||'Action failed'); }
async function rollback(){ if(!confirm('Restore last-good snapshot?')) return; const r=await api('/api/rollback',{method:'POST'}); alert(r.ok?r.message:('Failed: '+r.error)); }
function selectTurn(tid){ selectedTid=tid; const af=document.getElementById('c-autofollow'); if(af && tid!==lastNewestTid) af.checked=false; if(window._lastMon) renderTraces(window._lastMon); }

const _roloState = {}; // tid -> { idx, mode: 'rolodex'|'grid', count }
function _fmtTok(n){
  n = Number(n||0);
  return n >= 1000 ? (n/1000).toFixed(n>=10000?0:1) + 'K' : String(n);
}
function roloSetIdx(tid, idx){
  const st = _roloState[tid]; if(!st || !st.count) return;
  st.idx = Math.max(0, Math.min(st.count - 1, idx));
  applyRolodexTransforms(tid);
}
function roloStep(tid, delta){
  const st = _roloState[tid]; if(!st) return;
  roloSetIdx(tid, st.idx + delta);
}
function roloToggleMode(tid){
  const st = _roloState[tid]; if(!st) return;
  st.mode = st.mode === 'grid' ? 'rolodex' : 'grid';
  if(window._lastMon) renderTraces(window._lastMon);
}
function applyRolodexTransforms(tid){
  const st = _roloState[tid]; if(!st) return;
  const stage = document.querySelector(`[data-rolo-stage="${tid}"]`);
  if(!stage) return;
  const cards = stage.querySelectorAll('.rolo-card');
  const cur = st.idx;
  cards.forEach((c, i) => {
    const d = i - cur;
    const ad = Math.abs(d);
    if(ad > 5){ c.style.display = 'none'; return; }
    c.style.display = 'block';
    c.classList.toggle('center', d === 0);
    if(d === 0){
      c.style.transform = 'translate(-50%, -50%) translateX(0px) translateZ(0px) scale(1) rotateY(0deg)';
      c.style.opacity = '1';
      c.style.zIndex = '30';
    } else {
      const sign = d < 0 ? -1 : 1;
      const tx = sign * (72 + ad * 82);
      const tz = -ad * 75;
      const sc = Math.max(0.52, 1 - ad * 0.12);
      const ry = -sign * 34;
      c.style.transform = `translate(-50%, -50%) translateX(${tx}px) translateZ(${tz}px) scale(${sc}) rotateY(${ry}deg)`;
      c.style.opacity = String(Math.max(0.18, 1 - ad * 0.2));
      c.style.zIndex = String(25 - ad);
    }
  });
  const ctr = document.querySelector(`[data-rolo-ctr="${tid}"]`);
  if(ctr) ctr.textContent = `Image ${cur + 1} / ${st.count}`;
  const rng = document.querySelector(`[data-rolo-rng="${tid}"]`);
  if(rng && Number(rng.value) !== cur) rng.value = String(cur);
}
const _streamColors = ['#38bdf8','#34d399','#f59e0b','#c084fc','#fb7185','#2dd4bf','#a3e635','#fb923c'];
function _streamColor(appId){
  let h = 0; const s = String(appId || '0');
  for(let i=0;i<s.length;i++) h = ((h<<5)-h) + s.charCodeAt(i);
  return _streamColors[Math.abs(h) % _streamColors.length];
}
function _shortModel(m){
  const s = String(m || '').trim();
  if(!s) return '';
  const parts = s.split(/[-_/]+/).filter(Boolean);
  if(parts.length <= 2) return s.slice(0, 14);
  return parts.slice(-2).join('-').slice(0, 14);
}
function renderAppCtxStrip(appCtx, orchId){
  const el = document.getElementById('app-ctx-strip');
  if(!el) return;
  const list = appCtx || [];
  if(!list.length){ el.innerHTML = ''; return; }
  el.innerHTML = list.map(a => {
    const isO = orchId && orchId === a.app_id;
    const tip = `${a.label} (stream ${a.app_id} · ${a.model || 'model'}) · Updated ${a.updated_at}. Images: ${a.n_images} (~${_fmtTok(a.est_img_tokens)} tok) + Text/Tools (~${_fmtTok(a.est_text_tokens)} tok) = Combined ~${_fmtTok(a.est_total_tokens)} tok.`;
    const otip = isO ? 'Currently designated ★ Orchestrator (waits until all worker streams finish). Click to clear.' : 'Set this client stream as ★ Orchestrator (switches Queue Mode to Orchestrator Yield so it waits whenever any other worker stream is active).';
    return `<span class="app-ctx-chip" data-tip="${esc(tip)}" style="${isO?'border-color:#f5b942;background:#1e1a12':''}">
      <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${_streamColor(a.app_id)}"></span><strong style="color:#fff">${esc(a.label)}</strong>
      <button class="orch-btn ${isO?'on':''}" onclick="toggleOrchestrator('${esc(a.app_id)}')" data-tip="${esc(otip)}">${isO?'★ Orchestrator':'☆ Orchestrator'}</button>
      <span style="color:#22d3ee">🖼 ${a.n_images} (~${_fmtTok(a.est_img_tokens)})</span>
      <span style="color:#10b981">📝 ~${_fmtTok(a.est_text_tokens)}</span>
      <span style="color:#f5b942">Σ ~${_fmtTok(a.est_total_tokens)} tok</span>
      <button class="x-kill" onclick="cancelStream('${esc(a.app_id)}', event)" data-tip="Cancel any active or queued turn from this client stream without touching other streams.">✕</button>
    </span>`;
  }).join('');
}

function renderTraces(data){
  window._lastMon = data;
  tapUrl = data.tap_url || '';
  const pb = document.getElementById('btn-pause');
  if(pb) pb.textContent = data.paused ? '▶ Resume Capture' : '⏸ Pause Capture';
  const pm = document.getElementById('btn-pin-model');
  if(pm && data.pin_loaded_model !== undefined){
    pm.textContent = data.pin_loaded_model ? '🔒 Pin Model: ON' : '🔓 Pin Model: OFF';
    pm.classList.toggle('active', !!data.pin_loaded_model);
    pm.style.borderColor = data.pin_loaded_model ? 'var(--g)' : 'var(--am)';
  }
  const ah = document.getElementById('btn-auto-heal');
  if(ah && data.auto_heal_oom !== undefined){
    ah.textContent = data.auto_heal_oom ? '🩹 Auto-Heal: ON' : '🩹 Auto-Heal: OFF';
    ah.classList.toggle('active', !!data.auto_heal_oom);
    ah.style.borderColor = data.auto_heal_oom ? 'var(--g)' : 'var(--am)';
  }
  const mi = document.getElementById('c-max-img');
  if(mi && data.max_images_kept !== undefined && String(data.max_images_kept) !== mi.value && document.activeElement !== mi) mi.value = String(data.max_images_kept);
  const qm = document.getElementById('c-qmode');
  if(qm && data.queue_mode && qm.value !== data.queue_mode && document.activeElement !== qm) qm.value = data.queue_mode;
  const wg = document.getElementById('c-wgrace');
  if(wg && data.worker_grace_s !== undefined && document.activeElement !== wg){
    wg.style.display = data.queue_mode === 'orchestrator' ? 'inline-block' : 'none';
    const sv = String(Number(data.worker_grace_s) % 1 === 0 ? parseInt(data.worker_grace_s) : data.worker_grace_s);
    if(Array.from(wg.options).some(o=>o.value===sv)) wg.value = sv;
  }
  const cl = document.getElementById('c-lease');
  if(cl && data.sticky_lease_s !== undefined && document.activeElement !== cl){
    const lv = String(parseInt(Number(data.sticky_lease_s)));
    if(Array.from(cl.options).some(o=>o.value===lv)) cl.value = lv;
  }
  const cq = document.getElementById('btn-cancel-q');
  if(cq){
    const qc = Number(data.queued_count || 0);
    cq.style.display = qc > 0 ? 'inline-flex' : 'none';
    cq.textContent = `✕ Cancel Queued (${qc})`;
  }
  document.getElementById('tap-url-box').textContent = tapUrl;
  renderAppCtxStrip(data.app_ctx, data.orchestrator_app_id || '');
  const bar = document.getElementById('turn-bar'), view = document.getElementById('single-view');
  const traces = data.traces || [];
  if(!traces.length){
    selectedTid=null; lastNewestTid=null;
    bar.innerHTML = '<span class="hint">No turns captured yet on the Tap Proxy.</span>';
    if(!view.dataset.empty){ view.dataset.empty='1'; view.innerHTML=`<div class="hint" style="padding:6px 0">Waiting for requests on <code>${esc(tapUrl)}</code>...</div>`; }
    return;
  }
  const newest = traces[0], af = document.getElementById('c-autofollow');
  if(lastNewestTid !== newest.id){ lastNewestTid = newest.id; if(!af || af.checked || selectedTid===null) selectedTid=newest.id; }
  if(!traces.some(t=>t.id===selectedTid)) selectedTid=newest.id;
  bar.innerHTML = traces.map(t => {
    const act = t.id===selectedTid ? ' active' : '';
    const isLive = (t.status==='queued'||t.status==='waiting_workers'||t.status==='prefill'||t.status==='thinking'||t.status==='answering'||t.status==='tool_call');
    const dc = t.status==='thinking'?'think':isLive?'live':(t.status==='error'||t.status==='cancelled')?'err':'ok';
    const nImg = (t.images||[]).length;
    const qLbl = t.status==='waiting_workers'?' ⏸':(t.status==='queued'?` ⏳#${t.queue_pos||''}`:'');
    const sc = _streamColor(t.app_id);
    const sLbl = String(t.app_label || ('Client ' + (t.app_id||'').slice(0,4))).slice(0, 14);
    const mShort = _shortModel(t.model);
    const isOrch = data.orchestrator_app_id && data.orchestrator_app_id === t.app_id;
    const tip = `Turn #${t.id} · Client: ${t.app_label||'stream'}${isOrch?' (★ Orchestrator)':''} · Model: ${t.model||'?'} · ${t.status.toUpperCase()} · ${t.elapsed_s}s · ${t.n_tools} tools · ${nImg} img (~${_fmtTok(t.est_img_tokens)} tok) + Text (~${_fmtTok(t.est_text_tokens)} tok) = ~${_fmtTok(t.est_total_tokens)} tok combined. Click to inspect${isLive?' or click ✕ to cancel this turn':''}.`;
    return `<span class="turn-pill${act}" style="border-left:3px solid ${sc}" data-tip="${esc(tip)}" onclick="selectTurn(${t.id})"><span class="tdot ${dc}"></span>#${t.id} <span class="ptag" style="color:${sc};border-color:${sc}55">${isOrch?'★ ':''}${esc(sLbl)}${mShort?' · '+esc(mShort):''}</span> ${t.elapsed_s}s${qLbl}${nImg?' · '+nImg+'🖼':''}${isLive?`<button class="x-kill" onclick="cancelTrace(${t.id}, event)" data-tip="Cancel ONLY turn #${t.id} (aborts prefill/thinking/queue without disturbing other slots).">✕</button>`:''}</span>`;
  }).join('');

  const t = traces.find(x=>x.id===selectedTid) || newest;
  if(view.dataset.empty){ delete view.dataset.empty; view.innerHTML=''; }
  let el = view.querySelector('.trace-item');
  if(!el){
    el = document.createElement('div'); el.className='trace-item';
    el.innerHTML = `
      <div class="flex-between">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap"><strong data-r="title"></strong> <span class="badge" data-r="badge" data-tip="Current turn stage: QUEUED / WAITING_WORKERS → PREFILL → THINKING → ANSWERING / TOOL_CALL → DONE."></span> <button class="danger" data-r="killbtn" style="display:none;padding:2px 8px;font-size:11px" data-tip="Cancel ONLY this turn immediately (aborts its active request or removes it from the queue without disturbing other slots).">✕ Cancel Turn</button> <span style="color:var(--m);font-size:12px" data-r="meta"></span></div>
        <div style="font-family:ui-monospace,monospace;font-size:11.5px;color:var(--m)" data-r="stats" data-tip="Turn elapsed time, time-to-first-token (TTFT), tool count, and speed metrics."></div>
      </div>
      <div class="ctx-meter" data-r="ctxm"></div>
      <div style="color:var(--r);font-size:12px;margin-top:4px;display:none" data-r="err"></div>
      <div data-r="media-wrap"></div>
      <div class="trace-grid">
        <div>
          <div style="font-size:11px;color:#8cb4ff;font-weight:700;margin-bottom:3px" data-tip="Internal reasoning emitted before the final answer (supports both reasoning_content and inline <think> tags).">THINKING (live)</div>
          <div class="trace-pane think" data-r="think" data-main="1"></div>
        </div>
        <div>
          <div style="font-size:11px;color:var(--g);font-weight:700;margin-bottom:3px" data-tip="Final assistant message and structured tool calls sent back to the client app.">REPLY &amp; TOOL CALLS</div>
          <div class="trace-pane ans" data-r="ans" data-main="1"></div>
        </div>
      </div>
      <details style="margin-top:6px"><summary style="cursor:pointer;font-size:11px;color:var(--m)" data-r="psum" data-tip="Expand to inspect the last 6 raw messages sent into this turn."></summary><div class="trace-pane" style="margin-top:4px;height:140px" data-r="prompt"></div></details>`;
    view.appendChild(el);
  }

  const tcs = (t.tool_calls||[]).map(tc=>`${tc.name||'tool'}(${tc.arguments||''})`).join('\n');
  const ansText = [t.content, tcs?'\n[TOOL CALLS]\n'+tcs:''].filter(Boolean).join('\n') || (t.status==='thinking'?'(thinking...)':'(waiting...)');
  const thinkText = t.reasoning || (t.status==='prefill'?'(encoding prompt / image...)':'(no reasoning emitted)');
  const tm = t.timings||{};
  const stats = [`${t.elapsed_s}s`, t.ttft_s!=null?`TTFT ${t.ttft_s}s`:'', tm.prompt_per_second?`PP ${tm.prompt_per_second.toFixed(1)} t/s`:'', tm.predicted_per_second?`TG ${tm.predicted_per_second.toFixed(1)} t/s`:'', t.n_tools?`${t.n_tools} tools`:''].filter(Boolean).join(' · ');

  el.querySelector('[data-r="title"]').textContent = `#${t.id}`;
  const bd = el.querySelector('[data-r="badge"]'); bd.className='badge '+t.status; bd.textContent=t.status==='waiting_workers'?'WAITING WORKERS':(t.status==='queued'?`QUEUED #${t.queue_pos||''}`:t.status);
  const kb = el.querySelector('[data-r="killbtn"]');
  if(kb){
    const canKill = (t.status==='queued'||t.status==='waiting_workers'||t.status==='prefill'||t.status==='thinking'||t.status==='answering'||t.status==='tool_call');
    kb.style.display = canKill ? 'inline-flex' : 'none';
    kb.onclick = e => cancelTrace(t.id, e);
  }
  el.querySelector('[data-r="meta"]').textContent = `${t.started_at} · ${t.model}${t.app_label?' · '+t.app_label:''}`;
  el.querySelector('[data-r="stats"]').textContent = stats;
  const er = el.querySelector('[data-r="err"]'); er.style.display=t.error?'block':'none'; er.textContent=t.error||'';

  // Separated Image / Text / Combined context bar
  const ims = (t.images||[]).filter(i=>i.url);
  const imgTok = Number(t.est_img_tokens || (ims.length * 1024));
  const txtTok = Number(t.est_text_tokens || 0);
  const totTok = Math.max(1, imgTok + txtTok);
  const imgPct = Math.round(100 * imgTok / totTok);
  const txtPct = 100 - imgPct;
  el.querySelector('[data-r="ctxm"]').innerHTML = `
    <span style="color:var(--m)" data-tip="Estimated context window share split between screenshots (~1,024 tok/img) and text/tools (~chars ÷ 3.8).">Context Est:</span>
    <span class="ctx-bar" data-tip="Cyan = Images (${imgPct}%) · Green = Text & Tools (${txtPct}%)"><span class="seg-img" style="width:${imgPct}%"></span><span class="seg-txt" style="width:${txtPct}%"></span></span>
    <span style="color:#22d3ee" data-tip="Estimated image token footprint (${ims.length} screenshots attached).">🖼 ${ims.length} img (~${_fmtTok(imgTok)} tok · ${imgPct}%)</span>
    <span style="color:#10b981" data-tip="Estimated text + tool schema token footprint.">📝 Text (~${_fmtTok(txtTok)} tok · ${txtPct}%)</span>
    <span style="color:#f5b942;font-weight:700" data-tip="Combined estimated prompt tokens sent on this turn.">Σ Combined (~${_fmtTok(imgTok + txtTok)} tok)</span>${t.trimmed_images>0?`<span class="spd-tag" style="background:#3b2f12;color:#f5b942;border:1px solid #755e1c" data-tip="Older historical screenshots replaced with a short text placeholder by the Tap Proxy before forwarding to the model, keeping only the newest screenshots intact.">✂ ${t.trimmed_images} old img omitted</span>`:''}${t.rerouted_from?`<span class="spd-tag" style="background:#143628;color:#34d399;border:1px solid #10b981" data-tip="Anti-Ping-Pong Lock prevented an LRU eviction: rerouted incoming model request to the already-loaded VRAM model.">🔒 Pinned: ${esc(t.rerouted_from)} → ${esc(t.model)}</span>`:''}${t.auto_healed?`<span class="spd-tag" style="background:#143628;color:#34d399;border:1px solid #10b981" data-tip="${esc(t.heal_note||'Automatically adapted VRAM to live host load and retried cleanly.')}">🩹 Auto-Healed VRAM</span>`:''}${t.evicted_note?`<span class="spd-tag" style="background:#461919;color:#fca5a5;border:1px solid #ef5350" data-tip="${esc(t.evicted_note)}">⚠ ${esc(t.evicted_note.slice(0,36))}</span>`:''}${t.routed_aux?`<span class="spd-tag" style="background:#1e2854;color:#93c5fd;border:1px solid #3b82f6" data-tip="Routed to configured auxiliary endpoint to preserve the primary deep-context KV cache.">↪ Aux</span>`:''}`;

  // Compact 3D Rolodex / Cover-Flow Carousel OR Exploded Grid View
  const mw = el.querySelector('[data-r="media-wrap"]');
  const st = _roloState[t.id] || (_roloState[t.id] = { idx: Math.max(0, ims.length - 1), mode: 'rolodex', count: ims.length });
  if(st.count !== ims.length && st.idx === st.count - 1) st.idx = Math.max(0, ims.length - 1);
  st.count = ims.length;
  const mediaKey = `${t.id}:${st.mode}:${ims.length}:${ims.length?ims[ims.length-1].url:''}`;
  if(mw.dataset.mk !== mediaKey){
    mw.dataset.mk = mediaKey;
    if(!ims.length){
      mw.innerHTML = '';
    } else if(st.mode === 'grid'){
      mw.innerHTML = `<div class="rolo-shell">
        <div class="rolo-head">
          <span><strong style="color:#22d3ee">All ${ims.length} Screenshots</strong> <span class="hint">(click any image to open full size)</span></span>
          <button onclick="roloToggleMode(${t.id})" data-tip="Collapse all screenshots back into the compact 3D Rolodex carousel.">⇄ Back to Rolodex</button>
        </div>
        <div class="rolo-grid">${ims.map((im,i)=>`<a href="${esc(im.url)}" target="_blank" data-tip="Image #${i+1} of ${ims.length} (${esc(im.mime)} · ${Math.round((im.bytes||0)/1024)} KB). Click to open full size."><img src="${esc(im.url)}" loading="lazy"/><span class="rolo-badge">#${i+1}</span></a>`).join('')}</div>
      </div>`;
    } else {
      mw.innerHTML = `<div class="rolo-shell">
        <div class="rolo-head">
          <span><strong style="color:#22d3ee" data-rolo-ctr="${t.id}">Image ${st.idx+1} / ${ims.length}</strong> <span class="hint">· Scroll wheel, drag slider, or click side cards to flip</span></span>
          <button onclick="roloToggleMode(${t.id})" data-tip="Expand all ${ims.length} images into a scrollable grid view.">⊞ View All (${ims.length})</button>
        </div>
        <div class="rolo-stage" data-rolo-stage="${t.id}" onwheel="event.preventDefault();roloStep(${t.id}, event.deltaY>0?1:-1)">
          ${ims.map((im,i)=>`<div class="rolo-card" onclick="if(${i}===_roloState[${t.id}].idx){window.open('${esc(im.url)}','_blank')}else{roloSetIdx(${t.id},${i})}" data-tip="Image #${i+1}/${ims.length} (${esc(im.mime)} · ${Math.round((im.bytes||0)/1024)} KB). Click side card to center; click center card to open full size."><img src="${esc(im.url)}" loading="lazy"/><span class="rolo-badge">#${i+1}</span></div>`).join('')}
        </div>
        <div class="rolo-nav">
          <button onclick="roloSetIdx(${t.id},0)" data-tip="Jump to the first screenshot.">⏮</button>
          <button onclick="roloStep(${t.id},-1)" data-tip="Previous screenshot.">‹ Prev</button>
          <input type="range" min="0" max="${Math.max(0, ims.length-1)}" value="${st.idx}" data-rolo-rng="${t.id}" oninput="roloSetIdx(${t.id}, Number(this.value))" data-tip="Scrub quickly across all ${ims.length} screenshots."/>
          <button onclick="roloStep(${t.id},1)" data-tip="Next screenshot.">Next ›</button>
          <button onclick="roloSetIdx(${t.id},${ims.length-1})" data-tip="Jump to the newest screenshot.">⏭ Latest</button>
        </div>
      </div>`;
      applyRolodexTransforms(t.id);
    }
  } else if(ims.length && st.mode === 'rolodex'){
    applyRolodexTransforms(t.id);
  }

  updatePaneText(el.querySelector('[data-r="think"]'), thinkText);
  updatePaneText(el.querySelector('[data-r="ans"]'), ansText);
  el.querySelector('[data-r="psum"]').textContent = `Incoming prompt tail (${t.n_messages} msgs)`;
  updatePaneText(el.querySelector('[data-r="prompt"]'), (t.messages_tail||[]).map(m=>`[${m.role}] ${m.text}`).join('\n---\n'));
}

function renderGpuCards(gpus, gpuErr){
  const grid = document.getElementById('gpu-grid');
  grid.querySelectorAll('.gpu-dyn').forEach(e=>e.remove());
  const ctrlCard = document.getElementById('ctrl-card');
  const warn = document.getElementById('hw-warn');
  if(!gpus || !gpus.length){
    warn.style.display = 'block';
    warn.textContent = gpuErr ? `GPU telemetry unavailable: ${gpuErr} (if you recently updated NVIDIA drivers, reboot to reload the kernel module).` : 'No NVIDIA GPUs detected — running in CPU/manual mode.';
    return;
  }
  warn.style.display = 'none';
  gpus.forEach(g => {
    const pct = g.total_mib ? Math.round((g.used_mib/g.total_mib)*100) : 0;
    const cls = g.free_mib < 256 ? 'red' : (pct > 85 ? 'amber' : '');
    const div = document.createElement('div');
    div.className = 'card gpu-dyn';
    div.dataset.tip = `Physical GPU ${g.index}: ${g.name}. PCIe Gen${g.pcie_gen_max} x${g.pcie_width_cur}. Keeping >= 256 MiB free keeps CUDA Graphs active.`;
    div.innerHTML = `<div class="flex-between"><h2 style="margin:0">GPU ${g.index} · ${esc(g.name.replace('NVIDIA GeForce ',''))}</h2><span style="font-size:11.5px;color:var(--m)">${g.temp_c}°C · Gen${g.pcie_gen_max}x${g.pcie_width_cur}</span></div><div style="font-size:12px;margin-top:6px">${g.used_mib} / ${g.total_mib} MiB (${g.free_mib} free)</div><div class="bar-bg"><div class="bar-fill ${cls}" style="width:${pct}%"></div></div><div style="font-size:12px;color:var(--m)">Util: ${g.util_pct}%</div>`;
    grid.insertBefore(div, ctrlCard);
  });
}

async function poll(){
  try{
    const s = await api(`/api/status?logs=${logMode==='router'?'1':'0'}`);
    const act = (s.service||'').startsWith('active');
    document.getElementById('dot-svc').className = 'dot '+(act?'green':'red');
    document.getElementById('txt-svc').textContent = `Router: ${s.service}`;
    const ld = (s.models||[]).filter(m=>m.status==='loaded').map(m=>m.id);
    const ldg = (s.models||[]).filter(m=>m.status==='loading').map(m=>m.id);
    document.getElementById('dot-model').className = 'dot '+(ld.length?'green':(ldg.length?'amber':''));
    document.getElementById('txt-model').textContent = ld.length?`LIVE: ${ld.join(', ')}`:(ldg.length?`Loading: ${ldg.join(', ')}`:'Unloaded');
    const hero = document.getElementById('live-hero'), hb = document.getElementById('live-hero-badge'), ht = document.getElementById('live-hero-title'), hs = document.getElementById('live-hero-sub'), hbtn = document.getElementById('live-hero-load');
    if(hero){
      const isFrz = !!s.frozen;
      hero.classList.toggle('is-frozen', isFrz);
      hero.classList.toggle('is-live', !isFrz && ld.length > 0);
      hero.classList.toggle('is-loading', !isFrz && !ld.length && ldg.length > 0);
      const bk = document.getElementById('btn-freeze-kill'), bu = document.getElementById('btn-unfreeze');
      const hk = document.getElementById('live-hero-kill'), hu = document.getElementById('live-hero-unfreeze');
      if(bk) bk.style.display = isFrz ? 'none' : 'inline-flex';
      if(bu) bu.style.display = isFrz ? 'inline-flex' : 'none';
      if(hk) hk.style.display = isFrz ? 'none' : 'inline-flex';
      if(hu) hu.style.display = isFrz ? 'inline-flex' : 'none';
      if(isFrz){
        hb.textContent = 'FROZEN';
        ht.textContent = 'Stopped, Unloaded & Frozen';
        hs.textContent = 'All active proxy streams aborted · proxy blocking requests & auto-heal until you click Unfreeze.';
        if(hbtn) hbtn.style.display = 'none';
      } else if(ld.length){
        hb.textContent = 'LIVE';
        ht.textContent = ld.join(', ');
        const gsum = (s.gpus||[]).map(g=>`GPU${g.index} ${g.free_mib}M free`).join(' · ');
        hs.textContent = `Ready in VRAM${gsum ? ' · ' + gsum : ''}`;
        if(hbtn) hbtn.style.display = 'none';
      } else if(ldg.length){
        hb.textContent = 'LOADING';
        ht.textContent = ldg.join(', ');
        hs.textContent = 'Loading model weights & warming KV cache...';
        if(hbtn) hbtn.style.display = 'none';
      } else {
        hb.textContent = 'IDLE';
        ht.textContent = 'No model currently loaded';
        hs.textContent = (s.service||'').startsWith('active') ? 'Router is running — pick a model below and click Auto-Configure & Start.' : 'Router is stopped — click Start or Auto-Configure & Start.';
        if(hbtn) hbtn.style.display = 'inline-flex';
      }
    }
    document.getElementById('pill-env').textContent = `${s.service_info.mode} · CUDA=${s.service_info.cuda_visible_devices}`;
    if(s.mem) document.getElementById('pill-ram').textContent = `RAM Free: ${(s.mem.mem_avail_mb/1024).toFixed(1)}G · Swap: ${(s.mem.swap_used_mb/1024).toFixed(1)}G`;
    document.getElementById('active-bin').textContent = `Binary: ${s.service_info.binary || '(set in config.local.json)'}`;
    renderGpuCards(s.gpus, s.gpu_error);
    document.getElementById('btn-apply').disabled = s.worker.busy;
    document.getElementById('phase-txt').textContent = s.worker.phase;
    document.getElementById('phase-easy').textContent = s.worker.phase;
    updatePaneText(document.getElementById('log-box'), logMode==='router'?(s.router_logs||''):(s.worker.logs||[]).join('\n'));
  }catch(e){}
}


function _rateSpeed(tps, kind){
  if(!tps || tps <= 0) return ['—', '#1e293b', '#94a3b8'];
  if(kind === 'pp'){
    if(tps >= 1000) return ['Blazing', '#123828', '#34d399'];
    if(tps >= 450)  return ['Fast',    '#112e3d', '#22d3ee'];
    if(tps >= 180)  return ['Steady',  '#3b2f12', '#f5b942'];
    return                 ['Slow',    '#42191d', '#fb7185'];
  }
  if(tps >= 50) return ['Blazing', '#123828', '#34d399'];
  if(tps >= 30) return ['Fast',    '#112e3d', '#22d3ee'];
  if(tps >= 15) return ['Steady',  '#3b2f12', '#f5b942'];
  return               ['Slow',    '#42191d', '#fb7185'];
}


let _hdTimeline = [], _hdHoverX = null;
function drawHiDpiSpeedChart(tl){
  _hdTimeline = tl || [];
  const cv = document.getElementById('spd-hd-canvas');
  if(!cv || cv.offsetParent === null) return;
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cw = Math.max(300, cv.clientWidth || 720), ch = 180;
  if(cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)){
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  const cntEl = document.getElementById('spd-hd-count');
  if(cntEl) cntEl.textContent = `${_hdTimeline.length} samples`;

  const pad = { l: 46, r: 40, t: 14, b: 22 };
  const pw = cw - pad.l - pad.r, ph = ch - pad.t - pad.b;

  // Background grid
  ctx.strokeStyle = '#162033'; ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, monospace';
  for(let i=0;i<=4;i++){
    const gy = pad.t + (ph * i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(cw - pad.r, gy); ctx.stroke();
  }

  if(_hdTimeline.length < 2){
    ctx.fillStyle = '#64748b'; ctx.textAlign = 'center';
    ctx.fillText('Waiting for live prefill / decode samples...', cw / 2, ch / 2 + 4);
    return;
  }

  const ppMax = Math.max(500, Math.ceil(Math.max(100, ..._hdTimeline.filter(x=>x.kind==='pp').map(x=>x.tps)) * 1.15 / 100) * 100);
  const tgMax = Math.max(60, Math.ceil(Math.max(20, ..._hdTimeline.filter(x=>x.kind==='tg').map(x=>x.tps)) * 1.15 / 10) * 10);

  // Dual Y-axis labels
  ctx.fillStyle = '#22d3ee'; ctx.textAlign = 'right';
  for(let i=0;i<=4;i++){
    const v = Math.round(ppMax * (1 - i/4));
    ctx.fillText(String(v), pad.l - 6, pad.t + (ph * i / 4) + 3);
  }
  ctx.fillStyle = '#10b981'; ctx.textAlign = 'left';
  for(let i=0;i<=4;i++){
    const v = Math.round(tgMax * (1 - i/4));
    ctx.fillText(String(v), cw - pad.r + 6, pad.t + (ph * i / 4) + 3);
  }

  const mx = i => pad.l + (i / Math.max(1, _hdTimeline.length - 1)) * pw;
  const myPP = v => pad.t + (1 - Math.min(1, v / ppMax)) * ph;
  const myTG = v => pad.t + (1 - Math.min(1, v / tgMax)) * ph;

  // Draw Prefill segments (cyan)
  ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 2; ctx.beginPath();
  let started = false;
  _hdTimeline.forEach((pt, i) => {
    if(pt.kind === 'pp'){
      const x = mx(i), y = myPP(pt.tps);
      if(!started){ ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    } else started = false;
  });
  ctx.stroke();
  ctx.fillStyle = '#22d3ee';
  _hdTimeline.forEach((pt, i) => {
    if(pt.kind === 'pp'){ ctx.beginPath(); ctx.arc(mx(i), myPP(pt.tps), 2.3, 0, Math.PI*2); ctx.fill(); }
  });

  // Draw Decode segments (emerald)
  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2; ctx.beginPath();
  started = false;
  _hdTimeline.forEach((pt, i) => {
    if(pt.kind === 'tg'){
      const x = mx(i), y = myTG(pt.tps);
      if(!started){ ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    } else started = false;
  });
  ctx.stroke();

  // Interactive hover crosshair
  if(_hdHoverX !== null && _hdHoverX >= pad.l && _hdHoverX <= cw - pad.r){
    const idx = Math.max(0, Math.min(_hdTimeline.length - 1, Math.round(((_hdHoverX - pad.l) / pw) * (_hdTimeline.length - 1))));
    const pt = _hdTimeline[idx];
    const hx = mx(idx);
    ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.setLineDash([3,3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, ch - pad.b); ctx.stroke();
    ctx.setLineDash([]);
    const hy = pt.kind === 'pp' ? myPP(pt.tps) : myTG(pt.tps);
    ctx.fillStyle = pt.kind === 'pp' ? '#67e8f9' : '#6ee7b7';
    ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, Math.PI*2); ctx.fill();
    const rd = document.getElementById('spd-hd-readout');
    if(rd) rd.textContent = `${pt.slot} · ${pt.kind==='pp'?'PREFILL Δt/s':'DECODE tg_3s'}: ${pt.tps} t/s (avg ${pt.avg}) · ${(pt.toks||0).toLocaleString()} tok`;
  }
}
document.addEventListener('pointermove', e => {
  const cv = document.getElementById('spd-hd-canvas');
  if(!cv || e.target !== cv) return;
  const r = cv.getBoundingClientRect();
  _hdHoverX = e.clientX - r.left;
  drawHiDpiSpeedChart(_hdTimeline);
});
document.addEventListener('pointerout', e => {
  if(e.target && e.target.id === 'spd-hd-canvas'){
    _hdHoverX = null;
    const rd = document.getElementById('spd-hd-readout');
    if(rd) rd.textContent = 'hover chart to inspect';
    drawHiDpiSpeedChart(_hdTimeline);
  }
});

function renderLiveSpeeds(sp, slots){
  if(!sp) return;
  const pp = Number(sp.pp_tps || 0), tg = Number(sp.tg_tps || 0);
  const [ppLbl, ppBg, ppFg] = _rateSpeed(pp, 'pp');
  const [tgLbl, tgBg, tgFg] = _rateSpeed(tg, 'tg');
  const ppTag = document.getElementById('spd-pp-tag'), tgTag = document.getElementById('spd-tg-tag');
  if(ppTag){ ppTag.textContent = ppLbl; ppTag.style.background = ppBg; ppTag.style.color = ppFg; }
  if(tgTag){ tgTag.textContent = tgLbl; tgTag.style.background = tgBg; tgTag.style.color = tgFg; }
  document.getElementById('spd-pp-val').textContent = pp > 0 ? `${pp.toFixed(1)} t/s` : '—';
  document.getElementById('spd-tg-val').textContent = tg > 0 ? `${tg.toFixed(1)} t/s` : '—';
  document.getElementById('spd-pp-bar').style.width = `${Math.min(100, (pp / 1800) * 100).toFixed(1)}%`;
  document.getElementById('spd-tg-bar').style.width = `${Math.min(100, (tg / 100) * 100).toFixed(1)}%`;
  const latestTr = (window._lastMon && (window._lastMon.traces||[])[0]) || null;
  const lt = (latestTr && latestTr.timings) || {};
  const cacheN = Number(lt.cache_n || 0), promptN = Number(lt.prompt_n || 0);
  const cachePct = (cacheN + promptN) > 0 ? Math.round(1000 * cacheN / (cacheN + promptN)) / 10 : 0;
  const hc = document.getElementById('live-hero-cache');
  if(hc){
    if(cacheN > 0){ hc.style.display='inline-flex'; hc.textContent = `⚡ ${cachePct}% cached (${_fmtTok(cacheN)} tok)`; }
    else { hc.style.display='none'; }
  }
  if(ppTag && cacheN > 0 && cachePct >= 80 && sp.pp_prog >= 100){
    ppTag.textContent = `${cachePct}% Cached`;
    ppTag.style.background = '#103528';
    ppTag.style.color = '#34d399';
  }
  const lmStg = sp.lm_stage ? ` · ${sp.lm_stage}` : '';
  document.getElementById('spd-pp-note').textContent = pp > 0
    ? (sp.pp_prog < 100 ? `Reading prompt: ${sp.pp_prog}% (${sp.pp_toks.toLocaleString()} tok)${lmStg}` : (cacheN > 0 ? `${cachePct}% KV cached (${cacheN.toLocaleString()} tok) · read ${promptN.toLocaleString()} new in ${((lt.prompt_ms||0)/1000).toFixed(1)}s` : `Last burst: ${(sp.pp_toks||0).toLocaleString()} tok · ~${Math.round(pp * 0.75)} words/s`))
    : 'No prompt timing yet';
  document.getElementById('spd-tg-note').textContent = tg > 0
    ? `≈ ${Math.round(tg * 0.75)} words/sec` + (tg >= 40 ? ' · smooth fast typing' : (tg >= 15 ? ' · comfortable reading pace' : ' · slower than ideal'))
    : 'No decode timing yet';

  const anyProc = (slots || []).some(s => s.is_processing);
  const sum = document.getElementById('spd-summary');
  const anyPrefill = (slots || []).some(s => s.is_processing && (s.n_decoded || 0) === 0);
  if(sum){
    if(anyPrefill && sp.lm_stage) sum.textContent = `⚡ Layer-Major Prefill: ${sp.pp_prog}% (${sp.lm_stage}) @ ${pp.toFixed(0)} t/s`;
    else if(anyPrefill && sp.pp_prog >= 100) sum.textContent = `⚡ Layer-Major Prefill starting...`;
    else if(anyProc && sp.phase === 'prefill') sum.textContent = `Reading incoming prompt/images (${sp.pp_prog}%) — live Δt/s shown above`;
    else if(anyProc) sum.textContent = `Actively generating at ${tg.toFixed(1)} t/s`;
    else sum.textContent = tg > 0 ? `Idle · last run ${tg.toFixed(1)} t/s decode` : 'Idle · waiting for requests';
  }

  drawHiDpiSpeedChart(sp.timeline || []);

  // Per-slot speed badges
  const ss = document.getElementById('spd-slots');
  if(ss){
    const entries = Object.entries(sp.slot_speeds || {});
    ss.innerHTML = entries.map(([sid, v]) => {
      const col = v.mode === 'pp' ? '#22d3ee' : (v.mode === 'tg' ? '#10b981' : '#94a3b8');
      const tip = `${sid} latest speed: ${v.tps} t/s (${v.mode === 'pp' ? 'reading prompt' : v.mode === 'tg' ? 'generating tokens' : 'idle / last run'})`;
      return `<span class="spd-tag" data-tip="${esc(tip)}" style="background:#131b2c;border:1px solid #2b3854;color:${col}">${sid}: ${v.tps} t/s ${v.mode==='pp'?'(read)':v.mode==='tg'?'(gen)':''}</span>`;
    }).join('');
  }

  // Advanced SVG: Decode rolling line graph
  const tgSvg = document.getElementById('spd-tg-svg');
  const tgh = sp.tg_hist || [];
  if(tgSvg){
    const W = 420, H = 92, p = {l: 30, r: 8, t: 10, b: 14};
    if(tgh.length >= 2){
      const vals = tgh.map(x => x.tps);
      const vMax = Math.max(50, Math.ceil(Math.max(...vals) * 1.15 / 10) * 10);
      const avg = (vals.reduce((a,b)=>a+b,0) / vals.length).toFixed(1);
      const pk = Math.max(...vals).toFixed(1);
      document.getElementById('spd-tg-stats').textContent = `avg ${avg} · peak ${pk} t/s`;
      const mx = i => p.l + (i / (tgh.length - 1)) * (W - p.l - p.r);
      const my = v => p.t + (1 - v / vMax) * (H - p.t - p.b);
      const pts = tgh.map((x, i) => `${mx(i).toFixed(1)},${my(x.tps).toFixed(1)}`).join(' ');
      const area = `${mx(0).toFixed(1)},${H-p.b} ${pts} ${mx(tgh.length-1).toFixed(1)},${H-p.b}`;
      const y40 = my(40);
      tgSvg.innerHTML =
        `<defs><linearGradient id="tgG" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981" stop-opacity=".35"/><stop offset="100%" stop-color="#10b981" stop-opacity="0"/></linearGradient></defs>` +
        `<line x1="${p.l}" y1="${y40.toFixed(1)}" x2="${W-p.r}" y2="${y40.toFixed(1)}" stroke="#34d399" stroke-dasharray="4 3" opacity=".45"/>` +
        `<text x="${p.l-4}" y="${(y40+3).toFixed(1)}" text-anchor="end" fill="#34d399" font-size="8.5" font-family="monospace">40</text>` +
        `<text x="${p.l-4}" y="${p.t+5}" text-anchor="end" fill="#94a3b8" font-size="8.5" font-family="monospace">${vMax}</text>` +
        `<text x="${p.l-4}" y="${H-p.b}" text-anchor="end" fill="#94a3b8" font-size="8.5" font-family="monospace">0</text>` +
        `<polygon points="${area}" fill="url(#tgG)"/>` +
        `<polyline points="${pts}" fill="none" stroke="#34d399" stroke-width="2" stroke-linejoin="round"/>`;
    } else {
      tgSvg.innerHTML = `<text x="${W/2}" y="${H/2+3}" text-anchor="middle" fill="#64748b" font-size="11" font-family="monospace">Waiting for decode samples...</text>`;
      document.getElementById('spd-tg-stats').textContent = 'avg — · peak —';
    }
  }

  // Advanced SVG: Prefill bar chart
  const ppSvg = document.getElementById('spd-pp-svg');
  const pph = sp.pp_hist || [];
  if(ppSvg){
    const W = 320, H = 92, p = {l: 34, r: 8, t: 10, b: 14};
    if(pph.length){
      const vMax = Math.max(400, Math.ceil(Math.max(...pph.map(x=>x.tps)) * 1.15 / 100) * 100);
      const pw = W - p.l - p.r, ph = H - p.t - p.b;
      const bw = Math.max(6, Math.floor(pw / pph.length) - 4);
      const bars = pph.map((x, i) => {
        const bh = Math.max(3, (x.tps / vMax) * ph);
        const bx = p.l + i * (pw / pph.length) + 2;
        const by = p.t + ph - bh;
        return `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="2" fill="#22d3ee" opacity=".88"><title>${x.slot}: ${x.tps} t/s (${x.toks} tok in ${(x.ms/1000).toFixed(1)}s)</title></rect>`;
      }).join('');
      ppSvg.innerHTML =
        `<text x="${p.l-4}" y="${p.t+5}" text-anchor="end" fill="#94a3b8" font-size="8.5" font-family="monospace">${vMax}</text>` +
        `<text x="${p.l-4}" y="${H-p.b}" text-anchor="end" fill="#94a3b8" font-size="8.5" font-family="monospace">0</text>` +
        bars;
      document.getElementById('spd-pp-stats').textContent = `peak ${Math.max(...pph.map(x=>x.tps)).toFixed(0)} t/s`;
    } else {
      ppSvg.innerHTML = `<text x="${W/2}" y="${H/2+3}" text-anchor="middle" fill="#64748b" font-size="11" font-family="monospace">No prefill bursts yet</text>`;
    }
  }

  // Advanced MTP bar
  const mr = document.getElementById('spd-mtp-row');
  if(mr){
    if(sp.mtp){
      mr.style.display = 'flex';
      document.getElementById('spd-mtp-val').textContent = `${sp.mtp.pct}% (${sp.mtp.accepted}/${sp.mtp.generated} · mean ${sp.mtp.mean_len} tok/step)`;
      document.getElementById('spd-mtp-bar').style.width = `${Math.min(100, sp.mtp.pct)}%`;
    } else {
      mr.style.display = 'none';
    }
  }
}

async function pollMonitor(){
  let busy = false;
  try{
    const m = await api('/api/traces');
    renderTraces(m);
    renderLiveSpeeds(m.speeds, m.slots);
    const sp = document.getElementById('slot-pill'), slots = m.slots||[], ci = m.child||{};
    if(slots.length){
      const ap = slots.some(s=>s.is_processing); if(ap) busy = true;
      sp.textContent = `:${ci.port||'?'} ` + slots.map(s=>`S${s.id}[${s.is_processing?'PROC dec='+s.n_decoded:'IDLE'} ${(s.n_context_tokens||s.n_prompt_tokens||0).toLocaleString()}t]`).join(' | ');
      sp.style.color = ap?'var(--am)':'var(--g)'; sp.style.borderColor = ap?'var(--am)':'var(--g)';
    } else { sp.textContent = ci.id?`Loaded ${ci.id}`:'Idle'; sp.style.color='var(--m)'; sp.style.borderColor='var(--b)'; }
    if((m.active_count||0)>0) busy = true;
    updatePaneText(document.getElementById('events-box'), (m.events||[]).join('\n'));
  }catch(e){}
  clearTimeout(monTimer);
  monTimer = setTimeout(pollMonitor, busy ? 350 : 1200);
}

async function init(){
  const s = await api('/api/status');
  const sel = document.getElementById('c-model');
  const opts = Object.entries(s.models_cfg||{}).map(([k,v])=>`<option value="${esc(k)}">${esc(v.label||k)}</option>`);
  opts.push('<option value="__custom__">Custom GGUF Path...</option>');
  sel.innerHTML = opts.join('');
  const tm = document.getElementById('t-model');
  if(tm) tm.innerHTML = Object.entries(s.models_cfg||{}).map(([k,v])=>`<option value="${esc(k)}">${esc(v.label||k)}</option>`).join('');
  const te = document.getElementById('t-engine');
  const bins = Object.keys(s.binaries_cfg || {});
  if(te) te.innerHTML = (bins.length ? bins : ['betelgeuse','stock']).map(k=>`<option value="${esc(k)}">${esc(k)}</option>`).join('');
  document.querySelectorAll('.ctx-btn').forEach(b=>b.onclick=()=>{ selectCtx(Number(b.dataset.ctx)); refreshPlan(); });
  document.querySelectorAll('select,input').forEach(e=>e.addEventListener('input', refreshPlan));
  refreshPlan(); poll(); pollMonitor(); setInterval(poll, 2000);
}

let wizAudit = null;
function showTab(name){
  ['ctrl','wiz','res'].forEach(t => {
    document.getElementById('pane-'+t).classList.toggle('active', t===name);
    document.getElementById('tb-'+t).classList.toggle('active', t===name);
  });
  if(name==='wiz' && !wizAudit) loadWizard(false);
  if(name==='res') loadBenchmarks();
}

async function loadWizard(probeNet){
  const mdir = document.getElementById('w-mdir').value || '~/llama_models';
  const r = await api(`/api/wizard/preflight?models_dir=${encodeURIComponent(mdir)}&probe_net=${probeNet?1:0}`);
  wizAudit = r;
  const gtxt = (r.gpus||[]).length ? r.gpus.map(g=>`GPU${g.index} ${g.name} (${g.free_mib}/${g.total_mib} MiB)`).join(', ') : (r.gpu_error || 'None detected');
  document.getElementById('wiz-hw-summary').textContent =
`GPUs      : ${gtxt} (CUDA arch: ${r.cuda_arches})
RAM       : ${r.ram_avail_gb} GiB free / ${r.ram_total_gb} GiB total | CPU cores: ~${r.cpu_phys_est}
Storage   : ${r.storage.free_gb} GiB free / ${r.storage.total_gb} GiB on ${r.storage.drive_type} (${r.storage.path})
BuildTools: git=${r.toolchain.tools.git?'✓':'✗'} cmake=${r.toolchain.tools.cmake?'✓':'✗'} nvcc=${r.toolchain.tools.nvcc?'✓':'✗'} g++=${r.toolchain.tools['g++']?'✓':'✗'}${r.net_mb_s?' | Net: '+r.net_mb_s+' MB/s':''}`;
  const wb = document.getElementById('wiz-warns');
  if((r.warnings||[]).length){ wb.style.display='block'; wb.textContent = r.warnings.join(' | '); } else { wb.style.display='none'; }
  const rb = document.getElementById('wiz-resume-bar');
  if(r.resumable){
    rb.style.display='flex';
    document.getElementById('wiz-resume-txt').innerHTML = `<strong>Interrupted setup found</strong> (${r.resumable.done_steps}/${r.resumable.total_steps} steps done, phase: <code>${esc(r.resumable.phase)}</code>).`;
  } else { rb.style.display='none'; }
  document.getElementById('btn-autostart').textContent = r.autostart_installed ? '✓ Login Auto-Start Enabled' : '⚙ Auto-Start on Login';
  const exBins = Object.entries(r.existing_binaries || {});
  if(exBins.length){
    const engSel = document.getElementById('w-eng');
    if(engSel && !engSel.dataset.autoSet){ engSel.value = 'existing'; engSel.dataset.autoSet = '1'; }
    const wb2 = document.getElementById('wiz-warns');
    if(wb2 && !wb2.textContent){ wb2.style.display='block'; wb2.textContent = 'Existing engine binary detected (' + exBins.map(([k,v])=>k).join(', ') + ') — defaulted to reuse it (no recompile needed).'; }
  }

  const box = document.getElementById('wiz-models');
  box.innerHTML = (r.models||[]).map(m => {
    const ok = m.fits_hw && m.fits_disk;
    const badge = m.category === 'uncensored' ? '<span class="badge thinking">Uncensored</span>' : '<span class="badge answering">Standard</span>';
    return `<label class="mcard" style="display:block;cursor:pointer;opacity:${ok?1:.68}" data-tip="${esc(m.best_for)}">
      <div class="flex-between"><strong><input type="checkbox" class="w-mcb" value="${esc(m.id)}" ${ok && r.models.find(x=>x.fits_hw&&x.fits_disk)?.id===m.id?'checked':''} onchange="refreshWizEta()" style="width:auto;margin-right:6px"/>${esc(m.name)}</strong>${badge}</div>
      <div class="hint" style="margin-top:5px">${m.size_gb} GiB · min ${m.min_vram_gb}G VRAM / ${m.min_ram_gb}G RAM · ${m.supports_vision?'Vision ✓':'Text only'}</div>
      <div class="hint" style="color:${ok?'var(--g)':'var(--am)'}">${esc(m.fit_note)}</div>
    </label>`;
  }).join('');
  refreshWizEta();
}

function pickCat(cat){
  if(!wizAudit) return;
  document.querySelectorAll('.w-mcb').forEach(cb => {
    const m = (wizAudit.models||[]).find(x=>x.id===cb.value);
    if(!m) return;
    if(cat==='none') cb.checked = false;
    else if(cat==='both'){ const fit=(wizAudit.models||[]).filter(x=>x.fits_hw&&x.fits_disk); const p1=fit.find(x=>x.category==='uncensored'), p2=fit.find(x=>x.category==='standard'); cb.checked = (p1 && m.id===p1.id) || (p2 && m.id===p2.id); }
    else cb.checked = m.category===cat && m.fits_hw && m.fits_disk && m.size_gb <= 35;
  });
  refreshWizEta();
}

function getWizReq(){
  const mids = Array.from(document.querySelectorAll('.w-mcb:checked')).map(c=>c.value);
  const cu = (document.getElementById('w-custom').value||'').trim();
  const mm = document.getElementById('w-mmproj').value;
  return {
    model_ids: mids, custom_urls: cu ? [cu] : [],
    models_dir: document.getElementById('w-mdir').value || '~/llama_models',
    engine_choice: document.getElementById('w-eng').value,
    include_vision: !!mm, mmproj_id: mm,
    run_sweep: document.getElementById('w-sweep').checked,
    tiers: ['64k','128k','256k'],
    net_mb_s: wizAudit ? wizAudit.net_mb_s : 0,
  };
}

async function refreshWizEta(){
  const r = await api('/api/wizard/estimate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(getWizReq())});
  const el = document.getElementById('wiz-eta');
  el.textContent = r.warning_text + (r.disk_ok ? '' : ' [BLOCKED: NOT ENOUGH FREE DISK SPACE]');
  el.style.borderColor = r.disk_ok ? '#7d5d1e' : 'var(--r)';
  document.getElementById('btn-wiz-go').disabled = !r.disk_ok || (r.selected_models.length + r.custom_urls.length === 0);
}

async function startWizard(resume){
  const r = await api('/api/wizard/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({resume:!!resume, req:getWizReq()})});
  if(!r.ok) alert(r.error||'Failed to start wizard');
  pollWizard();
}
async function cancelWizard(){ await api('/api/wizard/cancel',{method:'POST'}); }
async function installAutostart(){
  const r = await api('/api/autostart',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  alert(r.ok ? r.message : ('Error: '+r.error));
  if(r.ok) document.getElementById('btn-autostart').textContent = '✓ Login Auto-Start Enabled';
}

async function pollWizard(){
  try{
    const s = await api('/api/wizard/status');
    document.getElementById('wiz-pbar').style.width = (s.pct||0)+'%';
    document.getElementById('wiz-phase').textContent = `${s.phase} (${s.pct||0}%)`;
    document.getElementById('btn-wiz-stop').style.display = s.busy ? 'inline-block' : 'none';
    updatePaneText(document.getElementById('wiz-log'), (s.logs||[]).join('\n'));
    if(s.busy) setTimeout(pollWizard, 1500);
  }catch(e){}
}

let _benchData = null, _bShowLabels = true, _bSelKey = null;
const _bPalette = ['#22d3ee','#10b981','#f59e0b','#a78bfa','#f43f5e','#38bdf8','#84cc16','#fb923c'];
const _bAxisMeta = {
  dec_tps: { label: 'Decode / Typing Speed (t/s)' },
  pp_tps: { label: 'Prefill / Reading Speed (t/s)' },
  ctx: { label: 'Context Window (tokens)' },
  min_free_vram: { label: 'Tightest Free GPU VRAM (MiB)' },
  intel_index: { label: 'Intelligence Index (0–100)' },
  coding_score: { label: 'Coding Score (0–100)' },
  reasoning_score: { label: 'Reasoning Score (0–100)' },
  agentic_score: { label: 'Agentic Score (0–100)' },
};

function setBenchPreset(name, btn){
  document.querySelectorAll('[data-bpre]').forEach(b => b.classList.toggle('active', b === btn));
  const bx = document.getElementById('bx-axis'), by = document.getElementById('by-axis');
  if(name==='read-write'){ bx.value='dec_tps'; by.value='pp_tps'; }
  else if(name==='intel-speed'){ bx.value='dec_tps'; by.value='intel_index'; }
  else if(name==='code-speed'){ bx.value='dec_tps'; by.value='coding_score'; }
  else if(name==='ctx-speed'){ bx.value='ctx'; by.value='dec_tps'; }
  renderBenchChart();
}
function toggleBenchLabels(){
  _bShowLabels = !_bShowLabels;
  const b = document.getElementById('btn-blabels');
  if(b){ b.textContent = 'Labels: ' + (_bShowLabels?'ON':'OFF'); b.classList.toggle('active', _bShowLabels); }
  renderBenchChart();
}

async function runQuickSelectedTest(){
  const req = getReq();
  if(req.model_id === '__custom__'){ alert('Use Auto-Configure & Start for custom GGUF paths, or add it to config.local.json.'); return; }
  if(!confirm(`Quick 1-Pass Test: ${req.model_id} [${req.engine}] @ ${Math.round(req.ctx/1024)}K?\n\nRuns ONE fast pass (~30–45s, zero compiling, zero multi-candidate sweep) on the sandbox port and saves to Benchmark Results.`)) return;
  const r = await api('/api/benchmarks/run-test', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model_id:req.model_id, ctx:req.ctx, engine:req.engine, mode:'quick', plan_req:req})});
  if(!r.ok){ alert(r.error || 'Could not start quick test'); return; }
  showTab('res'); pollBenchRun();
}
async function launchCustomTest(){
  const mid = document.getElementById('t-model').value;
  const eng = document.getElementById('t-engine').value;
  const ctx = Number(document.getElementById('t-ctx').value);
  const mode = document.getElementById('t-mode').value;
  const desc = mode === 'quick' ? 'ONE fast pass (~30–45s)' : 'multi-candidate auto-sweep (5–15 min)';
  if(!confirm(`Run ${desc} for ${mid} [${eng}] @ ${Math.round(ctx/1024)}K?\n\nUses GPU VRAM/compute on the sandbox port. Click ■ Stop Test anytime for instant stop.`)) return;
  const r = await api('/api/benchmarks/run-test', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model_id:mid, ctx, engine:eng, mode})});
  if(!r.ok){ alert(r.error || 'Could not start test'); return; }
  pollBenchRun();
}
async function runTargetedTest(modelId, ctx){
  const eng = (document.getElementById('t-engine') && document.getElementById('t-engine').value) || 'betelgeuse';
  if(!confirm(`Run Quick 1-Pass test for ${modelId} [${eng}] @ ${Math.round(ctx/1024)}K?\n\nTakes ~30–45s on the sandbox port (click ■ Stop Test anytime to cancel immediately).`)) return;
  const r = await api('/api/benchmarks/run-test', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model_id: modelId, ctx, engine: eng, mode: 'quick'})});
  if(!r.ok){ alert(r.error || 'Could not start test'); return; }
  pollBenchRun();
}
async function stopBenchTest(){
  await api('/api/benchmarks/cancel', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
  pollBenchRun();
}
async function pollBenchRun(){
  try{
    const s = await api('/api/benchmarks/run-status');
    const bar = document.getElementById('bench-run-bar');
    const sc = document.getElementById('btn-stop-test-ctrl');
    const sr = document.getElementById('btn-stop-test-res');
    const lb = document.getElementById('btn-launch-test');
    const qb = document.getElementById('btn-quick-test');
    if(sc) sc.style.display = s.busy ? 'inline-flex' : 'none';
    if(sr) sr.style.display = s.busy ? 'inline-flex' : 'none';
    if(lb) lb.disabled = !!s.busy;
    if(qb) qb.disabled = !!s.busy;
    if(s.busy || (s.logs && s.logs.length)){
      bar.style.display = 'block';
      document.getElementById('bench-run-phase').textContent = s.phase;
      updatePaneText(document.getElementById('bench-run-log'), (s.logs||[]).join('\n'));
    }
    if(s.busy){
      setTimeout(pollBenchRun, 1000);
    } else if(s.last_ok === true){
      loadBenchmarks();
    }
  }catch(e){}
}

async function fetchHfMetrics(){
  const b = document.getElementById('btn-hf-fetch');
  if(b){ b.disabled = true; b.textContent = 'Fetching HF...'; }
  try{
    const r = await api('/api/benchmarks/fetch-hf', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
    if(b) b.textContent = r.ok ? `✓ HF (${r.models_updated})` : 'HF Fetch Failed';
    await loadBenchmarks();
    setTimeout(()=>{ if(b){ b.disabled=false; b.textContent='↻ Fetch HF Metrics'; } }, 2200);
  }catch(e){
    if(b){ b.disabled=false; b.textContent='↻ Fetch HF Metrics'; }
  }
}

function renderBenchChart(){
  const box = document.getElementById('bchart-box'), svg = document.getElementById('bchart-svg');
  if(!box || !svg || !_benchData) return;
  const W = Math.max(300, box.clientWidth || 720), H = Math.max(240, box.clientHeight || 340);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const xk = document.getElementById('bx-axis').value || 'dec_tps';
  const yk = document.getElementById('by-axis').value || 'pp_tps';
  const allRows = (_benchData.extensive || []).filter(r => r[xk] !== null && r[xk] !== undefined && r[yk] !== null && r[yk] !== undefined && Number(r[xk]) > 0 && Number(r[yk]) > 0);
  const pad = { l: 60, r: 26, t: 20, b: 40 };
  const pw = Math.max(80, W - pad.l - pad.r), ph = Math.max(80, H - pad.t - pad.b);

  if(!allRows.length){
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#94a3b8" font-size="13">No measured points have both ${_bAxisMeta[xk].label} and ${_bAxisMeta[yk].label} yet.</text>`;
    document.getElementById('bchart-stats').textContent = '0 plotted';
    return;
  }

  const xs = allRows.map(r => Number(r[xk])), ys = allRows.map(r => Number(r[yk]));
  let xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xSpan = Math.max(xMax - xMin, xMax * 0.25, 1), ySpan = Math.max(yMax - yMin, yMax * 0.25, 1);
  xMin = Math.max(0, xMin - xSpan * 0.14); xMax = xMax + xSpan * 0.16;
  yMin = Math.max(0, yMin - ySpan * 0.14); yMax = yMax + ySpan * 0.16;

  const mx = v => pad.l + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
  const my = v => pad.t + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;
  const fmtV = (k, v) => k==='ctx' ? (v>=1048576?'1M':Math.round(v/1024)+'K') : (v>=100?Math.round(v):v.toFixed(0));

  const models = Array.from(new Set(allRows.map(r => r.model_id))).sort();
  const colorOf = mid => _bPalette[models.indexOf(mid) % _bPalette.length];

  let out = '';
  for(let i=0;i<=5;i++){
    const xv = xMin + (xMax - xMin) * (i/5), yv = yMin + (yMax - yMin) * (i/5);
    const gx = mx(xv), gy = my(yv);
    out += `<line x1="${gx}" y1="${pad.t}" x2="${gx}" y2="${pad.t+ph}" stroke="#1c273d" stroke-dasharray="3 3"/>`;
    out += `<text x="${gx}" y="${pad.t+ph+16}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">${fmtV(xk, xv)}</text>`;
    out += `<line x1="${pad.l}" y1="${gy}" x2="${pad.l+pw}" y2="${gy}" stroke="#1c273d" stroke-dasharray="3 3"/>`;
    out += `<text x="${pad.l-8}" y="${gy+3}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="monospace">${fmtV(yk, yv)}</text>`;
  }
  out += `<text x="${pad.l+pw/2}" y="${H-8}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="monospace">${esc(_bAxisMeta[xk].label)}</text>`;
  out += `<text x="15" y="${pad.t+ph/2}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="monospace" transform="rotate(-90 15 ${pad.t+ph/2})">${esc(_bAxisMeta[yk].label)}</text>`;

  // Reference speed line (40 t/s interactive fast target)
  if(xk==='dec_tps' && 40 > xMin && 40 < xMax){
    const rx = mx(40);
    out += `<line x1="${rx}" y1="${pad.t}" x2="${rx}" y2="${pad.t+ph}" stroke="#10b981" stroke-dasharray="5 4" opacity="0.55"/>`;
    out += `<text x="${rx+4}" y="${pad.t+13}" fill="#10b981" font-size="9.5" font-family="monospace">40 t/s Fast</text>`;
  }

  // Points (draw dots first, then collision-free labels on top layer)
  const placedLabels = [];
  const ptCircles = allRows.map(r => {
    const px = mx(Number(r[xk])), py = my(Number(r[yk]));
    const rad = Math.max(5.5, Math.min(11, 5 + Math.log2(Math.max(16, r.ctx/1024)) - 3.5));
    const lbl = `${r.model_id.length>18?r.model_id.slice(0,16)+'..':r.model_id} ${r.ctx>=1048576?'1M':Math.round(r.ctx/1024)+'K'}`;
    return { r, px, py, rad, lbl, col: colorOf(r.model_id) };
  });

  // Pass 1: dot circles
  ptCircles.forEach(pt => {
    const { r, px, py, rad, col } = pt;
    const isSel = r.key === _bSelKey;
    const swapCol = r.swap_mb <= 64 ? '#10b981' : '#f43f5e';
    out += `<g class="bpt" data-bkey="${esc(r.key)}" transform="translate(${px},${py})" style="cursor:pointer">`;
    out += `<circle r="${rad+3.5}" fill="none" stroke="${swapCol}" stroke-width="${isSel?2.2:1.2}" opacity="${isSel?1:0.55}"/>`;
    out += `<circle r="${rad}" fill="${col}" stroke="${isSel?'#fff':'#080c14'}" stroke-width="${isSel?2:1.2}"/>`;
    out += `</g>`;
  });

  // Pass 2: collision-avoiding labels with dark halo + subtle leader line if nudged
  if(_bShowLabels){
    const labelH = 14;
    const rectsOverlap = (a, b) => !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);
    const circleOverlap = (rect, cx, cy, cr) => {
      const nx = Math.max(rect.x1, Math.min(cx, rect.x2));
      const ny = Math.max(rect.y1, Math.min(cy, rect.y2));
      const dx = nx - cx, dy = ny - cy;
      return (dx*dx + dy*dy) < (cr + 3) * (cr + 3);
    };
    const areaOverlap = (a, b) => {
      const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
      const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
      return ox * oy;
    };
    const plotRect = { x1: pad.left + 2, x2: W - pad.right - 2, y1: pad.top + 2, y2: pad.t + ph - 2 };

    // Sort right-to-left/center-out priority doesn't matter much; selected first
    const ordered = ptCircles.slice().sort((a, b) => (b.r.key === _bSelKey) - (a.r.key === _bSelKey));
    let lblSvg = `<g class="bchart-labels" pointer-events="none">`;
    ordered.forEach(pt => {
      const { r, px, py, rad, lbl } = pt;
      const isSel = r.key === _bSelKey;
      const estW = Math.max(36, lbl.length * 6.3 + 6);
      const gap = rad + 6;
      const candidates = [
        { tx: px + gap, ty: py + 3.5, anc: 'start',  dx: 0,  dy: 0,   bias: 0 },
        { tx: px - gap, ty: py + 3.5, anc: 'end',    dx: 0,  dy: 0,   bias: 2 },
        { tx: px,       ty: py - gap - 2, anc: 'middle', dx: 0, dy: -4, bias: 6 },
        { tx: px,       ty: py + gap + 10, anc: 'middle', dx: 0, dy: 4, bias: 7 },
        { tx: px + gap, ty: py - gap - 1, anc: 'start',  dx: 2, dy: -4, bias: 10 },
        { tx: px - gap, ty: py - gap - 1, anc: 'end',    dx: -2, dy: -4, bias: 11 },
        { tx: px + gap, ty: py + gap + 9, anc: 'start',  dx: 2, dy: 4,  bias: 12 },
        { tx: px - gap, ty: py + gap + 9, anc: 'end',    dx: -2, dy: 4,  bias: 13 },
        { tx: px,       ty: py - gap - 18, anc: 'middle', dx: 0, dy: -16, bias: 22 },
        { tx: px,       ty: py + gap + 24, anc: 'middle', dx: 0, dy: 16,  bias: 24 },
      ];
      let best = null, bestScore = 1e18;
      for(const c of candidates){
        const x1 = c.anc==='start' ? c.tx : (c.anc==='end' ? c.tx - estW : c.tx - estW/2);
        const x2 = x1 + estW;
        const y1 = c.ty - 10, y2 = c.ty + 3;
        const rect = { x1: x1 - 2, x2: x2 + 2, y1: y1 - 1, y2: y2 + 1 };
        let score = c.bias;
        if(rect.x1 < plotRect.x1) score += (plotRect.x1 - rect.x1) * 40 + 500;
        if(rect.x2 > plotRect.x2) score += (rect.x2 - plotRect.x2) * 40 + 500;
        if(rect.y1 < plotRect.y1) score += (plotRect.y1 - rect.y1) * 40 + 500;
        if(rect.y2 > plotRect.y2) score += (rect.y2 - plotRect.y2) * 40 + 500;
        for(const pr of placedLabels){
          if(rectsOverlap(rect, pr)) score += 2000 + areaOverlap(rect, pr) * 3;
        }
        for(const oc of ptCircles){
          if(oc.r.key === r.key) continue;
          if(circleOverlap(rect, oc.px, oc.py, oc.rad + 3)) score += 1500;
        }
        if(score < bestScore){ bestScore = score; best = { c, rect }; }
      }
      placedLabels.push(best.rect);
      const { tx, ty, anc, dy } = best.c;
      if(Math.abs(dy) >= 12){
        lblSvg += `<line x1="${px}" y1="${py}" x2="${tx}" y2="${ty - 3}" stroke="#475569" stroke-width="1" stroke-dasharray="2 2"/>`;
      }
      lblSvg += `<text x="${tx}" y="${ty}" text-anchor="${anc}" fill="${isSel?'#fff':'#e2e8f0'}" font-size="10.5" font-family="monospace" font-weight="${isSel?'700':'500'}" paint-order="stroke" stroke="#080c14" stroke-width="3.5" stroke-linejoin="round">${esc(lbl)}</text>`;
    });
    lblSvg += `</g>`;
    out += lblSvg;
  }
  svg.innerHTML = out;
  document.getElementById('bchart-legend').innerHTML = models.map(m => `<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${colorOf(m)};margin-right:4px"></span>${esc(m)}</span>`).join('') + `<span style="opacity:.75">| Green ring = Zero-swap · Size = Context</span>`;
  document.getElementById('bchart-stats').textContent = `${allRows.length} configs plotted`;

  const tip = document.getElementById('bchart-tip');
  svg.querySelectorAll('.bpt').forEach(el => {
    const r = allRows.find(x => x.key === el.dataset.bkey);
    el.onmouseenter = e => {
      const br = box.getBoundingClientRect();
      const lx = e.clientX - br.left, ly = e.clientY - br.top;
      tip.style.left = (lx > W * 0.62 ? Math.max(8, lx - 255) : lx + 14) + 'px';
      tip.style.top = Math.max(8, Math.min(H - 170, ly - 18)) + 'px';
      const hfScores = (r.hf && r.hf.card_scores) ? Object.entries(r.hf.card_scores).slice(0,4).map(([k,v])=>`${k}: ${v}`).join(' · ') : '';
      const hfDl = (r.hf && r.hf.downloads) ? `HF: ${r.hf.downloads.toLocaleString()} dl · ${r.hf.likes||0}★` : '';
      tip.innerHTML = `
        <div style="font-weight:700;color:#fff">${esc(r.display_name)} <span style="color:#22d3ee">${Math.round(r.ctx/1024)}K</span></div>
        <div style="font-family:monospace;font-size:10.5px;color:#94a3b8;margin-bottom:4px">${esc(r.kv)} · nc=${r.ncmoe}L · ${esc(r.load_mode)} · MTP=${r.mtp?'ON':'OFF'}</div>
        <div style="font-family:monospace;font-size:11px;display:grid;grid-template-columns:1fr 1fr;gap:2px 8px">
          <span>Read: <b style="color:#22d3ee">${r.pp_tps} t/s</b></span>
          <span>Type: <b style="color:#10b981">${r.dec_tps} t/s</b></span>
          <span>Deep: <b>${r.deep_dec_tps||'-'} t/s</b></span>
          <span>Swap: <b style="color:${r.swap_mb<=64?'#10b981':'#f43f5e'}">${r.swap_mb}M</b></span>
          <span>Vision: <b>${r.img_pp_ms?(r.img_pp_ms/1000).toFixed(1)+'s':'-'}</b></span>
          <span>Free: <b>${r.g0_free!==''?r.g0_free+'/'+r.g1_free:'-'}</b></span>
        </div>
        ${r.intel_index!=null?`<div style="margin-top:4px;padding-top:4px;border-top:1px solid #222f46;font-family:monospace;font-size:10.5px;color:#c4b5fd">Intel ${r.intel_index} · Code ${r.coding_score??'-'} · Reason ${r.reasoning_score??'-'} · Agent ${r.agentic_score??'-'}</div>`:''}
        ${hfDl?`<div style="font-family:monospace;font-size:10px;color:#94a3b8;margin-top:2px">${esc(hfDl)}</div>`:''}
        ${hfScores?`<div style="font-family:monospace;font-size:10px;color:#67e8f9;margin-top:1px">${esc(hfScores)}</div>`:''}`;
      tip.classList.add('show');
    };
    el.onmouseleave = () => tip.classList.remove('show');
    el.onclick = () => {
      _bSelKey = r.key;
      renderBenchChart();
      const sb = document.getElementById('bchart-sel');
      sb.innerHTML = `<div><strong>${esc(r.display_name)} @ ${Math.round(r.ctx/1024)}K</strong> — Read <b style="color:#22d3ee">${r.pp_tps} t/s</b> · Type <b style="color:#10b981">${r.dec_tps} t/s</b> · Swap <b>${r.swap_mb}M</b> · ${esc(r.kv)}${r.intel_index!=null?' · Intel <b>'+r.intel_index+'</b>':''}</div><button class="primary" onclick="selectFromBench('${esc(r.model_id)}', ${r.ctx})">Use This Config</button>`;
      sb.classList.add('show');
    };
  });
}

async function loadBenchmarks(){
  const r = await api('/api/benchmarks');
  _benchData = r;
  renderBenchChart();
  const q = document.getElementById('res-quick');
  if(!(r.quick||[]).length){
    q.innerHTML = '<div class="hint">No benchmark results yet. Run the Setup Wizard or moe_sweeper.py to measure your models.</div>';
  } else {
    q.innerHTML = r.quick.map(x => `<div class="mcard">
      <div class="flex-between"><strong>${esc(x.display_name || x.model_id)}</strong><span class="badge ${x.swap_safe?'answering':'error'}">${x.swap_safe?'Zero Swap ✓':'Swap '+x.swap_mb+'M'}</span></div>
      <div class="hint" style="margin:6px 0">Best Window: <strong>${(x.best_ctx/1024).toFixed(0)}K</strong> (${esc(x.kv)}) · Rating: <strong>${esc(x.rating)}</strong>${x.intel_index!=null?' · Intel <strong>'+x.intel_index+'</strong>':''}</div>
      <div style="font-size:12.5px">Reading: <strong>${esc(x.reading)}</strong> · Typing: <strong>${esc(x.typing)}</strong>${x.deep_typing?' (deep: '+esc(x.deep_typing)+')':''}</div>
      <div class="hint">Vision: ${esc(x.vision)} · MTP: ${x.mtp?'ON':'OFF'}${(x.hf&&x.hf.downloads)?' · HF '+x.hf.downloads.toLocaleString()+' dl':''}</div>
      <div style="display:flex;gap:6px;margin-top:8px">
        ${(x.untested || x.reading==='Untested' || x.typing==='Untested')
          ? `<button class="primary" style="flex:1" onclick="runTargetedTest('${esc(x.model_id)}', ${x.best_ctx})" data-tip="Runs moe_sweeper.py for this exact model & context on your GPUs (temporarily uses high GPU/VRAM/CPU).">▶ Run Test</button>`
          : `<button class="primary" style="flex:1" onclick="selectFromBench('${esc(x.model_id)}', ${x.best_ctx})">Use This Model</button>
             <button onclick="runTargetedTest('${esc(x.model_id)}', ${x.best_ctx})" title="Re-run benchmark test">↻</button>`}
      </div>
    </div>`).join('');
  }
  const tb = document.querySelector('#res-table tbody');
  tb.innerHTML = (r.extensive||[]).map(x => `<tr>
    <td>${esc(x.display_name || x.model_id)}</td><td>${(x.ctx/1024).toFixed(0)}K</td><td>${x.intel_index??'-'}</td><td>${x.pp_tps?'<strong>'+x.pp_tps+'</strong>':`<button style="padding:2px 7px;font-size:11px" onclick="runTargetedTest('${esc(x.model_id)}', ${x.ctx})">▶ Run Test</button>`}</td><td>${x.dec_tps?'<strong>'+x.dec_tps+'</strong>':`<button style="padding:2px 7px;font-size:11px" onclick="runTargetedTest('${esc(x.model_id)}', ${x.ctx})">▶ Run Test</button>`}</td>
    <td>${x.deep_dec_tps||'-'}</td><td>${x.img_pp_ms?(x.img_pp_ms/1000).toFixed(1)+'s':'-'}</td><td>${x.swap_mb}</td>
    <td>${x.g0_free!==''?x.g0_free+'/'+x.g1_free:'-'}</td><td>${esc(x.kv)}</td><td>${x.ncmoe}L</td><td>${esc(x.load_mode)}</td><td>${x.mtp?'ON':'OFF'}</td>
  </tr>`).join('');
}

function selectFromBench(mid, ctx){
  showTab('ctrl');
  const sel = document.getElementById('c-model');
  if(Array.from(sel.options).some(o=>o.value===mid)) sel.value = mid;
  if(ctx) selectCtx(ctx);
  refreshPlan();
}

init();
</script></body></html>"""

class ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): return

    def _sec_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store"); self._sec_headers()
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers(); self.wfile.write(raw)

    def _check_access(self, require_csrf=False):
        if not _is_loopback_host(self.headers.get("Host", "")):
            self._json({"ok": False, "error": "Forbidden: invalid Host header"}, 403)
            return False
        if require_csrf:
            if not _origin_ok(self.headers, UI_PORT):
                self._json({"ok": False, "error": "Forbidden: cross-origin request blocked"}, 403)
                return False
            tok = self.headers.get("X-Workbench-Token", "")
            if not hmac.compare_digest(tok, CSRF_TOKEN):
                self._json({"ok": False, "error": "Forbidden: missing or invalid CSRF token"}, 403)
                return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n < 0 or n > MAX_UI_BODY_BYTES:
            raise ValueError("Request body too large")
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self):
        if not self._check_access(require_csrf=False):
            return
        u = urlparse(self.path)
        if u.path == "/":
            raw = HTML_PAGE.replace("__WB_CSRF_TOKEN__", CSRF_TOKEN).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store"); self._sec_headers()
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        elif u.path == "/api/status":
            want_logs = "logs=1" in (u.query or "")
            _gpus, _gerr = hw.detect_gpus_with_status()
            self._json({
                "service": ROUTER.status(), "service_info": ROUTER.service_info(),
                "gpus": _gpus, "gpu_error": _gerr, "mem": hw.read_system_memory(),
                "models": get_router_models(), "models_cfg": CFG["models"], "binaries_cfg": {k:v for k,v in (CFG.get("binaries") or {}).items() if v and Path(hw.expand(v)).is_file()},
                "worker": WORKER.snapshot(), "frozen": TAP.frozen, "router_logs": ROUTER.tail_logs(90) if want_logs else "",
            })
        elif u.path == "/api/traces":
            ci = get_loaded_child_info()
            snap = TAP.snapshot(limit=12)
            snap["child"] = ci
            snap["slots"] = get_child_slots(ci.get("port"))
            snap["events"] = get_router_events(100)
            snap["speeds"] = parse_live_speeds(260)
            self._json(snap)
        elif u.path.startswith("/api/trace/img/"):
            item = TAP.get_image(u.path.rsplit("/", 1)[-1])
            if not item:
                self.send_error(404); return
            mime, raw = item
            self.send_response(200); self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        elif u.path == "/api/wizard/preflight":
            from urllib.parse import unquote
            qs = dict(p.split("=", 1) for p in (u.query or "").split("&") if "=" in p)
            mdir = unquote(qs.get("models_dir", "~/llama_models"))
            pnet = qs.get("probe_net") == "1"
            self._json(wiz.preflight_audit(mdir, probe_net=pnet))
        elif u.path == "/api/wizard/status":
            self._json(wiz.WIZARD.snapshot())
        elif u.path == "/api/benchmarks/run-status":
            self._json(wiz.BENCH.snapshot())
        elif u.path == "/api/benchmarks":
            self._json(wiz.build_benchmark_report())
        elif u.path == "/api/benchmarks/export.csv":
            raw = wiz.export_benchmarks_csv().encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/csv; charset=utf-8")
            self._sec_headers(); self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        elif u.path == "/api/benchmarks/export.json":
            self._json(wiz.build_benchmark_report())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._check_access(require_csrf=True):
            return
        p = urlparse(self.path).path
        try:
            body = self._body()
        except Exception as ex:
            self._json({"ok": False, "error": str(ex)}, 400)
            return
        if p == "/api/plan":
            self._json(resolve_plan(body))
        elif p == "/api/apply":
            TAP.set_frozen(False)
            ok, msg = WORKER.apply(body)
            self._json({"ok": ok, "error": "" if ok else msg})
        elif p == "/api/freeze":
            notes = kill_all_and_freeze(freeze_proxy=True, kill_agents=bool(body.get("kill_agents", True)))
            self._json({"ok": True, "frozen": True, "message": " | ".join(notes)})
        elif p == "/api/unfreeze":
            if use_systemd():
                subprocess.run(["systemctl", "--user", "reset-failed", SERVICE_NAME], check=False)
            TAP.set_frozen(False)
            with WORKER.lock:
                if WORKER.phase.startswith("FROZEN"):
                    WORKER.phase = "Unfrozen — ready"
            WORKER.log("Unfroze Tap Proxy (clients & auto-heal enabled).")
            self._json({"ok": True, "frozen": False})
        elif p == "/api/service":
            act = body.get("action")
            try:
                if act == "stop": ROUTER.stop()
                elif act in ("start", "restart"): ROUTER.start_or_restart()
                else: self._json({"ok": False, "error": "Invalid action"}, 400); return
                self._json({"ok": True})
            except Exception as ex:
                self._json({"ok": False, "error": str(ex)})
        elif p == "/api/rollback":
            ok, msg = WORKER.rollback()
            self._json({"ok": ok, "message": msg if ok else "", "error": "" if ok else msg})
        elif p == "/api/traces/clear":
            TAP.clear()
            self._json({"ok": True})
        elif p == "/api/traces/settings":
            if "max_images_kept" in body:
                TAP.set_max_images(body.get("max_images_kept", 4))
            if "pin_loaded_model" in body:
                TAP.set_pin_loaded_model(body.get("pin_loaded_model"))
            if "auto_heal_oom" in body:
                TAP.set_auto_heal_oom(body.get("auto_heal_oom"))
            if any(k in body for k in ("queue_mode", "orchestrator_app_id", "worker_grace_s", "sticky_lease_s")):
                TAP.set_queue_settings(
                    queue_mode=body.get("queue_mode"),
                    orchestrator_app_id=body.get("orchestrator_app_id"),
                    worker_grace_s=body.get("worker_grace_s"),
                    sticky_lease_s=body.get("sticky_lease_s"),
                )
            TAP.save_persisted_settings()
            self._json({
                "ok": True, "max_images_kept": TAP.max_images_kept,
                "pin_loaded_model": TAP.pin_loaded_model, "auto_heal_oom": TAP.auto_heal_oom,
                "queue_mode": TAP.queue_mode, "orchestrator_app_id": TAP.orchestrator_app_id,
                "worker_grace_s": TAP.worker_grace_s, "sticky_lease_s": TAP.sticky_lease_s,
            })
        elif p == "/api/traces/cancel":
            res = TAP.cancel_traces(
                tid=body.get("id"),
                app_id=body.get("app_id"),
                all_queued=bool(body.get("all_queued", False)),
            )
            self._json({"ok": True, **res})
        elif p == "/api/traces/pause":
            paused = TAP.set_paused(not TAP.paused if "paused" not in body else bool(body["paused"]))
            self._json({"ok": True, "paused": paused})
        elif p == "/api/wizard/estimate":
            self._json(wiz.estimate_wizard_plan(body))
        elif p == "/api/wizard/start":
            ok, msg = wiz.WIZARD.start(body.get("req") or {}, resume=bool(body.get("resume", False)))
            self._json({"ok": ok, "error": "" if ok else msg})
        elif p == "/api/wizard/cancel":
            wiz.WIZARD.cancel()
            self._json({"ok": True})
        elif p == "/api/benchmarks/run-test":
            if is_router_busy():
                self._json({"ok": False, "error": "Active router slot is currently busy — stop or wait for it to finish before benchmarking."})
            else:
                mid = str(body.get("model_id", ""))
                ctx_v = int(body.get("ctx", 131072))
                eng = str(body.get("engine", "betelgeuse"))
                mode = str(body.get("mode", "quick"))
                plan_req = body.get("plan_req") or {"model_id": mid, "ctx": ctx_v, "engine": eng, "vision_mode": "auto", "parallel": 1, "layer_major": True, "moe_cache": True, "mtp": True}
                plan_obj = resolve_plan(plan_req) if mode == "quick" else None
                ok, msg = wiz.BENCH.start(mid, ctx_v, engine=eng, mode=mode, plan_override=plan_obj)
                self._json({"ok": ok, "error": "" if ok else msg, "message": msg if ok else ""})
        elif p == "/api/benchmarks/cancel":
            wiz.BENCH.cancel()
            self._json({"ok": True})
        elif p == "/api/benchmarks/fetch-hf":
            self._json(wiz.fetch_hf_metrics())
        elif p == "/api/autostart":
            ok, msg = wiz.install_autostart_unit(UI_PORT, TAP_PORT)
            self._json({"ok": ok, "message": msg if ok else "", "error": "" if ok else msg})
        else:
            self.send_error(404)


def main():
    global UI_PORT, TAP_PORT, ALLOW_REMOTE
    ap = argparse.ArgumentParser(description="Universal Auto-Adaptive LLM MoE Control Panel & Live Tap Proxy")
    ap.add_argument("--ui-port", type=int, default=UI_PORT)
    ap.add_argument("--tap-port", type=int, default=TAP_PORT)
    ap.add_argument("--allow-remote", action="store_true", help="Allow non-loopback Host headers (use only behind trusted VPN/TLS)")
    ap.add_argument("--start-frozen", action="store_true", help="Start with :18088 Tap Proxy frozen so clients cannot auto-wake the router")
    args = ap.parse_args()
    UI_PORT, TAP_PORT, ALLOW_REMOTE = args.ui_port, args.tap_port, args.allow_remote
    if args.start_frozen:
        TAP.set_frozen(True)
    if ROUTER_HOST not in ("127.0.0.1", "localhost", "::1") and not ALLOW_REMOTE:
        sys.exit(f"REFUSING to bind non-loopback host '{ROUTER_HOST}' without --allow-remote (security protection).")

    signal.signal(signal.SIGINT, lambda *_: (ROUTER.stop() if not use_systemd() else None, sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda *_: (ROUTER.stop() if not use_systemd() else None, sys.exit(0)))

    try:
        tap_srv = ReuseHTTPServer((ROUTER_HOST, TAP_PORT), TapProxyHandler)
        threading.Thread(target=tap_srv.serve_forever, daemon=True).start()
        print(f"Live Tap Proxy (thoughts/images/tools): http://{ROUTER_HOST}:{TAP_PORT}/v1 -> {ROUTER_URL}/v1", flush=True)
    except OSError as ex:
        print(f"WARNING: Tap Proxy port :{TAP_PORT} unavailable ({ex}); UI will still start.", flush=True)

    srv = ReuseHTTPServer((ROUTER_HOST, UI_PORT), Handler)
    print(f"Universal LLM MoE Control Panel: http://{ROUTER_HOST}:{UI_PORT} (mode={ROUTER.service_info()['mode']})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
