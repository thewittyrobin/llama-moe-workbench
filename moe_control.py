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
import datetime
import http.client
import json
import math
import os
import re
import shutil
import signal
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

ROOT_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = ROOT_DIR / "snapshots"
TUNED_PATH = ROOT_DIR / "tuned_tiers.json"
STATE_PATH = ROOT_DIR / "control_state.json"

CFG = hw.load_config()
INI_PATH = Path(hw.expand(CFG["ini_path"]))
SERVICE_NAME = CFG["service_name"]
SERVICE_PATH = Path.home() / ".config/systemd/user" / SERVICE_NAME
ROUTER_HOST = CFG.get("router_host", "127.0.0.1")
ROUTER_PORT = int(CFG.get("router_port", 18081))
ROUTER_URL = f"http://{ROUTER_HOST}:{ROUTER_PORT}"
UI_PORT = int(CFG.get("ui_port", 8788))
TAP_PORT = int(CFG.get("tap_port", 18088))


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
            cmd = [
                plan["binary"], "--models-preset", str(INI_PATH),
                "--models-max", "1", "--host", ROUTER_HOST,
                "--port", str(ROUTER_PORT), "--no-webui",
            ]
            if shutil.which("nice"):
                cmd = ["nice", "-n", "10"] + cmd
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
            "ERROR", " E ", " W ", "layer-major", "prefill phase")
    return [ln for ln in raw.splitlines() if any(k in ln for k in keep)][-50:]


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

    if TUNED_PATH.exists():
        try:
            win = json.loads(TUNED_PATH.read_text(encoding="utf-8")).get(f"{model_id}:{ctx}", {}).get("config")
            if win:
                ncmoe = int(win.get("ncmoe", ncmoe))
                cache = int(win.get("cache", cache)) if (req.get("moe_cache", True) and caps["moe_cache"]) else 0
                pub = int(win.get("pub", pub)) if caps["prefill_ubatch"] else 0
                kv_k = win.get("kv", kv_k)
                kv_v = win.get("kv_v", kv_v)
                kv_host = int(win.get("kv_host_mib", kv_host))
                load_mode = win.get("load_mode", load_mode)
                mmproj_dev_win = win.get("mmproj_dev")
                if win.get("split_parts"):
                    split_parts = win["split_parts"]
                if use_mtp and pub > batch:
                    batch = pub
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
        elif mmproj_dev_win:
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

    cuda_env = topos["multi_best_first"]["cuda_env"] if (mmproj_dev == "CUDA1" and "multi_best_first" in topos) else topo["cuda_env"]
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


def write_plan_files(plan):
    if plan["mtp"] and plan["pub"] > plan["batch"]:
        plan["batch"] = plan["pub"]
    ot_expr, entropy_ot = hw.build_override_tensor(plan["ncmoe"], plan["model"], plan.get("high_entropy_layers"))
    plan["override_tensor"] = ot_expr
    plan["entropy_ot"] = entropy_ot

    if use_systemd():
        env_lines = ""
        if plan["cuda_visible_devices"]:
            env_lines += f'Environment="CUDA_VISIBLE_DEVICES={plan["cuda_visible_devices"]}"\n'
        if plan["layer_major"] and plan["caps"]["is_betelgeuse"]:
            env_lines += 'Environment="BEL_LAYER_MAJOR=1"\n'
        SERVICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        SERVICE_PATH.write_text(
            "[Unit]\nDescription=LLM MoE Router (Managed by llama-moe-workbench)\nAfter=network-online.target\n\n"
            "[Service]\nType=simple\n"
            f"{env_lines}"
            f"ExecStart={plan['binary']} --models-preset {INI_PATH} --models-max 1 --host {ROUTER_HOST} --port {ROUTER_PORT} --no-webui\n"
            "Nice=10\nRestart=always\nRestartSec=3\n\n"
            "[Install]\nWantedBy=default.target\n",
            encoding="utf-8",
        )

    INI_PATH.parent.mkdir(parents=True, exist_ok=True)
    threads = max(2, int(plan.get("threads", hw.recommended_threads(False))))
    gsec = [
        "version = 1", "", "[*]",
        "n-gpu-layers = 999", "main-gpu = 0", "flash-attn = on",
        f"threads = {threads}", f"threads-batch = {threads}",
        f"parallel = {plan['parallel']}", "jinja = true",
        f"sleep-idle-seconds = {plan['idle_seconds']}",
    ]
    if plan["kv_unified"] and plan["parallel"] > 1:
        gsec.append("kv-unified = true")
        if plan["caps"]["no_cache_idle_slots"]:
            gsec.extend(["no-cache-idle-slots = true", "cache-ram = 0"])
        if plan["kv_per_slot"] > 0 and plan["caps"]["kv_unified_per_slot"]:
            gsec.append(f"kv-unified-per-slot = {plan['kv_per_slot']}")

    sec = gsec + [
        "", f"[{plan['model_id']}]",
        f"model = {plan['model']}",
        f"ctx-size = {plan['ctx']}",
        f"cache-type-k = {plan['kv']}",
        f"cache-type-v = {plan['kv_v']}",
        f"batch-size = {plan['batch']}",
        f"ubatch-size = {plan['ubatch']}",
        f"override-tensor = {plan['override_tensor']}",
        "temp = 1.0", "top-p = 0.95", "top-k = 20", "min-p = 0.0",
    ]
    if plan["caps"]["load_mode"] and plan["load_mode"]:
        sec.append(f"load-mode = {plan['load_mode']}")
    if plan["caps"]["lazy_mode"]:
        sec.append("lazy-mode = on")
    if plan["split_parts"]:
        sec.extend(["split-mode = layer", "tensor-split = " + ",".join(f"{x:.2f}" for x in plan["split_parts"])])
    elif plan["mmproj_dev"] == "CUDA1":
        sec.extend(["split-mode = layer", "tensor-split = 19.00,0.01"])
    else:
        sec.append("split-mode = none")
    if plan["lora"]:
        sec.append(f"lora = {plan['lora']}")
    if plan["ncmoe"] > 0 and not plan["entropy_ot"]:
        sec.append(f"n-cpu-moe = {plan['ncmoe']}")
    if plan["cache_mib"] > 0 and plan["caps"]["moe_cache"]:
        sec.extend([f"moe-cache-mib = {plan['cache_mib']}", "moe-cache-cpu-share = 0.00"])
    if plan["pub"] > 0 and plan["caps"]["prefill_ubatch"]:
        sec.extend(["prefill-min-tokens = 4096", f"prefill-ubatch = {plan['pub']}"])
    if plan["kv_host_mib"] > 0 and plan["caps"]["kv_host"]:
        sec.extend([f"kv-host-mib = {plan['kv_host_mib']}", "kv-hot-mib = 96", "cache-ram = 0"])
        if plan["caps"]["fit"]:
            sec.append("fit = off")
    if plan["mtp"]:
        sec.extend(["spec-type = draft-mtp", "spec-draft-n-max = 2"])
        if plan["caps"]["spec_probabilistic"]:
            sec.extend(["spec-draft-sampling = probabilistic", "spec-draft-p-min = 0"])
        if plan["caps"]["draft_kv_types"]:
            sec.extend(["cache-type-k-draft = q4_0", "cache-type-v-draft = q4_0"])
    if plan["mmproj"]:
        sec.append(f"mmproj = {plan['mmproj']}")
        if plan["mmproj_dev"] and plan["mmproj_dev"].startswith("CUDA"):
            sec.append("mmproj-offload = true")
            if plan["caps"]["mmproj_device"]:
                sec.append(f"mmproj-device = {plan['mmproj_dev']}")
        else:
            sec.append("no-mmproj-offload = true")
        if plan["image_max_tokens"] > 0 and plan["caps"]["image_max_tokens"]:
            sec.append(f"image-max-tokens = {plan['image_max_tokens']}")

    INI_PATH.write_text("\n".join(sec) + "\n", encoding="utf-8")


class ControlWorker:
    """Live host-VRAM probing + 8-attempt multi-knob self-healing apply worker."""

    def __init__(self):
        self.lock = threading.Lock()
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

    def _escalate_vram(self, plan, reason):
        if plan["pub"] > 512 and plan["ctx"] >= 131072:
            old = plan["pub"]
            plan["pub"] = 512
            if plan["batch"] > 512:
                plan["batch"] = 512
            self.log(f"{reason}: trimming prefill-ubatch {old}->512.")
            return True
        if plan["ncmoe"] < 34:
            old = plan["ncmoe"]
            plan["ncmoe"] = min(34, old + 2)
            self.log(f"{reason}: bumping MoE CPU offload ncmoe {old}->{plan['ncmoe']}.")
            return True
        if plan["cache_mib"] > 0:
            old = plan["cache_mib"]
            plan["cache_mib"] = 1024 if old > 1024 else 0
            self.log(f"{reason}: trimming moe-cache-mib {old}->{plan['cache_mib']}M.")
            return True
        if plan["pub"] > 256:
            old = plan["pub"]
            plan["pub"] = 256
            if plan["batch"] > 256:
                plan["batch"] = 256
            self.log(f"{reason}: trimming prefill-ubatch {old}->256.")
            return True
        if plan.get("mmproj_dev", "").startswith("CUDA"):
            old = plan["mmproj_dev"]
            plan["mmproj_dev"] = "CPU"
            self.log(f"{reason}: falling back mmproj {old}->CPU.")
            return True
        return False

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
                        if f_prim < min_free_prim and attempt < 8:
                            if len(order) == 2 and live.get(order[1], 0) >= min_free_sec + 350 and plan["split_parts"]:
                                sp = plan["split_parts"]
                                plan["split_parts"] = [round(max(2.0, sp[0] - 0.5), 2), round(sp[1] + 0.5, 2)]
                                self.log(f"Primary GPU free ({f_prim} MiB) < {min_free_prim} MiB floor; shifting split -> {plan['split_parts']}.")
                                continue
                            if self._escalate_vram(plan, f"Primary GPU free ({f_prim} MiB) < {min_free_prim} MiB floor"):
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
                    if (m or m2) and len(order) == 2 and len(plan["split_parts"]) == 2:
                        dev = int(m.group(2)) if m else int(m2.group(1))
                        mib = float(m.group(1)) if m else 384.0
                        step = max(0.4, min(1.4, (mib / 1024.0) * 0.7))
                        sp = plan["split_parts"]
                        if dev == 0 and sp[0] > 4.0:
                            plan["split_parts"] = [round(sp[0] - step, 2), round(sp[1] + step, 2)]
                            self.log(f"CUDA0 OOM ({mib:.0f} MiB): shifting split -> {plan['split_parts']}.")
                            continue
                        if dev == 1 and sp[1] > 2.0:
                            plan["split_parts"] = [round(sp[0] + step, 2), round(sp[1] - step, 2)]
                            self.log(f"CUDA1 OOM ({mib:.0f} MiB): shifting split -> {plan['split_parts']}.")
                            continue
                    if self._escalate_vram(plan, "Detected compute buffer / GPU OOM"):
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
    def __init__(self, max_traces=30, max_images=80):
        self.lock = threading.Lock()
        self.traces = deque(maxlen=max_traces)
        self.by_id = {}
        self.images = {}
        self.img_order = deque(maxlen=max_images)
        self.seq = 0
        self.active_count = 0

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

    def start_trace(self, path, req_obj):
        with self.lock:
            self.seq += 1
            tid = self.seq
            self.active_count += 1
        msgs = req_obj.get("messages") or []
        parsed, images_meta = [], []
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
            if len(joined) > 6000:
                joined = joined[:3000] + "\n... [truncated] ...\n" + joined[-2500:]
            parsed.append({"role": role, "text": joined})

        rec = {
            "id": tid, "path": path, "started_at": datetime.datetime.now().strftime("%H:%M:%S"),
            "t0": time.monotonic(), "ttft_s": None, "elapsed_s": 0.0, "status": "prefill",
            "model": req_obj.get("model", ""), "stream": bool(req_obj.get("stream", False)),
            "n_tools": len(req_obj.get("tools") or []), "n_messages": len(msgs),
            "images": images_meta, "messages_tail": parsed[-6:],
            "reasoning": "", "content": "", "tool_calls": {}, "timings": {}, "error": "",
        }
        with self.lock:
            if len(self.traces) == self.traces.maxlen:
                self.by_id.pop(self.traces[0]["id"], None)
            self.traces.append(rec)
            self.by_id[tid] = rec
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
                if r["status"] in ("prefill", "thinking", "answering", "tool_call"):
                    c["elapsed_s"] = round(time.monotonic() - r["t0"], 2)
                c.pop("t0", None)
                c.pop("_in_think", None)
                c["tool_calls"] = [v for _, v in sorted(r["tool_calls"].items())]
                out.append(c)
            return {"tap_url": f"http://{ROUTER_HOST}:{TAP_PORT}/v1", "active_count": self.active_count, "traces": out}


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

    def _forward(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        is_chat = self.command == "POST" and ("/chat/completions" in self.path or "/completions" in self.path)
        tid, client_stream, upgraded, orig_model, send_body = None, False, False, "", body
        if is_chat and body:
            try:
                req_obj = json.loads(body.decode("utf-8"))
                client_stream = bool(req_obj.get("stream", False))
                orig_model = req_obj.get("model", "")
                tid = TAP.start_trace(self.path, req_obj)
                if (not client_stream) and ("/chat/completions" in self.path) and req_obj.get("n", 1) == 1:
                    up = dict(req_obj); up["stream"] = True
                    send_body = json.dumps(up).encode("utf-8")
                    upgraded = True
            except Exception:
                pass
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP and k.lower() != "accept-encoding"}
        hdrs["Accept-Encoding"] = "identity"
        hdrs["Connection"] = "close"
        if send_body:
            hdrs["Content-Length"] = str(len(send_body))

        conn = None
        try:
            conn = http.client.HTTPConnection(ROUTER_HOST, ROUTER_PORT, timeout=600)
            conn.request(self.command, self.path, body=send_body if send_body else None, headers=hdrs)
            resp = conn.getresponse()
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
                try: conn.close()
                except Exception: pass

    def do_GET(self): self._forward()
    def do_POST(self): self._forward()
    def do_DELETE(self): self._forward()
    def do_OPTIONS(self): self._forward()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>llama-moe-workbench — Auto-Adaptive Control System</title>
<style>
  :root{--bg:#0f1117;--card:#171a23;--c2:#1e2230;--b:#2a3042;--t:#e6e9f2;--m:#939db8;--a:#5b8cff;--g:#38c172;--am:#f5b942;--r:#ef5350;--pane-h:320px}
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--t);font-size:14px}
  header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;padding:13px 20px;background:var(--card);border-bottom:1px solid var(--b)}
  h1{margin:0;font-size:17px}
  .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;background:var(--c2);border:1px solid var(--b)}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--m)} .dot.green{background:var(--g)} .dot.amber{background:var(--am)} .dot.red{background:var(--r)}
  .gpu-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;padding:14px 20px 0}
  .mon-wrap{padding:14px 20px 0}
  .mon-wrap.expanded{position:fixed;inset:0;z-index:9999;padding:12px;background:rgba(9,11,16,.97);overflow-y:auto}
  .mon-wrap.expanded>.card{min-height:calc(100vh - 24px);display:flex;flex-direction:column}
  .main{display:grid;grid-template-columns:445px 1fr;gap:14px;padding:14px 20px 24px} @media(max-width:1020px){.main{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--b);border-radius:10px;padding:14px}
  .card h2{margin:0 0 10px;font-size:12px;text-transform:uppercase;letter-spacing:.7px;color:var(--m)}
  .bar-bg{width:100%;height:9px;background:#0c0e14;border-radius:6px;overflow:hidden;margin:4px 0 7px}
  .bar-fill{height:100%;background:var(--g);transition:width .3s} .bar-fill.amber{background:var(--am)} .bar-fill.red{background:var(--r)}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px} .field{margin-bottom:10px}
  label{display:block;font-weight:600;font-size:12px;margin-bottom:4px;color:#cfd6ea}
  .hint{font-size:11px;color:var(--m);margin-top:3px;line-height:1.35}
  select,input[type=text]{width:100%;padding:8px 10px;border-radius:6px;border:1px solid var(--b);background:#0d1018;color:var(--t);font-size:13px}
  .ctx-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
  .ctx-btn{padding:8px 6px;border-radius:7px;border:1px solid var(--b);background:var(--c2);color:var(--t);font-weight:700;cursor:pointer}
  .ctx-btn.active,.sz-btn.active,button.primary{background:var(--a);border-color:var(--a);color:#fff}
  .toggle-row{display:flex;align-items:center;justify-content:space-between;padding:7px 10px;border-radius:7px;background:var(--c2);border:1px solid var(--b);margin-bottom:7px}
  .toggle-row label{margin:0;font-size:13px;cursor:pointer}
  button{cursor:pointer;border:1px solid var(--b);background:var(--c2);color:var(--t);padding:7px 11px;border-radius:7px;font-size:12px;font-weight:600}
  button:hover{border-color:var(--a)} button.green{background:#1e6b43;border-color:var(--g);color:#fff} button.danger{background:#6b2222;border-color:var(--r);color:#fff}
  button:disabled{opacity:.45;cursor:not-allowed}
  .flex-between{display:flex;justify-content:space-between;align-items:center;gap:8px}
  .plan-box,.log-box{background:#090b10;border:1px solid var(--b);border-radius:8px;padding:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;white-space:pre-wrap;line-height:1.45}
  .plan-box{color:#b9d1ff} .log-box{color:#c7d2ea;height:260px;overflow-y:auto}
  .turn-bar{display:flex;gap:6px;overflow-x:auto;padding:4px 0 8px;margin-bottom:6px;border-bottom:1px solid var(--b)}
  .turn-pill{display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;font-size:11.5px;font-family:ui-monospace,monospace;background:var(--c2);border:1px solid var(--b);color:var(--m);cursor:pointer;white-space:nowrap}
  .turn-pill.active{background:#1e2b4a;border-color:var(--a);color:#fff}
  .tdot{width:7px;height:7px;border-radius:50%;background:var(--m)} .tdot.live{background:var(--am)} .tdot.think{background:#5b8cff} .tdot.ok{background:var(--g)} .tdot.err{background:var(--r)}
  .badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;text-transform:uppercase}
  .badge.prefill{background:#3b3114;color:var(--am)} .badge.thinking{background:#1e2854;color:#8cb4ff} .badge.answering,.badge.tool_call{background:#153c2c;color:var(--g)} .badge.done{background:var(--c2);color:var(--m)} .badge.cancelled,.badge.error{background:#461919;color:#ff8a8a}
  .trace-item{background:#0c0f17;border:1px solid var(--b);border-radius:8px;padding:10px}
  .trace-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px} @media(max-width:900px){.trace-grid{grid-template-columns:1fr}}
  .trace-pane{background:#080a0f;border:1px solid #202636;border-radius:6px;padding:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;height:var(--pane-h);min-height:120px;max-height:85vh;resize:vertical;overflow-y:auto;white-space:pre-wrap;word-break:break-word;line-height:1.5}
  .trace-pane.think{color:#9fc0ff;border-color:#2c4070} .trace-pane.ans{color:#b8f2cf;border-color:#214e3a}
  .shot-strip{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px} .shot-thumb{max-height:140px;border-radius:6px;border:1px solid var(--b);background:#000}
  .slot-pill{display:inline-flex;align-items:center;gap:8px;padding:5px 11px;border-radius:7px;background:var(--c2);border:1px solid var(--b);font-family:ui-monospace,monospace;font-size:12px}
</style></head>
<body>
<header>
  <h1>llama-moe-workbench <span style="font-weight:400;color:var(--m);font-size:13px">— Auto-Adaptive Control System &amp; Live Monitor</span></h1>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
    <span class="pill"><span class="dot" id="dot-svc"></span><span id="txt-svc">Router: ...</span></span>
    <span class="pill"><span class="dot" id="dot-model"></span><span id="txt-model">Loaded: ...</span></span>
    <span class="pill" id="pill-env">Mode: ...</span>
    <span class="pill" id="pill-ram">RAM/Swap: ...</span>
  </div>
</header>

<section class="gpu-grid" id="gpu-grid">
  <div class="card"><h2>Router Controls</h2>
    <div style="display:flex;flex-wrap:wrap;gap:7px">
      <button class="green" onclick="svcAction('start')">▶ Start</button>
      <button onclick="svcAction('restart')">↻ Restart</button>
      <button class="danger" onclick="svcAction('stop')">■ Stop</button>
      <button onclick="rollback()">↩ Rollback Last Good</button>
    </div>
    <div class="hint" id="active-bin" style="margin-top:8px">Binary: ...</div>
  </div>
</section>

<section class="mon-wrap" id="mon-section">
  <div class="card">
    <div class="flex-between" style="flex-wrap:wrap;gap:8px">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <h2 style="margin:0">Live Request, Thinking &amp; Screenshot Monitor</h2>
        <span class="slot-pill" id="slot-pill">Slots: checking...</span>
        <span class="pill" style="font-family:ui-monospace,monospace">Tap Proxy: <strong id="tap-url" style="color:var(--a)">...</strong></span>
      </div>
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center">
        <button class="sz-btn" data-sz="200px" onclick="setPaneSize('200px')">S</button>
        <button class="sz-btn active" data-sz="360px" onclick="setPaneSize('360px')">M</button>
        <button class="sz-btn" data-sz="600px" onclick="setPaneSize('600px')">L</button>
        <button id="btn-expand" onclick="toggleExpand()">⛶ Expand</button>
        <button onclick="copyTap()">Copy Tap URL</button>
        <button onclick="clearTraces()">Clear</button>
      </div>
    </div>
    <div class="hint" style="margin:6px 0 8px">
      Point Open WebUI / Cline / OpenCode / OpenSky at the Tap Proxy URL (plain <code>http://</code>) to watch live screenshots, streaming <code>reasoning_content</code> / <code>&lt;think&gt;</code>, replies, and tool calls — even for <code>stream:false</code> clients.
      <label style="display:inline;margin-left:8px;font-weight:600;cursor:pointer"><input type="checkbox" id="c-autofollow" checked style="width:auto;vertical-align:middle"/> Auto-follow newest</label>
    </div>
    <div class="turn-bar" id="turn-bar"><span class="hint">No turns yet...</span></div>
    <div id="single-view"><div class="hint" style="padding:8px 0">Waiting for requests on Tap Proxy...</div></div>
    <details style="margin-top:8px"><summary style="cursor:pointer;font-size:12px;color:var(--m);font-weight:600">Live Router Timing &amp; Slot Events</summary><div class="trace-pane" id="events-box" style="margin-top:6px;height:140px;color:#d6dce8"></div></details>
  </div>
</section>

<div class="main">
  <div class="card">
    <h2>1. Model &amp; Context Window</h2>
    <div class="field"><select id="c-model"></select></div>
    <div id="custom-wrap" style="display:none">
      <div class="field"><label>Model ID</label><input type="text" id="c-custom-id" value="custom-moe"/></div>
      <div class="field"><label>GGUF Path</label><input type="text" id="c-custom-model" placeholder="/path/to/model.gguf"/></div>
      <div class="field"><label>LoRA Path (optional)</label><input type="text" id="c-custom-lora" placeholder="optional"/></div>
      <div class="field"><label>mmproj GGUF (optional)</label><input type="text" id="c-custom-mmproj" placeholder="optional"/></div>
    </div>
    <div class="ctx-grid" style="margin-bottom:10px">
      <button class="ctx-btn" data-ctx="32768">32K</button><button class="ctx-btn" data-ctx="65536">64K</button>
      <button class="ctx-btn active" data-ctx="131072">128K</button><button class="ctx-btn" data-ctx="262144">256K</button>
      <button class="ctx-btn" data-ctx="524288">512K</button><button class="ctx-btn" data-ctx="1048576">1M</button>
    </div>

    <h2>2. Multi-Slot KV &amp; Hardware Options</h2>
    <div class="row">
      <div><label>Engine</label><select id="c-engine"><option value="betelgeuse">Auto — Betelgeuse (bel-server)</option><option value="stock">Fallback — Stock llama-server</option></select></div>
      <div><label>Vision Offload</label><select id="c-vision"><option value="auto">Auto GPU (most free VRAM)</option><option value="CUDA1">Force CUDA1 (secondary)</option><option value="CUDA0">Force CUDA0 (primary)</option><option value="cpu">Force CPU (0 VRAM)</option><option value="off">Off</option></select></div>
    </div>
    <div class="row">
      <div><label>KV Cache Slots (<code>--parallel</code>)</label><select id="c-parallel"><option value="1" selected>1 Slot (max cold pp)</option><option value="2">2 Slots (dual-app hot KV)</option><option value="3">3 Slots</option><option value="4">4 Slots</option><option value="5">5 Slots</option><option value="8">8 Slots</option></select></div>
      <div><label>Per-Slot Cap</label><select id="c-kv-cap"><option value="0" selected>Dynamic (recommended)</option><option value="32768">32K max/slot</option><option value="65536">64K max/slot</option><option value="131072">128K max/slot</option></select></div>
    </div>
    <div class="toggle-row"><label for="c-kvu">Unified Shared KV Pool (<code>--kv-unified --no-cache-idle-slots</code>)</label><input type="checkbox" id="c-kvu" checked/></div>
    <div class="toggle-row"><label for="c-lm">Layer-Major Prefill (<code>BEL_LAYER_MAJOR=1</code> on Betelgeuse)</label><input type="checkbox" id="c-lm" checked/></div>
    <div class="toggle-row"><label for="c-cache">GPU MoE Expert Cache (<code>--moe-cache-mib</code>)</label><input type="checkbox" id="c-cache" checked/></div>
    <div class="toggle-row"><label for="c-mtp">Speculative MTP (probabilistic, 32K–256K)</label><input type="checkbox" id="c-mtp" checked/></div>
    <div class="toggle-row"><label for="c-verify">Auto-detect live VRAM &amp; self-heal OOM until model loads</label><input type="checkbox" id="c-verify" checked/></div>
    <div class="toggle-row"><label for="c-force">Force interrupt if a slot is busy</label><input type="checkbox" id="c-force"/></div>
    <button class="primary" id="btn-apply" style="width:100%;padding:11px;margin-top:8px" onclick="applyConfig()">⚡ Auto-Detect, Tune &amp; Activate Router</button>
  </div>

  <div style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <div class="flex-between"><h2 style="margin:0">Automated Plan Preview</h2><span id="phase-txt" style="font-size:12px;color:var(--am)">Idle</span></div>
      <div class="plan-box" id="plan-box" style="margin-top:8px">Loading...</div>
    </div>
    <div class="card">
      <div class="flex-between"><h2 style="margin:0">Auto-Tune Log &amp; Router Logs</h2><div><button onclick="setLogMode('apply')">Auto-Tune</button> <button onclick="setLogMode('router')">Router Logs</button></div></div>
      <div class="log-box" id="log-box" style="margin-top:8px"></div>
    </div>
  </div>
</div>

<script>
let selectedCtx = 131072, logMode = 'apply', selectedTid = null, lastNewestTid = null, tapUrl = '', monTimer = null;
const api = async (p, o={}) => (await fetch(p, o)).json();
const esc = s => String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

function setPaneSize(h){ document.documentElement.style.setProperty('--pane-h',h); try{localStorage.setItem('wb_pane_h',h);}catch(e){} document.querySelectorAll('.sz-btn').forEach(b=>b.classList.toggle('active',b.dataset.sz===h)); document.querySelectorAll('#single-view .trace-pane[data-main="1"]').forEach(el=>el.style.height=''); }
function toggleExpand(f){ const s=document.getElementById('mon-section'), b=document.getElementById('btn-expand'); const ex=typeof f==='boolean'?f:!s.classList.contains('expanded'); s.classList.toggle('expanded',ex); b.textContent=ex?'🗗 Contract':'⛶ Expand'; document.body.style.overflow=ex?'hidden':''; }
document.addEventListener('keydown', e => { if(e.key==='Escape' && document.getElementById('mon-section').classList.contains('expanded')) toggleExpand(false); });
try{ const sh=localStorage.getItem('wb_pane_h'); if(sh) setPaneSize(sh); }catch(e){}
function copyTap(){ if(tapUrl) navigator.clipboard?.writeText(tapUrl); }
async function clearTraces(){ await fetch('/api/traces/clear',{method:'POST'}); pollMonitor(); }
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

function renderTraces(data){
  window._lastMon = data;
  tapUrl = data.tap_url || '';
  document.getElementById('tap-url').textContent = tapUrl;
  const bar = document.getElementById('turn-bar'), view = document.getElementById('single-view');
  const traces = data.traces || [];
  if(!traces.length){
    selectedTid=null; lastNewestTid=null;
    bar.innerHTML = '<span class="hint">No turns yet on Tap Proxy</span>';
    if(!view.dataset.empty){ view.dataset.empty='1'; view.innerHTML=`<div class="hint" style="padding:8px 0">Waiting for requests on <code>${esc(tapUrl)}</code>...</div>`; }
    return;
  }
  const newest = traces[0], af = document.getElementById('c-autofollow');
  if(lastNewestTid !== newest.id){ lastNewestTid = newest.id; if(!af || af.checked || selectedTid===null) selectedTid=newest.id; }
  if(!traces.some(t=>t.id===selectedTid)) selectedTid=newest.id;
  bar.innerHTML = traces.map(t => {
    const act = t.id===selectedTid ? ' active' : '';
    const dc = t.status==='thinking'?'think':(t.status==='prefill'||t.status==='answering'||t.status==='tool_call')?'live':(t.status==='error'||t.status==='cancelled')?'err':'ok';
    return `<button class="turn-pill${act}" onclick="selectTurn(${t.id})"><span class="tdot ${dc}"></span>#${t.id} ${t.elapsed_s}s${(t.images||[]).length?' · '+t.images.length+'🖼':''}</button>`;
  }).join('');

  const t = traces.find(x=>x.id===selectedTid) || newest;
  if(view.dataset.empty){ delete view.dataset.empty; view.innerHTML=''; }
  let el = view.querySelector('.trace-item');
  if(!el){
    el = document.createElement('div'); el.className='trace-item';
    el.innerHTML = `<div class="flex-between" style="flex-wrap:wrap;gap:6px"><div><strong data-r="title"></strong> <span class="badge" data-r="badge"></span> <span style="color:var(--m);font-size:12px" data-r="meta"></span></div><div style="font-family:ui-monospace,monospace;font-size:11.5px;color:var(--m)" data-r="stats"></div></div><div style="color:var(--r);font-size:12px;margin-top:4px;display:none" data-r="err"></div><div class="shot-strip" data-r="imgs" style="display:none"></div><div class="trace-grid"><div><div style="font-size:11px;color:#8cb4ff;font-weight:700;margin-bottom:3px">THINKING (reasoning_content / &lt;think&gt;)</div><div class="trace-pane think" data-r="think" data-main="1"></div></div><div><div style="font-size:11px;color:var(--g);font-weight:700;margin-bottom:3px">REPLY &amp; TOOL CALLS</div><div class="trace-pane ans" data-r="ans" data-main="1"></div></div></div><details style="margin-top:6px"><summary style="cursor:pointer;font-size:11px;color:var(--m)" data-r="psum"></summary><div class="trace-pane" style="margin-top:4px;height:140px" data-r="prompt"></div></details>`;
    view.appendChild(el);
  }
  const tcs = (t.tool_calls||[]).map(tc=>`${tc.name||'tool'}(${tc.arguments||''})`).join('\n');
  const ansText = [t.content, tcs?'\n[TOOL CALLS]\n'+tcs:''].filter(Boolean).join('\n') || (t.status==='thinking'?'(thinking...)':'(waiting...)');
  const thinkText = t.reasoning || (t.status==='prefill'?'(encoding prompt / image...)':'(no reasoning emitted)');
  const tm = t.timings||{};
  const stats = [`${t.elapsed_s}s`, t.ttft_s!=null?`TTFT ${t.ttft_s}s`:'', tm.prompt_per_second?`PP ${tm.prompt_per_second.toFixed(1)} t/s`:'', tm.predicted_per_second?`TG ${tm.predicted_per_second.toFixed(1)} t/s`:'', t.n_tools?`${t.n_tools} tools`:'', (t.images||[]).length?`${t.images.length} img`:''].filter(Boolean).join(' · ');
  el.querySelector('[data-r="title"]').textContent = `#${t.id}`;
  const bd = el.querySelector('[data-r="badge"]'); bd.className='badge '+t.status; bd.textContent=t.status;
  el.querySelector('[data-r="meta"]').textContent = `${t.started_at} · ${t.model}`;
  el.querySelector('[data-r="stats"]').textContent = stats;
  const er = el.querySelector('[data-r="err"]'); er.style.display=t.error?'block':'none'; er.textContent=t.error||'';
  const ik = `${t.id}:`+(t.images||[]).map(i=>i.url).join('|');
  const ie = el.querySelector('[data-r="imgs"]');
  if(ie.dataset.ik !== ik){
    ie.dataset.ik = ik;
    const ims = (t.images||[]).filter(i=>i.url);
    ie.style.display = ims.length?'flex':'none';
    ie.innerHTML = ims.map(i=>`<a href="${esc(i.url)}" target="_blank"><img class="shot-thumb" src="${esc(i.url)}"/></a>`).join('');
  }
  updatePaneText(el.querySelector('[data-r="think"]'), thinkText);
  updatePaneText(el.querySelector('[data-r="ans"]'), ansText);
  el.querySelector('[data-r="psum"]').textContent = `Incoming prompt tail (${t.n_messages} msgs)`;
  updatePaneText(el.querySelector('[data-r="prompt"]'), (t.messages_tail||[]).map(m=>`[${m.role}] ${m.text}`).join('\n---\n'));
}

function renderGpuCards(gpus){
  const grid = document.getElementById('gpu-grid');
  grid.querySelectorAll('.gpu-dyn').forEach(e=>e.remove());
  const ctrlCard = grid.lastElementChild;
  (gpus||[]).forEach(g => {
    const pct = g.total_mib ? Math.round((g.used_mib/g.total_mib)*100) : 0;
    const cls = g.free_mib < 256 ? 'red' : (pct > 85 ? 'amber' : '');
    const div = document.createElement('div');
    div.className = 'card gpu-dyn';
    div.innerHTML = `<div class="flex-between"><h2 style="margin:0">GPU ${g.index} (${esc(g.name)})</h2><span style="font-size:12px;color:var(--m)">${g.temp_c}°C · PCIe Gen${g.pcie_gen_max}x${g.pcie_width_cur}</span></div><div style="font-size:12px;margin-top:6px">VRAM: ${g.used_mib} / ${g.total_mib} MiB (${g.free_mib} MiB free)</div><div class="bar-bg"><div class="bar-fill ${cls}" style="width:${pct}%"></div></div><div style="font-size:12px">Util: ${g.util_pct}%</div>`;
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
    document.getElementById('dot-model').className = 'dot '+(ld.length?'green':'');
    document.getElementById('txt-model').textContent = ld.length?`Loaded: ${ld.join(', ')}`:'Loaded: idle';
    document.getElementById('pill-env').textContent = `${s.service_info.mode} · CUDA=${s.service_info.cuda_visible_devices}`;
    if(s.mem) document.getElementById('pill-ram').textContent = `RAM Free: ${(s.mem.mem_avail_mb/1024).toFixed(1)}G · Swap: ${(s.mem.swap_used_mb/1024).toFixed(1)}G`;
    document.getElementById('active-bin').textContent = `Binary: ${s.service_info.binary || '(set in config.local.json)'}`;
    renderGpuCards(s.gpus);
    document.getElementById('btn-apply').disabled = s.worker.busy;
    document.getElementById('phase-txt').textContent = s.worker.phase;
    const lb = document.getElementById('log-box');
    updatePaneText(lb, logMode==='router'?(s.router_logs||''):(s.worker.logs||[]).join('\n'));
  }catch(e){}
}

async function pollMonitor(){
  let busy = false;
  try{
    const m = await api('/api/traces');
    renderTraces(m);
    const sp = document.getElementById('slot-pill'), slots = m.slots||[], ci = m.child||{};
    if(slots.length){
      const ap = slots.some(s=>s.is_processing);
      if(ap) busy = true;
      sp.textContent = `:${ci.port||'?'} ` + slots.map(s=>`S${s.id}[${s.is_processing?'PROC dec='+s.n_decoded:'IDLE'} ${(s.n_context_tokens||s.n_prompt_tokens||0).toLocaleString()}t]`).join(' | ');
      sp.style.color = ap?'var(--am)':'var(--g)'; sp.style.borderColor = ap?'var(--am)':'var(--g)';
    } else { sp.textContent = ci.id?`Loaded ${ci.id}`:'No model loaded'; sp.style.color='var(--m)'; sp.style.borderColor='var(--b)'; }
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
  document.querySelectorAll('.ctx-btn').forEach(b=>b.onclick=()=>{ document.querySelectorAll('.ctx-btn').forEach(x=>x.classList.remove('active')); b.classList.add('active'); selectedCtx=Number(b.dataset.ctx); refreshPlan(); });
  document.querySelectorAll('select,input').forEach(e=>e.addEventListener('input', refreshPlan));
  refreshPlan(); poll(); pollMonitor(); setInterval(poll, 2000);
}
init();
</script></body></html>"""


class ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): return

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
        self.end_headers(); self.wfile.write(raw)

    def _body(self):
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        elif u.path == "/api/status":
            want_logs = "logs=1" in (u.query or "")
            self._json({
                "service": ROUTER.status(), "service_info": ROUTER.service_info(),
                "gpus": hw.detect_gpus(), "mem": hw.read_system_memory(),
                "models": get_router_models(), "models_cfg": CFG["models"],
                "worker": WORKER.snapshot(), "router_logs": ROUTER.tail_logs(90) if want_logs else "",
            })
        elif u.path == "/api/traces":
            ci = get_loaded_child_info()
            snap = TAP.snapshot(limit=12)
            snap["child"] = ci
            snap["slots"] = get_child_slots(ci.get("port"))
            snap["events"] = get_router_events(100)
            self._json(snap)
        elif u.path.startswith("/api/trace/img/"):
            item = TAP.get_image(u.path.rsplit("/", 1)[-1])
            if not item:
                self.send_error(404); return
            mime, raw = item
            self.send_response(200); self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        else:
            self.send_error(404)

    def do_POST(self):
        p = urlparse(self.path).path
        body = self._body()
        if p == "/api/plan":
            self._json(resolve_plan(body))
        elif p == "/api/apply":
            ok, msg = WORKER.apply(body)
            self._json({"ok": ok, "error": "" if ok else msg})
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
        else:
            self.send_error(404)


def main():
    global UI_PORT, TAP_PORT
    ap = argparse.ArgumentParser(description="Universal Auto-Adaptive LLM MoE Control Panel & Live Tap Proxy")
    ap.add_argument("--ui-port", type=int, default=UI_PORT)
    ap.add_argument("--tap-port", type=int, default=TAP_PORT)
    args = ap.parse_args()
    UI_PORT, TAP_PORT = args.ui_port, args.tap_port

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
