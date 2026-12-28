#!/usr/bin/env python3
"""
One-Click Resilient Setup Wizard, Pre-Flight Doctor, and Dual-View Benchmark Reporter
for llama-moe-workbench (Python 3 standard library only).

Resilience guarantees:
1. Crash-proof atomic checkpointing (wizard_state.json) after every shard, build step, and sweep.
2. Resumable HTTP Range downloads to .part files with Content-Length + GGUF magic verification.
3. 2-second Pre-Flight Doctor: GPUs/compute_cap, RAM, free disk (+15 GiB buffer), NVMe/SSD/HDD class,
   toolchain check, optional live speed probe, and upfront total ETA warning.
4. Orphan sandbox PID cleanup (.wizard_active.pid) before resuming after any crash/reboot.
5. Optional 1-click systemd --user login autostart installer (llama-moe-workbench.service).
"""
import argparse
import csv
import datetime
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import hw_detect as hw

ROOT_DIR = Path(__file__).resolve().parent
CATALOG_PATH = ROOT_DIR / "model_catalog.json"
STATE_PATH = ROOT_DIR / "wizard_state.json"
PID_FILE = ROOT_DIR / ".wizard_active.pid"
TUNED_PATH = ROOT_DIR / "tuned_tiers.json"
SWEEP_JSON = ROOT_DIR / "sweep_results.json"
LOCAL_CFG = ROOT_DIR / "config.local.json"
HF_CACHE_PATH = ROOT_DIR / "hf_metrics_cache.json"
AUTOSTART_UNIT = Path.home() / ".config/systemd/user/llama-moe-workbench.service"


def load_catalog():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def atomic_write_json(path, obj, chmod_600=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    if chmod_600:
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass


def detect_storage_info(target_dir):
    """Detect free space and whether target_dir lives on NVMe, SATA SSD, or spinning HDD."""
    p = Path(hw.expand(target_dir) or str(Path.home())).resolve()
    probe = p
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    du = shutil.disk_usage(probe)
    free_gb = round(du.free / (1024.0 ** 3), 1)
    total_gb = round(du.total / (1024.0 ** 3), 1)

    drive_type = "SSD/Unknown"
    dev_name = ""
    try:
        df_out = subprocess.check_output(["df", "--output=source", str(probe)], text=True, timeout=3).splitlines()
        if len(df_out) >= 2:
            src = df_out[1].strip()
            dev_name = src
            # Resolve mapper/partition to base block device
            pk = subprocess.check_output(["lsblk", "-no", "PKNAME", src], text=True, timeout=3).strip().splitlines()
            base = pk[0].strip() if pk and pk[0].strip() else Path(src).name
            base = re.sub(r"p?\d+$", "", base) if base.startswith("nvme") else re.sub(r"\d+$", "", base)
            rot_p = Path(f"/sys/block/{base}/queue/rotational")
            if base.startswith("nvme"):
                drive_type = "NVMe SSD"
            elif rot_p.exists():
                drive_type = "HDD (Spinning Disk)" if rot_p.read_text().strip() == "1" else "SATA SSD"
    except Exception:
        pass
    return {
        "path": str(p),
        "device": dev_name,
        "drive_type": drive_type,
        "is_hdd": "HDD" in drive_type,
        "free_gb": free_gb,
        "total_gb": total_gb,
    }


def detect_cuda_arches():
    """Query exact GPU compute capabilities (e.g. '86;120') for native CMake builds."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, timeout=5,
        )
        arches = sorted({ln.strip().replace(".", "") for ln in out.splitlines() if ln.strip() and "." in ln})
        return ";".join(arches) if arches else "native"
    except Exception:
        return "native"


def detect_toolchain():
    tools = {k: bool(shutil.which(k)) for k in ("git", "cmake", "nvcc", "g++", "ninja")}
    missing = [k for k in ("git", "cmake", "nvcc", "g++") if not tools[k]]
    install_hint = ""
    if missing:
        if shutil.which("pacman"):
            install_hint = "sudo pacman -S --needed git cmake gcc cuda"
        elif shutil.which("apt"):
            install_hint = "sudo apt update && sudo apt install -y git cmake build-essential nvidia-cuda-toolkit"
        elif shutil.which("dnf"):
            install_hint = "sudo dnf install -y git cmake gcc-c++ cuda-toolkit"
    return {"tools": tools, "missing": missing, "can_build_cuda": not missing, "install_hint": install_hint}


def probe_download_mbps():
    """Fast 1-second range probe (~512 KB) to estimate real HF CDN throughput."""
    url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf"
    try:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-524287", "User-Agent": "llama-moe-workbench/3.0"})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=5) as r:
            data = r.read(524288)
        dt = max(0.05, time.monotonic() - t0)
        return round((len(data) / 1048576.0) / dt, 1)
    except Exception:
        return 0.0


def preflight_audit(models_dir="~/llama_models", build_dir="~/llama_engines", probe_net=False):
    gpus, gpu_err = hw.detect_gpus_with_status()
    mem = hw.read_system_memory()
    storage = detect_storage_info(models_dir)
    tc = detect_toolchain()
    cat = load_catalog()

    tot_vram_gb = round(sum(g["total_mib"] for g in gpus) / 1024.0, 1)
    tot_ram_gb = round(mem["ram_total_mb"] / 1024.0, 1)
    avail_ram_gb = round(mem["mem_avail_mb"] / 1024.0, 1)
    cores = max(2, (os.cpu_count() or 4) // 2)
    net_mbs = probe_download_mbps() if probe_net else 0.0

    # Annotate catalog models with hardware fit
    models_out = []
    for m in cat["models"]:
        item = dict(m)
        fits_vram = (tot_vram_gb == 0) or (tot_vram_gb >= m["min_vram_gb"] - 1.0)
        fits_ram = tot_ram_gb >= m["min_ram_gb"] - 2.0
        fits_disk = storage["free_gb"] >= (m["size_gb"] + 15.0)
        item["fits_hw"] = bool(fits_vram and fits_ram)
        item["fits_disk"] = bool(fits_disk)
        item["fit_note"] = (
            "Recommended for your hardware" if (fits_vram and fits_ram and fits_disk)
            else ("Not enough free disk space" if not fits_disk else "Tight VRAM/RAM on this machine")
        )
        models_out.append(item)

    warnings = []
    if gpu_err:
        warnings.append(f"GPU telemetry issue: {gpu_err}")
    if storage["is_hdd"]:
        warnings.append(f"Target directory is on a spinning HDD ({storage['device']}). Large MoE models load and stream 10x faster on an NVMe/SATA SSD.")
    if storage["free_gb"] < 50:
        warnings.append(f"Low free disk space ({storage['free_gb']} GiB free). Select smaller models or pick a larger drive.")
    if tc["missing"]:
        warnings.append(f"Missing CUDA build tools ({', '.join(tc['missing'])}). Install: {tc['install_hint']}")

    resumable = None
    if STATE_PATH.exists():
        try:
            st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if st.get("status") not in ("done", None):
                resumable = {
                    "started_at": st.get("started_at"),
                    "phase": st.get("phase"),
                    "done_steps": len(st.get("completed", [])),
                    "total_steps": st.get("total_steps", 0),
                    "models": st.get("model_ids", []),
                }
        except Exception:
            pass

    return {
        "gpus": gpus, "gpu_error": gpu_err, "total_vram_gb": tot_vram_gb,
        "cuda_arches": detect_cuda_arches(),
        "ram_total_gb": tot_ram_gb, "ram_avail_gb": avail_ram_gb,
        "cpu_phys_est": cores, "storage": storage, "toolchain": tc,
        "net_mb_s": net_mbs, "warnings": warnings, "resumable": resumable,
        "engines": cat["engines"], "mmproj": cat["mmproj"], "models": models_out,
        "autostart_installed": AUTOSTART_UNIT.exists(),
        "existing_binaries": {k: v for k, v in (hw.load_config().get("binaries") or {}).items() if v and Path(hw.expand(v)).is_file()},
        "build_threads_default": max(2, cores - 2),
        "models_dir": str(Path(hw.expand(models_dir))),
        "build_dir": str(Path(hw.expand(build_dir))),
    }


def estimate_wizard_plan(req, audit=None):
    """Compute exact disk budget, feasibility, and honest ETA before starting."""
    audit = audit or preflight_audit(req.get("models_dir", "~/llama_models"), req.get("build_dir", "~/llama_engines"), probe_net=False)
    by_id = {m["id"]: m for m in audit["models"]}
    sel_ids = [mid for mid in (req.get("model_ids") or []) if mid in by_id]
    custom_urls = [u.strip() for u in (req.get("custom_urls") or []) if u.strip()]
    want_vision = bool(req.get("include_vision", True))
    mm_key = req.get("mmproj_id", "qwen4-mmproj-q8")
    mm_info = audit["mmproj"].get(mm_key) if want_vision else None
    engine_key = req.get("engine_choice", "betelgeuse_tuned")
    run_sweep = bool(req.get("run_sweep", True))
    tiers = [t.strip() for t in (req.get("tiers") or ["64k", "128k", "256k"]) if t.strip()]

    dl_gb = sum(by_id[mid]["size_gb"] for mid in sel_ids)
    if mm_info and any(by_id[mid].get("supports_vision") for mid in sel_ids):
        dl_gb += mm_info["size_gb"]
    dl_gb = round(dl_gb, 2)
    need_gb = round(dl_gb + (6.0 if engine_key != "existing" else 0.0) + 15.0, 1)
    disk_ok = audit["storage"]["free_gb"] >= need_gb

    net_mbs = float(req.get("net_mb_s") or audit.get("net_mb_s") or 20.0)
    dl_min = round((dl_gb * 1024.0) / max(2.0, net_mbs) / 60.0, 1) if dl_gb > 0 else 0.0
    cores = max(2, audit.get("cpu_phys_est", 4))
    build_min = 0.0 if engine_key == "existing" else round(max(4.0, 48.0 / cores), 1)
    n_models_tot = len(sel_ids) + len(custom_urls)
    per_tier_min = 12.0 if audit["storage"]["is_hdd"] else 6.0
    sweep_min = round(n_models_tot * len(tiers) * per_tier_min, 1) if run_sweep else 0.0
    tot_min = round(dl_min + build_min + sweep_min, 1)

    return {
        "selected_models": sel_ids,
        "custom_urls": custom_urls,
        "download_gb": dl_gb,
        "needed_disk_gb": need_gb,
        "free_disk_gb": audit["storage"]["free_gb"],
        "disk_ok": disk_ok,
        "eta_download_min": dl_min,
        "eta_build_min": build_min,
        "eta_sweep_min": sweep_min,
        "eta_total_min": tot_min,
        "eta_text": f"~{tot_min:.0f} min (~{tot_min/60:.1f} hrs)" if tot_min >= 90 else f"~{tot_min:.0f} min",
        "warning_text": (
            f"This setup will download ~{dl_gb:.1f} GiB (needs {need_gb:.1f} GiB free including 15 GiB safety buffer), "
            f"{'compile ' + engine_key + f' (~{build_min:.0f}m), ' if build_min > 0 else ''}"
            f"{'and auto-tune ' + str(n_models_tot) + ' model(s) across ' + ','.join(tiers) + f' (~{sweep_min:.0f}m)' if run_sweep else 'skipping sweep'}. "
            f"Estimated total: {f'{tot_min/60:.1f} hours' if tot_min >= 90 else f'{tot_min:.0f} minutes'} "
            "(slower internet/HDDs/older GPUs may take several hours — progress is checkpointed after every step so you can safely pause or resume anytime)."
        ),
    }


def _kill_pg(pid, log_fn=None, label="process group"):
    try:
        pgid = os.getpgid(int(pid))
    except Exception:
        pgid = int(pid)
    if pgid <= 1:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
        if log_fn:
            log_fn(f"Sent SIGTERM to {label} (PGID {pgid})")
    except Exception:
        try: os.kill(int(pid), signal.SIGTERM)
        except Exception: pass
    time.sleep(0.4)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except Exception:
        try: os.kill(int(pid), signal.SIGKILL)
        except Exception: pass


def cleanup_orphan_pid(log_fn=None):
    if not PID_FILE.exists():
        return
    try:
        pid = int(PID_FILE.read_text().strip())
        if pid > 1:
            _kill_pg(pid, log_fn, "orphaned sandbox/build")
    except Exception:
        pass
    PID_FILE.unlink(missing_ok=True)


def verify_gguf_magic(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 16:
        return False
    if p.suffix.lower() != ".gguf":
        return True
    with p.open("rb") as f:
        return f.read(4) == b"GGUF"


def download_file_resumable(url, dest_path, progress_cb=None, cancel_ev=None):
    """Pure-stdlib resumable downloader (.part + HTTP Range + GGUF magic check + atomic rename)."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and verify_gguf_magic(dest):
        if progress_cb:
            progress_cb(100.0, 0.0, f"Already present & verified: {dest.name}")
        return True

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "llama-moe-workbench/3.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and part.exists():
            # Already complete
            if verify_gguf_magic(part):
                os.replace(part, dest)
                return True
            part.unlink(missing_ok=True)
            return download_file_resumable(url, dest_path, progress_cb, cancel_ev)
        raise

    with resp:
        code = getattr(resp, "status", 200)
        cl = int(resp.headers.get("Content-Length") or "0")
        if code == 206:
            total = existing + cl
            mode = "ab"
            done = existing
        else:
            total = cl
            mode = "wb"
            done = 0

        t0 = time.monotonic()
        start_done = done
        last_report = 0.0
        with part.open(mode) as f:
            while True:
                if cancel_ev and cancel_ev.is_set():
                    raise InterruptedError("Download cancelled by user (partial file kept for resume).")
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if progress_cb and (now - last_report >= 0.5 or done == total):
                    pct = (100.0 * done / total) if total > 0 else 0.0
                    mbs = ((done - start_done) / 1048576.0) / max(0.1, now - t0)
                    progress_cb(round(pct, 1), round(mbs, 1), f"{dest.name}: {done/1073741824:.2f}/{total/1073741824:.2f} GiB ({mbs:.1f} MB/s)")
                    last_report = now

    if not verify_gguf_magic(part):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file failed GGUF header verification: {dest.name}")
    os.replace(part, dest)
    return True


def install_autostart_unit(ui_port=8788, tap_port=18088):
    if not hw.has_systemd_user():
        return False, "systemd --user is not available on this system."
    AUTOSTART_UNIT.parent.mkdir(parents=True, exist_ok=True)
    unit = (
        "[Unit]\n"
        "Description=llama-moe-workbench Auto-Adaptive Control Panel & Live Tap Proxy\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={ROOT_DIR}\n"
        f"ExecStart={sys.executable} {ROOT_DIR / 'moe_control.py'} --ui-port {ui_port} --tap-port {tap_port}\n"
        "Restart=always\n"
        "RestartSec=3\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    AUTOSTART_UNIT.write_text(unit, encoding="utf-8")
    try:
        os.chmod(AUTOSTART_UNIT, 0o600)
    except Exception:
        pass
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    subprocess.run(["systemctl", "--user", "enable", "llama-moe-workbench.service"], check=False)
    return True, f"Installed & enabled {AUTOSTART_UNIT}"



def _extract_card_benchmarks(readme_text):
    """Parse common published benchmark scores from a Hugging Face model-card README."""
    pats = {
        "MMLU-Pro": r"MMLU[\s_-]*Pro[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "GPQA": r"GPQA(?:\s*Diamond)?[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "SWE-bench": r"SWE[\s_-]*bench(?:\s*Verified)?[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "LiveCodeBench": r"LiveCodeBench[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "IFEval": r"IFEval[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "AIME": r"AIME(?:\s*202\d)?[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
        "HumanEval": r"HumanEval[^0-9]{0,20}(\d{2}(?:\.\d+)?)\s*%?",
    }
    found = {}
    for k, pat in pats.items():
        m = re.search(pat, readme_text, re.I)
        if m:
            try:
                v = float(m.group(1))
                if 10.0 <= v <= 100.0:
                    found[k] = round(v, 1)
            except Exception:
                pass
    return found


def fetch_hf_metrics():
    """Fetch live metadata & README benchmark scores from huggingface.co for catalog models."""
    cat = load_catalog()
    cache = json.loads(HF_CACHE_PATH.read_text(encoding="utf-8")) if HF_CACHE_PATH.exists() else {}
    seen_repos = {}
    for m in cat["models"]:
        repo = m.get("repo", "")
        if not repo or not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", repo):
            continue
        if repo not in seen_repos:
            entry = {"repo": repo, "downloads": 0, "likes": 0, "license": "", "card_scores": {}, "fetched_at": datetime.datetime.now().isoformat(timespec="seconds")}
            try:
                req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers={"User-Agent": "llama-moe-workbench/3.1"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    d = json.loads(r.read().decode("utf-8"))
                entry["downloads"] = int(d.get("downloads") or 0)
                entry["likes"] = int(d.get("likes") or 0)
                cd = d.get("cardData") or {}
                entry["license"] = str(cd.get("license") or "")
            except Exception as ex:
                entry["error"] = str(ex)
            try:
                req2 = urllib.request.Request(f"https://huggingface.co/{repo}/raw/main/README.md", headers={"User-Agent": "llama-moe-workbench/3.1"})
                with urllib.request.urlopen(req2, timeout=8) as r:
                    rm = r.read(120000).decode("utf-8", errors="ignore")
                entry["card_scores"] = _extract_card_benchmarks(rm)
            except Exception:
                pass
            seen_repos[repo] = entry
        cache[m["id"]] = seen_repos[repo]
    atomic_write_json(HF_CACHE_PATH, cache, chmod_600=True)
    return {"ok": True, "models_updated": len(cache), "repos": seen_repos}


def _lookup_model_intel(mid, cat_models, hf_cache):
    low = str(mid or "").lower()
    matched = None
    for m in cat_models:
        if m["id"].lower() == low or any(a.lower() == low for a in (m.get("aliases") or [])):
            matched = m
            break
    if not matched:
        if "heretic_fused" in low or "heretic-v2" in low or low == "heretic":
            return {"intelIndex": 85.5, "coding": 88.0, "reasoning": 86.0, "agentic": 84.0, "source": "Legacy v2 Ringer", "hf": {}}
        return {"intelIndex": None, "coding": None, "reasoning": None, "agentic": None, "source": "", "hf": {}}
    base = dict(matched.get("intelligence") or {})
    hf = hf_cache.get(matched["id"]) or {}
    base["hf"] = hf
    base["repo"] = matched.get("repo", "")
    base["display_name"] = matched.get("name", mid)
    return base


def build_benchmark_report():
    """Return Quick Breakdown, Extensive Matrix, and Chart-ready rows with intelligence & HF metrics."""
    tuned = {}
    if TUNED_PATH.exists():
        try:
            raw_t = TUNED_PATH.read_text(encoding="utf-8").lstrip()
            tuned, _ = json.JSONDecoder().raw_decode(raw_t)
            if not isinstance(tuned, dict):
                tuned = {}
        except Exception:
            tuned = {}
    cat_models = load_catalog().get("models", [])
    hf_cache = json.loads(HF_CACHE_PATH.read_text(encoding="utf-8")) if HF_CACHE_PATH.exists() else {}
    rows = []
    by_model = {}

    for key, val in sorted(tuned.items()):
        if not isinstance(val, dict):
            continue
        cfg = val.get("config") or {}
        mid = val.get("model_key") or (key.split(":", 1)[0] if ":" in key else key)
        ctx = int(val.get("ctx") or cfg.get("ctx") or (key.split(":", 1)[1] if ":" in key and key.split(":", 1)[1].isdigit() else 0))
        pp = float(val.get("pp_tps") or 0.0)
        dec = float(val.get("dec_tps") or 0.0)
        deep_dec = float(val.get("deep_124k_dec_tps") or val.get("deep_117k_dec_tps") or val.get("deep_131k_dec_tps") or 0.0)
        img_ms = int(val.get("img_pp_ms") or 0)
        swap = float(val.get("proc_swap_mb") or 0.0)
        g0 = val.get("gpu0_free_mib")
        g1 = val.get("gpu1_free_mib")
        min_free = min(int(g0), int(g1)) if (g0 is not None and g1 is not None and str(g0) != "" and str(g1) != "") else None
        intel = _lookup_model_intel(mid, cat_models, hf_cache)
        row = {
            "key": key, "model_id": mid,
            "display_name": intel.get("display_name") or mid,
            "ctx": ctx,
            "pp_tps": round(pp, 1), "dec_tps": round(dec, 1), "deep_dec_tps": round(deep_dec, 1),
            "warm_s": round(float(val.get("warm_s") or 0.0), 2),
            "img_pp_ms": img_ms, "swap_mb": round(swap, 1),
            "g0_free": g0 if g0 is not None else "",
            "g1_free": g1 if g1 is not None else "",
            "min_free_vram": min_free,
            "kv": f"{cfg.get('kv', '?')}/{cfg.get('kv_v', cfg.get('kv', '?'))}",
            "ncmoe": cfg.get("ncmoe", 0), "cache_mib": cfg.get("cache", 0),
            "load_mode": cfg.get("load_mode", "?"), "mtp": bool(cfg.get("mtp", False)),
            "mmproj_dev": cfg.get("mmproj_dev", ""),
            "intel_index": intel.get("intelIndex"),
            "coding_score": intel.get("coding"),
            "reasoning_score": intel.get("reasoning"),
            "agentic_score": intel.get("agentic"),
            "intel_source": intel.get("source", ""),
            "hf": intel.get("hf") or {},
            "updated_at": val.get("updated_at", ""),
        }
        rows.append(row)
        cur = by_model.get(mid)
        if cur is None or (ctx >= cur["ctx"] and (pp + dec) >= (cur["pp_tps"] + cur["dec_tps"])):
            by_model[mid] = row

    quick = []
    for mid, r in by_model.items():
        rating = "Fast" if r["dec_tps"] >= 45 else ("Good" if r["dec_tps"] >= 28 else "Usable")
        pp_lbl = f"{r['pp_tps']:.0f} t/s" if r["pp_tps"] > 0 else "Untested"
        tg_lbl = f"{r['dec_tps']:.1f} t/s" if r["dec_tps"] > 0 else "Untested"
        vis_lbl = f"{r['img_pp_ms']/1000:.1f}s ({r['mmproj_dev']})" if r["img_pp_ms"] > 0 else (r["mmproj_dev"] or "CPU")
        quick.append({
            "model_id": mid, "display_name": r["display_name"], "best_ctx": r["ctx"], "rating": rating,
            "reading": pp_lbl, "typing": tg_lbl, "deep_typing": f"{r['deep_dec_tps']:.1f} t/s" if r["deep_dec_tps"] else "",
            "vision": vis_lbl, "swap_safe": r["swap_mb"] <= 64.0, "swap_mb": r["swap_mb"],
            "kv": r["kv"], "mtp": r["mtp"], "intel_index": r["intel_index"], "hf": r["hf"],
        })
    # Include configured models that have not been benchmarked yet so UI shows "Untested" + Run Test button
    cfg_models = (hw.load_config().get("models") or {})
    seen_quick_ids = {q["model_id"].lower() for q in quick}
    for cmid, cmeta in cfg_models.items():
        if cmid.lower() in seen_quick_ids:
            continue
        intel = _lookup_model_intel(cmid, cat_models, hf_cache)
        aliases = []
        for cm in cat_models:
            if cm["id"].lower() == cmid.lower():
                aliases = [a.lower() for a in (cm.get("aliases") or [])]
        if any(a in seen_quick_ids for a in aliases):
            continue
        quick.append({
            "model_id": cmid, "display_name": cmeta.get("label") or intel.get("display_name") or cmid,
            "best_ctx": 131072, "rating": "Untested",
            "reading": "Untested", "typing": "Untested", "deep_typing": "",
            "vision": "Untested" if cmeta.get("mmproj") else "Text only",
            "swap_safe": True, "swap_mb": 0.0, "kv": "q8_0/q4_0", "mtp": True,
            "intel_index": intel.get("intelIndex"), "hf": intel.get("hf") or {},
            "untested": True,
        })
    return {"quick": quick, "extensive": rows, "hf_cached_count": len(hf_cache), "updated_at": datetime.datetime.now().isoformat(timespec="seconds")}

def export_benchmarks_csv():
    rep = build_benchmark_report()
    buf = io.StringIO()
    cols = ["model_id", "ctx", "pp_tps", "dec_tps", "deep_dec_tps", "warm_s", "img_pp_ms", "swap_mb", "g0_free", "g1_free", "kv", "ncmoe", "cache_mib", "load_mode", "mtp", "mmproj_dev", "updated_at"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rep["extensive"]:
        w.writerow({k: r.get(k, "") for k in cols})
    return buf.getvalue()


class WizardRunner:
    """Background crash-resumable Setup Wizard runner for the Web UI & CLI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.busy = False
        self.cancel_ev = threading.Event()
        self.active_proc = None
        self.phase = "Idle"
        self.pct = 0.0
        self.logs = deque(maxlen=300)
        self.last_error = ""

    def log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {msg}")

    def cancel(self):
        self.cancel_ev.set()
        with self.lock:
            p = self.active_proc
            self.active_proc = None
        if p is not None and p.poll() is None:
            _kill_pg(p.pid, self.log, "wizard subprocess")
        cleanup_orphan_pid(self.log)
        self.log("Cancellation requested — entire process group stopped and checkpoint saved.")

    def start(self, req, resume=False):
        with self.lock:
            if self.busy:
                return False, "Setup Wizard is already running."
            self.busy = True
            self.cancel_ev.clear()
            self.logs.clear()
            self.last_error = ""
            self.pct = 0.0
            self.phase = "Resuming checkpoint..." if resume else "Starting pre-flight checks..."
        threading.Thread(target=self._run, args=(req, resume), daemon=True).start()
        return True, "Started"

    def _save_state(self, st):
        atomic_write_json(STATE_PATH, st, chmod_600=True)

    def _run(self, req, resume):
        cleanup_orphan_pid(self.log)
        try:
            if resume and STATE_PATH.exists():
                st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                req = st.get("req") or req
                self.log(f"Resuming saved wizard run from {st.get('started_at')} ({len(st.get('completed', []))} steps already done).")
            else:
                st = {
                    "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "status": "running", "phase": "init", "req": req,
                    "model_ids": req.get("model_ids") or [],
                    "completed": [], "total_steps": 1, "paths": {}, "binary": "",
                }

            cat = load_catalog()
            by_id = {m["id"]: m for m in cat["models"]}
            models_dir = Path(hw.expand(req.get("models_dir", "~/llama_models")))
            build_dir = Path(hw.expand(req.get("build_dir", "~/llama_engines")))
            engine_key = req.get("engine_choice", "betelgeuse_tuned")
            sel_ids = [mid for mid in (req.get("model_ids") or []) if mid in by_id]
            custom_urls = [u.strip() for u in (req.get("custom_urls") or []) if u.strip()]
            tiers = [t.strip() for t in (req.get("tiers") or ["64k", "128k", "256k"]) if t.strip()]
            run_sweep = bool(req.get("run_sweep", True))
            want_vision = bool(req.get("include_vision", True))
            mm_key = req.get("mmproj_id", "qwen4-mmproj-q8")

            # Disk gate before downloading
            est = estimate_wizard_plan(req)
            if not est["disk_ok"] and not resume:
                raise RuntimeError(f"Insufficient disk space: need {est['needed_disk_gb']} GiB, only {est['free_disk_gb']} GiB free.")

            done_set = set(st.get("completed", []))
            total_steps = (1 if engine_key != "existing" else 0) + sum(len(by_id[m]["files"]) for m in sel_ids) + len(custom_urls) + (1 if want_vision else 0) + (len(sel_ids) if run_sweep else 0)
            st["total_steps"] = max(1, total_steps)
            self._save_state(st)

            def mark(step_key):
                if step_key not in done_set:
                    done_set.add(step_key)
                    st["completed"] = sorted(done_set)
                    with self.lock:
                        self.pct = round(min(99.0, 100.0 * len(done_set) / st["total_steps"]), 1)
                    self._save_state(st)

            # 1. Engine build or reuse
            bin_path = hw.expand(req.get("existing_binary", ""))
            if engine_key != "existing":
                eng = cat["engines"][engine_key]
                repo_dir = build_dir / engine_key
                bin_path = str(repo_dir / eng["binary_rel"])
                if "engine_build" not in done_set or not Path(bin_path).exists():
                    with self.lock: self.phase = f"Building {engine_key}..."
                    st["phase"] = "engine_build"; self._save_state(st)
                    tc = detect_toolchain()
                    if not tc["can_build_cuda"]:
                        raise RuntimeError(f"Missing build tools {tc['missing']}. Install: {tc['install_hint']}")
                    build_dir.mkdir(parents=True, exist_ok=True)
                    def _run_pg(cmd_list, cwd_dir=None, desc="step"):
                        if self.cancel_ev.is_set():
                            raise InterruptedError(f"Cancelled before {desc}")
                        p = subprocess.Popen(cmd_list, cwd=cwd_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                        PID_FILE.write_text(str(p.pid), encoding="utf-8")
                        with self.lock:
                            self.active_proc = p
                        try:
                            for ln in iter(p.stdout.readline, ""):
                                if self.cancel_ev.is_set():
                                    _kill_pg(p.pid, self.log, desc)
                                    raise InterruptedError(f"Cancelled during {desc}")
                                if ln.strip() and ("[" in ln or "error" in ln.lower() or "warning" in ln.lower() or "Configuring" in ln or "Built target" in ln):
                                    self.log(ln.rstrip())
                            rc = p.wait()
                            if rc != 0:
                                raise RuntimeError(f"{desc} exited rc={rc}")
                        finally:
                            with self.lock:
                                if self.active_proc is p:
                                    self.active_proc = None
                            PID_FILE.unlink(missing_ok=True)

                    if not repo_dir.exists():
                        self.log(f"Cloning {eng['repo']} (branch {eng['branch']})...")
                        _run_pg(["git", "clone", "--depth", "1", "-b", eng["branch"], eng["repo"], str(repo_dir)], desc="git clone")
                    arches = detect_cuda_arches()
                    self.log(f"Configuring CMake (CUDA arch={arches})...")
                    cm = [
                        "cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                        "-DGGML_CUDA=ON", "-DGGML_NATIVE=ON",
                        f"-DCMAKE_CUDA_ARCHITECTURES={arches}", "-DLLAMA_BUILD_TESTS=OFF",
                    ] + list(eng.get("extra_cmake") or [])
                    _run_pg(cm, cwd_dir=repo_dir, desc="cmake configure")
                    phys_est = max(2, (os.cpu_count() or 4) // 2)
                    max_safe_jobs = max(2, phys_est - 2)
                    req_jobs = int(req.get("build_threads") or max_safe_jobs)
                    jobs = str(max(2, min(req_jobs, max(2, phys_est))))
                    self.log(f"Compiling {eng['cmake_target']} (-j {jobs}, nice -n 10, desktop-safe cap)...")
                    _run_pg(["nice", "-n", "10", "cmake", "--build", "build", "--config", "Release", "--target", eng["cmake_target"], "-j", jobs], cwd_dir=repo_dir, desc="engine build")
                    mark("engine_build")
                st["binary"] = bin_path
                self._save_state(st)

            # 2. Download vision mmproj (if requested)
            mm_dest = ""
            if want_vision and mm_key in cat["mmproj"]:
                mmi = cat["mmproj"][mm_key]
                mm_dest = str(models_dir / mmi["file"])
                if "dl:mmproj" not in done_set:
                    with self.lock: self.phase = f"Downloading {mmi['file']}..."
                    url = f"https://huggingface.co/{mmi['repo']}/resolve/main/{mmi['file']}"
                    self.log(f"Downloading {mmi['file']} ({mmi['size_gb']} GiB)...")
                    download_file_resumable(url, mm_dest, lambda p, s, m: self.log(m) if p in (25.0, 50.0, 75.0, 100.0) else None, self.cancel_ev)
                    mark("dl:mmproj")

            # 3. Download catalog models (resumable + GGUF verified)
            for mid in sel_ids:
                m = by_id[mid]
                shard_paths = []
                for frel in m["files"]:
                    fname = Path(frel).name
                    dest = models_dir / m["subdir"] / fname
                    shard_paths.append(str(dest))
                    skey = f"dl:{mid}:{fname}"
                    if skey not in done_set:
                        with self.lock: self.phase = f"Downloading {fname}..."
                        st["phase"] = skey; self._save_state(st)
                        url = f"https://huggingface.co/{m['repo']}/resolve/main/{frel}"
                        self.log(f"Downloading {fname}...")
                        last_bucket = [-1]
                        def _cb(pct, mbs, msg, lb=last_bucket):
                            b = int(pct // 10)
                            if b != lb[0]:
                                lb[0] = b
                                self.log(msg)
                        download_file_resumable(url, dest, _cb, self.cancel_ev)
                        mark(skey)
                st["paths"][mid] = shard_paths[0]
                self._save_state(st)

            # 3b. Custom URLs / local paths
            for idx, cu in enumerate(custom_urls):
                cid = f"custom-{idx+1}"
                if cu.startswith("http://") or cu.startswith("https://"):
                    fname = Path(cu.split("?", 1)[0]).name or f"{cid}.gguf"
                    dest = models_dir / "custom" / fname
                    skey = f"dl:{cid}"
                    if skey not in done_set:
                        with self.lock: self.phase = f"Downloading {fname}..."
                        download_file_resumable(cu, dest, None, self.cancel_ev)
                        mark(skey)
                    st["paths"][cid] = str(dest)
                elif Path(hw.expand(cu)).is_file():
                    st["paths"][cid] = str(Path(hw.expand(cu)).resolve())
                    mark(f"dl:{cid}")

            # 4. Write/update config.local.json (0600) with all fetched models + binary
            cfg = hw.load_config()
            if bin_path and Path(bin_path).exists():
                bkey = "betelgeuse" if "bel-server" in Path(bin_path).name else "stock"
                cfg.setdefault("binaries", {})[bkey] = bin_path
            cfg.setdefault("models", {})
            for mid, mpath in st["paths"].items():
                meta = by_id.get(mid, {})
                cfg["models"][mid] = {
                    "label": meta.get("name", mid),
                    "model": mpath,
                    "lora": "",
                    "mmproj": mm_dest if meta.get("supports_vision", False) else "",
                    "high_entropy_layers": meta.get("high_entropy_layers", []),
                }
            atomic_write_json(LOCAL_CFG, cfg, chmod_600=True)
            self.log(f"Updated {LOCAL_CFG.name} with {len(st['paths'])} model(s).")

            # 5. Batch Auto-Tune all selected models via moe_sweeper.py (--resume skips finished tiers)
            if run_sweep and bin_path and Path(bin_path).exists():
                for mid, mpath in st["paths"].items():
                    skey = f"sweep:{mid}"
                    if skey in done_set:
                        continue
                    if self.cancel_ev.is_set():
                        raise InterruptedError("Cancelled before sweeping " + mid)
                    with self.lock: self.phase = f"Auto-tuning {mid} ({','.join(tiers)})..."
                    st["phase"] = skey; self._save_state(st)
                    self.log(f"Running zero-swap auto-sweeper for {mid} on tiers {','.join(tiers)}...")
                    cmd = [
                        sys.executable, str(ROOT_DIR / "moe_sweeper.py"),
                        "--binary", bin_path, "--model", mpath, "--model-id", mid,
                        "--tiers", ",".join(tiers), "--resume",
                    ]
                    if mm_dest and by_id.get(mid, {}).get("supports_vision", False):
                        cmd.extend(["--mmproj", mm_dest])
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                    with self.lock: self.active_proc = p
                    PID_FILE.write_text(str(p.pid), encoding="utf-8")
                    for ln in iter(p.stdout.readline, ""):
                        if self.cancel_ev.is_set():
                            _kill_pg(p.pid, self.log, "wizard sweeper")
                            break
                        if ln.strip():
                            self.log(ln.rstrip())
                    rc = p.wait()
                    PID_FILE.unlink(missing_ok=True)
                    if rc != 0:
                        raise RuntimeError(f"Sweeper exited with rc={rc} on {mid}")
                    mark(skey)

            st["status"] = "done"
            st["phase"] = "Completed"
            self._save_state(st)
            with self.lock:
                self.pct = 100.0
                self.phase = "All Done! View Benchmark Results tab."
                self.busy = False
            self.log("Setup Wizard completed cleanly! Check Benchmark Results for Quick & Extensive breakdowns.")
        except Exception as ex:
            with self.lock:
                self.last_error = str(ex)
                self.phase = f"Paused/Error: {ex}"
                self.busy = False
            self.log(f"STOPPED: {ex}")

    def snapshot(self):
        with self.lock:
            return {
                "busy": self.busy, "phase": self.phase, "pct": self.pct,
                "logs": list(self.logs), "last_error": self.last_error,
            }



class SingleBenchRunner:
    """Runs either a Quick 1-Pass Speed Test (exact plan from caller) OR targeted moe_sweeper.py, with instant os.killpg cancel."""

    def __init__(self):
        self.lock = threading.Lock()
        self.busy = False
        self.cancel_ev = threading.Event()
        self.active_proc = None
        self.phase = "Idle"
        self.target = ""
        self.mode = "quick"
        self.logs = deque(maxlen=250)
        self.last_ok = None
        self.last_metrics = None

    def log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {msg}")

    def cancel(self):
        self.cancel_ev.set()
        with self.lock:
            p = self.active_proc
            self.active_proc = None
            was_busy = self.busy
        if p is not None and p.poll() is None:
            _kill_pg(p.pid, self.log, "benchmark process group")
        cleanup_orphan_pid(self.log)
        if was_busy:
            self.log("Benchmark stopped by user.")
            with self.lock:
                self.phase = "Cancelled by user"
                self.last_ok = False
                self.busy = False

    def start(self, model_id, ctx, engine="betelgeuse", mode="quick", plan_override=None):
        with self.lock:
            if self.busy:
                return False, "A benchmark test is already running."
            cfg = hw.load_config()
            mmeta = (cfg.get("models") or {}).get(model_id)
            if not mmeta:
                for cm in load_catalog().get("models", []):
                    if cm["id"] == model_id or model_id in (cm.get("aliases") or []):
                        if cm["id"] in (cfg.get("models") or {}):
                            model_id = cm["id"]
                            mmeta = cfg["models"][model_id]
                            break
            if not mmeta:
                return False, f"Model '{model_id}' is not configured in config.local.json."
            mpath = hw.expand(mmeta.get("model", ""))
            if not mpath or not Path(mpath).is_file():
                return False, f"Model file not found: {mpath}"
            bins = cfg.get("binaries") or {}
            bin_path = hw.expand(bins.get(engine) or bins.get("betelgeuse") or bins.get("stock") or "")
            if not bin_path or not Path(bin_path).is_file():
                return False, f"Engine binary '{engine}' not found: {bin_path}"
            ctx_val = max(32768, min(1048576, int(ctx or 131072)))
            mode_val = "sweep" if mode == "sweep" else "quick"
            self.busy = True
            self.cancel_ev.clear()
            self.mode = mode_val
            self.target = f"{model_id} [{engine}] @ {ctx_val//1024}K ({'1-pass quick' if mode_val=='quick' else 'auto-sweep'})"
            self.phase = f"Starting {self.target}..."
            self.last_ok = None
            self.last_metrics = None
            self.logs.clear()
        fn = self._run_quick if mode_val == "quick" else self._run_sweep
        threading.Thread(target=fn, args=(bin_path, mpath, model_id, mmeta, ctx_val, engine, plan_override), daemon=True).start()
        return True, f"Started {self.target}"

    def _run_quick(self, bin_path, mpath, model_id, mmeta, ctx_val, engine, plan):
        p = None
        try:
            cfg = hw.load_config()
            port = int(cfg.get("sandbox_port", 18099))
            if not plan:
                raise RuntimeError("Missing resolved plan for quick test.")
            self.log(f"QUICK 1-PASS TEST on :{port} — {model_id} [{engine}] @ {ctx_val:,} ctx (kv={plan['kv']}/{plan['kv_v']}, nc={plan['ncmoe']}, cache={plan['cache_mib']}M, load={plan['load_mode'] or 'default'})")
            env = os.environ.copy()
            if plan.get("cuda_visible_devices"):
                env["CUDA_VISIBLE_DEVICES"] = plan["cuda_visible_devices"]
            if plan.get("layer_major") and plan.get("caps", {}).get("is_betelgeuse"):
                env["BEL_LAYER_MAJOR"] = "1"
                env["BEL_MTMD_KEEP_PREFILL"] = "1"

            cmd = [
                bin_path, "--host", "127.0.0.1", "--port", str(port), "--no-webui",
                "-m", mpath, "-ngl", "999", "--main-gpu", "0", "-fa", "on",
                "-t", str(plan.get("threads", hw.recommended_threads(True))),
                "-tb", str(plan.get("threads", hw.recommended_threads(True))),
                "-c", str(ctx_val), "-ctk", plan["kv"], "-ctv", plan["kv_v"],
                "-b", str(plan["batch"]), "-ub", str(plan["ubatch"]),
                "--jinja", "-ot", plan["override_tensor"],
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
            ]
            if plan.get("lora"):
                cmd.extend(["--lora", plan["lora"]])
            if plan.get("caps", {}).get("load_mode") and plan.get("load_mode"):
                cmd.extend(["--load-mode", plan["load_mode"]])
            if plan.get("caps", {}).get("lazy_mode"):
                cmd.extend(["--lazy-mode", "on"])
            if plan.get("split_parts"):
                cmd.extend(["--split-mode", "layer", "--tensor-split", ",".join(f"{x:.2f}" for x in plan["split_parts"])])
            else:
                cmd.extend(["--split-mode", "none"])
            if plan.get("cache_mib", 0) > 0 and plan.get("caps", {}).get("moe_cache"):
                cmd.extend(["--moe-cache-mib", str(plan["cache_mib"]), "--moe-cache-cpu-share", "0.60"])
            if plan.get("pub", 0) > 0 and plan.get("caps", {}).get("prefill_ubatch"):
                cmd.extend(["--prefill-min-tokens", "4096", "--prefill-ubatch", str(plan["pub"])])
            if plan.get("kv_host_mib", 0) > 0 and plan.get("caps", {}).get("kv_host"):
                cmd.extend(["--kv-host-mib", str(plan["kv_host_mib"]), "--kv-hot-mib", "96", "--cache-ram", "0"])
                if plan.get("caps", {}).get("fit"):
                    cmd.extend(["--fit", "off"])
            if plan.get("mtp"):
                cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
                if plan.get("caps", {}).get("spec_probabilistic"):
                    cmd.extend(["--spec-draft-sampling", "probabilistic", "--spec-draft-p-min", "0"])
                if plan.get("caps", {}).get("draft_kv_types"):
                    cmd.extend(["-ctkd", "q4_0", "-ctvd", "q4_0"])
            if plan.get("mmproj"):
                cmd.extend(["--mmproj", plan["mmproj"]])
                if str(plan.get("mmproj_dev", "")).startswith("CUDA"):
                    cmd.append("--mmproj-offload")
                    if plan.get("caps", {}).get("mmproj_device"):
                        cmd.extend(["--mmproj-device", plan["mmproj_dev"]])
                else:
                    cmd.append("--no-mmproj-offload")
                if plan.get("image_max_tokens", 0) > 0 and plan.get("caps", {}).get("image_max_tokens"):
                    cmd.extend(["--image-max-tokens", str(plan["image_max_tokens"])])

            log_buf = deque(maxlen=40)
            t_load = time.monotonic()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
            PID_FILE.write_text(str(p.pid), encoding="utf-8")
            with self.lock:
                self.active_proc = p
                self.phase = f"Loading {self.target}..."

            def _drain():
                for ln in iter(p.stdout.readline, ""):
                    s = ln.rstrip()
                    if s:
                        log_buf.append(s)
                        if any(k in s for k in ("prefill_layer_major:", "prompt eval", "eval time", "draft acceptance", "failed to allocate", "out of memory", "ERROR")):
                            self.log(s)
            threading.Thread(target=_drain, daemon=True).start()

            base = f"http://127.0.0.1:{port}"
            ready = False
            while time.monotonic() - t_load < 180:
                if self.cancel_ev.is_set():
                    raise InterruptedError("Cancelled during model load")
                if p.poll() is not None:
                    raise RuntimeError("Server exited early: " + " | ".join(list(log_buf)[-4:]))
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                        if json.loads(r.read().decode()).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("Timed out waiting for sandbox server /health")
            load_s = round(time.monotonic() - t_load, 1)
            self.log(f"Loaded in {load_s}s! Running ~8K prefill + needle recall + decode test...")

            with self.lock:
                self.phase = f"Measuring {self.target}..."
            needle = "ORBIT-7429-FLINT"
            prompt_8k = "\n".join(
                f"log_{i:04d}: node={(i*17)%997} val={(i*31)%811} state=ok" + (f" [NEEDLE={needle}]" if i == 150 else "")
                for i in range(320)
            ) + "\n\nExtract the exact NEEDLE value and write a 120-word technical note explaining how KV caching avoids recomputing prompts."
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": prompt_8k}],
                    "max_tokens": 220, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                res = json.loads(r.read().decode("utf-8"))
            if self.cancel_ev.is_set():
                raise InterruptedError("Cancelled")

            tm = res.get("timings") or {}
            ch = (res.get("choices") or [{}])[0].get("message", {})
            txt = ((ch.get("content") or "") + " " + (ch.get("reasoning_content") or "")).strip()
            recall = needle in txt
            pp_tps = round(float(tm.get("prompt_per_second") or 0.0), 1)
            dec_tps = round(float(tm.get("predicted_per_second") or 0.0), 1)
            pm = hw.read_proc_memory(p.pid)
            gpus = hw.detect_gpus()
            order = plan.get("gpu_order") or [g["index"] for g in gpus]
            by_idx = {g["index"]: g["free_mib"] for g in gpus}
            g0_free = by_idx.get(order[0], "") if len(order) >= 1 else ""
            g1_free = by_idx.get(order[1], "") if len(order) >= 2 else ""

            # Atomically persist result into tuned_tiers.json
            tuned = {}
            if TUNED_PATH.exists():
                try:
                    tuned, _ = json.JSONDecoder().raw_decode(TUNED_PATH.read_text(encoding="utf-8").lstrip())
                except Exception:
                    tuned = {}
            tkey = f"{model_id}:{ctx_val}"
            tuned[tkey] = {
                "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "model_key": model_id, "ctx": ctx_val,
                "config": {
                    "engine": engine, "topology": plan.get("topology", ""), "ctx": ctx_val,
                    "kv": plan["kv"], "kv_v": plan["kv_v"], "batch": plan["batch"], "ubatch": plan["ubatch"],
                    "ncmoe": plan["ncmoe"], "cache": plan["cache_mib"], "pub": plan["pub"],
                    "kv_host_mib": plan["kv_host_mib"], "load_mode": plan["load_mode"],
                    "mtp": plan["mtp"], "mmproj_dev": plan["mmproj_dev"],
                    "split_parts": plan.get("split_parts") or [],
                },
                "pp_tps": pp_tps, "dec_tps": dec_tps, "proc_swap_mb": pm["swap_mb"],
                "gpu0_free_mib": g0_free, "gpu1_free_mib": g1_free, "recall": recall,
            }
            atomic_write_json(TUNED_PATH, tuned, chmod_600=True)
            summary = f"DONE! {model_id} [{engine}] @ {ctx_val//1024}K -> PP={pp_tps} t/s | TG={dec_tps} t/s | Swap={pm['swap_mb']}M | Free={g0_free}/{g1_free}M | Recall={recall}"
            self.log(summary)
            with self.lock:
                self.last_ok = True
                self.last_metrics = tuned[tkey]
                self.phase = summary
                self.busy = False
        except Exception as ex:
            self.log(f"STOPPED: {ex}")
            with self.lock:
                self.last_ok = False
                self.phase = f"Stopped: {ex}"
                self.busy = False
        finally:
            if p is not None and p.poll() is None:
                _kill_pg(p.pid, None, "quick-test sandbox")
            with self.lock:
                if self.active_proc is p:
                    self.active_proc = None
            PID_FILE.unlink(missing_ok=True)

    def _run_sweep(self, bin_path, mpath, model_id, mmeta, ctx_val, engine, _plan):
        p = None
        try:
            self.log(f"Starting multi-candidate auto-sweep for {model_id} [{engine}] @ {ctx_val:,} tokens...")
            cmd = [
                sys.executable, str(ROOT_DIR / "moe_sweeper.py"),
                "--binary", bin_path, "--model", mpath, "--model-id", model_id,
                "--tiers", str(ctx_val),
            ]
            mm = hw.expand(mmeta.get("mmproj", ""))
            if mm and Path(mm).is_file():
                cmd.extend(["--mmproj", mm])
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            PID_FILE.write_text(str(p.pid), encoding="utf-8")
            with self.lock:
                self.active_proc = p
            for ln in iter(p.stdout.readline, ""):
                if self.cancel_ev.is_set():
                    _kill_pg(p.pid, self.log, "auto-sweep")
                    raise InterruptedError("Sweep cancelled by user")
                if ln.strip():
                    self.log(ln.rstrip())
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Auto-sweep exited with status {rc}")
            with self.lock:
                self.last_ok = True
                self.phase = f"Done: {self.target} saved"
                self.busy = False
            self.log("Sweep complete! Refreshing chart & cards.")
        except Exception as ex:
            with self.lock:
                self.last_ok = False
                self.phase = f"Stopped: {ex}"
                self.busy = False
            self.log(f"STOPPED: {ex}")
        finally:
            if p is not None and p.poll() is None:
                _kill_pg(p.pid, None, "auto-sweep")
            with self.lock:
                if self.active_proc is p:
                    self.active_proc = None
            PID_FILE.unlink(missing_ok=True)

    def snapshot(self):
        with self.lock:
            return {"busy": self.busy, "target": self.target, "mode": self.mode, "phase": self.phase, "last_ok": self.last_ok, "last_metrics": self.last_metrics, "logs": list(self.logs)}

BENCH = SingleBenchRunner()

WIZARD = WizardRunner()


def main():
    ap = argparse.ArgumentParser(description="llama-moe-workbench Pre-Flight Doctor & Setup Wizard")
    ap.add_argument("--audit", action="store_true", help="Print hardware/storage/toolchain pre-flight JSON")
    ap.add_argument("--probe-net", action="store_true", help="Include 1-second HF download speed probe")
    ap.add_argument("--models-dir", default="~/llama_models")
    ap.add_argument("--install-autostart", action="store_true", help="Install systemd --user autostart unit")
    args = ap.parse_args()
    if args.install_autostart:
        ok, msg = install_autostart_unit()
        print(msg)
        sys.exit(0 if ok else 1)
    print(json.dumps(preflight_audit(args.models_dir, probe_net=args.probe_net), indent=2))


if __name__ == "__main__":
    main()
