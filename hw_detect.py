#!/usr/bin/env python3
"""
Hardware, PCIe, RAM/Swap, GGUF shard size, systemd, and binary capability auto-detection.
Python 3 standard library only — zero external dependencies.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
LOCAL_CFG = ROOT_DIR / "config.local.json"
EXAMPLE_CFG = ROOT_DIR / "config.example.json"

QWEN4_35B_HIGH_ENTROPY = [0, 1, 2, 14, 18]


def expand(p):
    return str(Path(p).expanduser()) if p else ""


def has_systemd_user():
    if not shutil.which("systemctl"):
        return False
    try:
        r = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, text=True, timeout=3)
        return r.returncode == 0
    except Exception:
        return False


def load_config():
    src = LOCAL_CFG if LOCAL_CFG.exists() else EXAMPLE_CFG
    cfg = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
    cfg.setdefault("process_mode", "auto")
    cfg.setdefault("service_name", "llama-router.service")
    cfg.setdefault("ini_path", "~/.config/llama-routers/models.ini")
    cfg.setdefault("router_host", "127.0.0.1")
    cfg.setdefault("router_port", 18081)
    cfg.setdefault("ui_port", 8788)
    cfg.setdefault("tap_port", 18088)
    cfg.setdefault("sandbox_port", 18099)
    cfg.setdefault("binaries", {})
    cfg.setdefault("models", {})

    for key, exe in (("betelgeuse", "bel-server"), ("stock", "llama-server")):
        cur = expand(cfg["binaries"].get(key, ""))
        if not cur or not Path(cur).exists():
            found = shutil.which(exe)
            if found:
                cfg["binaries"][key] = found
    return cfg


def detect_gpus_with_status():
    """Return (gpus_list, error_message) so UI can explain NVML/driver mismatches cleanly."""
    fields = (
        "index,name,utilization.gpu,memory.used,memory.total,memory.free,"
        "temperature.gpu,pcie.link.gen.current,pcie.link.width.current,"
        "pcie.link.gen.max,pcie.link.width.max"
    )
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        if r.returncode != 0:
            msg = (r.stderr or r.stdout or f"nvidia-smi exited {r.returncode}").strip().splitlines()[0]
            return [], msg
    except FileNotFoundError:
        return [], "nvidia-smi not found (no NVIDIA driver detected)"
    except Exception as ex:
        return [], str(ex)

    def _i(v):
        try:
            return int(float(v))
        except Exception:
            return 0

    gpus = []
    for ln in r.stdout.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 11:
            gen_max = max(1, _i(p[9]))
            w_cur = max(1, _i(p[8]))
            gpus.append({
                "index": _i(p[0]),
                "name": p[1],
                "util_pct": _i(p[2]),
                "used_mib": _i(p[3]),
                "total_mib": _i(p[4]),
                "free_mib": _i(p[5]),
                "temp_c": _i(p[6]),
                "pcie_gen_cur": _i(p[7]),
                "pcie_width_cur": w_cur,
                "pcie_gen_max": gen_max,
                "pcie_width_max": _i(p[10]),
                "pcie_score": gen_max * w_cur,
            })
    return gpus, ""


def detect_gpus():
    return detect_gpus_with_status()[0]

def rank_gpus(gpus):
    """Order GPUs so largest VRAM + fastest PCIe link comes first (ideal CUDA0)."""
    return sorted(gpus, key=lambda g: (g["total_mib"], g["pcie_score"], g["free_mib"]), reverse=True)


def recommend_topologies(gpus):
    """Build hardware-specific CUDA_VISIBLE_DEVICES topologies dynamically."""
    if not gpus:
        return {"cpu_only": {"label": "CPU Only", "cuda_env": "", "order": []}}
    ranked = rank_gpus(gpus)
    primary = ranked[0]
    out = {
        "primary_only": {
            "label": f"Primary GPU Only (GPU {primary['index']}: {primary['name']}, {primary['total_mib']//1024}GB)",
            "cuda_env": str(primary["index"]),
            "order": [primary["index"]],
        }
    }
    if len(ranked) >= 2:
        order = [g["index"] for g in ranked]
        names = " + ".join(f"GPU{g['index']}({g['total_mib']//1024}GB)" for g in ranked)
        out["multi_best_first"] = {
            "label": f"Multi-GPU Best-First ({','.join(map(str, order))}: {names})",
            "cuda_env": ",".join(map(str, order)),
            "order": order,
        }
        nat_order = [g["index"] for g in gpus]
        if nat_order != order:
            out["multi_native"] = {
                "label": f"Multi-GPU Native Order ({','.join(map(str, nat_order))})",
                "cuda_env": "",
                "order": nat_order,
            }
    return out


def compute_initial_split(gpus, order, reserve_primary_mib=1800, reserve_other_mib=900):
    """Compute proportional tensor-split matching the given CUDA_VISIBLE_DEVICES order."""
    by_idx = {g["index"]: g for g in gpus}
    weights = []
    for pos, idx in enumerate(order):
        g = by_idx.get(idx)
        free = g["free_mib"] if g else 8000
        res = reserve_primary_mib if pos == 0 else reserve_other_mib
        weights.append(max(512.0, float(free - res)))
    tot = sum(weights) or 1.0
    return [round((w / tot) * 20.0, 2) for w in weights]


def estimate_model_size_gb(model_path):
    """Sum total size in GiB across single or multi-shard GGUF files."""
    if not model_path:
        return 0.0
    p = Path(expand(model_path))
    if not p.exists():
        return 0.0
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if m:
        prefix, _, total_s = m.groups()
        tot_b = 0
        for shard in p.parent.glob(f"{prefix}-*-of-{total_s}.gguf"):
            try:
                tot_b += shard.stat().st_size
            except Exception:
                pass
        if tot_b > 0:
            return round(tot_b / (1024.0 ** 3), 2)
    try:
        return round(p.stat().st_size / (1024.0 ** 3), 2)
    except Exception:
        return 0.0


def estimate_initial_ncmoe(model_gb, total_free_vram_gb, ctx, kv_k="q8_0", kv_v="q4_0", cache_mib=2048):
    """Physics-based starting estimate for CPU-offloaded MoE layers on arbitrary hardware."""
    if model_gb <= 0 or total_free_vram_gb <= 0:
        return 12 if ctx >= 131072 else 4
    # Rough KV + compute + safety headroom estimate (GiB)
    kv_factor = 0.012 if kv_k == "q8_0" and kv_v == "q8_0" else (0.009 if kv_k == "q8_0" else 0.0065)
    kv_gb = (ctx / 1024.0) * kv_factor
    overhead_gb = kv_gb + (cache_mib / 1024.0) + 1.6
    # Estimate active weights (~72% of GGUF if PLE table present, else ~95%)
    est_active_gb = model_gb * 0.78 if model_gb >= 26.0 else model_gb * 0.92
    deficit_gb = max(0.0, (est_active_gb + overhead_gb) - total_free_vram_gb)
    if deficit_gb <= 0.2:
        return 0
    per_layer_gb = max(0.35, min(0.85, est_active_gb / 40.0))
    return min(34, max(2, int(round(deficit_gb / per_layer_gb))))


def build_override_tensor(ncmoe, model_path="", high_entropy_layers=None, n_layers=40):
    """Build entropy-guided -ot expression if high-entropy layers are known, else base PLE offload."""
    layers = list(high_entropy_layers or [])
    if not layers and model_path and re.search(r"qwen[-_]?4.*35b", Path(model_path).name, re.I):
        layers = QWEN4_35B_HIGH_ENTROPY
    if ncmoe > 0 and layers:
        hi = set(layers)
        low = [str(i) for i in range(n_layers) if i not in hi][:ncmoe]
        if low:
            return f"per_layer_token_embd=CPU,blk\\.({'|'.join(low)})\\.ffn_.*_exps=CPU", True
    return "per_layer_token_embd=CPU", False


def read_system_memory():
    mem, vm = {}, {}
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) >= 2:
                mem[p[0].rstrip(":")] = int(p[1])
        for ln in Path("/proc/vmstat").read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) == 2 and p[0] in ("pswpin", "pswpout"):
                vm[p[0]] = int(p[1])
    except Exception:
        pass
    swap_tot = mem.get("SwapTotal", 0) / 1024.0
    swap_free = mem.get("SwapFree", 0) / 1024.0
    return {
        "ram_total_mb": round(mem.get("MemTotal", 0) / 1024.0, 1),
        "mem_avail_mb": round(mem.get("MemAvailable", 0) / 1024.0, 1),
        "swap_total_mb": round(swap_tot, 1),
        "swap_used_mb": round(swap_tot - swap_free, 1),
        "pswpin": vm.get("pswpin", 0),
        "pswpout": vm.get("pswpout", 0),
    }


def read_proc_memory(pid):
    out = {"rss_mb": 0.0, "swap_mb": 0.0, "lck_mb": 0.0}
    try:
        for ln in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) >= 2:
                if p[0] == "VmRSS:": out["rss_mb"] = round(int(p[1]) / 1024.0, 1)
                elif p[0] == "VmSwap:": out["swap_mb"] = round(int(p[1]) / 1024.0, 1)
                elif p[0] == "VmLck:": out["lck_mb"] = round(int(p[1]) / 1024.0, 1)
    except Exception:
        pass
    return out


def probe_binary_caps(binary_path):
    """Detect supported flags from `<binary> --help` for both llama.cpp and Betelgeuse."""
    caps = {
        "exists": False, "moe_cache": False, "prefill_ubatch": False,
        "kv_host": False, "mmproj_device": False, "image_max_tokens": False,
        "load_mode": False, "load_mode_dio": False, "lazy_mode": False,
        "fit": False, "dflash2": False, "kv_unified": False,
        "kv_unified_per_slot": False, "no_cache_idle_slots": False,
        "spec_probabilistic": False, "draft_kv_types": False,
        "is_betelgeuse": False,
    }
    if not binary_path or not Path(binary_path).exists():
        return caps
    caps["exists"] = True
    caps["is_betelgeuse"] = "bel-server" in Path(binary_path).name
    try:
        out = subprocess.run([binary_path, "--help"], capture_output=True, text=True, timeout=6).stdout
        caps["moe_cache"] = "--moe-cache-mib" in out
        caps["prefill_ubatch"] = "--prefill-ubatch" in out
        caps["kv_host"] = "--kv-host-mib" in out
        caps["mmproj_device"] = "--mmproj-device" in out
        caps["image_max_tokens"] = "--image-max-tokens" in out
        caps["load_mode"] = "--load-mode" in out
        caps["load_mode_dio"] = ("dio" in out and "--load-mode" in out)
        caps["lazy_mode"] = "--lazy-mode" in out
        caps["fit"] = "--fit" in out
        caps["dflash2"] = "draft-dflash2" in out
        caps["kv_unified"] = "--kv-unified" in out
        caps["kv_unified_per_slot"] = "--kv-unified-per-slot" in out
        caps["no_cache_idle_slots"] = "--no-cache-idle-slots" in out
        caps["spec_probabilistic"] = "--spec-draft-sampling" in out
        caps["draft_kv_types"] = "--cache-type-k-draft" in out
    except Exception:
        pass
    return caps


def recommended_threads(desktop_safe=True):
    logical = os.cpu_count() or 4
    phys_est = max(2, logical // 2)
    return max(2, phys_est - 2) if desktop_safe else phys_est


if __name__ == "__main__":
    gpus = detect_gpus()
    mem = read_system_memory()
    print(json.dumps({
        "systemd_user": has_systemd_user(),
        "cpu_threads_recommended": recommended_threads(True),
        "memory": mem,
        "gpus": gpus,
        "topologies": recommend_topologies(gpus),
    }, indent=2))
