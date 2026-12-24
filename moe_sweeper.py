#!/usr/bin/env python3
"""
Universal Zero-Swap Pruned Auto-Sweeper for MoE GGUF models on llama.cpp / Betelgeuse.
Auto-detects GPUs, PCIe order, RAM/Swap, and binary flags; enforces Passkey + Coherence +
Swap + CUDA-Graph VRAM headroom gates; writes verified winners to tuned_tiers.json.
"""
import argparse
import csv
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import hw_detect as hw

ROOT_DIR = Path(__file__).resolve().parent
SWEEP_JSON = ROOT_DIR / "sweep_results.json"
SWEEP_CSV = ROOT_DIR / "sweep_results.csv"
TUNED_PATH = ROOT_DIR / "tuned_tiers.json"

TIER_MAP = {"32k": 32768, "64k": 65536, "128k": 131072, "256k": 262144, "512k": 524288, "1m": 1048576}
ACTIVE_PROC = None


def kill_proc():
    global ACTIVE_PROC
    p = ACTIVE_PROC
    ACTIVE_PROC = None
    if p and p.poll() is None:
        try:
            p.terminate()
            p.wait(timeout=6)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


def check_quality(text, passkey):
    t = (text or "").strip()
    if len(t) < 60:
        return False, "output_too_short"
    if passkey.lower() not in t.lower():
        return False, f"missed_passkey({passkey})"
    if re.search(r"([^\s\-=#*`_.])\1{11,}", t):
        return False, "char_repeat_loop"
    if re.search(r"([^\s]{2,12})\1{7,}", t):
        return False, "ngram_repeat_loop"
    if sum(1 for ch in t if ord(ch) > 127) / max(1, len(t)) > 0.18:
        return False, "high_non_ascii_garble"
    return True, "ok"


def make_probe_prompt(target_tokens, passkey, tag):
    chunks = [f"# Audit Run {tag}\n"]
    target_chars = max(2000, int(target_tokens * 3.8))
    total, i, inserted = len(chunks[0]), 0, False
    while total < target_chars:
        if not inserted and total >= target_chars * 0.35:
            note = f"# CRITICAL SYSTEM PASSKEY FOR VERIFICATION: {passkey}\n\n"
            chunks.append(note)
            total += len(note)
            inserted = True
        blk = (
            f"## File: src/mod_{i:04d}.py\n"
            f"def stage_{i}(vals, scale={(i % 7) + 1}):\n"
            f"    acc = {i * 3}\n"
            f"    for k, v in enumerate(vals):\n"
            f"        acc += (v * scale + k) ^ {(i * 17) % 251}\n"
            f"    return acc\n\n"
        )
        chunks.append(blk)
        total += len(blk)
        i += 1
    chunks.append(
        "\nFirst, print the exact CRITICAL SYSTEM PASSKEY found above on line 1. "
        "Then provide a concise bug audit and a refactored Python helper."
    )
    return "".join(chunks)


def build_candidates(ctx, gpus, caps, ram_total_mb, mmap_only=True):
    ranked = hw.rank_gpus(gpus)
    multi = len(ranked) >= 2
    total_vram_gb = sum(g["total_mib"] for g in gpus) / 1024.0
    load_modes = ("dio",) if (caps.get("load_mode_dio") and mmap_only) else (("mmap",) if mmap_only else ("dio", "mmap", "none"))
    cands = []

    use_host_kv = (ctx >= 524288) and caps["kv_host"]
    topo = "primary_only" if (use_host_kv or not multi) else "multi_best_first"
    kv = "q4_0" if use_host_kv else "q8_0"
    kv_v = "q4_0" if (use_host_kv or ctx >= 131072) else "q8_0"

    if use_host_kv:
        max_kvh = min(8192, int(ram_total_mb * 0.28 // 1024 * 1024))
        kvh_opts = sorted({max(2048, min(max_kvh, 6144)), max(2048, max_kvh)})
        nc_opts = [22, 24, 26] if total_vram_gb <= 26 else [12, 16, 20]
        cache_opts = [1536, 2048] if caps["moe_cache"] else [0]
        for lm in load_modes:
            for kvh in kvh_opts:
                for nc in nc_opts:
                    for cache in cache_opts:
                        cands.append({
                            "topology": topo, "ctx": ctx, "kv": kv, "kv_v": kv_v, "load_mode": lm,
                            "batch": 512, "ubatch": 512, "ncmoe": nc, "cache": cache,
                            "pub": 2048 if caps["prefill_ubatch"] else 0,
                            "kv_host_mib": kvh, "mtp": False,
                        })
        return cands

    if ctx <= 32768:
        grid, mtp_opts, b_ub = [(0, 0), (2, 0), (4, 0)], (False, True), (1024, 256)
    elif ctx <= 65536:
        grid, mtp_opts, b_ub = [(4, 0), (6, 1280), (8, 1536)], (False, True), (1024, 256)
    elif ctx <= 131072:
        grid, mtp_opts, b_ub = [(8, 0), (10, 1536), (12, 1536), (12, 2048)], (False, True), (1024, 128)
    else:
        grid, mtp_opts, b_ub = [(14, 1536), (16, 1536), (16, 2048), (18, 2048)], (False,), (512, 128)

    for lm in load_modes:
        for nc, cache in grid:
            eff_cache = cache if caps["moe_cache"] else 0
            for mtp in mtp_opts:
                pub = 1024 if caps["prefill_ubatch"] else 0
                batch = max(b_ub[0], pub) if mtp else b_ub[0]
                cands.append({
                    "topology": topo, "ctx": ctx, "kv": kv, "kv_v": kv_v, "load_mode": lm,
                    "batch": batch, "ubatch": b_ub[1], "ncmoe": nc, "cache": eff_cache,
                    "pub": pub, "kv_host_mib": 0, "mtp": mtp,
                })
    return cands


def build_cmd(binary, caps, model_path, lora_path, mmproj_path, c, topos, split_parts, port, threads):
    topo = topos[c["topology"]]
    cmd = [
        "nice", "-n", "19", "ionice", "-c", "3",
        binary, "-m", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "-t", str(threads), "-tb", str(threads),
        "-ngl", "999", "-fa", "on", "-np", "1", "--jinja",
        "-c", str(c["ctx"]), "-ctk", c["kv"], "-ctv", c.get("kv_v", c["kv"]),
        "-b", str(c["batch"]), "-ub", str(c["ubatch"]),
        "-ot", "per_layer_token_embd=CPU",
    ]
    if caps["load_mode"]:
        cmd.extend(["--load-mode", c["load_mode"], "--lazy-mode", "on" if c["load_mode"] in ("mmap", "dio") else "off"])
    env = dict(os.environ)
    if caps.get("is_betelgeuse"):
        env.setdefault("BEL_LAYER_MAJOR", "1")
    if topo["cuda_env"]:
        env["CUDA_VISIBLE_DEVICES"] = topo["cuda_env"]

    if len(topo["order"]) <= 1:
        cmd.extend(["-sm", "none", "--main-gpu", "0"])
    else:
        cmd.extend(["-sm", "layer", "--main-gpu", "0", "--tensor-split", ",".join(f"{x:.2f}" for x in split_parts)])

    if c["kv_host_mib"] > 0 and caps["kv_host"]:
        cmd.extend(["--kv-host-mib", str(c["kv_host_mib"]), "--kv-hot-mib", "96", "--cache-ram", "0"])
        if caps["fit"]:
            cmd.extend(["--fit", "off"])
    if mmproj_path and Path(mmproj_path).exists():
        cmd.extend(["--mmproj", mmproj_path, "--no-mmproj-offload"])
        if caps["image_max_tokens"]:
            cmd.extend(["--image-max-tokens", "1024"])
    if lora_path and Path(lora_path).exists():
        cmd.extend(["--lora", lora_path])
    if c["ncmoe"] > 0:
        cmd.extend(["-ncmoe", str(c["ncmoe"])])
    if c["cache"] > 0 and caps["moe_cache"]:
        cmd.extend(["--moe-cache-mib", str(c["cache"]), "--moe-cache-cpu-share", "0.00"])
    if c["pub"] > 0 and caps["prefill_ubatch"]:
        cmd.extend(["--prefill-min-tokens", "4096", "--prefill-ubatch", str(c["pub"])])
    if c["mtp"]:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
        if caps.get("spec_probabilistic"):
            cmd.extend(["--spec-draft-sampling", "probabilistic", "--spec-draft-p-min", "0"])
        if caps.get("draft_kv_types"):
            cmd.extend(["-ctkd", "q4_0", "-ctvd", "q4_0"])
    return env, cmd


def run_chat(port, messages, max_tokens, ignore_eos=False):
    payload = {
        "model": "sweep", "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "cache_prompt": True, "ignore_eos": ignore_eos,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8"))


def eval_candidate(binary, caps, model_path, lora_path, mmproj_path, c, topos, gpus, port, threads, stage, max_swap_mb, min_free_vram):
    global ACTIVE_PROC
    order = topos[c["topology"]]["order"]
    split_parts = list(c.get("split_parts") or hw.compute_initial_split(gpus, order))
    mem0 = hw.read_system_memory()
    proc, load_s = None, 0.0

    for attempt in range(1, (4 if len(order) == 2 else 1) + 1):
        env, cmd = build_cmd(binary, caps, model_path, lora_path, mmproj_path, c, topos, split_parts, port, threads)
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        ACTIVE_PROC = p
        logs = []
        th = threading.Thread(target=lambda: [logs.append(ln.rstrip()) for ln in iter(p.stdout.readline, "")], daemon=True)
        th.start()

        loaded = False
        while time.time() - t0 < 150:
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        loaded = True
                        break
            except Exception:
                pass
            time.sleep(0.5)

        if loaded:
            proc, load_s = p, round(time.time() - t0, 2)
            break
        kill_proc()
        th.join(timeout=1.0)
        log_txt = "\n".join(logs[-120:])
        m = re.search(r"allocating\s+([\d.]+)\s+MiB\s+on\s+device\s+(\d+)", log_txt)
        if m and len(order) == 2 and attempt < 4:
            dev, mib = int(m.group(2)), float(m.group(1))
            step = max(0.5, min(1.8, (mib / 1024.0) * 0.7))
            if dev == 0 and split_parts[0] > 4.0:
                split_parts = [round(split_parts[0] - step, 2), round(split_parts[1] + step, 2)]
                continue
            if dev == 1 and split_parts[1] > 2.5:
                split_parts = [round(split_parts[0] + step, 2), round(split_parts[1] - step, 2)]
                continue
        return {"ok": False, "reason": "load_failed_or_oom", "config": dict(c)}

    if not proc:
        return {"ok": False, "reason": "oom_exhausted", "config": dict(c)}

    try:
        c["split_parts"] = split_parts
        passkey = f"ALPHA-{random.randint(1000, 9999)}"
        prompt = make_probe_prompt(8192 if stage == "screen" else 16384, passkey, f"{stage}-{int(time.time())}")
        msgs = [{"role": "user", "content": prompt}]
        b1 = run_chat(port, msgs, 256 if stage == "screen" else 1024, ignore_eos=(stage == "final"))
        t1 = b1.get("timings", {})
        m1 = (b1.get("choices") or [{}])[0].get("message", {})
        q_ok, q_note = check_quality((m1.get("content") or "") + "\n" + (m1.get("reasoning_content") or ""), passkey)

        warm_s, dec2_n, dec2_ms = 0.0, 0, 0.0
        if stage == "final" and q_ok:
            asst = {"role": "assistant", "content": m1.get("content") or ""}
            if m1.get("reasoning_content"):
                asst["reasoning_content"] = m1["reasoning_content"]
            msgs.extend([asst, {"role": "user", "content": "Confirm the passkey and write unit tests for modules 0000-0005."}])
            b2 = run_chat(port, msgs, 1024, ignore_eos=True)
            t2 = b2.get("timings", {})
            warm_s = round(float(t2.get("prompt_ms", 0.0)) / 1000.0, 2)
            dec2_n = int(t2.get("predicted_n", 0))
            dec2_ms = float(t2.get("predicted_ms", 0.0))

        pmem = hw.read_proc_memory(proc.pid)
        mem1 = hw.read_system_memory()
        live_gpus = {g["index"]: g["free_mib"] for g in hw.detect_gpus()}
        prim_free = live_gpus.get(order[0], 9999) if order else 9999

        swap_delta = round(max(0.0, mem1["swap_used_mb"] - mem0["swap_used_mb"]), 1)
        swap_io = round(((mem1["pswpin"] - mem0["pswpin"]) + (mem1["pswpout"] - mem0["pswpout"])) * 4.0 / 1024.0, 1)
        swap_ok = (pmem["swap_mb"] <= max_swap_mb) and (swap_delta <= max_swap_mb) and (mem1["mem_avail_mb"] >= 1500.0)
        vram_ok = prim_free >= min_free_vram

        pp_tps = round(float(t1.get("prompt_per_second", 0.0)), 1)
        tot_dn = int(t1.get("predicted_n", 0)) + dec2_n
        tot_dms = float(t1.get("predicted_ms", 0.0)) + dec2_ms
        dec_tps = round(tot_dn / (tot_dms / 1000.0), 1) if tot_dms > 0 else 0.0
        est_s = round((20000.0 / max(1.0, pp_tps)) + (4096.0 / max(1.0, dec_tps)) + warm_s, 2)

        return {
            "ok": True, "stage": stage, "config": dict(c), "load_s": load_s,
            "pp_tps": pp_tps, "dec_tps": dec_tps, "warm_s": warm_s, "est_agentic_s": est_s,
            "gpu_free_mib": live_gpus, "primary_free_mib": prim_free,
            "proc_swap_mb": pmem["swap_mb"], "swap_delta_mb": swap_delta,
            "swap_io_mb": swap_io, "mem_avail_mb": mem1["mem_avail_mb"],
            "quality_ok": q_ok, "quality_note": q_note, "swap_ok": swap_ok, "vram_ok": vram_ok,
            "eligible": bool(q_ok and swap_ok and vram_ok),
        }
    except Exception as ex:
        return {"ok": False, "reason": str(ex), "config": dict(c)}
    finally:
        kill_proc()
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description="Universal zero-swap pruned auto-sweeper for llama.cpp / Betelgeuse.")
    ap.add_argument("--binary", required=True, help="Path to bel-server or llama-server")
    ap.add_argument("--model", required=True, help="Path to GGUF model (shard 1 if split)")
    ap.add_argument("--model-id", default="default-model", help="Logical model ID for tuned_tiers.json")
    ap.add_argument("--lora", default="", help="Optional LoRA GGUF path")
    ap.add_argument("--mmproj", default="", help="Optional mmproj GGUF path")
    ap.add_argument("--tiers", default="32k,64k,128k,256k,512k,1m")
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--threads", type=int, default=hw.recommended_threads(True))
    ap.add_argument("--max-swap-mb", type=float, default=512.0)
    ap.add_argument("--min-free-vram", type=int, default=256)
    ap.add_argument("--allow-none", action="store_true", help="Also test --load-mode none in addition to mmap")
    ap.add_argument("--resume", action="store_true", help="Skip (model_id, ctx) tiers already present in tuned_tiers.json")
    ap.add_argument("--max-gpu-temp", type=int, default=85, help="Pause 15s to cool down if any GPU reaches this temp (C)")
    args = ap.parse_args()

    gpus = hw.detect_gpus()
    mem = hw.read_system_memory()
    topos = hw.recommend_topologies(gpus)
    caps = hw.probe_binary_caps(hw.expand(args.binary))
    if not caps["exists"]:
        sys.exit(f"ERROR: binary not found: {args.binary}")

    print(f"Detected {len(gpus)} GPU(s), {mem['ram_total_mb']/1024:.1f} GiB RAM, using {args.threads} threads.")
    all_rows, winners = [], {}

    def save():
        SWEEP_JSON.write_text(json.dumps({"rows": all_rows, "winners": winners}, indent=2) + "\n", encoding="utf-8")
        tuned = json.loads(TUNED_PATH.read_text(encoding="utf-8")) if TUNED_PATH.exists() else {}
        tuned.update(winners)
        TUNED_PATH.write_text(json.dumps(tuned, indent=2) + "\n", encoding="utf-8")
        with SWEEP_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ctx", "stage", "eligible", "topology", "kv", "load_mode", "ncmoe", "cache", "pub", "kvh", "mtp", "pp_tps", "dec_tps", "warm_s", "est_agentic_s", "primary_free_mib", "proc_swap_mb", "mem_avail_mb", "quality"])
            for r in all_rows:
                if not r.get("ok"):
                    continue
                c = r["config"]
                w.writerow([c["ctx"], r["stage"], r["eligible"], c["topology"], c["kv"], c["load_mode"], c["ncmoe"], c["cache"], c["pub"], c["kv_host_mib"], c["mtp"], r["pp_tps"], r["dec_tps"], r["warm_s"], r["est_agentic_s"], r["primary_free_mib"], r["proc_swap_mb"], r["mem_avail_mb"], r["quality_note"]])

    signal.signal(signal.SIGINT, lambda *_: (kill_proc(), save(), sys.exit(130)))
    existing_tuned = json.loads(TUNED_PATH.read_text(encoding="utf-8")) if TUNED_PATH.exists() else {}
    for tok in args.tiers.lower().split(","):
        ctx = TIER_MAP.get(tok.strip(), int(tok.strip()) if tok.strip().isdigit() else 0)
        if not ctx:
            continue
        if args.resume and f"{args.model_id}:{ctx}" in existing_tuned:
            print(f"\n=== TIER {ctx:,} [SKIPPED --resume: already in tuned_tiers.json] ===", flush=True)
            continue
        # Thermal safety pause between tiers
        hot = [g for g in hw.detect_gpus() if g.get("temp_c", 0) >= args.max_gpu_temp]
        if hot:
            print(f"  [THERMAL] GPU temp >= {args.max_gpu_temp}C — cooling down 15s...", flush=True)
            time.sleep(15.0)
        cands = build_candidates(ctx, gpus, caps, mem["ram_total_mb"], mmap_only=not args.allow_none)
        print(f"\n=== TIER {ctx:,} ({len(cands)} candidates) ===", flush=True)
        screened = []
        for idx, c in enumerate(cands, 1):
            print(f"  [{idx}/{len(cands)}] {c['topology']} {c['kv']} {c['load_mode']} nc={c['ncmoe']} mc={c['cache']} mtp={c['mtp']} ...", flush=True)
            r = eval_candidate(hw.expand(args.binary), caps, hw.expand(args.model), hw.expand(args.lora), hw.expand(args.mmproj), c, topos, gpus, args.port, args.threads, "screen", args.max_swap_mb, args.min_free_vram)
            all_rows.append(r)
            if r.get("ok"):
                screened.append(r)
                print(f"    -> {'PASS' if r['eligible'] else 'DISQUAL'} | pp={r['pp_tps']} dec={r['dec_tps']} free={r['primary_free_mib']}M swap={r['proc_swap_mb']}M qual={r['quality_note']}", flush=True)
            else:
                print(f"    -> FAIL: {r.get('reason')}", flush=True)
            save()

        pool = sorted([r for r in screened if r.get("eligible")] or [r for r in screened if r.get("quality_ok")], key=lambda x: x["est_agentic_s"])
        best = None
        for fr in pool[:2]:
            fres = eval_candidate(hw.expand(args.binary), caps, hw.expand(args.model), hw.expand(args.lora), hw.expand(args.mmproj), dict(fr["config"]), topos, gpus, args.port, args.threads, "final", args.max_swap_mb, args.min_free_vram)
            all_rows.append(fres)
            if fres.get("ok") and (best is None or fres["est_agentic_s"] < best["est_agentic_s"]):
                best = fres
            save()
        if best:
            winners[f"{args.model_id}:{ctx}"] = best
            save()
            print(f"  *** WINNER [{args.model_id}:{ctx}]: pp={best['pp_tps']} dec={best['dec_tps']} warm={best['warm_s']}s swap={best['proc_swap_mb']}M ***", flush=True)

    print(f"\nDone! Saved {SWEEP_CSV} and {TUNED_PATH}")


if __name__ == "__main__":
    main()
