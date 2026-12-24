# llama-moe-workbench

**Zero-dependency, hardware-aware auto-adaptive control panel, live thinking/screenshot monitor, and zero-swap auto-sweeper for running large Mixture-of-Experts (MoE) GGUF models on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server`) and [`Betelgeuse`](https://github.com/Betelgeuse-AI/Betelgeuse) (`bel-server`).**

> **Pure Python 3 standard library — `pip install` nothing.** Auto-detects your GPUs, VRAM, PCIe link speeds, RAM, and swap, then automatically finds, loads, and self-heals the fastest stable configuration for your machine.

Works with **Open WebUI**, **OpenCode**, **Cline**, **OpenSky**, and any OpenAI-compatible client across **Qwen**, **DeepSeek**, **Mixtral**, **GLM**, **Llama 4**, and other GGUF models.

---

## Problems This Solves (Why People Use It)

- **"I want a one-click installer that downloads models, builds the fastest engine, tests everything up front, and resumes if my PC crashes."**
  Open the built-in **Setup Wizard** tab (`setup_wizard.py`): it scans your GPUs, RAM, and drive type (**NVMe vs SATA SSD vs HDD**), gives an honest upfront ETA, lets you pick **Uncensored / Standard / Both / Custom** models, downloads via resumable verified `.part` transfers, natively compiles our patched **[`thewittyrobin/Betelgeuse` (`workbench-tuned`)](https://github.com/thewittyrobin/Betelgeuse/tree/workbench-tuned)** or stock `llama.cpp`, batch-tunes every model with thermal/swap watchdogs + crash-resume checkpoints (`wizard_state.json`), and displays **Quick** (Easy Mode) vs. **Extensive** (Advanced Mode) benchmark breakdowns.
- **"I don't know how to load a large MoE GGUF model on my GPUs (`--tensor-split`, `-ncmoe`, `-ot`, `-ctk/-ctv`)."**
  `moe_control.py` probes your live free VRAM, ranks your fastest PCIe GPU as `CUDA0`, estimates how many MoE layers to offload, and generates the exact `models.ini` + launch config automatically.
- **"`failed to allocate compute pp buffers` or `CUDA out of memory` when desktop apps/browsers are open."**
  Before loading, `moe_control.py` measures **actual live free VRAM** and runs an **8-attempt multi-knob self-healing loop**:
  `tensor-split balance` → `prefill-ubatch trim (1024→512→256)` → `MoE CPU offload bump (ncmoe += 2)` → `MoE cache trim` → `GPU→CPU vision fallback` → `CUDA-Graph headroom floor check (>= 256 MiB)` → live inference sanity check, with automatic rollback on failure.
- **"My PC freezes or swaps 8+ GB to disk when loading MoE models on 32 GB RAM."**
  Uses `--load-mode dio --lazy-mode on` (Direct I/O selective host pinning when supported, else `mmap`), asymmetric `q8_0/q4_0` KV cache, and enforces hard zero-swap gates in `moe_sweeper.py` (`nice -n 19 ionice -c 3`).
- **"I can't see what my local agent (OpenCode / Cline / OpenSky) is thinking or looking at."**
  Built-in **Single-Window Live Monitor & Transparent Tap Proxy (`:18088 → :18081`)** displays incoming screenshots as thumbnails, live streaming `reasoning_content` / `<think>` tokens, replies, and tool calls — and **transparently upgrades non-streaming (`stream: false`) requests to SSE upstream** so you watch thoughts stream live while clients still receive standard JSON.
- **"Running two tools (e.g. Cline/OpenCode + a desktop vision agent) wipes the KV cache every turn."**
  Built-in **Custom Multi-Slot KV Controls (`--parallel 1–8`, `--kv-unified`, `--no-cache-idle-slots`)** keep multiple apps hot simultaneously in one shared VRAM pool with automatic prefix routing (LCP similarity) — zero client code changes required.
- **"Vision screenshots take 20+ seconds on CPU."**
  **Dynamic GPU Vision Auto-Placement** automatically puts `mmproj` on whichever GPU has the most free VRAM (`--mmproj-offload --mmproj-device CUDA0/CUDA1`), cutting screenshot encoding from ~21s to ~4–6s, with automatic CPU fallback if VRAM gets tight.

---

## 3-Step Quickstart

### 1. Clone and inspect your detected hardware

    git clone https://github.com/thewittyrobin/llama-moe-workbench.git
    cd llama-moe-workbench
    python3 hw_detect.py

### 2. Configure your binaries and GGUF models

    cp config.example.json config.local.json

Edit `config.local.json` to point to your `llama-server` or `bel-server` binary and GGUF model path(s) (or choose **"Custom GGUF Path..."** directly inside the Web UI).

*Works with `systemd --user` automatically if available, or seamlessly runs `llama-server`/`bel-server` as a managed subprocess on any Linux / WSL2 / container setup (`"process_mode": "auto"`).*

### 3. Launch the Auto-Adaptive Control Panel & Live Tap Proxy

    python3 moe_control.py

- **Control Panel & Live Monitor:** `http://127.0.0.1:8788`
- **Live Tap Proxy (for Open WebUI / OpenCode / Cline / OpenSky):** `http://127.0.0.1:18088/v1` *(plain `http://`, API key blank)*

### Optional: Run the Zero-Swap Pruned Auto-Sweeper

Find the mathematically fastest zero-swap, passkey-verified config for every context tier (`32K`–`1M`) on your exact hardware:

    python3 moe_sweeper.py \
      --binary /path/to/bel-server \
      --model /path/to/model.gguf \
      --tiers 32k,64k,128k,256k,512k,1m

Results are written to `sweep_results.csv` and `tuned_tiers.json` (automatically picked up by `moe_control.py`).

---

## Real-World Verified Results (Mixed Dual-GPU Consumer Rig)

Measured on **RTX 5060 Ti (16 GB, PCIe 4.0 x8) + RTX 3070 Ti (8 GB, PCIe 3.0 x4) + Ryzen 5 5600X + 31 GiB RAM** running **Qwen4-35B-A3B** (`q8_0/q4_0` KV, `--load-mode dio --lazy-mode on`, entropy-guided `-ot`, probabilistic MTP, `BEL_LAYER_MAJOR=1`, `0.0 MiB` swap):

| Workload / Model | Context | Cold Prefill | Decode (`temp=1.0`) | GPU Vision (`mmproj-BF16`) | `VmSwap` |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B UD-Q4_K_XL** (256K daily driver) | `262K` | **`1,713 t/s`** | **`64 t/s`** shallow / **`44–58 t/s`** @ 74K–124K | **`4.2s`** (`CUDA1`, `5.0×` vs CPU) | `0.0 MiB` |
| **Qwen4-35B UD-Q5_K_XL** (131K–256K max IQ) | `131K–256K` | **`1,774 t/s`** | **`58 t/s`** shallow / **`45 t/s`** @ 117K | **`5.8s`** (`CUDA0`, `3.7×` vs CPU) | `0.0 MiB` |
| **Qwen4-35B Stock UD-IQ4_XS** | `262K` | **`1,276 t/s`** | **`102 t/s`** shallow / **`46–54 t/s`** @ 124K | **`CUDA1`** | `0.0 MiB` |
| **Dual-App Hot KV** (`-np 2 --kv-unified --no-cache-idle-slots`) | `262K` shared | **`1,253 t/s`** | **`47 t/s`** · **`381 ms`** app switch (`14.7K` cached) | **`4.4s`** | `0.0 MiB` |

---

## FAQ & Troubleshooting

- **Why am I not seeing thoughts in the Live Monitor?**
  Make sure your client (Open WebUI, OpenCode, Cline, OpenSky) points to the **Tap Proxy** at `http://127.0.0.1:18088/v1` (plain `http://`, not `https://`), not `:18081/v1` directly.
- **Why does `llama-server` wipe my first app's KV cache when I use `--parallel 2 --kv-unified`?**
  `llama-server` enables `--cache-idle-slots` by default, which clears idle slots under `--kv-unified`. `moe_control.py` automatically sets `--no-cache-idle-slots` + `--cache-ram 0` when using unified multi-slot KV so both apps stay hot in VRAM.
- **Can I use this with stock `llama.cpp` (without Betelgeuse)?**
  Yes! `hw_detect.py` probes `<binary> --help` and only emits flags your binary actually supports. Betelgeuse-only options (`--moe-cache-mib`, `--prefill-ubatch`, `BEL_LAYER_MAJOR=1`) are automatically omitted on stock `llama-server`.
- **Does it require `systemd`?**
  No. Set `"process_mode": "auto"` (default) or `"subprocess"` in `config.local.json` and `moe_control.py` will manage `llama-server`/`bel-server` directly.

---

## Privacy & Online Data Disclosure (Offline by Default)

- **Zero background internet calls:** `moe_control.py` operates 100% offline on `127.0.0.1`.
- **Manual-only Hugging Face fetch:** live model-card metrics (downloads, likes, license, published `MMLU-Pro`/`GPQA`/`SWE-bench`/`IFEval` scores) are fetched from `https://huggingface.co` **only when you explicitly click `Fetch HF Metrics`** (or start a download in the Setup Wizard), and cached locally in gitignored `hf_metrics_cache.json`.

## Security Hardening (Built-In)

Running local AI control panels alongside everyday web browsing carries real localhost risks (cross-site CSRF, DNS rebinding, and INI/systemd injection). `moe_control.py` protects against all of them out of the box:

- **Strict Loopback Binding & Anti-DNS-Rebinding:** binds strictly to `127.0.0.1` (refuses `0.0.0.0`/LAN unless `--allow-remote` is explicitly passed) and validates the HTTP `Host` header on every `:8788` and `:18088` request.
- **Per-Session 256-Bit CSRF Token + `Origin`/`Referer` Checks:** every state-changing `POST` endpoint requires both same-origin headers and a cryptographic `X-Workbench-Token` generated fresh on startup.
- **Anti-Injection Input Validation:** rejects newlines/control characters, enforces `.gguf` + existing-file checks, locks executable binaries to `config.local.json` only, caps request body sizes, and sets `0600` file permissions on written configs.
- **Tap Proxy Endpoint Allowlist & Privacy Pause:** `:18088` only forwards inference endpoints (`/v1/*`, `/health`, `/models`, `/props`, `/tokenize`, `/detokenize`) and includes a one-click **Pause Capture** button so prompts/screenshots aren't stored in RAM when desired.
- **Hardened Browser Headers:** `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and strict `Content-Security-Policy`.

## License
MIT
