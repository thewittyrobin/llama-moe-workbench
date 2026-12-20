# llama-moe-workbench

Zero-dependency (Python 3 standard library only) **hardware-aware control panel and pruned zero-swap auto-sweeper** for large Mixture-of-Experts (MoE) GGUF models on **llama.cpp** and **[Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse)** (`bel-server`).

Built to solve real-world multi-GPU consumer rig bottlenecks: mixed PCIe link speeds (e.g. PCIe 4.0 x8 + PCIe 3.0 x4), RAM/swap thrashing under pinned memory (`--load-mode none` vs `mmap`), CUDA-Graph VRAM floors (`>= 256 MiB`), speculative MTP buffer sizing (`batch >= prefill_ubatch`), and silent token corruption.

## Features
- **`hw_detect.py`** — Auto-detects all NVIDIA GPUs, VRAM, PCIe gen/lane bandwidth (ranking fastest/largest GPU as `CUDA0` via `CUDA_VISIBLE_DEVICES`), system RAM/swap, CPU cores, and binary capabilities via `--help` probing.
- **`moe_sweeper.py`** — Pruned two-stage auto-sweeper wrapped in `nice -n 19 ionice -c 3` (never freezes your desktop). Enforces three mandatory gates on every candidate:
  1. **Passkey + Coherence Gate** (rejects garbled output / repetition loops / failed recall)
  2. **Zero-Swap RAM Gate** (`VmSwap`, system swap growth, `pswpin`/`pswpout`, and `MemAvailable`)
  3. **VRAM Headroom Gate** (`>= 256 MiB` free on primary GPU to keep CUDA Graphs active, with automatic dual-GPU OOM split recovery)
  Outputs `sweep_results.csv` and `tuned_tiers.json`.
- **`moe_control.py`** — Local web UI (`http://127.0.0.1:8788`) that loads `tuned_tiers.json` winners, auto-configures `CUDA_VISIBLE_DEVICES`, `models.ini`, `Nice=10` systemd user units, GPU vision offloading (`--mmproj-device` on idle secondary GPUs at `512K-1M`), and rotating snapshots.

## Quickstart

1. Clone and inspect detected hardware:

    git clone https://github.com/thewittyrobin/llama-moe-workbench.git
    cd llama-moe-workbench
    python3 hw_detect.py

2. Copy `config.example.json` to `config.local.json` and point to your `bel-server` / `llama-server` binaries and GGUF models.

3. Find the fastest zero-swap configs for your hardware:

    python3 moe_sweeper.py \
      --binary /path/to/bel-server \
      --model /path/to/model.gguf \
      --tiers 32k,64k,128k,256k,512k,1m

4. Launch the Production Control Panel (`http://127.0.0.1:8788`):

    python3 moe_control.py

## Example Measured Results (Mixed Dual-GPU Rig: 16 GB PCIe 4.0 x8 + 8 GB PCIe 3.0 x4, 32 GB RAM, Qwen4-35B-A3B UD-IQ4_XS)
- **32K (`q8_0`, `mmap`, MTP):** `1,559 t/s` prefill, `75.0 t/s` decode, `0.0 MiB` swap
- **64K (`q8_0`, `mmap`, MTP):** `1,045 t/s` prefill, `83.8 t/s` decode, `0.0 MiB` swap (`22.4 GiB` free RAM)
- **128K (`q8_0`, `mmap`, MTP):** `909 t/s` prefill, **91.1 t/s** decode, `0.0 MiB` swap (`22.6 GiB` free RAM)
- **256K (`q8_0`, `mmap`):** `758 t/s` prefill, `41.6-47.5 t/s` decode, `0.0 MiB` swap (`23.0 GiB` free RAM)
- **1M (`q4_0` host-KV, primary GPU only):** `325 t/s` prefill, `29.1 t/s` decode, `0.0 MiB` swap (secondary GPU 100% free)

## License
MIT
