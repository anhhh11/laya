# `laya-server` — Unified Zero-Python Laya Engine Binary

`laya-server` compiles `laya-core`, `laya-cpu` (Multi-ISA SIMD), `laya-wgpu` (Vulkan / Metal / DX12 / WebGPU), optional `laya-cuda` (`CUgraphExec` + dynamic `libcuda`/`libcublas` loading), the adaptive micro-batching HTTP server, Admin Model & Multi-LoRA Manager, and the embedded Browser WebGPU Playground into a single portable executable.

## Build

```bash
# Default portable build (Multi-ISA CPU + WebGPU + Embedded Playground)
cargo build --release -p laya-server

# Include dynamic NVIDIA CUDA backend (still runs on CPU/AMD/Intel hosts without NVIDIA drivers!)
cargo build --release -p laya-server --features cuda

# Cross-compile for Android ARM64 (e.g. Snapdragon 855 / LG V50)
cargo check -p laya-server --target aarch64-linux-android
```

## Subcommands

### 1. `doctor`
Inspect OS/CPU/SIMD tier, physical or Big.LITTLE performance cores, CUDA & WebGPU devices, RAM/VRAM, checkpoints, port availability, and run a 1-pass finite + deterministic self-test:

```bash
laya-server doctor --models-dir ~/laya_models
```

### 2. `benchmark`
Benchmark `short_x1`, `short_x3`, `long_x3`, and `batch16x3` across backends (`auto`, `all`, `cpu`, `webgpu`, `cuda`, `hybrid`), check cross-backend argmax & `max |dp|` parity, and print optimal `--device` / `--quant` / `--threads` flags:

```bash
laya-server benchmark --models-dir ~/laya_models --models multilingual --devices all
```

### 3. `predict`
Run one-shot structured CLI inference:

```bash
laya-server predict \
  --models-dir ~/laya_models \
  --state "Xin chào, đơn hàng #1042 bị trừ tiền hai lần" \
  --questions '{"dept":{"type":"choice","instructions":"Route ticket","criteria":{"billing":null,"tech":null}}}'
```

### 4. `serve`
Launch the full Laya HTTP API (`GET /health`, `POST /v1/route`, `POST /v1/systemone`, `POST /v1/systemone/batch`), Admin Model Manager (`/v1/admin/*`), and Browser WebGPU Playground (`GET /playground`):

```bash
# Default: preloads ONLY `multilingual` (~740 MB GPU VRAM / ~160 MB CPU Q8_0 RAM);
# `english` and `typed-decisions` stay unloaded until requested or loaded via Admin API / GUI.
laya-server serve --models-dir ~/laya_models --port 7885

# Strict single-checkpoint mode (never auto-load `english` on English text; route to resident `multilingual`):
laya-server serve --models-dir ~/laya_models --preload multilingual --lazy-auto-load=false

# 0 MB pure lazy startup + auto-unload after 15 minutes of inactivity:
laya-server serve --models-dir ~/laya_models --preload none --idle-unload-secs 900
```

#### Admin Model & Multi-LoRA Manager Endpoints
Protected by `Authorization: Bearer <LAYA_API_KEY>` when `LAYA_API_KEY` is set:
- `GET /v1/admin/models`: Lists all discovered checkpoints & LoRAs (`status`, `device`, `quant`, `memory_mb`, `idle_secs`, `path`).
- `POST /v1/admin/models/load`: `{"model": "english", "device": "auto", "quant": "q8_0"}` or `{"model": "multilingual:vi-support"}`.
- `POST /v1/admin/models/unload`: `{"model": "english"}` — frees RAM/VRAM immediately.
- `POST /v1/admin/reload`: Zero-downtime shadow load + 1-pass finite sanity check + atomic `ArcSwap` swap (also triggered by `SIGHUP`).

### 5. `export`
Export compact quantized `.layaq` (`q8_0`, `q4_0`, `w8a16`) bundles + tokenizer + optional LoRA + browser WebGPU SDK:

```bash
laya-server export --models-dir ~/laya_models --model multilingual --quant q8_0 --out ./dist/multilingual-q8
```
