# Multimodal Laya Vision (`image` + Optional `text` Decisions)

Native single-forward-pass calibrated decisions (`choice`, `score`, `noul` + `act_head`) over **images plus optional text**, adapted from [r33drichards/laya-vision](https://github.com/r33drichards/laya-vision) (Apache 2.0) and implemented **100% natively in zero-Python Rust (`laya-core`, `laya-cuda`, `laya-cpu`, `laya-server`)** as well as in the optional Python API (`laya.load_vlm`).

---

## 1. Supported Image Inputs

Anywhere a `state` is accepted (HTTP `POST /v1/systemone`, `POST /v1/systemone/batch`, `POST /v1/vision/systemone`, `POST /v1/vision/step`, MCP `laya_decide` / `laya_decide_batch`, Studio `/playground`, or Python `VLMAgent.predict`), images may be supplied via `state["image"]`, `state["images"]`, or top-level `image` / `images` in any of these formats:

- **`http://` or `https://` URL** (`{"image": "https://example.com/photo.jpg", "note": "customer report"}`) — fetched natively in Rust via `ureq` (`--features download`, 10 s timeout, 20 MiB cap, `http://`/`https://` only).
- **`data:image/...;base64,...` data URI** or raw base64 string (e.g. from browser/mobile screenshots or `/playground` file upload / `Ctrl+V` clipboard paste).
- **Python in-process only**: `PIL.Image.Image`, `np.ndarray` (`uint8` HWC), local file path, or raw image bytes (local filesystem paths are disabled over HTTP for security).

---

## 2. Zero-Python Native Rust Vision in `laya-server` (Recommended)

`laya-server` embeds the complete `SmolVLM-201M` (`thaitea/laya-vision`) multimodal pipeline natively in Rust with **zero Python processes**, **zero PyTorch**, and **zero extra sidecar services**:

- **`laya-core::vision`**: Pure-Rust PNG/JPEG/WebP/GIF/BMP decoding, cached sparse-banded 1-step composed Lanczos-3 tables (`H×W → 2048 → 512`), 64-bit image content hashing, SmolVLM sequence builder (`option_block_mask`, 48-token option cap, `noul` `[false, true]` readout), and SafeTensors loader.
- **`laya-cuda::CudaVisionBackend`** (`cuda-vision`):
  - **GPU-side sparse-banded Lanczos-3 + direct Conv2D patch unfold**: uploads raw RGB `u8` (`13×` less PCIe H2D traffic) and eliminates CPU resize overhead (`7.5 ms → ~0.3 ms`).
  - **Static `CUgraphExec` CUDA Graphs**: captures the fixed-shape Vision Tower + Connector (`115` launches → `1` `cuGraphLaunch`) AND bucketed single-question (`B == 1`) SmolLM2 + Decision Head paths.
  - **Fused GEMMs + WMMA FlashAttention v2**: load-time fused SigLIP QKV (52 TFLOPS WMMA FlashAttention v2), fused SmolLM2 QKV + GateUp, and optional `CUBLAS_COMPUTE_16F` (`--vision-quant fp16_fast`) or **`W8A16` (`Q8`)** (`--vision-quant w8a16`, Split-K WMMA + vectorized INT8 dequant + Row-Q8 token embeddings, `-45.5%` weights).
  - **GPU Image Feature LRU Cache** (`[64, 576]` = 72 KiB/image, 32 entries) + **Exact Shared Prefix KV-Cache** for multi-question (`B > 1`) requests sharing the same image + state prefix.
  - Clean RAII `Drop` frees GPU VRAM immediately on `/v1/admin/models/unload`.
- **`laya-cpu::CpuVisionBackend`** (`cpu-vision`, portable Multi-ISA SIMD across AVX-VNNI / AVX2 / SSE4.2 / ARM64 `sdot` / NEON): supports `Q8_0` (default, **`235.9 MB`** with Row-Q8 embeddings), `Q4_0` (**`158.0 MB`** with tiled Q4 SIMD + Row-Q8 embeddings), `FP16`, and reference `FP32` (`max |Δp| = 0.00050`), plus a 16-entry image feature cache (`~7.8×` faster repeat queries).

### Quickstart (Unified Native Binary)

```bash
# Build unified server with native CUDA + HTTPS image URL fetching
cargo build --manifest-path laya-native/Cargo.toml --release -p laya-server --features cuda,download

# Start unified laya-server with native zero-Python multimodal vision (lazy-loaded on cuda:1)
LAYA_VISION_MODEL=/path/to/smolvlm-201m \
LAYA_VISION_DEVICE=cuda:1 \
laya-server serve --host 0.0.0.0 --port 7885 --preload multilingual
```

To eagerly preload vision alongside text at startup instead of lazy-loading on the first image request, include `vision` in `--preload` (e.g. `--preload multilingual,vision`).

### Configuration Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LAYA_VISION_MODEL` | *(unset / disabled)* | Path to a local `SmolVLM-201M` Laya vision checkpoint directory (`vlm_agent_config.json`, `backbone/config.json`, `model.safetensors`, `tokenizer/`). Enables zero-Python native Rust vision across `/v1/systemone`, `/v1/systemone/batch`, `/v1/vision/*`, `/v1/admin/models/*`, MCP `laya_decide`, and `/playground`. |
| `LAYA_VISION_DEVICE` | `auto` | Execution device for native vision: `auto` (picks CUDA GPU with the most free VRAM when built with `--features cuda`, otherwise falls back to CPU), `cuda`, `cuda:<idx>`, or `cpu`. |
| `LAYA_VISION_QUANT` | `auto` | Weight precision for native vision: on CUDA, `auto`/`fp16` (strict parity FP32-accum), `fp16_fast` (FP16-accum Tensor Cores, `16.3 ms` server `1q`), or `w8a16`/`q8_0` (`217.7 MB` weights, `-45%` VRAM); on CPU, `auto`/`q8_0` (`235.9 MB`), `q4_0` (`158.0 MB`), `fp32`, or `fp16`. |
| `LAYA_VISION_WORKER_URL` | *(unset / disabled)* | Optional legacy loopback URL (e.g. `http://127.0.0.1:7886`) of the Python sidecar `scripts/laya_vision_worker.py`. Only used when `LAYA_VISION_MODEL` is unset. |

### HTTP Example (Image URL + Text)

```bash
curl -sS -X POST http://127.0.0.1:7885/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": {
      "image": "https://example.com/photo.jpg",
      "note": "customer inspection"
    },
    "questions": {
      "setting": {
        "type": "choice",
        "instructions": "Where was this photo taken?",
        "criteria": ["outdoors", "indoors", "underwater", "night city"]
      },
      "outdoors": {
        "type": "noul",
        "instructions": "Was this photo taken outdoors?"
      }
    }
  }'
```

### Dedicated Vision & Lifecycle Routes

- `GET /v1/vision/health` — Native vision status (`mode: "native"`), loaded backend/device/dtype, loaded `vision:<adapter>` list, and VRAM (`memory_mb`).
- `POST /v1/vision/systemone` — Direct vision `choice` / `score` / `noul` endpoint (supports `"model": "vision:<adapter>"`).
- `POST /v1/vision/step` — Low-latency single-frame stepping endpoint (`{"image": "<url|data-uri|base64>", "question": {...}, "model"?: "vision:<adapter>"}`).
- `POST /v1/admin/models/load`, `/unload`, `/reload` with `{"model": "vision"}` or `{"model": "vision:<adapter>"}` — Hot-switch `device` or `quant`, load/reload/unload calibrated vision adapters, or immediately unload base vision weights to release GPU VRAM.

---

## 3. Calibrated Vision Adapters (`vision:<adapter>`: Calibration-Only & Vision LoRA)

`laya-server` natively supports **both calibration-only vision adapters (`0.00 ms` overhead) and Vision LoRA + temperature calibration adapters** on CUDA (`CudaVisionBackend`) and CPU (`CpuVisionBackend`) without modifying base vision weights:

- **Storage namespace**: `<loras_dir>/vision/<adapter>.safetensors` + `<loras_dir>/vision/<adapter>.adapter_config.json` (with `"base_model_name_or_path": "vision"`). Top-level adapters tagged with `"base_model_name_or_path": "vision"` are also discovered automatically and isolated from text LoRAs.
- **Calibration-only (`mode: "calibrate"`, zero-Python native Rust)**:
  - Runs directly inside `laya-server` (`native-rust-vision-calibrate`) reusing the already-loaded `VisionModelRunner` (zero Python startup, zero extra VRAM).
  - Fits NLL-optimal `[choice, score, noul]`, `temperature_by_options`, and optional `lang_temperatures` overrides.
  - At inference time, stays 100% on the base `CUgraphExec` CUDA Graph fast path (`0.00 ms` latency overhead, `0.00 MB` weight memory).
- **Vision LoRA & LoRA + Calibration (`mode: "lora"` / `"lora+calibrate"`)**:
  - Trained via `POST /v1/admin/train` (or MCP `laya_train` / `scripts/laya_train_worker.py`) with `"base_model": "vision"`.
  - Freezes SigLIP + Connector (precomputing `72 KiB`/image features once for ~5× faster training & minimal VRAM) and trains FP32 LoRA weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across all 20 SmolLM2 layers) over Turing-safe FP16 / BF16 base weights, restoring the best validation epoch and optionally fitting post-LoRA validation temperatures.
  - At inference time on CUDA (`CudaVisionBackend`), SmolLM2-only Vision LoRAs **100% share the base Vision Tower CUDA Graph and GPU Image Feature LRU Cache**, applying strided `cublasGemmEx` LoRA deltas directly into the fused `QKV` / `GateUp` projections (`~+1–2 ms` fresh frame, `~9.3 ms` cached `/v1/vision/step`, `max |Δp| = 0.00000` vs PyTorch). Optional SigLIP (`q/k/v/out/fc1/fc2`) and Connector (`connector.modality_projection.proj`) LoRA keys are also supported natively in `laya-core`, `laya-cpu`, and `laya-cuda`.
  - Automatically hot-reloads (`auto_reload: true`) into `laya-server` and serves immediately via `"model": "vision:<adapter>"` with zero contamination of base `"vision"` outputs.

### Training & Querying a Calibrated Vision Adapter

```bash
# 1a. Native zero-Python Rust calibration (~2 s on GPU, 0.00 ms inference overhead)
curl -sS -X POST http://127.0.0.1:7885/v1/admin/train \
  -H "Content-Type: application/json" \
  -d '{
    "base_model": "vision",
    "adapter_name": "asset-qa-cal",
    "mode": "calibrate",
    "questions": {
      "asset_type": {
        "type": "choice",
        "instructions": "Classify the visual asset category.",
        "criteria": ["qa_sheet", "tech_concept", "landscape_art"]
      },
      "is_pure_art": {
        "type": "noul",
        "instructions": "Is this clean pure artwork without overlaid text or contact-sheet grid?"
      }
    },
    "jsonl": "{\"state\":{\"image\":\"https://example.com/a.jpg\"},\"labels\":{\"asset_type\":\"tech_concept\",\"is_pure_art\":true}}\n...",
    "auto_reload": true
  }'

# 1b. GPU Vision LoRA + Validation Calibration (~36 s for 60 images / 5 epochs on RTX 2060)
curl -sS -X POST http://127.0.0.1:7885/v1/admin/train \
  -H "Content-Type: application/json" \
  -d '{
    "base_model": "vision",
    "adapter_name": "asset-qa-lora",
    "mode": "lora+calibrate",
    "device": "cuda:1",
    "rank": 8,
    "alpha": 16,
    "epochs": 5,
    "lr": 0.0003,
    "questions": { ... },
    "jsonl": "...",
    "auto_reload": true
  }'

# 2. Query immediately via model="vision:<adapter>" (HTTP /v1/systemone, /v1/vision/step, or MCP laya_decide)
curl -sS -X POST http://127.0.0.1:7885/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vision:asset-qa-lora",
    "state": {"image": "https://example.com/new_asset.jpg"},
    "questions": { ... }
  }'
```

### Measured End-to-End Real-World Adapter Benchmark (RTX 2060 12GB)

Evaluated on a 3-class visual asset + binary pure-art QA task (60 labeled train/val images, **18 completely unseen holdout images**, live HTTP inference):

| Model / Adapter | Training Mode & Time | Adapter Size | Unseen 3-Way Choice Acc | Unseen `noul` Acc | Combined Acc | Unseen NLL | Unseen ECE | Fresh `2q` Server p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`vision` (base)** | zero-shot | `0.00 MB` | `72.22%` | `72.22%` | `72.22%` | `0.6587` | `0.1617` | `24.44 ms` |
| **`vision:<cal>`** | `calibrate` (**`2.0 s`** native Rust) | **`0.00 MB`** | `72.22%` | `72.22%` | `72.22%` | **`0.5934`** (`-9.9%`) | **`0.1106`** (`-31.6%`) | **`24.28 ms`** (`0.00 ms` overhead) |
| **`vision:<lora>`** | `lora+calibrate` (**`36.0 s`** `cuda:1`) | **`6.21 MB`** (r=8) | **`94.44%`** (`+22.2 pts`) | **`100.00%`** (`+27.8 pts`) | **`97.22%`** (`+25.0 pts`) | **`0.1522`** (`-76.9%`) | **`0.0364`** (`-77.5%`) | **`26.55 ms`** (`9.28 ms` cached step) |

- **PyTorch vs Live Rust CUDA parity on trained LoRA weights**: `10/10` exact agreement, **`max |Δp| = 0.00000`**.
- **Synthetic CUDA FP16 vs CPU FP32 cross-backend parity**: `max |Δp| = 0.00170` (SmolLM2-only LoRA) and `max |Δp| = 0.00030` (SigLIP + Connector + SmolLM2 LoRA), `1q` vs `3q` shared prefix KV-cache delta `0.00000`.

---

## 4. Measured Hardware Benchmarks (Phase B Native Rust vs Phase A PyTorch)

Measured against `thaitea/laya-vision` (`SmolVLM-201M`, 20 LM layers, `option_attention="block"`) and verified against the golden fixture [`tests/fixtures/laya_vision_smolvlm201m_golden.json`](../tests/fixtures/laya_vision_smolvlm201m_golden.json):

### NVIDIA GeForce RTX 2060 12GB (Turing `sm_75`, Live HTTP LAN)

| Mode | Weights | Load Time | New Image `1q` (LAN / Srv) | New Image `3q` (LAN / Srv) | Cached Image `1q` (LAN / Srv) | Cached Image `3q` (LAN / Srv) | `max \|Δp\|` vs PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase A (PyTorch Sidecar)** | `399.8 MB` | `11,061 ms` | `23.57 ms` *(fixed graph)* | `55.88 ms` (`52.19 ms`) | `23.57 ms` | `55.88 ms` | `0.00000` (ref) |
| **Phase B v1 (eager Rust CUDA)** | `399.1 MB` | `797–1,558 ms` | `31.12 ms` (`30.10 ms`) | `40.47 ms` (`39.62 ms`) | `31.12 ms` | `40.47 ms` | `0.00070` |
| **Phase B v2 `fp16` (default)** | `399.1 MB` | **`899 ms`** | **`23.35 ms`** (`22.25 ms`) | **`25.71 ms`** (`24.65 ms`) | **`6.55 ms`** (`5.60 ms`) | **`12.51 ms`** (`11.51 ms`) | **`0.00360`** (`3/3` exact) |
| **Phase B v2 `fp16_fast` (`acc16`)** | `399.1 MB` | **`791 ms`** | **`17.30 ms`** (**`16.27 ms`**) | **`23.12 ms`** (**`21.88 ms`**) | **`6.68 ms`** (**`5.56 ms`**) | **`12.29 ms`** (**`11.18 ms`**) | `0.01760` (`3/3` exact) |
| **Phase B v2 `w8a16` (`Q8`)** | **`217.7 MB`** | `1,361 ms` | **`24.99 ms`** (`24.02 ms`) | **`27.44 ms`** (`26.41 ms`) | **`7.12 ms`** (`6.22 ms`) | **`13.18 ms`** (`12.01 ms`) | `0.02460` (`3/3` exact) |

- **vs Phase A PyTorch**: `fp16_fast` is faster **over LAN with dynamic questions** (`17.30 ms` LAN / `16.27 ms` server) than PyTorch's in-process fixed-question CUDA Graph (`18.61 ms`), and **`2.42×` faster** on 3-question requests (`23.12 ms` vs `55.88 ms`), with **`14×` faster model load** and **0 Python processes**.
- **Repeat questions on the same image**: GPU feature cache drops `1q` to **`5.56 ms`** server (`6.55 ms` LAN) — within **`~1.5×`** of pure-text Laya (`~3.5–4.4 ms`).
- **VRAM cleanup**: `POST /v1/admin/models/unload {"model": "vision"}` immediately frees all vision buffers back to idle VRAM.

### CPU-Only Portable Backend (`CpuVisionBackend`)

| Precision | RAM Footprint | New Image `3q` | Cached Image `3q` | `max \|Δp\|` vs PyTorch RTX 2060 |
|---|---:|---:|---:|---:|
| **`FP32`** | `764.9 MB` | `3,735 ms` | **`553 ms`** (`6.8×` faster) | **`0.00050`** (`3/3` exact argmax) |
| **`Q8_0` (default, Row-Q8 emb)** | **`235.9 MB`** (`3.2×` smaller) | `3,094–3,875 ms` | **`495 ms`** (`7.8×` faster) | **`0.02410`** (`3/3` exact argmax) |
| **`Q4_0` (tiled SIMD + Row-Q8 emb)** | **`158.0 MB`** (`4.8×` smaller) | `4,730 ms` | `778 ms` | `0.20180` (`3/3` exact argmax) |

---

## 5. Python Quickstart (`laya.load_vlm` & `StaticStep`)

For Python-native scripts or fixed-question PyTorch CUDA Graph game loops, install the optional `[vision]` extra (`pip install -e ".[vision]"` — `pillow` + `torchvision`):

```python
import laya

# Automatically picks Turing-safe FP16 on sm_75 GPUs (RTX 2060 / T4), BF16 on sm_80+, FP32 on CPU.
agent = laya.load_vlm("thaitea/laya-vision", device="auto", dtype="auto", preprocess="gpu")

result = agent.predict(
    {"image": "https://example.com/package.jpg", "note": "customer says it arrived broken"},
    {
        "damage": {
            "type": "score",
            "instructions": "How much damage does the item show?",
            "criteria": ["none", "cosmetic: scratches or dents", "functional: parts broken", "destroyed"],
        },
        "category": {
            "type": "choice",
            "instructions": "What kind of item is this?",
            "criteria": ["electronics", "clothing", "furniture", "food", "other"],
        },
        "outdoors": {"type": "noul", "instructions": "Was the photo taken outdoors?"},
    },
)
print(result["answers"])
```

### Real-Time Game / Camera Loops (`StaticStep` CUDA Graph)

For fixed-question Python loops where only the frame changes, `laya.StaticStep` captures resize → `SigLIP-B/16` → pixel-shuffle connector → `SmolLM2` → decision head into one CUDA Graph:

```python
import numpy as np
from laya import StaticStep, load_vlm

agent = load_vlm("thaitea/laya-vision", device="cuda", dtype="auto", preprocess="gpu")
step = StaticStep(
    agent,
    {"type": "choice", "instructions": "Choose action", "criteria": ["left", "right", "fire", "noop"]},
    frames=1,
    batch=1,
)
ans = step.answer(frame_hwc_uint8)  # ~18.6 ms in FP16 on RTX 2060 (2.44x faster than eager)
```

> **Language & License Note**: `laya/vlm*.py`, `scripts/laya_vision_worker.py`, and all native Rust crates (`laya-core`, `laya-cuda`, `laya-cpu`, `laya-server`) are Apache 2.0. The published `thaitea/laya-vision` Hugging Face weights are CC BY-NC-SA 4.0 (non-commercial) and primarily English-trained; for dense non-English UI text inside screenshots, pass OCR/DOM text in `state["text"]` alongside `state["image"]` or fine-tune on target-language image+text data.
