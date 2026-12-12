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

- **`laya-core::vision`**: Pure-Rust PNG/JPEG/WebP/GIF/BMP decoding, cached sparse-banded 1-step composed Lanczos-3 resize (`H×W → 2048 → 512`, `~7.5 ms`), Conv2D patch unfolding, SmolVLM sequence builder (`option_block_mask`, 48-token option cap, `noul` `[false, true]` readout), and SafeTensors loader.
- **`laya-cuda::CudaVisionBackend`** (`cuda-vision`, FP16 backbone + FP32 Tensor Core accumulation + FP32 Decision Head):
  - **SigLIP-B/16 (12L)** with load-time fused QKV weights and **WMMA Tensor Core FlashAttention v2 (`sm_75`+, 0 register spills)**.
  - **4× Pixel-Shuffle Connector** (`1024 → 64` visual tokens) and token/image embedding splice.
  - **SmolLM2 (20L GQA, 9Q / 3KV)** with RoPE, SwiGLU, RMSNorm, and `option_block_mask` online-softmax FlashAttention.
  - **2-Layer FP32 Bidirectional Pre-Norm Decision Head (ReLU)** + Scorer + Action Head.
  - Clean RAII `Drop` frees 100% of GPU VRAM (`~472–492 MiB`) immediately on `/v1/admin/models/unload`.
- **`laya-cpu::CpuVisionBackend`** (`cpu-vision`, portable Multi-ISA SIMD fallback across AVX-VNNI / AVX2 / SSE4.2 / ARM64 `sdot` / NEON): supports both `Q8_0` (`316.9 MB` RAM, `max |Δp| = 0.0168`) and reference `FP32` (`764.9 MB` RAM, `max |Δp| = 0.00050`).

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
| `LAYA_VISION_QUANT` | `auto` | Weight precision for CPU native vision: `auto` (`q8_0`), `q8_0`, `fp32`, or `fp16`. CUDA vision uses FP16 backbone with FP32 accumulation + FP32 Decision Head. |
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

- `GET /v1/vision/health` — Native vision status (`mode: "native"`), loaded backend/device/dtype, and VRAM (`memory_mb`).
- `POST /v1/vision/systemone` — Direct vision `choice` / `score` / `noul` endpoint.
- `POST /v1/vision/step` — Low-latency single-frame stepping endpoint (`{"image": "<url|data-uri|base64>", "question": {...}}`).
- `POST /v1/admin/models/load` / `POST /v1/admin/models/unload` with `{"model": "vision"}` — Load (with optional `device`/`quant` override) or immediately unload vision weights, releasing GPU VRAM back to the host.

---

## 3. Measured Hardware Benchmarks (Phase B Native Rust vs Phase A PyTorch)

Measured against `thaitea/laya-vision` (`SmolVLM-201M`, 20 LM layers, `option_attention="block"`) and verified against the golden fixture [`tests/fixtures/laya_vision_smolvlm201m_golden.json`](../tests/fixtures/laya_vision_smolvlm201m_golden.json):

### NVIDIA GeForce RTX 2060 12GB (Turing `sm_75`, `FP16`)

| Workload | Phase A (PyTorch Sidecar) | Phase B (Zero-Python Rust CUDA) | Improvement / Parity |
|---|---:|---:|---|
| **Cold / Page-Cached Model Load** | `11,061 ms` | **`797 ms`** (cached) / **`1,558 ms`** (cold) | **`7.1× – 13.9×` faster** |
| **3-Question `/v1/systemone` (LAN p50)** | `55.88 ms` (`52.19 ms` GPU) | **`40.47 ms`** (`39.62 ms` server) | **`1.38×` faster** (100% dynamic shapes) |
| **1-Question `/v1/vision/step` (in-process / LAN)** | `18.61 ms` / `23.57 ms` (fixed CUDA Graph) | **`28.07 ms`** / **`31.12 ms`** (fully dynamic) | Zero graph capture stall, dynamic questions |
| **Batch 2 Images `/v1/systemone/batch` (LAN)** | `112.0 ms` (`106.4 ms` GPU) | **`73.27 ms`** (`72.35 ms` server) | **`1.53×` faster** |
| **MCP `laya_decide` (image + text)** | `~55 ms` (+ loopback proxy hop) | **`35.43 ms`** in-process | **`1.55×` faster** |
| **Pure-Text `/v1/systemone` (regression check)** | `3.07–4.8 ms` LAN | **`4.40 ms`** server (`5.14 ms` LAN) | `0 µs` overhead from vision |
| **Golden Parity (`max \|Δp\|` vs PyTorch FP16)** | `0.00000` (reference) | **`0.00070`** (`3/3` exact argmax) | **`7×` tighter than `0.005` gate** |
| **VRAM Weights / Unload Reclaim** | `399.8 MiB` (+ Python RSS) | **`399.1 MiB`** (**`492 MiB`** freed on unload) | Zero Python process, zero leak |

### CPU-Only Portable Backend (AMD Ryzen 5 5600G, 6C/12T AVX2)

| Precision | Cold Load | 3-Question Latency | RAM Footprint | `max \|Δp\|` vs PyTorch RTX 2060 |
|---|---:|---:|---:|---:|
| **`CpuVisionBackend` FP32** | `506.9 ms` (`21.8×` vs PyTorch) | `3,948 ms` | `764.9 MB` | **`0.00050`** (`3/3` exact argmax) |
| **`CpuVisionBackend` Q8_0** | `1,051.8 ms` | `3,094 ms` | **`316.9 MB`** | **`0.01680`** (`3/3` exact argmax) |

---

## 4. Python Quickstart (`laya.load_vlm` & `StaticStep`)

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
