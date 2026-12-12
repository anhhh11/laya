# Multimodal Laya Vision (`image` + Optional `text` Decisions)

Native single-forward-pass calibrated decisions (`choice`, `score`, `noul` + `act_head`) over **images plus optional text**, adapted from [r33drichards/laya-vision](https://github.com/r33drichards/laya-vision) (Apache 2.0) and integrated seamlessly into Laya's Python API, unified `laya-server` HTTP API, Native MCP (`laya_decide`), and Studio `/playground`.

---

## 1. Supported Image Inputs

Anywhere a `state` is accepted (Python `VLMAgent.predict`, HTTP `POST /v1/systemone`, `POST /v1/systemone/batch`, `POST /v1/vision/step`, MCP `laya_decide`, or `/playground`), images may be supplied via `state["image"]`, `state["images"]`, or top-level `image` / `images` in any of these formats:

- **`http://` or `https://` URL** (`{"image": "https://example.com/photo.jpg", "note": "customer report"}`)
- **`data:image/...;base64,...` data URI** or raw base64 string (e.g. from browser/mobile screenshots or `/playground` upload / `Ctrl+V` paste)
- **Python in-process only**: `PIL.Image.Image`, `np.ndarray` (`uint8` HWC), local file path, or raw image bytes (local filesystem paths are disabled by default on the HTTP worker for security).

---

## 2. Python Quickstart (`laya.load_vlm` & `StaticStep`)

Install the optional `[vision]` extra (`pip install -e ".[vision]"` — `pillow` + `torchvision`):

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

For fixed-question loops where only the frame changes, `laya.StaticStep` captures resize → `SigLIP-B/16` → pixel-shuffle connector → `SmolLM2` → decision head into one CUDA Graph:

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

---

## 3. Unified `laya-server` HTTP, MCP & Playground Setup (Phase A)

Start the local loopback Vision sidecar (`scripts/laya_vision_worker.py`) and point `laya-server` at it via `--vision-worker-url` or the **`LAYA_VISION_WORKER_URL`** environment variable:

```bash
# 1. Start local Vision sidecar (~400 MiB VRAM in FP16 on RTX 2060)
python scripts/laya_vision_worker.py \
  --host 127.0.0.1 --port 7886 \
  --model thaitea/laya-vision \
  --device cuda:0 --dtype auto --preprocess gpu

# 2. Start unified laya-server with transparent image routing
LAYA_VISION_WORKER_URL=http://127.0.0.1:7886 \
laya-server serve --host 0.0.0.0 --port 7885 --preload multilingual
```

### Configuration Environment Variable

| Variable | Default | Purpose |
|---|---|---|
| `LAYA_VISION_WORKER_URL` | *(unset / disabled)* | Local loopback URL (e.g. `http://127.0.0.1:7886`) of `scripts/laya_vision_worker.py`. When set, `laya-server` automatically routes `/v1/systemone`, `/v1/systemone/batch`, `/v1/vision/*`, `/v1/admin/models`, and MCP `laya_decide` requests carrying images (`image`/`images` or `model="vision"`) to the local vision worker while leaving pure-text requests on the native Rust hot path with `0 µs` overhead. |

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

### Dedicated Vision Routes

- `GET /v1/vision/health` — Vision worker health, loaded device/dtype, VRAM (`memory_mb`), cached CUDA graphs.
- `POST /v1/vision/systemone` — Direct vision `choice` / `score` / `noul` endpoint.
- `POST /v1/vision/step` — Cached `StaticStep` CUDA Graph endpoint (`{"image": "<url|data-uri|base64>", "question": {...}}`) for real-time game/camera stepping.

---

## 4. Measured Hardware Benchmarks (`RTX 2060 12GB`, Turing `sm_75`, `FP16`)

Measured on `NVIDIA GeForce RTX 2060 12GB` with `thaitea/laya-vision` (`SmolVLM-201M`, 20 LM layers, `option_attention="block"`, `preprocess="gpu"` 1-step composed Lanczos resize):

| Workload | Execution Path | Latency (p50) | Notes |
|---|---|---:|---|
| **Pure-text `/v1/systemone` (regression check)** | Native Rust CUDA (`multilingual` 22L FP16) | **`3.07 ms`** LAN (`2.25 ms` GPU) | `0 µs` overhead from vision routing |
| **Image + text (1 `choice` q, in-process)** | `VLMAgent.predict` FP16 (`gpu` resize) | `45.44 ms` | `408.0 MiB` resident / `453.7 MiB` peak VRAM |
| **Image + text (1 `choice` q, CUDA Graph)** | `StaticStep` FP16 (`gpu` resize) | **`18.61 ms`** (`min 18.13 ms`) | **`2.44×` faster**, `max \|Δp\| = 0.00000` vs eager |
| **Image + text (3 simultaneous q, in-process)** | `VLMAgent.predict` FP16 (`gpu` resize) | `51.15 ms` | Prefix-cache parity `max \|Δp\| = 0.00050` |
| **Base64 Image + text `/v1/systemone` (3q)** | HTTP LAN → `laya-server` → vision worker | **`55.88 ms`** LAN (`52.19 ms` GPU) | Full `choice` + `noul` + `score` |
| **`StaticStep` HTTP `/v1/vision/step` (1q)** | HTTP LAN → `laya-server` → CUDA Graph | **`23.57 ms`** LAN (`20.60 ms` GPU) | `cuda_graph: true` |
| **Batch `/v1/systemone/batch` (2 images)** | HTTP LAN → `laya-server` → vision worker | **`112.0 ms`** LAN (`106.4 ms` GPU) | Sequential GPU batch |
| **Resident Vision VRAM** | `cuda:1` FP16 | **`399.8 MiB`** (`~498 MiB` w/ CUDA ctx) | Leaves `~9.9 GiB` free on 12 GB GPU |

> **Language & License Note**: `laya/vlm*.py` and `scripts/laya_vision_worker.py` are Apache 2.0. The published `thaitea/laya-vision` Hugging Face weights are CC BY-NC-SA 4.0 (non-commercial) and primarily English-trained; for dense Vietnamese UI text inside screenshots, pass OCR/DOM text in `state["text"]` alongside `state["image"]` or fine-tune on Vietnamese image+text data.

---

## 5. Phase B Roadmap — Native Rust Multimodal Backend (`laya-native`)

Phase A locks down the exact HTTP, MCP, Playground, and golden parity contract (`tests/fixtures/laya_vision_smolvlm201m_golden.json`). Phase B replaces the loopback Python sidecar with native zero-Python Rust inference inside `laya-core` / `laya-cuda` / `laya-wgpu` / `laya-cpu` with **zero API changes**:

1. **Image decoder + 1-step separable Lanczos resize** in `laya-core` (plus URL fetch behind `download` feature).
2. **SigLIP-B/16 Vision Encoder + 4× Pixel-Shuffle Connector** (`12` ViT layers, `d=768`, `1024 → 64` tokens → projection).
3. **SmolLM2 GQA (`9` Q / `3` KV heads, `20` layers, `d=576`, RMSNorm, SwiGLU, RoPE) + `option_block_mask`** (or native `ModernVBERT-250M` reusing our existing `ModernBERT` encoder directly!).
4. Verify `max |Δp| < 0.005` against `tests/fixtures/laya_vision_smolvlm201m_golden.json`.
