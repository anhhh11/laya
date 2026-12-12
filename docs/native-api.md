# Native `laya-server` API Reference (HTTP, Vision, Admin, Training, MCP & WebGPU SDK)

Complete API documentation for the unified zero-Python Rust **`laya-server`** binary (`http://127.0.0.1:7885` by default). One process serves:

- **Text inference & Multi-LoRA routing** (`mmBERT` / `ModernBERT`, `~3–4 ms` on GPU, `~15–89 ms` on CPU/Android)
- **Native Multimodal Vision** (`SmolVLM-201M`, `~16–25 ms` new frame / `~5.6 ms` cached frame on GPU, `Q8_0`/`Q4_0` on CPU)
- **Live Model/LoRA/Vision lifecycle management** (load, quant hot-swap, unload VRAM reclaim, zero-downtime `ArcSwap` reload)
- **Dataset authoring, feedback capture, active-learning pre-labeling & Calibration/LoRA/Fine-Tune jobs**
- **Native MCP** (`POST /mcp` Streamable HTTP + `laya-server mcp` stdio, 10 tools)
- **Embedded Studio `/playground` & Browser WebGPU SDK** (`/sdk/*`)

---

## 1. Conventions: Auth, Headers, Limits & Errors

### Base URL & Authentication
- Default bind address: `http://0.0.0.0:7885`
- If **`LAYA_API_KEY`** is set on the server, every route (except unauthenticated liveness `GET /health` which returns only `{"status": "ok"}`, `/playground`, `/sdk/laya-webgpu.*`, and `/sdk/laya-skill.zip`) requires:
  ```http
  Authorization: Bearer <LAYA_API_KEY>
  ```
- Missing/invalid tokens return `401 Unauthorized` with `WWW-Authenticate: Bearer`.

### Response Timing Headers
Every inference response (`POST /v1/systemone`, `/v1/systemone/batch`, `/v1/vision/systemone`, `/v1/vision/step`, `/v1/admin/prelabel`) attaches:
```http
Server-Timing: inference;dur=22.250
X-Inference-Time-Ms: 22.250
```

### Body Limits & Timeouts
| Route Group | Max Request Body | Body Read Timeout |
|---|---:|---:|
| Text inference & admin (`/v1/route`, `/v1/systemone` text-only, `/v1/admin/models/*`) | `2 MiB` | `10 s` |
| Multimodal Vision (`/v1/systemone` when vision enabled, `/v1/vision/*`) | `16 MiB` | `10 s` |
| Training & MCP (`/v1/admin/train`, `/mcp`) | `16 MiB` | `10 s` |
| Remote image URL fetch (`http://` / `https://`) | `20 MiB` | `10 s` |

### Error Response Format & Status Codes
Errors return JSON: `{"detail": "<human-readable message>"}` (dataset/training validation errors may also include `"errors": [...]`).

| Code | Meaning |
|---:|---|
| `200` | Success (JSON, HTML, JS/WASM, ZIP, or CSV/JSONL stream) |
| `202` | Accepted (JSON-RPC 2.0 MCP notification with no `id`) |
| `400` | Malformed JSON, empty body, or unpaired UTF-16 surrogate |
| `401` | Missing or invalid `Authorization: Bearer` token |
| `403` | Browser model/LoRA download disabled (enable `--allow-model-download`) |
| `404` | Checkpoint, LoRA, asset, or training job not found |
| `408` | Request body read timed out |
| `413` | Request body exceeded size cap |
| `422` | Schema/question/parameter validation error or refused wire key |
| `502` | Legacy loopback vision sidecar unreachable (only when using `LAYA_VISION_WORKER_URL`) |
| `503` | Admission semaphore full (`Retry-After: 1`) |

---

## 2. Question & Answer Schema

### Question Types (`questions` map)
`questions` is a non-empty JSON object mapping arbitrary `question_id` strings to specs:

```json
{
  "intent": {
    "type": "choice",
    "instructions": "Route this customer ticket",
    "criteria": ["billing", "technical", "sales", "other"]
  },
  "urgency": {
    "type": "score",
    "instructions": "How urgent is this issue?",
    "criteria": ["low: no rush", "medium: today", "high: outage or financial loss"]
  },
  "needs_human": {
    "type": "noul",
    "instructions": "Does this request require immediate human escalation?"
  }
}
```

- **`choice`**: Pick one label from `criteria` (`2..=100` strings). Returns `choice`, `probabilities`, `confidence`, `answer_confidence`, `x_jev_confidence`, `action.act_probability`.
- **`score`**: Ordered rubric (`2..=100` criteria). Returns `score` (0-indexed integer), `criterion` (label), `probabilities`, `confidence`, `answer_confidence`, `action.act_probability`.
- **`noul`**: Calibrated yes/no probability (`criteria` omitted). Returns `noul` (`p(true)` in `[0, 1]`), `confidence`, `answer_confidence`, `action.act_probability`.

### Optional `min_confidence` Abstention Gate
Pass a scalar float (`0.75`) or per-type/per-question map (`{"choice": 0.7, "noul": 0.8}` or `{"intent": 0.85}`). When an answer's confidence falls below threshold, Laya flags low-confidence/abstention metadata so your caller can escalate to a larger LLM or human.

---

## 3. Endpoint Map

| Method | Path | Category |
|---|---|---|
| `GET` | `/health` | Core |
| `POST` | `/v1/route` | Core |
| `POST` | `/v1/systemone` | Core (Text + Auto-Routed Vision) |
| `POST` | `/v1/systemone/batch` | Core (Batch 1..=64, Text or Vision) |
| `GET` | `/v1/vision/health` | Vision |
| `POST` | `/v1/vision/systemone` | Vision |
| `POST` | `/v1/vision/step` | Vision (Low-Latency Single Frame) |
| `GET` | `/v1/admin/models` | Admin Lifecycle |
| `POST` | `/v1/admin/models/load` | Admin Lifecycle |
| `POST` | `/v1/admin/models/unload` | Admin Lifecycle |
| `POST` | `/v1/admin/reload` | Admin Lifecycle |
| `POST` | `/v1/admin/template` | Dataset & Training |
| `GET` / `POST` | `/v1/admin/feedback` | Dataset & Training |
| `POST` | `/v1/admin/prelabel` | Dataset & Training |
| `GET` / `POST` | `/v1/admin/train` | Dataset & Training |
| `GET` | `/v1/admin/train/{job_id}` | Dataset & Training |
| `POST` | `/mcp` | Native MCP (JSON-RPC 2.0) |
| `GET` | `/playground` | Embedded Studio UI |
| `GET` | `/sdk/laya-webgpu.js` | Browser WebGPU SDK |
| `GET` | `/sdk/laya-webgpu.wasm` | Browser WebGPU SDK |
| `GET` | `/sdk/laya-skill.zip` | Agent Skill Export |
| `GET` | `/sdk/models/{name}/{*file}` | Browser Model Weights/Configs |
| `GET` | `/sdk/loras/{name}` | Browser LoRA Weights |

---

## 4. Core Inference & Routing Endpoints

### `GET /health`
Returns server status and resident text checkpoints.

```bash
curl -s http://127.0.0.1:7885/health
```

```json
{
  "status": "ok",
  "loaded": ["multilingual"],
  "device": "cuda:0,cuda:1",
  "default_model": "multilingual"
}
```

### `POST /v1/route`
Dry-run the language/task/LoRA router without running a forward pass.

**Request fields:**
- `state` *(required)* — String, JSON object, or message list.
- `questions` *(optional)* — Object of question specs (used when `LAYA_AUTO_TASK_DETECTION` is enabled).
- `model` *(optional)* — Explicit checkpoint (`"multilingual"`, `"english"`, `"typed-decisions"`, `"vision"`) or `"base:lora"` (e.g. `"multilingual:vi-support"`, `"vision:asset-qa"`).
- `task`, `lang`, `lang_guess` *(optional strings)* — Routing hints.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/route \
  -H "Content-Type: application/json" \
  -d '{"state": {"message": "Tôi muốn hoàn tiền đơn hàng"}, "questions": {}}'
```

```json
{
  "model": "multilingual",
  "repo": "convaiinnovations/laya/multilingual",
  "reason": "non-English script/language detected"
}
```

### `POST /v1/systemone`
Primary unified decision endpoint for **both text and multimodal image+text**.

- **Automatic Routing:**
  - Pure text (`state` has no `image`/`images`) → native text engine (`multilingual` / LoRA, `~3–4 ms` GPU).
  - Image present (`state.image`, `state.images`, top-level `image`, top-level `images`, `model: "vision"`, or `model: "vision:<adapter>"`) → native zero-Python `vision` engine (`SmolVLM-201M`, plus optional calibrated Vision LoRA / temperature adapter).

**Request fields:**
- `state` *(required for text; optional for vision if top-level `image`/`images` is provided)* — Any JSON value (text, object with optional `image`/`images`, or chat array).
- `questions` *(required)* — Non-empty map of `question_id -> QuestionSpec`.
- `image` / `images` *(optional, vision)* — `http(s)://` URL, `data:image/...;base64,...` data URI, or raw base64 string (or array thereof).
- `model` *(optional)* — Checkpoint name (`"multilingual"`, `"english"`, `"typed-decisions"`, `"vision"`) or `"base:lora"` (`"multilingual:vi-support"`, `"vision:asset-qa"`). Filesystem paths are rejected (`422`).
- `lang`, `lang_guess`, `task` *(optional strings)* — Language calibration / task routing hints.
- `max_len` *(optional integer `16..=8192`)*, `head_max_len` *(optional integer `16..=2048`)*.
- `min_confidence` *(optional number `0.0..=1.0` or map)*.

**Example A — Pure Text (with LoRA):**
```bash
curl -s -X POST http://127.0.0.1:7885/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "multilingual",
    "state": {"message": "Payment failed twice and I need a refund"},
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "Route this ticket",
        "criteria": ["billing", "technical", "sales"]
      },
      "refund": {
        "type": "noul",
        "instructions": "Is the user asking for a refund?"
      }
    }
  }'
```

**Example B — Multimodal Image URL + Text:**
```bash
curl -s -X POST http://127.0.0.1:7885/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": {
      "image": "https://example.com/package.jpg",
      "note": "customer says the box arrived crushed"
    },
    "questions": {
      "damage": {
        "type": "score",
        "instructions": "Assess package damage",
        "criteria": ["none", "minor dent", "crushed", "destroyed"]
      },
      "outdoors": {
        "type": "noul",
        "instructions": "Was this photo taken outdoors?"
      }
    }
  }'
```

**Response (vision example):**
```json
{
  "answers": {
    "damage": {
      "type": "score",
      "score": 2,
      "criterion": "crushed",
      "confidence": 0.71,
      "answer_confidence": 0.84,
      "probabilities": {"none": 0.02, "minor dent": 0.11, "crushed": 0.84, "destroyed": 0.03},
      "action": {"act_probability": 0.94}
    },
    "outdoors": {
      "type": "noul",
      "noul": 0.12,
      "confidence": 0.88,
      "answer_confidence": 0.88,
      "action": {"act_probability": 0.98}
    }
  },
  "model": "vision",
  "backend": "cuda-vision",
  "device": "cuda:1 (NVIDIA GeForce RTX 2060)",
  "dtype": "fp16",
  "n_images": 1,
  "infer_ms": 24.65,
  "routing": {
    "model": "vision",
    "repo": "thaitea/laya-vision",
    "reason": "multimodal image input"
  }
}
```

### `POST /v1/systemone/batch`
Evaluate `1..=64` states against one shared `questions` dictionary in a single request (preserves input order even when states route to different checkpoints/LoRAs).

**Request fields:**
- `states` *(required)* — Array of `1..=64` non-null states (text objects or objects containing `image`/`images`).
- `questions` *(required)* — Non-empty `QuestionSpec` map.
- `image` / `images` *(optional)* — Shared image(s) applied across all states.
- `model`, `task`, `lang`, `lang_guess`, `max_len`, `head_max_len`, `min_confidence` *(optional)*.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/systemone/batch \
  -H "Content-Type: application/json" \
  -d '{
    "states": [
      {"message": "Cancel my subscription"},
      {"message": "The app crashes on startup"}
    ],
    "questions": {
      "team": {"type": "choice", "instructions": "Assign team", "criteria": ["billing", "engineering"]}
    }
  }'
```

**Response:** `{"results": [ <systemone response 0>, <systemone response 1> ]}` (plus `"infer_ms"` for vision batches).

---

## 5. Dedicated Vision Endpoints

### `GET /v1/vision/health`
Inspect native vision status without triggering a load.

```bash
curl -s http://127.0.0.1:7885/v1/vision/health
```

```json
{
  "status": "ok",
  "mode": "native",
  "loaded": ["vision"],
  "loaded_adapters": ["vision:asset-qa"],
  "backend": "cuda-vision",
  "device": "cuda:1 (NVIDIA GeForce RTX 2060)",
  "dtype": "fp16",
  "memory_mb": 399.1,
  "model_path": "/path/to/smolvlm-201m"
}
```

*(Returns `{"status": "disabled", "loaded": []}` if neither `--vision-model` nor `--vision-worker-url` is configured.)*

### `POST /v1/vision/systemone`
Identical schema to `POST /v1/systemone`, always dispatched directly to the vision engine (allows text-only prompts or explicit `"model": "vision:<adapter>"`).

### `POST /v1/vision/step`
Low-latency single-frame decision endpoint for game/agent/camera loops (uses bucketed `CUgraphExec` CUDA Graphs on GPU: `~16–22 ms` new frame, `~5.6 ms` cached frame; `~9.3 ms` cached with a Vision LoRA).

**Request fields:**
- `image` or `images` (or `state.image`) — URL, data URI, or raw base64 image.
- `question` *(required)* — Single `QuestionSpec` object (or a 1-key `questions` object).
- `model` *(optional)* — `"vision"` or calibrated vision adapter `"vision:<adapter>"`.
- `state` *(optional)* — Extra text context alongside the frame.
- `lang`, `max_len`, `head_max_len`, `min_confidence` *(optional)*.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/vision/step \
  -H "Content-Type: application/json" \
  -d '{
    "image": "https://example.com/frame.png",
    "question": {
      "type": "choice",
      "instructions": "Choose the next move",
      "criteria": ["left", "right", "jump", "wait"]
    }
  }'
```

```json
{
  "answer": {
    "type": "choice",
    "choice": "jump",
    "confidence": 0.64,
    "probabilities": {"left": 0.05, "right": 0.07, "jump": 0.84, "wait": 0.04},
    "answer_confidence": 0.84,
    "action": {"act_probability": 0.96}
  },
  "infer_ms": 18.82,
  "model": "vision",
  "backend": "cuda-vision",
  "device": "cuda:1 (NVIDIA GeForce RTX 2060)",
  "dtype": "fp16",
  "n_images": 1
}
```

---

## 6. Admin Model, LoRA & Vision Lifecycle Endpoints

### `GET /v1/admin/models`
Returns all discovered and loaded text checkpoints, text LoRAs, native `vision`, and calibrated vision adapters (`kind: "vision_lora"` under `<loras_dir>/vision/`).

```bash
curl -s http://127.0.0.1:7885/v1/admin/models
```

```json
{
  "models": [
    {"name": "multilingual", "kind": "checkpoint", "status": "loaded", "device": "cuda:0,cuda:1", "quant": "fp16", "memory_mb": 598.4},
    {"name": "multilingual:vi-support", "kind": "lora", "status": "discovered", "memory_mb": 0.0},
    {"name": "vision", "kind": "vision", "status": "loaded", "device": "cuda:1 (NVIDIA GeForce RTX 2060)", "quant": "fp16", "backend": "cuda-vision", "memory_mb": 399.1, "idle_secs": 4},
    {"name": "vision:asset-qa", "kind": "vision_lora", "status": "loaded", "calibration_only": false, "rank": 8, "version": 1, "memory_mb": 6.21}
  ],
  "preload": "multilingual",
  "lazy_auto_load": true,
  "max_loaded": 3,
  "idle_unload_secs": 0,
  "default_device": "cuda:0,cuda:1",
  "default_quant": "fp16",
  "vision_enabled": true
}
```

### `POST /v1/admin/models/load`
Load or hot-switch quantization/device for any checkpoint, text LoRA (`"multilingual:my-lora"`), `"vision"`, or calibrated vision adapter (`"vision:<adapter>"`).

**Request fields:**
- `model` *(required)* — Checkpoint name, `"base:lora"`, `"vision"`, or `"vision:<adapter>"`.
- `device` *(optional)* — e.g. `"cuda:1"`, `"cuda:0,cuda:1"`, `"cpu"`, `"webgpu"`, `"auto"`.
- `quant` *(optional)*:
  - Text models: `"fp16"`, `"w8a16"`, `"q8_0"`, `"q4_0"`, `"fp32"`, `"auto"`.
  - Vision on CUDA: `"fp16"` (strict parity), `"fp16_fast"` (52 TFLOPS FP16-accum), `"w8a16"` / `"q8_0"` (`218 MB` weights, `-45%` VRAM).
  - Vision on CPU: `"q8_0"` (`236 MB`), `"q4_0"` (`158 MB`), `"fp32"`, `"fp16"`.
- `path` *(optional)* — Server-side path override for checkpoints, LoRAs, or vision adapters (`..` rejected with `422`).

```bash
# Hot-switch vision into low-VRAM W8A16 (Q8) mode on cuda:1
curl -s -X POST http://127.0.0.1:7885/v1/admin/models/load \
  -H "Content-Type: application/json" \
  -d '{"model": "vision", "device": "cuda:1", "quant": "w8a16"}'
```

### `POST /v1/admin/models/unload`
Unload a text checkpoint, text LoRA, `"vision"`, or `"vision:<adapter>"` — immediately freeing GPU VRAM / RAM.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/admin/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model": "vision"}'
```

```json
{"status": "unloaded", "model": "vision"}
```

### `POST /v1/admin/reload`
Atomic zero-downtime hot-reload of one or all active text checkpoints/LoRAs and loaded vision adapters (empty body `{}` reloads all active models & vision adapters; also triggered by sending `SIGHUP` to `laya-server`).

**Request fields (all optional):** `model` (supports `"multilingual:vi-support"`, `"vision"`, `"vision:<adapter>"`), `device`, `quant`, `path`.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/admin/reload \
  -H "Content-Type: application/json" \
  -d '{"model": "multilingual:vi-support"}'
```

---

## 7. Dataset Authoring, Feedback, Pre-Labeling & Training Endpoints

### `POST /v1/admin/template`
Generate a schema-validated UTF-8 BOM CSV or JSONL starter dataset for your `questions`.

**Request fields:**
- `questions` *(required)* — `QuestionSpec` map.
- `format` *(optional)* — `"csv"` (default, includes UTF-8 BOM for Excel) or `"jsonl"`.
- `raw` *(optional boolean, or `?raw=1`, or `Accept: text/csv`)* — Return raw downloadable file instead of JSON wrapper.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/admin/template \
  -H "Content-Type: application/json" \
  -d '{"format": "csv", "questions": {"intent": {"type": "choice", "instructions": "Route", "criteria": ["billing", "tech"]}}}'
```

### `POST /v1/admin/feedback` & `GET /v1/admin/feedback`
Record and inspect validated human/agent gold-label examples in `LAYA_DATASETS_DIR`.

**`POST` request fields:**
- `state` *(required)* — Input state.
- `questions` *(required)* — `QuestionSpec` map.
- `labels` *(or `expected`, required)* — Map of `question_id -> ground-truth value` (validated against criteria/types).
- `dataset` *(optional string)* — Dataset name (default `"feedback"`).

**`GET` query params:** `?dataset=<name>&limit=20`.

```bash
curl -s -X POST http://127.0.0.1:7885/v1/admin/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "support_vi",
    "state": {"message": "Hóa đơn tháng này bị tính hai lần"},
    "questions": {"intent": {"type": "choice", "instructions": "Route", "criteria": ["billing", "tech"]}},
    "labels": {"intent": "billing"}
  }'
```

### `POST /v1/admin/prelabel`
Auto-label `1..=64` unlabeled states and partition results into high-confidence auto-accepted vs low-confidence review items.

**Request fields:** `states` (`1..=64`), `questions`, optional `model`, `min_confidence` (default `0.85`), `lang`, `task`, `lang_guess`.

### `POST /v1/admin/train`, `GET /v1/admin/train`, `GET /v1/admin/train/{job_id}`
Launch and monitor asynchronous **Calibration**, **LoRA**, **LoRA + Calibrate**, or **Full Fine-Tune** jobs with upfront row-level dataset validation and optional automatic hot-reload upon completion.

**`POST /v1/admin/train` request fields:**
| Field | Type | Default | Description |
|---|---|---|---|
| `adapter_name` | `string` | *(required)* | Output adapter/checkpoint name (alphanumeric, `-`, `_`, `.`) |
| `base_model` | `string` | `"multilingual"` | Base checkpoint to adapt (`"multilingual"`, `"english"`, `"typed-decisions"`, or `"vision"`) |
| `mode` | `string` | `"lora+calibrate"` | `"calibrate"` (zero-Python native Rust for `vision`), `"lora"`, `"lora+calibrate"`, or `"finetune"` *(text checkpoints only)* |
| `device` | `string` | `"auto"` | Training device (`"auto"`, `"cuda:0"`, `"cuda:1"`, `"cpu"`) |
| `questions` | `object` | `null` | `QuestionSpec` map (required for CSV/JSONL unless inferred from dataset) |
| `csv` / `jsonl` / `dataset_name` | `string` | `null` | Inline UTF-8/BOM CSV (supports `image` column for vision), inline JSONL (`state.image` or top-level `image`), or saved feedback dataset name |
| `rank` | `integer` | `8` | LoRA rank |
| `alpha` | `number` | `16.0` | LoRA scaling alpha |
| `epochs` | `integer` | `3` | Training epochs |
| `lr` | `number` | `0.0001` | Learning rate |
| `lang` | `string` | `null` | Optional ISO language tag (e.g. `"vi"`) for per-language temperature calibration |
| `auto_reload` | `boolean` | `true` | Automatically hot-reload the trained adapter into `laya-server` when finished |

```bash
# Submit calibration job from saved feedback dataset
curl -s -X POST http://127.0.0.1:7885/v1/admin/train \
  -H "Content-Type: application/json" \
  -d '{"adapter_name": "support-cal", "mode": "calibrate", "dataset_name": "support_vi"}'

# List all jobs or inspect one job
curl -s http://127.0.0.1:7885/v1/admin/train
curl -s http://127.0.0.1:7885/v1/admin/train/<job_id>
```

---

## 8. Native MCP Endpoint (`POST /mcp` & `laya-server mcp`)

Supports **MCP `2025-03-26` & `2024-11-05`** over Streamable HTTP (`POST /mcp`, zero extra VRAM) or `stdio` (`laya-server mcp --remote http://127.0.0.1:7885`).

### Available MCP Tools (10)
| Tool | Description |
|---|---|
| `laya_decide` | Single-state `choice`/`score`/`noul` decision on text OR image+text (`state.image`, `image`, `images`, `model`, `min_confidence`, `lang`) |
| `laya_decide_batch` | Batched decisions over `1..=64` text or image states |
| `laya_route` | Inspect checkpoint/LoRA selection without inference |
| `laya_models` | List all checkpoints, LoRAs, and native `vision` status |
| `laya_load_model` | Load or hot-swap a checkpoint, LoRA, or `"vision"` (`device`, `quant`) |
| `laya_unload_model` | Unload a checkpoint, LoRA, or `"vision"` to free VRAM/RAM |
| `laya_reload` | Zero-downtime `ArcSwap` hot-reload of one or all active models |
| `laya_doctor` | Inspect host GPUs, SIMD tier, RAM, and catalog |
| `laya_train` | Launch async Calibration / LoRA / Fine-Tune job |
| `laya_train_status` | Poll one or all training jobs |

### Example JSON-RPC 2.0 `tools/call`
```bash
curl -s -X POST http://127.0.0.1:7885/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "name": "laya_decide",
      "arguments": {
        "state": {"image": "https://example.com/photo.jpg", "note": "inspection"},
        "questions": {
          "outdoors": {"type": "noul", "instructions": "Was this photo taken outdoors?"}
        }
      }
    }
  }'
```

---

## 9. Embedded Studio & Browser WebGPU SDK

| Endpoint | Description |
|---|---|
| `GET /playground` | Self-contained Studio web app (text + image URL / file upload / `Ctrl+V`, admin panel, training wizard, and browser WebGPU runner) |
| `GET /sdk/laya-webgpu.js` | Browser WebGPU + WASM SIMD JS loader |
| `GET /sdk/laya-webgpu.wasm` | Compiled `laya-wasm` binary |
| `GET /sdk/laya-skill.zip` | Ready-to-install `laya-system1` agent skill bundle (`?base_url=...&schema=...`) |
| `GET /sdk/models/{name}/{*file}` | Stream `model.q8_0.layaq`, `model.q4_0.layaq` (auto-quantized on the fly if missing), `model.safetensors`, `rl_agent_config.json`, `config.json`, `tokenizer.json`. Requires `--allow-model-download`. |
| `GET /sdk/loras/{name}` | Stream LoRA `.safetensors` (synthesizes a SafeTensors envelope for calibration-only `.adapter_config.json` files). Requires `--allow-model-download`. |

---

## 10. Server CLI & Environment Variables (`laya-server serve`)

| CLI Flag | Environment Variable | Default | Purpose |
|---|---|---|---|
| `--host` | `LAYA_HOST` | `0.0.0.0` | Bind address |
| `--port` | `LAYA_PORT` | `7885` | Bind port |
| `--models-dir` | `LAYA_MODELS_DIR` | auto | Directory containing text checkpoints |
| `--loras-dir` | `LAYA_LORAS_DIR` | auto | Directory containing LoRA & calibration adapters |
| `--datasets-dir` | `LAYA_DATASETS_DIR` | `./datasets` | Directory for feedback & training datasets |
| `--device` | `LAYA_DEVICE` | `auto` | Text execution device(s): `auto`, `cuda:0,cuda:1`, `webgpu`, `cpu`, `hybrid` |
| `--quant` | `LAYA_QUANT` | `auto` | Text quantization: `auto`, `fp16`, `w8a16`, `q8_0`, `q4_0`, `fp32` |
| `--threads` | `LAYA_THREADS` | `auto` | CPU thread pool size |
| `--preload` | `LAYA_PRELOAD` | `multilingual` | Checkpoints to preload: `multilingual`, `multilingual,vision`, `none`, `all`, or `auto` |
| `--lazy-auto-load` | `LAYA_LAZY_AUTO_LOAD` | `true` | Auto-load unloaded checkpoints on demand |
| `--max-loaded` | `LAYA_MAX_LOADED` | `3` | Max resident text checkpoints before LRU eviction (`0` = unlimited) |
| `--idle-unload-secs` | `LAYA_IDLE_UNLOAD_SECS` | `0` | Auto-unload idle checkpoints after N seconds (`0` = disabled) |
| `--microbatch-ms` | `LAYA_MICROBATCH_MS` | `1.5` | Dynamic micro-batching window (ms) |
| `--max-batch` | `LAYA_MAX_BATCH` | `16` | Max states per micro-batch |
| `--max-concurrent` | `LAYA_MAX_CONCURRENT` | `128` | Max concurrent admitted HTTP requests |
| `--question-cache-size` | `LAYA_QUESTION_CACHE_SIZE` | `4096` | LRU cache size for tokenized question heads |
| `--default-model` | `LAYA_DEFAULT_MODEL` | `multilingual` | Fallback checkpoint when language/task is ambiguous (`auto` selects by hardware) |
| `--auto-task-detection` | `LAYA_AUTO_TASK_DETECTION` | `false` | Enable automatic task-based checkpoint routing |
| `--jev-strict` | `LAYA_JEV_STRICT` | `false` | Strip non-Jev extension fields from responses |
| `--allow-model-download` | `LAYA_ALLOW_MODEL_DOWNLOAD` | `false` | Allow `/sdk/models/*` and `/sdk/loras/*` downloads |
| — | `LAYA_API_KEY` | *(unset)* | Require `Authorization: Bearer <key>` on API routes |
| `--vision-model` | `LAYA_VISION_MODEL` | *(unset)* | Path to local `SmolVLM-201M` checkpoint directory (enables zero-Python native vision) |
| `--vision-device` | `LAYA_VISION_DEVICE` | `auto` | Vision device: `auto` (most-free-VRAM CUDA GPU or CPU), `cuda:<idx>`, or `cpu` |
| `--vision-quant` | `LAYA_VISION_QUANT` | `auto` | Vision quant: `fp16`, `fp16_fast`, `w8a16`, `q8_0`, `q4_0`, `fp32`, or `auto` |
| `--vision-worker-url` | `LAYA_VISION_WORKER_URL` | *(unset)* | Optional legacy loopback Python vision worker URL (only used when `LAYA_VISION_MODEL` is unset) |

---

## 11. Minimal Client Examples

### Python (Zero External Dependencies)
```python
import json, urllib.request

def laya_decide(state, questions, base="http://127.0.0.1:7885", model=None, api_key=None):
    body = {"state": state, "questions": questions}
    if model:
        body["model"] = model
    req = urllib.request.Request(
        f"{base}/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())

# Text call (~3-4 ms)
print(laya_decide(
    {"message": "Refund my duplicate charge"},
    {"intent": {"type": "choice", "instructions": "Route", "criteria": ["billing", "tech"]}},
))

# Multimodal image URL call (~22-25 ms)
print(laya_decide(
    {"image": "https://example.com/photo.jpg", "note": "check scene"},
    {"outdoors": {"type": "noul", "instructions": "Taken outdoors?"}},
))
```

### TypeScript / JavaScript (`fetch`)
```ts
const res = await fetch("http://127.0.0.1:7885/v1/systemone", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    state: { image: "https://example.com/photo.jpg", note: "quality check" },
    questions: {
      defective: { type: "noul", instructions: "Is the product visibly damaged?" },
    },
  }),
});
const data = await res.json();
console.log(data.answers.defective.noul);
```
