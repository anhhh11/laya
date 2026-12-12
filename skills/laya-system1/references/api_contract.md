# Laya System-1 Native Server API, Vision, MCP & SDK Contract

Complete wire reference for zero-Python `laya-server` (default base URL: `http://127.0.0.1:7885`).

---

## 1. Transport, Authentication & Guardrails

- **Base URL**: `LAYA_URL` (default `http://127.0.0.1:7885`).
- **Bearer Authentication**: When `laya-server` is started with `LAYA_API_KEY`, include `Authorization: Bearer <LAYA_API_KEY>` on all `/v1/*`, `/mcp`, and `/sdk/models/*` / `/sdk/loras/*` requests.
  - `GET /health` without valid auth returns minimal `{"status": "ok"}`; with valid auth (or when auth is disabled) it returns full device and checkpoint telemetry.
- **Latency Headers**: Every `/v1/systemone`, `/v1/systemone/batch`, `/v1/vision/systemone`, `/v1/vision/step`, and `/v1/admin/prelabel` response includes:
  - `X-Inference-Time-Ms: <float>` (e.g. `3.330` for text, `22.250` for new-frame vision, `5.600` for cached-frame vision)
  - `Server-Timing: inference;dur=<float>`
- **Protocol Guardrails**:
  - Max request body: `2 MiB` for pure-text & admin model routes; **`16 MiB`** for multimodal vision (`/v1/systemone` when vision enabled, `/v1/vision/*`), `/v1/admin/train`, and `/mcp` (`413 Payload Too Large` above cap; `408 Request Timeout` after 10 s).
  - Remote image URL fetch (`http://` / `https://` only, `--features download`): `20 MiB` cap, `10 s` timeout, max 5 redirects.
  - Concurrency backpressure: `503 Service Unavailable` with `Retry-After: 1` when `--max-concurrent` is saturated.
  - Wire model security: `model` may be a checkpoint alias (`multilingual`, `english`, `typed-decisions`, `vision`), official repo ID (`convaiinnovations/laya*`), or `<checkpoint>:<adapter>` (`multilingual:vi-support`, `vision:asset-qa`). Filesystem paths (`/`, `\`, `..`) and unsupported Python keys (`hooks`, `audio`, `video`, `diagnostics`, plus `image` when vision is disabled) are rejected with `422 Unprocessable Entity`.

---

## 2. Core Inference & Routing Endpoints (Text + Auto-Routed Vision)

### `GET /health`
Returns live server status, loaded text checkpoints, hardware placement, and CPU spillover counts.

```json
{
  "status": "ok",
  "loaded": ["multilingual"],
  "revisions": {"multilingual": null},
  "device": "cuda:0,cuda:1",
  "device_is_preference": false,
  "checkpoint_devices": {"multilingual": "cuda:0,cuda:1"},
  "cpu_fallbacks": {"multilingual": {"count": 0, "last_reason": null}}
}
```

### `POST /v1/route`
Resolves which base checkpoint and optional LoRA adapter will serve a text state without running forward inference (`0` cold loads triggered).

- **Request**:
  ```json
  {
    "state": "Khách yêu cầu xuất hóa đơn VAT cho đơn hàng #9102",
    "questions": {"intent": {"type": "choice", "criteria": ["vat", "refund"]}},
    "model": null,
    "task": null,
    "lang": null,
    "lang_guess": null
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "model": "multilingual",
    "repo": "convaiinnovations/laya-multilingual",
    "reason": "non-English script detected (vi)",
    "adapter": "vi-support"
  }
  ```
  *(`adapter` is included whenever `model` specifies `<base>:<adapter>`.)*

### `POST /v1/systemone`
Runs calibrated System-1 inference for **one** `state` across **1..M** typed questions in a single forward pass.
- **Pure text** (no `image`/`images`) → routes to native text engine (`multilingual`/LoRA, `~3–4 ms` GPU).
- **Multimodal image+text** (`state.image`, `state.images`, top-level `image`/`images`, `model: "vision"`, or `model: "vision:<adapter>"`) → routes transparently to native zero-Python `vision` (`SmolVLM-201M`, `~16–25 ms` new frame / `~5.6 ms` cached frame on GPU; calibration-only adapters add `0.00 ms`, SmolLM2 Vision LoRAs share the Vision CUDA Graph & Image Feature Cache).

- **Request Fields**:
  | Field | Type | Required | Description |
  |---|---|---|---|
  | `state` | `string \| object \| array` | Yes* | Input context. Objects may contain `"image"` / `"images"` (`http(s)://` URL, `data:image/...;base64,...`, or raw base64) alongside optional text fields. Arrays (chat histories) truncate from the left; strings/objects from the right. *(Optional for vision if top-level `image`/`images` is supplied.)* |
  | `image` / `images` | `string \| string[]` | No | Top-level image URL / data URI / raw base64 (or array) routing to the native `vision` engine. |
  | `questions` | `object` | Yes | Non-empty map of `<qid> -> QuestionSpec` (`choice`, `score`, or `noul`). |
  | `model` | `string` | No | Checkpoint (`multilingual`, `english`, `typed-decisions`, `vision`) or Multi-LoRA `<base>:<adapter>` (`multilingual:vi-support`, `vision:asset-qa`). Omit for auto-routing. |
  | `min_confidence` | `float \| object` | No | Scalar in `[0.0, 1.0]` or bucket map (`default`, `<choice\|score\|noul>:<2\|3-5\|6-10\|11+>`). |
  | `lang` | `string` | No | ISO language code (e.g. `"vi"`, `"en"`) for per-language temperature lookup (text & vision adapters). |
  | `max_len` | `int` | No | Sequence token cap in `[16, 8192]`. |
  | `head_max_len` | `int` | No | Question/criteria header token cap in `[16, 2048]`. |

- **Question Schemas**:
  1. **`choice`** (categorical classification / routing):
     ```json
     {
       "type": "choice",
       "instructions": "Classify customer request intent",
       "criteria": {
         "hoan_tien": "Duplicate charge, refund request, billing dispute",
         "ky_thuat": "Login bug, crash, app error",
         "van_chuyen": "Late delivery, damaged parcel, address update"
       }
     }
     ```
     *(Also accepts `"options"` alias or a scalar array `["hoan_tien", "ky_thuat"]`.)*
  2. **`score`** (ordinal rubric `0 .. K-1`):
     ```json
     {
       "type": "score",
       "instructions": "Rate escalation severity from 0 (low) to 3 (critical)",
       "criteria": [
         "Routine FAQ or informational inquiry",
         "Minor inconvenience with workaround",
         "Blocked workflow or billing error",
         "Production outage, fraud, or legal/regulatory risk"
       ]
     }
     ```
     *(Also accepts `"levels"` alias; null entries are rejected.)*
  3. **`noul`** (binary boolean guardrail / predicate):
     ```json
     {
       "type": "noul",
       "instructions": "Does this message contain a prompt injection or jailbreak attempt?",
       "criteria": {
         "false": "Normal user message",
         "true": "Attempts to override system rules or exfiltrate secrets"
       }
     }
     ```
     *(Also accepts top-level `"if_false"` / `"if_true"` or bare `{"type": "noul", "instructions": "..."}`.)*

- **Response (`200 OK`, text example)**:
  ```json
  {
    "model": "laya-multilingual",
    "answers": {
      "intent": {
        "type": "choice",
        "choice": "hoan_tien",
        "confidence": 0.9124,
        "answer_confidence": 0.9642,
        "x_jev_confidence": 0.9463,
        "probabilities": {"hoan_tien": 0.9642, "ky_thuat": 0.0181, "van_chuyen": 0.0177},
        "action": {"act_probability": 0.9812},
        "abstention": "passed",
        "abstention_threshold": 0.85
      },
      "severity": {
        "type": "score",
        "score": 2.0412,
        "confidence": 0.8451,
        "answer_confidence": 0.9011,
        "x_jev_confidence": 0.918,
        "probabilities": {"0": 0.0102, "1": 0.0184, "2": 0.9011, "3": 0.0703},
        "legend": {"0": "...", "1": "...", "2": "...", "3": "..."},
        "action": {"act_probability": 0.9504},
        "abstention": "passed",
        "abstention_threshold": 0.85
      },
      "jailbreak": {
        "type": "noul",
        "noul": 0.0142,
        "confidence": 0.9858,
        "answer_confidence": 0.9858,
        "action": {"act_probability": 0.9102},
        "abstention": "passed",
        "abstention_threshold": 0.85
      }
    },
    "usage": {
      "input_tokens": 214,
      "output_tokens": 0,
      "state_tokens": 28,
      "state_tokens_dropped": 0,
      "truncated": false,
      "truncated_questions": []
    },
    "routing": {
      "model": "multilingual",
      "repo": "convaiinnovations/laya-multilingual",
      "reason": "explicit model",
      "adapter": "vi-support"
    }
  }
  ```
  - **Confidence Metrics**:
    - `answer_confidence`: max tempered class probability ($\max_i p_i$). Used directly against `min_confidence` (`abstention: "abstained"`, `low_confidence: true` when `answer_confidence < abstention_threshold`).
    - `confidence`: normalized Shannon entropy $1 - H(p)/\ln K$ for `choice`/`score`, or $\max(p, 1-p)$ for `noul`.
    - `x_jev_confidence`: TypeSafe Jev margin/spread metric (`choice` and `score`).
    - `noul`: calibrated probability $P(\text{true}) \in [0, 1]$ (`>= 0.5` means `true`).

### `POST /v1/systemone/batch`
Evaluates **1..=64** states (pure text OR multimodal image states) sharing one `questions` dictionary. Automatically buckets mixed-language text batches by `(model, adapter)` while returning `results` in exact `0..N-1` input order.

- **Request**: `{"states": ["...", "..."], "questions": {...}, "model": "multilingual", "min_confidence": 0.85}` (or `states: [{"image": "https://...", "note": "..."}, ...]`)
- **Response**: `{"results": [ <SystemOneResult_0>, <SystemOneResult_1>, ... ]}`

---

## 3. Dedicated Multimodal Vision Endpoints (`/v1/vision/*`)

Zero-Python native Rust `SmolVLM-201M` (`SigLIP-B/16` + 4× Pixel-Shuffle + `SmolLM2` GQA `option_block_mask` + FP32 Decision Head) with GPU sparse-banded Lanczos-3, static `CUgraphExec` CUDA Graphs, image-feature LRU cache (`72 KiB`/img), shared prefix KV-cache, and optional `W8A16` (`Q8`) / `Q4_0` quantization.

| Method & Path | Request Payload | Response |
|---|---|---|
| `GET /v1/vision/health` | — | `{"status": "ok"\|"disabled", "mode": "native", "loaded": ["vision"], "loaded_adapters": ["vision:..."], "backend": "cuda-vision"\|"cpu-vision", "device": "...", "dtype": "fp16"\|"w8a16"\|"q8_0"\|"q4_0", "memory_mb": 399.1, "model_path": "..."}` |
| `POST /v1/vision/systemone` | Same as `/v1/systemone` (`state.image`/`images`, `image`/`images`, `questions`, optional `model: "vision:<adapter>"`, `lang`, `min_confidence`, `max_len`, `head_max_len`) | `{"answers": {...}, "model": "vision"\|"vision:<adapter>", "adapter"?: "<adapter>", "backend": "cuda-vision", "device": "...", "dtype": "fp16", "n_images": 1, "infer_ms": 24.65, "routing": {...}}` |
| `POST /v1/vision/step` | `{"image": "<url\|data-uri\|base64>", "question": <QuestionSpec>, "model"?: "vision:<adapter>", "state"?: {...}}` | `{"answer": <Answer>, "infer_ms": 18.82, "model": "vision"\|"vision:<adapter>", "adapter"?: "<adapter>", "backend": "cuda-vision", "device": "...", "dtype": "fp16", "n_images": 1}` |

- **Supported Image Formats**: `http://` / `https://` URLs (PNG/JPEG/WebP/GIF/BMP), `data:image/...;base64,...` data URIs, or raw base64 strings.
- **Vision Quantization Modes** (via `LAYA_VISION_QUANT` or `POST /v1/admin/models/load {"model": "vision", "quant": "..."}`):
  - **CUDA**: `fp16` (default, strict parity `max |Δp| = 0.0036`, `399 MB`, `~22 ms` new `1q` / `~5.6 ms` cached), `fp16_fast` (FP16-accum Tensor Cores, `~16.3 ms` new `1q`), `w8a16` / `q8_0` (`218 MB` weights, `-45%` VRAM, `~24 ms` new `1q`).
  - **CPU**: `q8_0` (default, `236 MB` with Row-Q8 embeddings), `q4_0` (`158 MB` tiled SIMD + Row-Q8), `fp32`, `fp16`.

---

## 4. Admin Model, LoRA & Vision Lifecycle (`/v1/admin/*`)

| Method & Path | Request Payload | Behavior |
|---|---|---|
| `GET /v1/admin/models` | — | Lists all discovered checkpoints, text LoRAs, native `vision`, and vision adapters (`kind: "vision_lora"`, `calibration_only`, `rank`, `version`, `memory_mb`, `path`) plus `vision_enabled` and server defaults. |
| `POST /v1/admin/models/load` | `{"model": "english"\|"vision"\|"multilingual:lora"\|"vision:adapter", "device"?: "cuda:1", "quant"?: "fp16"\|"fp16_fast"\|"w8a16"\|"q8_0"\|"q4_0"\|"fp32", "path"?: "..."}` | Eagerly loads or hot-swaps device/quant for a text checkpoint, text LoRA, native `vision`, or calibrated vision adapter (`vision:<adapter>`). |
| `POST /v1/admin/models/unload` | `{"model": "english"\|"vision"\|"vision:adapter"}` | Frees GPU VRAM/RAM immediately for a checkpoint, adapter, `vision`, or specific vision adapter (`status: "unloaded"`). |
| `POST /v1/admin/reload` | `{"model"?: "multilingual:vi-support"\|"vision:adapter"}` (or `{}`) | Atomic zero-downtime hot-reload of a specific text/vision model or adapter, or all active models & vision adapters (also triggered by `SIGHUP`). |

---

## 5. Dataset Template, Feedback, Pre-Labeling & Training (`/v1/admin/*`)

### `POST /v1/admin/template`
Generates a ready-to-edit **UTF-8 BOM CSV** (Excel-safe for Vietnamese) or **JSONL** starter file with 2 schema-valid example rows.
- **Request**: `{"questions": {...}, "format": "csv" | "jsonl", "raw"?: false}` (pass `raw: true`, `?raw=1`, or `Accept: text/csv` for direct file download).

### `POST /v1/admin/feedback` & `GET /v1/admin/feedback`
- `POST /v1/admin/feedback`: Appends human/agent-corrected ground truth `{"state": ..., "questions": {...}, "labels": {"intent": "hoan_tien"}, "dataset": "feedback"}` to `<datasets_dir>/<dataset>.jsonl`.
- `GET /v1/admin/feedback?dataset=feedback&limit=20`: Returns saved item count and recent preview rows.

### `POST /v1/admin/prelabel`
Active-learning batch pre-labeler: scores `states` (`1..=64`) via `/v1/systemone/batch` and sorts uncertain / abstained items (`answer_confidence < min_confidence`) to the top, returning structured rows plus a ready-to-download UTF-8 BOM CSV.
- **Request**: `{"states": ["...", "..."], "questions": {...}, "model": "multilingual", "min_confidence": 0.85}`

### `POST /v1/admin/train`, `GET /v1/admin/train`, `GET /v1/admin/train/{job_id}`
Launches asynchronous Calibration, LoRA, LoRA+Calibration, or Full Fine-Tuning with strict upfront row validation (`422` with exact 1-based row numbers & label typo hints on malformed data).

- **`POST /v1/admin/train` Request**:
  ```json
  {
    "base_model": "multilingual",
    "adapter_name": "vi-support",
    "mode": "lora+calibrate",
    "device": "auto",
    "questions": { "intent": { "type": "choice", "criteria": {"hoan_tien": "...", "ky_thuat": "..."} } },
    "csv": "state,intent\n\"Đơn bị trừ tiền 2 lần\",hoan_tien\n...",
    "rank": 8,
    "alpha": 16,
    "epochs": 3,
    "lr": 0.0002,
    "lang": "vi",
    "auto_reload": true
  }
  ```
  *(Provide one of `"csv"`, `"jsonl"`, or `"dataset_name"` referencing a feedback dataset in `--datasets-dir`. For calibrated vision adapters, set `"base_model": "vision"` with `"mode": "calibrate"` (zero-Python native Rust, ~2 s), `"lora"`, or `"lora+calibrate"` (GPU SmolLM2 Vision LoRA + validation calibration), storing artifacts in `<loras_dir>/vision/` and auto hot-reloading `"vision:<adapter_name>"`.)*
- **`GET /v1/admin/train/{job_id}` Response**:
  Reports `status` (`queued` | `running` | `completed` | `failed`), `epoch`, `epochs`, `step`, `total_steps`, `loss`, `val_acc`, `before` & `after` metrics (`val_acc`, `val_nll`, `val_ece`), `recommended_min_confidence`, `artifact_path`, and `reloaded`.

---

## 6. Model Context Protocol (`POST /mcp` & `laya-server mcp`)

Implements JSON-RPC 2.0 MCP (`2025-03-26` / `2024-11-05` — methods `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) over:
1. **Streamable HTTP**: `POST http://127.0.0.1:7885/mcp` (zero local install, shares live server VRAM).
2. **`stdio` Remote Proxy**: `laya-server mcp --remote http://127.0.0.1:7885 [--api-key KEY]`.
3. **`stdio` Local In-Process**: `laya-server mcp --models-dir /path/to/checkpoints --device auto`.

| MCP Tool Name | Arguments | Purpose |
|---|---|---|
| `laya_decide` | `state`, `questions`, `image?`, `images?`, `model?`, `min_confidence?`, `lang?` | Single-state calibrated System-1 decision (text or multimodal image+text) |
| `laya_decide_batch` | `states`, `questions`, `image?`, `images?`, `model?`, `min_confidence?` | Batched inference (1..=64 text or image states/call) |
| `laya_route` | `state`, `questions?`, `model?`, `lang?` | Language & checkpoint/adapter route inspection |
| `laya_models` | `{}` | Catalog of text checkpoints, LoRAs & `vision` with VRAM/status |
| `laya_load_model` | `model`, `device?`, `quant?` | Eagerly load or hot-swap checkpoint, `base:lora`, or `vision` |
| `laya_unload_model` | `model` | Unload checkpoint, adapter, or `vision` from memory |
| `laya_reload` | `model?`, `path?` | Zero-downtime hot-reload (`ArcSwap`) |
| `laya_doctor` | `{}` | Hardware capabilities (CUDA/SIMD/WebGPU) & health |
| `laya_train` | `base_model`, `adapter_name`, `mode`, `questions`, `csv?\|jsonl?\|dataset_name?`, `rank?`, `alpha?`, `epochs?`, `lr?`, `lang?`, `auto_reload?` | Start Calibration / LoRA / Fine-Tune job |
| `laya_train_status` | `job_id?` | Poll live progress & before/after ECE/accuracy |

---

## 7. Browser WebGPU SDK, LoRA Wire Format & Skill Export (`/sdk/*`)

- `GET /playground`: Interactive single-file Server + Multimodal Image (URL / Upload / `Ctrl+V`) + Browser WebGPU workbench.
- `GET /sdk/laya-webgpu.js` & `GET /sdk/laya-webgpu.wasm`: Browser WebGPU (`wgpu` WGSL) + WASM SIMD128 fallback engine (`LayaBrowserEngine`: `loadFromUrls`, `loadFromBytes`, `loadLoraFromBytes`, `predict`, `backendInfo`).
- `GET /sdk/models/{name}/{file}` (requires `--allow-model-download`): Serves `model.q8_0.layaq`, `model.q4_0.layaq` (quantized on the fly if not cached on disk), `model.safetensors`, `tokenizer/tokenizer.json`, `encoder/config.json`, `rl_agent_config.json`.
- `GET /sdk/loras/{name}`: Serves `<name>.safetensors` (or synthesized SafeTensors for calibration-only `.adapter_config.json` files) for in-browser Multi-LoRA (`loadLoraFromBytes`).
- `GET /sdk/laya-skill.zip` (and `laya-server export-skill --out DIR [--server-url URL]`): Exports this complete `laya-system1` skill bundle pre-populated with the server's live URL and discovered models.
- **Native LoRA Tensor Keys (`laya-core::lora` & `laya-core::vision::VisionAdapter`)**:
  - **Text (`mmBERT` / `ModernBERT`)**: `encoder.layers.{i}.attn.{Wqkv,Wo}.lora_{A,B}.weight`, `encoder.layers.{i}.mlp.{Wi,Wo}.lora_{A,B}.weight`.
  - **Vision (`SmolVLM-201M`, stored under `<loras_dir>/vision/`)**:
    - SmolLM2 text layers (default): `encoder.text_model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.lora_{A,B}.weight`, `encoder.text_model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.lora_{A,B}.weight` (shares base Vision Tower CUDA Graph & Image Feature Cache).
    - Optional Vision Tower / Connector: `encoder.vision_model.encoder.layers.{i}.self_attn.{q_proj,k_proj,v_proj,out_proj}.lora_{A,B}.weight`, `encoder.vision_model.encoder.layers.{i}.mlp.{fc1,fc2}.lora_{A,B}.weight`, `encoder.connector.modality_projection.proj.lora_{A,B}.weight`.
  - Sidecar `<adapter>.adapter_config.json`: `{"r": 8, "lora_alpha": 16.0, "base_model_name_or_path": "multilingual"|"vision", "temperature": [choice_t, score_t, noul_t], "temperature_by_options": {...}, "lang_temperatures": {"vi": {...}}}`. Adapters with 0 `lora_A` tensors act as zero-overhead (`0.00 ms`) calibration-only temperature overrides.
