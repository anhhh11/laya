# Laya System-1 Native Server API, MCP & SDK Contract

Complete wire reference for `laya-server` (default live deployment: `http://127.0.0.1:7885`, local: `http://127.0.0.1:7885`).

---

## 1. Transport, Authentication & Guardrails

- **Base URL**: `LAYA_URL` (default `http://127.0.0.1:7885`).
- **Bearer Authentication**: When `laya-server` is started with `--api-key` or `LAYA_API_KEY`, include `Authorization: Bearer <LAYA_API_KEY>` on all `/v1/*`, `/mcp`, and `/sdk/models/*` requests.
  - `GET /health` without valid auth returns minimal `{"status": "ok"}`; with valid auth (or when auth is disabled) it returns full device and checkpoint telemetry.
- **Latency Headers**: Every `/v1/systemone` and `/v1/systemone/batch` response includes:
  - `X-Inference-Time-Ms: <float>` (e.g. `3.330`)
  - `Server-Timing: inference;dur=<float>`
- **Protocol Guardrails**:
  - Max request body: `2 MiB` (`413 Payload Too Large` above 2 MiB; `408 Request Timeout` after 10 s).
  - Concurrency backpressure: `503 Service Unavailable` with `Retry-After: 1` when `--max-concurrent` is saturated.
  - Wire model security: `model` may be a checkpoint alias (`multilingual`, `english`, `typed-decisions`), official repo ID (`convaiinnovations/laya*`), or `<checkpoint>:<adapter>` (`multilingual:vi-support`). Filesystem paths (`/`, `\`, `..`) and in-process Python keys (`hooks`, `image`, `audio`, `video`, `diagnostics`) are rejected with `422 Unprocessable Entity`.

---

## 2. Core Inference & Routing Endpoints

### `GET /health`
Returns live server status, loaded checkpoints, hardware placement, and CPU spillover counts.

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
Resolves which base checkpoint and optional LoRA adapter will serve a state without running GPU forward inference (`0` cold loads triggered).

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

- **Request Fields**:
  | Field | Type | Required | Description |
  |---|---|---|---|
  | `state` | `string \| object \| array` | Yes | Input context. Arrays (chat histories) truncate from the left if over budget; strings/objects truncate from the right. |
  | `questions` | `object` | Yes | Non-empty map of `<qid> -> QuestionSpec` (`choice`, `score`, or `noul`). |
  | `model` | `string` | No | Checkpoint (`multilingual`, `english`, `typed-decisions`) or Multi-LoRA `<base>:<adapter>` (`multilingual:vi-support`). Omit for auto-routing. |
  | `min_confidence` | `float \| object` | No | Scalar in `[0.0, 1.0]` or bucket map (`default`, `<choice\|score\|noul>:<2\|3-5\|6-10\|11+>`). |
  | `lang` | `string` | No | ISO language code (e.g. `"vi"`, `"en"`) for per-language temperature lookup. |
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

- **Response (`200 OK`)**:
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
Evaluates **1..=64** states sharing one `questions` dictionary. Automatically buckets mixed-language batches by `(model, adapter)` while returning `results` in exact `0..N-1` input order (reusing cached tokenized question heads across the entire batch).

- **Request**: `{"states": ["...", "..."], "questions": {...}, "model": "multilingual", "min_confidence": 0.85}`
- **Response**: `{"results": [ <SystemOneResult_0>, <SystemOneResult_1>, ... ]}`

---

## 3. Admin Model & Multi-LoRA Lifecycle (`/v1/admin/*`)

| Method & Path | Request Payload | Behavior |
|---|---|---|
| `GET /v1/admin/models` | — | Lists all discovered checkpoints & LoRAs (`name`, `kind`, `status`, `device`, `quant`, `memory_mb`, `idle_secs`, `rank`, `path`) plus server defaults. |
| `POST /v1/admin/models/load` | `{"model": "english", "device"?: "cuda:0,cuda:1", "quant"?: "fp16"\|"q8_0"\|"q4_0"\|"fp32", "path"?: "..."}` | Eagerly loads a checkpoint or `<base>:<lora>` adapter into GPU/CPU memory. |
| `POST /v1/admin/models/unload` | `{"model": "english"}` | Frees VRAM/RAM for a checkpoint or adapter (`status: "unloaded"`). |
| `POST /v1/admin/reload` | `{"model"?: "multilingual:vi-support"}` (or `{}`) | Atomic zero-downtime `ArcSwap` hot-reload of a specific model/LoRA or all active models (also triggered by `SIGHUP`). |

---

## 4. Dataset Template, Feedback, Pre-Labeling & Training (`/v1/admin/*`)

### `POST /v1/admin/template`
Generates a ready-to-edit **UTF-8 BOM CSV** (Excel-safe for Vietnamese) or **JSONL** starter file with 2 schema-valid example rows.
- **Request**: `{"questions": {...}, "format": "csv" | "jsonl"}`

### `POST /v1/admin/feedback` & `GET /v1/admin/feedback`
- `POST /v1/admin/feedback`: Appends human/agent-corrected ground truth `{"state": ..., "questions": {...}, "labels": {"intent": "hoan_tien"}, "dataset": "feedback"}` to `<datasets_dir>/<dataset>.jsonl`.
- `GET /v1/admin/feedback?dataset=feedback`: Returns saved item count and recent preview rows.

### `POST /v1/admin/prelabel`
Active-learning batch pre-labeler: scores `states` via `/v1/systemone/batch` and sorts uncertain / abstained items (`answer_confidence < min_confidence`) to the top, returning structured rows plus a ready-to-download UTF-8 BOM CSV.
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
  *(Provide one of `"csv"`, `"jsonl"`, or `"dataset_name"` referencing a feedback dataset in `--datasets-dir`.)*
- **`GET /v1/admin/train/{job_id}` Response**:
  Reports `status` (`queued` | `running` | `completed` | `failed`), `epoch`, `epochs`, `step`, `total_steps`, `loss`, `val_acc`, `before` & `after` metrics (`val_acc`, `val_nll`, `val_ece`), `recommended_min_confidence`, `artifact_path`, and `reloaded`.

---

## 5. Model Context Protocol (`POST /mcp` & `laya-server mcp`)

Implements JSON-RPC 2.0 MCP (`2025-03-26` / `2024-11-05` — methods `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) over:
1. **Streamable HTTP**: `POST http://127.0.0.1:7885/mcp` (zero local install, shares live server VRAM).
2. **`stdio` Remote Proxy**: `laya-server mcp --remote http://127.0.0.1:7885 [--api-key KEY]`.
3. **`stdio` Local In-Process**: `laya-server mcp --models-dir /path/to/checkpoints --device auto`.

| MCP Tool Name | Arguments | Purpose |
|---|---|---|
| `laya_decide` | `state`, `questions`, `model?`, `min_confidence?`, `lang?` | Single-state calibrated System-1 decision |
| `laya_decide_batch` | `states`, `questions`, `model?`, `min_confidence?` | Batched inference (up to 64 states/call) |
| `laya_route` | `state`, `questions?`, `model?`, `lang?` | Language & checkpoint/adapter route inspection |
| `laya_models` | `{}` | Catalog of checkpoints & LoRAs with VRAM/status |
| `laya_load_model` | `model`, `device?`, `quant?` | Eagerly load checkpoint or `base:lora` |
| `laya_unload_model` | `model` | Unload checkpoint or adapter from memory |
| `laya_reload` | `model?`, `path?` | Zero-downtime hot-reload (`ArcSwap`) |
| `laya_doctor` | `{}` | Hardware capabilities (CUDA/SIMD/WebGPU) & health |
| `laya_train` | `base_model`, `adapter_name`, `mode`, `questions`, `csv?\|jsonl?\|dataset_name?`, `rank?`, `alpha?`, `epochs?`, `lr?`, `lang?`, `auto_reload?` | Start Calibration / LoRA / Fine-Tune job |
| `laya_train_status` | `job_id?` | Poll live progress & before/after ECE/accuracy |

---

## 6. Browser WebGPU SDK, LoRA Wire Format & Skill Export (`/sdk/*`)

- `GET /playground`: Interactive single-file Server + Browser WebGPU workbench.
- `GET /sdk/laya-webgpu.js` & `GET /sdk/laya-webgpu.wasm`: Browser WebGPU (`wgpu` WGSL) + WASM SIMD128 fallback engine (`LayaBrowserEngine`: `loadFromUrls`, `loadFromBytes`, `loadLoraFromBytes`, `predict`, `backendInfo`).
- `GET /sdk/models/{name}/{file}` (requires `--allow-model-download`): Serves `model.q8_0.layaq`, `model.q4_0.layaq` (quantized on the fly if not cached on disk), `model.safetensors`, `tokenizer/tokenizer.json`, `encoder/config.json`, `rl_agent_config.json`.
- `GET /sdk/loras/{name}`: Serves `<name>.safetensors` for in-browser Multi-LoRA (`loadLoraFromBytes`).
- `GET /sdk/laya-skill.zip` (and `laya-server export-skill --out DIR [--server-url URL]`): Exports this complete `laya-system1` skill bundle pre-populated with the server's live URL and discovered models.
- **Native LoRA Tensor Keys (`laya-core::lora`)**:
  - `encoder.layers.{i}.attn.Wqkv.lora_{A,B}.weight` (`[r, D]` / `[3*D, r]`)
  - `encoder.layers.{i}.attn.Wo.lora_{A,B}.weight` (`[r, D]` / `[D, r]`)
  - `encoder.layers.{i}.mlp.Wi.lora_{A,B}.weight` (`[r, D]` / `[2*F, r]`)
  - `encoder.layers.{i}.mlp.Wo.lora_{A,B}.weight` (`[r, F]` / `[D, r]`)
  - Sidecar `<adapter>.adapter_config.json`: `{"r": 8, "lora_alpha": 16.0, "base_model_name_or_path": "multilingual", "temperature": [choice_t, score_t, noul_t], "temperature_by_options": {...}, "lang_temperatures": {"vi": {...}}}`. Adapters with 0 `lora_A` tensors act as zero-overhead (`0.00 ms`) calibration-only temperature overrides.
