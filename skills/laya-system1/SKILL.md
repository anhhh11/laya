---
name: laya-system1
description: >-
  Interact with the Laya native System-1 decision engine (http://127.0.0.1:7885 or LAYA_URL)
  via REST, MCP, zero-dep Python/TypeScript clients, or Browser WebGPU (~3.7 ms text & ~16-25 ms
  native multimodal vision choice/score/noul decisions, image URL/base64, Multi-LoRA routing,
  min_confidence abstention, Bayesian/Symbolic gating, lazy model/vision management, UTF-8 BOM
  CSV/JSONL dataset authoring, and Calibration/LoRA/Fine-Tune training). Use whenever routing
  intents, analyzing images/screenshots, triaging tickets, gating LLM/tool calls, pre-labeling
  datasets, managing Laya checkpoints/LoRAs/vision, or training calibrated domain adapters.
---

# Laya System-1 Decision Engine Playbook

Laya (`laya-server`) is a zero-Python native Rust + CUDA/CPU/WebGPU System-1 decision engine delivering **~3.3–4.0 ms** text decisions (`multilingual` / LoRAs) and **~16–25 ms** new-frame (**~5.6 ms** cached-frame) multimodal image+text decisions (`SmolVLM-201M` native CUDA/CPU) for temperature-calibrated `choice`, `score`, and `noul` outputs.

## 1. Endpoints, Auth & Bundled Tools

- **Base URL (`LAYA_URL`)**: defaults to `http://127.0.0.1:7885` (local fallback: `http://127.0.0.1:7885`).
- **Auth (`LAYA_API_KEY`)**: optional `Authorization: Bearer <key>` header when server auth is enabled.
- **MCP**:
  - Streamable HTTP: `http://127.0.0.1:7885/mcp` (JSON-RPC 2.0 `POST /mcp`)
  - `stdio` proxy/local: `laya-server mcp --remote http://127.0.0.1:7885` (see [mcp_config.example.json](./mcp_config.example.json))
- **Zero-Dependency Scripts** (100% Python 3 stdlib / standard `fetch` TS):
  - [scripts/laya_client.py](./scripts/laya_client.py) — CLI + importable `LayaClient` (`health`, `models`, `load`, `unload`, `reload`, `route`, `decide`, `batch-csv`, `prelabel-csv`, `mcp-call`)
  - [scripts/dataset_tool.py](./scripts/dataset_tool.py) — `template-csv` (UTF-8 BOM), `template-jsonl`, `validate`, `split`
  - [scripts/train_and_reload.py](./scripts/train_and_reload.py) — submit/poll `/v1/admin/train` (or local worker), compare ECE/accuracy, hot-reload
  - [scripts/laya_client.ts](./scripts/laya_client.ts) — Node 18+/Bun/Deno/Browser client + `LayaBrowserEngine` WebGPU helper
- **References**: [references/api_contract.md](./references/api_contract.md) · [references/dataset_schema.md](./references/dataset_schema.md)

## 2. When to Use Laya System-1 vs LLM System-2

| Use Laya System-1 (~3.7 ms, deterministic, calibrated) | Escalate to LLM System-2 (generative, slow) |
|---|---|
| Closed-set intent/department routing (`choice`) | Open-ended prose, code generation, or summarization |
| Ordinal rubric grading & severity scoring (`score` `0..K-1`) | Multi-step synthesis across novel, unbounded schemas |
| Binary policy/PII/safety/action guardrails (`noul` `true`/`false`) | Ambiguous cases where Laya returns `abstention == "abstained"` |
| High-throughput batch triage (`/v1/systemone/batch`, 1–64 states/call) | Interactive clarification questions back to the user |
| Pre-LLM Bayesian/Symbolic gating & active-learning pre-labeling | Zero-shot reasoning requiring external world knowledge |

## 3. Core Inference & Multi-LoRA Routing (`base:lora`)

Auto-route (`multilingual` for Vietnamese/non-English, `english` for English) or pin a checkpoint (`multilingual`, `english`, `typed-decisions`) or zero-copy Multi-LoRA adapter (`<base>:<adapter>`, e.g. `multilingual:vi-support`):

```bash
# Health, model catalog, and language routing check
python3 scripts/laya_client.py health
python3 scripts/laya_client.py models
python3 scripts/laya_client.py route --state "Đơn hàng #4821 bị trừ tiền 2 lần, hoàn tiền giúp tôi"

# Single decision (supports choice, score, and noul in one pass)
python3 scripts/laya_client.py decide \
  --model multilingual \
  --min-confidence 0.80 \
  --state "Đơn hàng #4821 bị trừ tiền 2 lần, hoàn tiền giúp tôi" \
  --questions '{
    "intent": {"type": "choice", "instructions": "Phân loại yêu cầu khách hàng", "criteria": {
      "hoan_tien": "Trừ tiền trùng, yêu cầu hoàn tiền, sai hóa đơn",
      "ky_thuat": "Lỗi ứng dụng, không đăng nhập được, treo màn hình",
      "van_chuyen": "Giao hàng chậm, thất lạc bưu kiện, đổi địa chỉ"
    }},
    "khan_cap": {"type": "noul", "instructions": "Khách hàng bị thiệt hại tài chính cần xử lý ngay?"}
  }'

# High-throughput CSV batch inference (UTF-8 BOM output)
python3 scripts/laya_client.py batch-csv \
  --input tickets.csv --questions questions.json --output predictions.csv --model multilingual:vi-support
```

## 4. `min_confidence` Abstention & Symbolic + Bayesian Gating

Pass `min_confidence` as a scalar (`0.85`) or bucket map (`{"choice:3-5": 0.85, "noul:2": 0.90, "default": 0.80}`). When `answer_confidence < threshold`, Laya emits `"abstention": "abstained"` and `"low_confidence": true`.

Combine **Symbolic invariants** + **Bayesian posterior gating** over Laya's calibrated probabilities before waking an LLM:

```python
from scripts.laya_client import LayaClient, bayesian_gate

client = LayaClient()  # reads LAYA_URL (default http://127.0.0.1:7885)

def triage_ticket(text: str, amount_vnd: int, questions: dict) -> dict:
    # 1. Symbolic hard rule (deterministic domain invariant)
    if amount_vnd >= 50_000_000:
        return {"route": "vip_human_review", "source": "symbolic_rule"}

    # 2. System-1 fast pass (~3.7 ms)
    res = client.decide(state=text, questions=questions, model="multilingual", min_confidence=0.82)
    ans = res["answers"]["intent"]

    # 3. Bayesian log-odds update with empirical class prior (e.g. refund base rate = 0.15)
    p_refund = ans["probabilities"].get("hoan_tien", 0.0)
    post_refund = bayesian_gate(likelihood_prob=p_refund, prior_prob=0.15)

    if ans.get("abstention") == "abstained" or (0.35 < post_refund < 0.80):
        return {"route": "escalate_system2_llm", "laya_hint": ans, "posterior": post_refund}
    return {"route": ans["choice"], "confidence": ans["answer_confidence"], "source": "laya_system1"}
```

## 5. Lazy Model, Vision Load/Unload & Zero-Downtime Hot-Reload

`laya-server` keeps `--preload multilingual` warm and lazy-loads other checkpoints, LoRAs, or native `vision` (`SmolVLM-201M`) on demand. Requests carrying `state.image` / `state.images` (`http(s)://` URL, `data:image/...;base64,...`, or raw base64) or top-level `image`/`images` route automatically to `vision`:

```bash
# Multimodal image URL + text decision (POST /v1/systemone or MCP laya_decide)
curl -s -X POST http://127.0.0.1:7885/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": {"image": "https://example.com/photo.jpg", "note": "package inspection"},
    "questions": {"outdoors": {"type": "noul", "instructions": "Taken outdoors?"}}
  }'

# Low-latency single-frame stepping (~16-22 ms new frame, ~5.6 ms cached frame)
curl -s -X POST http://127.0.0.1:7885/v1/vision/step \
  -H "Content-Type: application/json" \
  -d '{"image": "https://example.com/frame.png", "question": {"type": "choice", "instructions": "Move", "criteria": ["left", "right", "jump"]}}'

# Load / hot-swap quantization / unload checkpoints & vision (CUDA: fp16 | fp16_fast | w8a16; CPU: q8_0 | q4_0)
python3 scripts/laya_client.py load vision --device cuda:1 --quant w8a16
python3 scripts/laya_client.py unload vision
python3 scripts/laya_client.py load english --device cuda:0,cuda:1 --quant fp16
python3 scripts/laya_client.py reload --model multilingual:vi-support   # ArcSwap zero-downtime swap
```

## 6. Authoring Vietnamese/English Datasets & Active-Learning Pre-Labeling

Always use **UTF-8 with BOM (`\xef\xbb\xbf`)** for CSVs so Excel preserves Vietnamese diacritics, ASCII `snake_case` option keys (`hoan_tien`), NFC-normalized text, and realistic Vietnamese register mix (full diacritics, stripped-diacritic mobile typing, chat abbreviations). See [references/dataset_schema.md](./references/dataset_schema.md).

```bash
# 1. Generate Excel-ready UTF-8 BOM CSV or JSONL template from questions.json
python3 scripts/dataset_tool.py template-csv --questions questions.json --out train.csv --lang vi

# 2. Pre-label unlabeled states & sort lowest-confidence rows to the top for rapid review
python3 scripts/laya_client.py prelabel-csv \
  --input raw_logs.csv --questions questions.json --output review_queue.csv --min-confidence 0.85

# 3. Strictly validate every row/label & inspect class balance, then stratified split
python3 scripts/dataset_tool.py validate --data train.csv --questions questions.json
python3 scripts/dataset_tool.py split --data train.csv --questions questions.json \
  --train-out split_train.csv --val-out split_val.csv --val-ratio 0.15
```

## 7. Calibration, LoRA & Full Fine-Tuning (`/v1/admin/train`)

Choose the lightest mode matching your data size (supports both **text checkpoints** like `multilingual` and **multimodal `vision`**):
- **`calibrate`** (40–400 rows, <15 s; zero-Python native Rust for `vision` in ~2 s): fits `[choice, score, noul]` & per-language temperatures; exports a 0-weight sidecar (`0.00 ms` latency cost) that reduces ECE and recommends `min_confidence`.
- **`lora+calibrate`** (60–2,000+ rows, **recommended default**): trains rank-`r` LoRA (`Wqkv`/`Wo`/`Wi`/`Wo` for text, or 20L SmolLM2 `q/k/v/o/gate/up/down` for `vision`) in FP16 + fits temperatures on held-out validation split.
- **`lora`** (60–2,000+ rows): rank-`r` adapter weights without temperature refit.
- **`finetune`** (1,000+ rows, text checkpoints): full checkpoint export (`model.safetensors` + configs + tokenizer).

```bash
# Text LoRA + calibration -> query via --model multilingual:vi-support
python3 scripts/train_and_reload.py \
  --base-model multilingual \
  --adapter vi-support \
  --mode lora+calibrate \
  --dataset train.csv \
  --questions questions.json \
  --lang vi --rank 8 --alpha 16 --epochs 3

# Vision calibration-only (~2 s native Rust) or Vision LoRA + calibration -> query via model="vision:<adapter>"
curl -sS -X POST http://127.0.0.1:7885/v1/admin/train \
  -H "Content-Type: application/json" \
  -d '{"base_model": "vision", "adapter_name": "asset-qa", "mode": "lora+calibrate", "questions": {...}, "jsonl": "...", "auto_reload": true}'
```

## 8. Embedding Browser WebGPU (`/sdk/laya-webgpu.{js,wasm}`)

Run 100% offline in-browser via WebGPU (`Q8_0`/`Q4_0` `.layaq`) with automatic WASM SIMD128 CPU fallback:

```js
import init, { LayaBrowserEngine } from "http://127.0.0.1:7885/sdk/laya-webgpu.js";

await init("http://127.0.0.1:7885/sdk/laya-webgpu.wasm");
const engine = await LayaBrowserEngine.loadFromUrls({
  modelUrl: "http://127.0.0.1:7885/sdk/models/multilingual/model.q8_0.layaq",
  tokenizerUrl: "http://127.0.0.1:7885/sdk/models/multilingual/tokenizer/tokenizer.json",
  configUrl: "http://127.0.0.1:7885/sdk/models/multilingual/encoder/config.json",
  agentConfigUrl: "http://127.0.0.1:7885/sdk/models/multilingual/rl_agent_config.json",
  preferWebGpu: true,
});
const out = await engine.predict("Giao hàng quá chậm!", JSON.stringify(questions), null, 0.8);
```
