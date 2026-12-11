# `laya-gateway`

High-throughput Rust (`Axum` / `Hyper` / `Tokio`) multi-GPU HTTP/1.1 frontend and per-model adaptive micro-batcher for `laya-serve`.

## Architecture

Instead of sharing a single Python GIL across multiple CUDA worker threads, `laya-gateway` listens on `:7885` and distributes requests across isolated single-GPU `python -m laya.serve` worker processes (`127.0.0.1:7886` on GPU 0, `127.0.0.1:7887` on GPU 1) over persistent HTTP/1.1 keep-alive connections (`TCP_NODELAY`).

### Key Capabilities

- **Exact Wire Compatibility**: Exposes `GET /health`, `POST /v1/route`, `POST /v1/systemone`, `POST /v1/systemone/batch`, plus `/docs`, `/redoc`, and `/openapi.json` (locked down with `404` when `LAYA_API_KEY` is set).
- **Zero-Wait Uncontended Fast Path (`0.0 ms` sleep)**: When an idle worker (`in_flight == 0`) is available and no micro-batch is open for that group, `POST /v1/systemone` forwards immediately with zero sleep.
- **Per-Model Adaptive Micro-Batching**: Under concurrent bursts, compatible `POST /v1/systemone` requests sharing `(model_hint, canonical_questions, controls, auth_header)` coalesce within `LAYA_GATEWAY_MICROBATCH_MS` (default `1.5 ms`, up to `LAYA_GATEWAY_MAX_BATCH=16`) into a single `POST /v1/systemone/batch` call and unpack `results[i]` zero-copy back to each caller with `Server-Timing` and `X-Inference-Time-Ms` preserved.
- **Mixed-Model Isolation**: Microsecond Rust script/language detection (`src/language_hint.rs`, ported from `laya-rust/src/language_detection.rs`) separates `english`, `multilingual`, and `typed-decisions` groups so fast `multilingual` passes never head-of-line block behind `english` passes.
- **Strict Error Isolation**: Malformed/oversized/refused bodies bypass coalescing directly to `/v1/systemone`; if a coalesced `/v1/systemone/batch` ever returns non-`200`, the gateway automatically replays each item individually to `/v1/systemone` so healthy siblings succeed with `200` and invalid items receive their exact `4xx`.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LAYA_GATEWAY_HOST` | `0.0.0.0` | Listen address (falls back to `LAYA_HOST`) |
| `LAYA_GATEWAY_PORT` | `7885` | Listen port (falls back to `LAYA_PORT`) |
| `LAYA_WORKERS` | `http://127.0.0.1:7886,http://127.0.0.1:7887` | Comma-separated backend `laya.serve` URLs |
| `LAYA_GATEWAY_MICROBATCH_MS` | `1.5` | Adaptive micro-batch window in milliseconds (`0` disables) |
| `LAYA_GATEWAY_MAX_BATCH` | `16` | Maximum requests coalesced per `/v1/systemone/batch` (`1..=64`) |
| `LAYA_GATEWAY_MAX_CONCURRENT` | `128` | Admission cap (`503` + `Retry-After: 1` when saturated) |
| `LAYA_BODY_READ_TIMEOUT` | `10` | Seconds allowed to stream a request body (`408` on timeout) |
| `LAYA_API_KEY` | *(unset)* | Optional Bearer token enforced in constant time |
| `LAYA_DEFAULT_MODEL` | `multilingual` | Fallback routing hint for undecided/no-letter states |
| `LAYA_AUTO_TASK` | `0` | Enable workflow-signature hint for `typed-decisions` |

## Build & Test

```bash
cargo build --release
cargo test -- --nocapture
```

## Systemd Deployment (`deploy/`)

- `deploy/cpu-performance-governor.service` — sets CPU scaling governor to `performance`
- `deploy/laya-worker-gpu0.service` — GPU 0 worker on `127.0.0.1:7886` (`LAYA_MICROBATCH_MS=0`)
- `deploy/laya-worker-gpu1.service` — GPU 1 worker on `127.0.0.1:7887` (`LAYA_MICROBATCH_MS=0`)
- `deploy/laya-gateway.service` — Rust gateway on `0.0.0.0:7885`
