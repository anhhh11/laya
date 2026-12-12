# Laya Optimization & Native Multi-Target Architecture Guide

Engineering deep dive comparing **Original Stock Laya** against the **Optimized Laya Platform** across GPU kernels, CPU/Android SIMD, WebGPU/Browser WASM, HTTP micro-batching, Multi-LoRA calibration, MCP, and on-device training.

For the companion measured tables across all workloads and physical devices, see [benchmarks-optimized-rtx2060.md](benchmarks-optimized-rtx2060.md), [q4-vs-q8-and-speed-roadmap.md](q4-vs-q8-and-speed-roadmap.md), [vision-multimodal.md](vision-multimodal.md), and [vision-pairing-rtx2060.md](vision-pairing-rtx2060.md).

---

## 1. Original Laya vs. Optimized Laya: Architectural Overview

| Dimension | Original Stock Laya (Eager / `compile=True`) | Phase 1 Full-Wave (Triton v3 + Rust Gateway) | **Phase 2 & 3 Unified Native `laya-server`** |
|---|---|---|---|
| **Runtime & Packaging** | Python + PyTorch + HuggingFace + FastAPI (`~6+ GB` venv/CUDA libs) | Rust Axum gateway (`4.0 MB`) + 2 isolated Python/Triton workers | **Single `13.56 MiB` Rust ELF** (`libc`, `libm`, `libgcc_s` only; `11.87 MiB` Android; `965 KiB` gz WASM) |
| **`multilingual` `short_x1` GPU** | `28.77 ms` fwd / `30.11 ms` e2e | `2.69 ms` fwd / `3.25 ms` e2e (`10.7×` fwd) | **`2.38 ms` e2e** (`fp16`) / **`2.37 ms`** (`w8a16`) (**`12.7×` faster**) |
| **`multilingual` `long_x3` (`L=966`)** | `113.05 ms` fwd / `116.28 ms` e2e | `43.92 ms` fwd / `45.87 ms` e2e | **`19.99 ms` e2e** (`fp16`) / **`19.84 ms`** (`hybrid`) (**`5.86×` faster**) |
| **Live `:7885` `multiling_x1` HTTP Wall** | `9.71 ms` (Triton v2, 1 Python proc) | `5.78 ms` p50 (`4.19 ms` infer) | **`3.76 ms` localhost / `4.01 ms` LAN p50** (`3.33 ms` infer; **`0.43 ms` HTTP+Router gap**) |
| **Concurrent `/v1/systemone` (`c=32`, 3q)** | `235 req/s` (`705 q/s`), `p95 = 315 ms` | `463.0 req/s` (`1,389 q/s`), `p95 = 90.0 ms` | **`519.1 req/s` (`1,557.3 q/s`)**, **`p95 = 77.4–88.3 ms`** (**`2.21×` q/s, `4.1×` lower p95**) |
| **Dual-GPU Resident VRAM** | `~5.0–5.1 GiB / GPU` (`~6.1 GiB` free) | `5,076 / 5,094 MiB` (`7.01 GiB` free) | **`1,454 MiB / GPU`** (`--preload multilingual` + lazy load -> **`10.41 GiB / GPU` free**) |
| **CPU / Edge / Browser Targets** | PyTorch CPU / ONNX runtime required | Server-only CUDA + Python | **7-tier portable SIMD CPU (`137 MB` RAM)**, **Android `sdot`**, **Vulkan/Metal/DX12 + Browser WebGPU** |
| **Numerical Parity (`864` Cases)** | Baseline (`863/864` vs FP32) | **`864/864` (`100%`)** vs stock FP16, `0` NaN/Inf | **`100%` argmax parity** (`max \|dp\| <= 0.0010` `fp16`), `compute-sanitizer: 0 errors` |
| **Extensibility & Agent Tooling** | Offline Python `laya-train` CLI | Static checkpoints at startup | **Live Multi-LoRA (`base:lora`), 0-ms calibration sidecars, `ArcSwap` reload, Native MCP, Studio GUI, `laya-system1` Skill** |

### 1.1 Why Original Laya Bottlenecked (and Why `torch.compile` Stalled on Turing `sm_75`)

1. **GPU Kernel Launch Storm & Full-Sequence Head Waste**:
   Stock eager PyTorch launches hundreds of small elementwise, normalization, rotary, and GEMM kernels per forward (`28.77 ms` on `multilingual`, `36.75 ms` on `english`), runs both Decision Head layers over all `M = B·L` sequence tokens even though only `MS = B·S` (`[CLS]` + option markers) are read at the end, and leaves `scorer` and `act_head` in eager FP32.
2. **Why `torch.compile` and TileLang Hit Walls on RTX 2060 (`sm_75`)**:
   - **Turing Hardware Constraints**: `sm_75` (30 SMs, `64 KB` SMEM/SM, 125W cap) lacks Ampere BF16 Tensor Cores (`sm_80+`), lacks `cp.async`, has no FlashAttention-2 kernels in PyTorch/TensorRT, and **halves FP16 Tensor Core throughput (`52 -> 26 TFLOPS`)** whenever dense GEMMs default to FP32 accumulation (`CUBLAS_COMPUTE_32F`).
   - **Dynamic-Shape Mask Materialization**: Under dynamic shapes, TorchInductor cannot prove last-dimension alignment on ModernBERT's broadcast `(rows, 1, L, L)` mask and materializes a dense `[rows, heads, L, L]` buffer (**`0.8 GB` at `32 × 1024` tokens**), thrashing GDDR6 bandwidth and the caching allocator.
   - **Cold Compilation & Process-Global Graph Lock**: Inductor cold-start takes tens of seconds per shape, re-records CUDA graphs for un-warmed concrete shapes, and `compile_mode="reduce-overhead"` serializes replays across agents behind a module-level Python `threading.Lock` while cloning output tensors on every step.
   - **TileLang Target Lock-In**: TileLang's GPU primitives (`T.alloc_fragment`, `GemmWarpPolicy`, 16-bit types) are CUDA-specific and lower on CPU only to a scalar reference loop, offering no portable desktop/mobile/WebGPU path.
3. **CPython Single-GIL & Lock Contention Ceiling (`267.9 req/s` at `0.00 ms` GPU)**:
   Replacing the GPU forward in `laya.serve` with an instant `0.00 ms` NumPy no-op on the 14-core Xeon revealed a hard single-process ceiling of **`267.9 req/s`** (`p95 = 113.1 ms`):
   - One Python GIL was shared by `uvloop` and both GPU worker threads (`13.83 ms` of pure Python CPU work per `16×3` batch).
   - Both GPU workers serialized behind a single process-global `_TOKENIZE_LOCK`, calling `tok(single_str)` 16 times instead of batched `encode_batch`.
   - `lang.analyse()` scanned every JSON state **three times** in Python (`378–800 µs`), `Router` called `inspect.signature()` and `uuid.uuid4()` twice per call, `serialize_state` duplicated `_state_length`'s `json.dumps`, and `len(states) == 1` disabled thread-local question-head caching (`10` global lock hits per 3-question request).
4. **Serving Queue & Graph-Pool Tail Spikes (`p95 = 315–508 ms`)**:
   - `_Worker._pump` executed `await asyncio.sleep(2 ms)` *before* starting its `infer_ms` timer whenever a prior burst had occurred within 50 ms, silently adding `+2.0 ms` to uncontended sequential calls.
   - `english` and `multilingual` shared one worker queue (head-of-line blocking), while 3 isolated CUDA Graph pools with fine `(B, L, S)` bucketing (`>1,500` keys vs a 64-entry LRU) triggered live graph evictions and 3-pass re-captures under `_GRAPH_CAPTURE_LOCK`.

---

## 2. GPU Engine Optimizations: Phase 1 Triton → Phase 2 Native CUDA

### 2.1 Phase 1 (`laya/triton_kernels.py` + `laya/fast_triton.py`)
- **In-Graph Post-Head Fusion (`33 -> 0` Eager Launches)**: Converted `scorer` and `act_head` weights to FP16 while keeping LayerNorm, softmax, and Shannon entropy in strict FP32; fused 3-state `mmask_i8` handling (`K=1` and mixed masks) and action softmax directly *inside* the captured CUDA Graph. `FastTritonLaya.forward_probs` executes **1 pinned async `int32` H2D DMA → 1 `cudaGraphLaunch` → 1 pinned async D2H DMA**.
- **Selective Final Decision Head & Zero-Cost Epilogues**: Evaluates Head Layer 1 only at `MS = B·S` (`[CLS]` + option marker positions) instead of all `M = B·L` tokens, and folds residual biases (`out_b`, `l2b`) directly into `fused_add_ln` and `fused_residual_add_fp32` in strict FP32 (`0 µs` extra kernel cost).
- **Turing `sm_75` Mixed-Precision Recipe**: Uses `52 TFLOPS` FP16-accumulated Tensor Core GEMMs on `sm < 80` while keeping attention accumulation, softmax, norms, and residuals in FP32 — achieving **`864 / 864` (`100%`) argmax parity** vs stock PyTorch FP16 (`0` NaN/Inf).
- **Zero-Copy Long-Context RoPE + Sliding Window (`L > 512`)**: `fused_rope_and_pack_chunk_qkv` eliminated the `6×` KV `unfold` DRAM expansion (`5.6 GB` saved on `long_x15`, `-22.4 to -40.0 ms` latency drop).
- **Shared Per-Device Graph Pool & `W8A16` Split-K WMMA**: Sharing one `graph_pool_handle()` per GPU across all checkpoints + coarsened micro-batch buckets (`_MAX_GRAPHS = 128`) saved **`-676 MiB / GPU`** in FP16, while symmetric per-channel INT8 weight-only quantization (`w8a16`, custom `sm_75` Split-K WMMA for `M <= 80` + Triton dequant for `M > 80`) saved **`-1,500 MiB / GPU`**.

### 2.2 Phase 2 (`laya-native/crates/laya-cuda/` — Zero-Python Native CUDA)
- **Zero Hard-Link Dynamic Driver & cuBLAS Loader (`src/ffi.rs`)**: Loads `libcuda.so.1` / `nvcuda.dll`, `libcublasLt.so.12`, and `libcublas.so.12` lazily via `dlopen` (`RTLD_GLOBAL`). The unified `laya-server` binary links **zero** CUDA libraries at the ELF level and runs out of the box on AMD, Intel, or headless CPU machines without `LD_LIBRARY_PATH`.
- **Zero-Spill AOT `sm_75` + PTX Fatbin (`518 KB`)**: Compiles 29 custom CUDA C++ kernels into an embedded `sm_75` + forward-compatible `compute_75` PTX fatbin with **`0` register spills across all 29 kernels** and **`0` errors under `compute-sanitizer --tool memcheck`**.
- **WMMA Zero-Copy FlashAttention v2 (`laya_flash_attn_qkv_d64_f16` & `sel_d64_f16`)**:
  - Tiled `BQ = 32, BC = 32` in `16 KB` shared memory (`4 CTAs / SM` on Turing's `64 KB` SMEM), pre-scaling `0.125 * Q` for full-rate `52 TFLOPS` `wmma<half>` QK and PV Tensor Core fragments with strict FP32 online softmax.
  - Reads strided packed `[B, L, 3, H, Dh]` directly with integer `lens[B]` and sliding radius `W = 64`, writing contiguous `[B*L, H*Dh]` with **zero mask buffers** and **zero post-SDPA transpose copies**: executes in **`9.7 µs`** at `(B=1, L=72)` and **`272.1 µs`** at `(B=3, L=966)` — **`7.04×` faster** than PyTorch CUTLASS SDPA, cutting `multilingual` `long_x3` from `48.24 ms` down to **`19.99 ms`**.
- **Register-Cached LayerNorms, Multi-LoRA LRU & Deterministic Zero-Leak `Drop`**:
  - Keeps row activations in registers across mean/variance/normalize (`D <= 2048`), vectorizes `__half2` `erf`-GeGLU, applies cached Multi-LoRA deltas (`Y += scale * (X @ A^T) @ B^T`) without touching base weights, and deterministically releases all `CUgraphExec` handles plus the shared `600 MiB` transient arena when the last model unloads (`6,147.4 MiB` exact free-VRAM invariant across 5 load/unload cycles).

---

## 3. CPU & Android Edge Optimizations (`crates/laya-cpu`)

1. **7-Tier Runtime-Dispatched Portable SIMD (Zero `-C target-cpu=native`)**:
   Compiled with a universal baseline (`SSE2` on `x86_64`, `NEON` on `aarch64`) and per-function `#[target_feature]` runtime dispatch so one binary scales safely across every CPU generation:
   - **`AVX-VNNI` (`Core i5-12500` Alder Lake+)**: `{vex} vpdpbusd` INT8 dot-products using an on-the-fly `w_i8 ^ 0x80` sign-bias trick with zero extra weight storage.
   - **`AVX2 + FMA` (`Ryzen 5 5600G`, `Ryzen 3 2200G`, `Xeon E5-2680 v4`)**: `MR=3, NR=4` 12-YMM register-blocked `vpmaddubsw + vpmaddwd + vfmadd231ps` microkernels + dynamically gated `F16C`.
   - **`SSE4.2 + SSSE3 + SSE4.1` (`Intel Celeron J3455`)**: 128-bit `_mm_maddubs_epi16` path; full `objdump -d` ELF audit verified `4,039` AVX/FMA/VNNI instructions strictly inside `#[target_feature]` functions and **`0` illegal VEX instructions** in baseline code (**zero `SIGILL` risk**).
   - **`ARM64 dotprod` (`LG V50 Snapdragon 855`)**: `MR=4, NR=2` `sdot` INT8 dot-product microkernel (`30` `sdot` instructions strictly inside `dotprod`-gated functions, `0` outside; requires no `i8mm`).
   - **`ARM64 NEON`**, **`WASM simd128`** (`i16x8_extmul_*_i8x16 + i32x4_extadd_pairwise_i16x8`), and **Portable `Scalar`** (`round_ties_even` activation quantization verified **100% bit-identical** across `AVX2 == SSE4.2 == Scalar`).
2. **Topology-Aware Physical & Big.LITTLE Thread Pool (`src/pool.rs`)**:
   Automatically binds to **physical cores only** on x86 (avoiding SMT cache contention) and uses `sched_setaffinity` on ARM64 Linux/Android to pin worker threads exclusively onto **Big.LITTLE performance cores** (`cpu4..7` Cortex-A76 on Snapdragon 855, skipping little `A55` cores). On `LG V50`, `--device auto` selects `cpu` `sdot` (`369.47 ms`, `137.3 MB` RAM) ahead of `Adreno 640` WebGPU (`1,055.41 ms`, `350.1 MB`).
3. **`Q8_0` / `Q4_0` Block Quantization & Zero-Copy `mmap` Vocabulary (`137.3 MB` Active RAM)**:
   Encoder and head matrices stream in compact `Q8_0` / `Q4_0` blocks while `mmBERT-base`'s `393 MB` (`256,000 × 768`) token embedding table stays memory-mapped on disk, paging only the `M` active token rows per request (`137.3 MB` resident RAM for `multilingual`, `30.17–40.61 ms` `short_x1` on 6-core `Ryzen 5 5600G`).

---

## 4. Portable WebGPU (`crates/laya-wgpu`) & Browser WASM SDK (`crates/laya-wasm`)

1. **Strict WebGPU 1.0 WGSL Compute Engine (9 Shader Modules, Zero `shader-f16` Bugs)**:
   - Uses pure `f32` compute over 36-byte `Q8_0` `u32`-packed storage blocks (`GpuBlockQ8`), `<= 7` storage buffers + `1` 256B-aligned dynamic-offset uniform arena per stage (`<= 8` WebGPU 1.0 default limit), and sharded token embeddings (`<= 81 MiB`/shard, safely inside the `128 MiB` `maxStorageBufferBindingSize` limit on browsers and mobile GPUs).
   - Includes `sdpa_packed_dh64` (zero-spill 32-query online-softmax FlashAttention for global and `W=64` sliding attention with zero `O(L^2)` mask buffers), bank-conflict-free `BM=32, BN=64, BK=32` `vec4` tiled `Q8_0` matmul + `q8_gemv`, degree-6 `erf`-GeGLU (`1.416e-7` max error), `lora_delta.wgsl`, and fused `post_head.wgsl`.
   - On integrated `Radeon Vega 7`, `batch16x3` runs **`1.84×` faster** than the 6-core AVX2 CPU with `100%` cross-backend argmax parity.
2. **Qualcomm Android KGSL `2,000 ms` Watchdog & Desktop TDR Protection**:
   Mobile Adreno GPUs terminate any single `vkQueueSubmit` exceeding `2.0 s`. `laya-wgpu` combines adaptive chunked `CommandEncoder` flushes (`< 350 ms` per submit on Android, uploading incremental uniform slices and polling `Maintain::Wait` between chunks) with automatic row sub-batching (`<= 192` tokens/pass on Android), verified to `max |d_logit| < 1e-4` against single-submit execution.
3. **`2.56 MiB` (`965 KiB` Gzipped) Browser SDK & Self-Contained Studio Playground**:
   - `laya-wasm` compiles `laya-core` + `laya-wgpu` + `WasmCpuFallbackBackend` (`simd128` fallback requiring no `SharedArrayBuffer` COOP/COEP headers) into `/sdk/laya-webgpu.{js,wasm}`, exposing `LayaBrowserEngine.{loadFromUrls, loadFromBytes, loadLoraFromBytes, predict, backendInfo}` with automatic config inference from SafeTensors shapes.
   - Embedded zero-CDN `/playground` provides a compact 2-column workbench with `Server | Browser WebGPU` switching, Visual Question Builder, side-by-side `base` vs `base:lora` A/B comparison, inline `Fix & Save` feedback, CSV/JSONL template & active-learning pre-labeling, live training progress, 1-click Skill `.zip` export, and live `Browser WebGPU` / `curl` / `Python` / `Rust` / `MCP` snippets.

---

## 5. Serving, Python Hot-Path & Production Platform Features

1. **Python In-Process Hot-Path Cleanups (`laya/{common,agent,router,lang,serve}.py`)**:
   For applications importing the Python `laya` package directly, lock-free `backend_tokenizer.encode_batch_fast`, C-level single-pass `lang.analyse` (**`11.3×` faster**: `128.55 -> 11.35 µs` on Xeon with `58/58` bit-exact parity), `@lru_cache` kwarg inspection, structural `_same_question_schema`, single-request question-head caching, and `orjson` cut `Router.predict_batch(16x3)` Python overhead by **`2.23×`** and `0-ms` GPU batch serving latency by **`2.28×`**.
2. **Native Rust Worker-Pull Adaptive Micro-Batcher (`crates/laya-server`)**:
   - **Zero uncontended sleep (`0.0 ms`)**: Idle slots claim incoming single requests immediately (`3.76 ms` localhost / `4.01 ms` LAN p50; `0.43 ms` total HTTP + JSON + language-routing overhead).
   - **Bounded worker-pull coalescing (`in_flight <= 2`)**: Under burst concurrency, requests coalesce by `(model, adapter, questions, controls)` with zero cross-model head-of-line blocking (`519.1 req/s` / `1,557.3 q/s` at `c=32`, **`4.1×` lower p95** than Triton v2) plus `hybrid` GPU→CPU spillover when primary GPU slots saturate.
3. **Selective Preload, Multi-LoRA, Zero-Overhead Calibration & Atomic `ArcSwap` Reload**:
   - `--preload multilingual` keeps startup VRAM at **`1,454 MiB / GPU`** (`10.41 GiB / GPU` free for co-resident services) while lazy-loading `english` or `typed-decisions` on demand with configurable LRU (`--max-loaded`) and idle reaping (`--idle-unload-secs`).
   - **Multi-LoRA & Calibration-Only Sidecars**: `<base>:<adapter>` (`multilingual:vi-support`) applies rank-`r` adapters (`Wqkv`, `Wo`, `Wi`, `Wo`) + per-adapter `[choice, score, noul]` and per-language temperatures from `<adapter>.adapter_config.json`. Calibration-only adapters (`0` `lora_A` tensors) skip matmul deltas completely (**`0.00 ms` latency overhead**).
   - **Shadow-Verified `ArcSwap` Hot-Reload**: `POST /v1/admin/reload` (or `SIGHUP`) loads new weights off the hot path, runs a 1-pass finite sanity check, and atomically swaps pointers — rejecting corrupt files with `HTTP 422` while serving `100%` of live traffic uninterrupted.
4. **Native MCP, On-Device Training API & Exportable `laya-system1` Agent Skill**:
   - **Native Rust MCP**: Built-in JSON-RPC 2.0 Streamable HTTP (`POST /mcp`) and `stdio` (`laya-server mcp [--remote URL]`) exposing 10 tools (`laya_decide`, `laya_decide_batch`, `laya_route`, `laya_models`, `laya_load_model`, `laya_unload_model`, `laya_reload`, `laya_doctor`, `laya_train`, `laya_train_status`).
   - **End-to-End Dataset & Training Loop**: `/v1/admin/{template,feedback,prelabel,train}` + `scripts/laya_train_worker.py` support UTF-8 BOM CSV & JSONL validation, active-learning uncertainty sorting, GPU FP16 AMP / CPU `calibrate`, `lora`, `lora+calibrate`, and `finetune` modes with automatic safety-gated hot-reload.
   - **Portable Agent Skill (`skills/laya-system1/` & `GET /sdk/laya-skill.zip`)**: Zero-dependency stdlib Python (`laya_client.py`, `dataset_tool.py`, `train_and_reload.py`) and TypeScript (`laya_client.ts`) clients + Bayesian/Symbolic gating recipes for Antigravity, Claude Code, Codex, and Cursor.
