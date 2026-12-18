# Laya Apple Silicon macOS Optimization & Benchmark Report (`Apple M4`)

Permanent record of hardware auto-detection, native Apple Silicon optimizations, numerical parity, and before/after benchmarks measured on an **Apple M4 Mac mini** across all three checkpoints (`multilingual`, `english`, `typed-decisions`), every backend (`metal`, `webgpu`, `cpu` `i8mm` / `Accelerate SME2`, PyTorch `mps` / `cpu`, `onnx`), and live HTTP serving (`c=16`, `c=32`).

---

## 1. Host & Automatic Hardware Detection

| Property | Measured Value |
|---|---|
| **Chip** | Apple M4 (`arm64`, 10 physical cores: 4 Performance + 6 Efficiency, 10-core Apple GPU) |
| **Memory** | 16 GB Unified Memory (`12,124 MB` Metal recommended max working set) |
| **ISA Extensions** | `NEON`, `DotProd (sdot)`, `I8MM (smmla)`, `FP16`, `BF16`, `SME` + `SME2` |
| **OS / Toolchains** | macOS 27.2 (`Darwin 27.2.0`), Rust `1.100.1`, Python `3.13.5`, PyTorch `2.15.0` (MPS), `transformers 5.27.0`, `onnxruntime 1.32.0` |
| **Zero-Flag Auto Config** | `laya-server` auto-detects `Apple M4 (4P+6E)`, `16,384 MB` RAM, `I8MM (smmla)`, and Metal UMA GPU → automatically selects **`--device metal --quant fp16 --threads 10`** |

---

## 2. What Was Optimized for macOS / Apple Silicon

1. **Native Apple Metal Compute Engine (`laya-native/crates/laya-metal`)**:
   - Hardware **`simdgroup_half8x8` / `simdgroup_float8x8` (`simdgroup_multiply_accumulate`)** FP16 GEMM with strict FP32 accumulation (exact calibration parity), dual-tile dispatch (`16×32` small-`M` for single-request saturation + `32×64` aliased-SMEM `8 KB` tile for high occupancy), and zero-barrier `simd_sum` small-`M` GEMV & LayerNorms.
   - `half4`-tiled online-softmax FlashAttention (`sdpa_packed_dh64`, global + sliding window `W=64`, zero `O(L^2)` mask buffer).
   - True zero-copy **`MTLResourceStorageModeShared`** Unified Memory I/O, **1 `MTLCommandBuffer` + 1 `MTLComputeCommandEncoder`** per forward, inline `set_bytes` (zero per-call bind-group allocations), Multi-LoRA, selective final Decision Head, and fused FP32 post-head.
   - Wired into `laya-server` as the automatic default (`--device auto` → `metal` `fp16`, also accepting `--device metal` / `--device mps` and `hybrid` = `metal + cpu`).
2. **macOS Hardware Discovery & Apple Silicon CPU (`laya-core`, `laya-cpu`)**:
   - `sysctlbyname` CPU brand (`Apple M4 (4P+6E)`), physical core topology, and Mach `host_statistics64` available/total RAM reporting (replacing Linux-only `/proc` & `/sys` probes that returned `"aarch64 CPU"` and `0 MB` RAM).
   - `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` on worker threads for P-core scheduling priority.
   - **ARMv8.6 `I8MM` (`smmla`)** `MR=4 × NR=4` `Q8_0` microkernel (`SimdTier::Arm64I8mm`), dynamically dispatched on M2–M5.
   - **Apple Accelerate (`cblas_sgemm`)** on macOS for `cpu --quant fp32`, tapping directly into Apple M4's **SME2 / AMX** matrix coprocessor.
3. **Portable `laya-wgpu` Metal & Python Ecosystem Fixes**:
   - Single-command-buffer submission on macOS in `laya-wgpu` (no mobile Android watchdog chunking).
   - `setup_laya_macos.sh`: branches on `arm64` vs `x86_64` so Apple Silicon installs modern PyTorch/MPS + `orjson` instead of Intel's legacy `torch==2.2.2` / `numpy<2` pin.
   - `scripts/laya_train_worker.py`: auto-selects `mps` on Apple Silicon (CUDA → MPS → CPU) with MPS memory reporting.
   - `laya/agent.py`: adds `LAYA_MPS_AMP=fp16|bf16|fp32` override (keeping verified optimal `mps_amp_min_rows=5` default) + MPS OOM cache cleanup.
   - `laya/onnx_agent.py`: adds opt-in `LAYA_ONNX_COREML=1` with safe CPU fallback (kept opt-in because ORT 1.32 CoreML fragments ModernBERT into 200 dynamic partitions).

---

## 3. Native Rust Engine: Before vs. After (All 3 Checkpoints)

All numbers are p50 latencies (warmup=2, iters=5) via `laya-server benchmark`, saved in `benchmarks/results/macos_m4_*.json`.

### 3.1 `multilingual` (`mmBERT-base`, 322M)

| Backend / Config | Memory | `short_x1` | `short_x3` | `long_x3` | `batch16x3` (48q) | `max \|dp\|` vs ref |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline `laya-server` (`auto` = `webgpu q8_0`)** | 350.1 MB | 48.54 ms | 94.12 ms | 778.17 ms | 1,038.68 ms (46.2 q/s) | 0.0000 |
| Baseline `laya-server` (`cpu q8_0`, `sdot` 10T) | 137.3 MB | 27.78 ms | 79.34 ms | 679.85 ms | 797.53 ms (60.1 q/s) | 0.0130 |
| Baseline `laya-server` (`cpu q8_0`, `sdot` 4T P-only) | 137.3 MB | 29.19 ms | 82.46 ms | 1,049.06 ms | 1,162.69 ms (41.2 q/s) | — |
| Python PyTorch MPS (`torch 2.15`, default) | — | 14.87 ms | 25.81 ms | 177.25 ms | 264.68 ms (181.4 q/s) | 0.0014 |
| Python PyTorch CPU (`torch 2.15`, 4T FP32) | — | 23.05 ms | 43.33 ms | 318.00 ms | 434.02 ms (110.6 q/s) | 0.0000 |
| Python ONNX Runtime (`CPUExecutionProvider`) | — | 22.38 ms | 44.77 ms | 535.66 ms | 725.47 ms (66.2 q/s) | 0.0000 |
| **Optimized `cpu q8_0` (`I8MM smmla` + QoS, 10T)** | **137.3 MB** | **26.00 ms** | **69.39 ms** | **623.48 ms** | **696.70 ms (69.1 q/s)** | 0.0243 |
| **Optimized `cpu fp32` (`Accelerate SME2`)** | 478.5 MB | 29.02 ms | **47.97 ms** | **487.60 ms** | **478.64 ms (100.2 q/s)** | **0.0000** |
| **Optimized `laya-server` (`auto` = `metal fp16`)** | 619.5 MB | **7.44 ms** | **16.68 ms** | **153.16 ms** | **210.10 ms (228.5 q/s)** | **0.0000** |
| **Speedup (`metal fp16` vs Baseline `auto`)** | — | **`6.52×`** | **`5.64×`** | **`5.08×`** | **`4.94×`** | **100% parity** |
| **Speedup (`metal fp16` vs PyTorch MPS)** | — | **`2.00×`** | **`1.55×`** | **`1.16×`** | **`1.26×`** | — |

### 3.2 `english` (`ModernBERT-large`, 421M)

| Backend / Config | Memory | `short_x1` | `short_x3` | `long_x3` | `batch16x3` (48q) | `max \|dp\|` |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline `laya-server` (`auto` = `webgpu q8_0`)** | 459.7 MB | 91.47 ms | 195.13 ms | 1,864.96 ms | 2,415.84 ms (19.9 q/s) | 0.0000 |
| Baseline `laya-server` (`cpu q8_0`, `sdot` 10T) | 401.0 MB | 62.54 ms | 172.28 ms | 1,870.59 ms | 2,118.03 ms (22.6 q/s) | 0.0059 |
| Python PyTorch MPS (`torch 2.15`, default) | — | 28.61 ms | 57.27 ms | 473.83 ms | 647.11 ms (74.2 q/s) | 0.0013 |
| Python PyTorch CPU (`torch 2.15`, 4T FP32) | — | 66.64 ms | 115.84 ms | 847.91 ms | 1,098.45 ms (43.7 q/s) | 0.0000 |
| **Optimized `cpu q8_0` (`I8MM smmla` + QoS, 10T)** | **401.0 MB** | **57.82 ms** | **149.94 ms** | **1,650.39 ms** | **1,898.38 ms (25.3 q/s)** | 0.0098 |
| **Optimized `cpu fp32` (`Accelerate SME2`)** | 1,410.9 MB | 69.34 ms | **124.34 ms** | **1,223.93 ms** | **1,223.44 ms (39.2 q/s)** | **0.0000** |
| **Optimized `laya-server` (`auto` = `metal fp16`)** | 812.8 MB | **16.61 ms** | **43.70 ms** | **419.80 ms** | **575.42 ms (83.4 q/s)** | **0.0000** |
| **Speedup (`metal fp16` vs Baseline `auto`)** | — | **`5.51×`** | **`4.47×`** | **`4.44×`** | **`4.20×`** | **100% parity** |
| **Speedup (`metal fp16` vs PyTorch MPS)** | — | **`1.72×`** | **`1.31×`** | **`1.13×`** | **`1.12×`** | — |

### 3.3 `typed-decisions` (`ModernBERT-large`, 421M)

| Backend / Config | Memory | `short_x1` | `short_x3` | `long_x3` | `batch16x3` (48q) | `max \|dp\|` |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline `laya-server` (`auto` = `webgpu q8_0`)** | 459.7 MB | 91.51 ms | 196.55 ms | 1,865.14 ms | 2,417.45 ms (19.9 q/s) | 0.0000 |
| Baseline `laya-server` (`cpu q8_0`, `sdot` 10T) | 401.0 MB | 60.47 ms | 171.10 ms | 1,854.20 ms | 2,145.96 ms (22.3 q/s) | 0.0088 |
| Python PyTorch MPS (`torch 2.15`, default) | — | 28.65 ms | 57.26 ms | 472.80 ms | 646.45 ms (74.3 q/s) | 0.0006 |
| **Optimized `cpu q8_0` (`I8MM smmla` + QoS, 10T)** | **401.0 MB** | **58.12 ms** | **151.33 ms** | **1,645.71 ms** | **1,899.49 ms (25.3 q/s)** | 0.0062 |
| **Optimized `cpu fp32` (`Accelerate SME2`)** | 1,410.9 MB | 69.33 ms | **124.67 ms** | **1,231.19 ms** | **1,228.60 ms (39.1 q/s)** | **0.0000** |
| **Optimized `laya-server` (`auto` = `metal fp16`)** | 812.8 MB | **16.22 ms** | **43.14 ms** | **419.44 ms** | **575.16 ms (83.5 q/s)** | **0.0000** |
| **Speedup (`metal fp16` vs Baseline `auto`)** | — | **`5.64×`** | **`4.56×`** | **`4.45×`** | **`4.20×`** | **100% parity** |

---

## 4. Live HTTP Server Throughput & Concurrency (`laya-server serve --device auto --preload multilingual`)

| Workload | Baseline (`webgpu q8_0`) | **Optimized (`metal fp16`)** | Improvement |
|---|---:|---:|---:|
| **Sequential `/v1/systemone` (`x1`)** | 49.70 ms p50 | **10.64 ms p50** (10.24 ms min) | **`4.67×` faster** |
| **Sequential `/v1/systemone` (`x3`)** | 95.24 ms p50 | **17.61 ms p50** (17.36 ms min) | **`5.41×` faster** |
| **Concurrent `c=16` (`3q/req`, 128 reqs)** | 14.1 req/s (42.3 q/s), p95 1,143.9 ms | **70.6 req/s (211.7 q/s)**, p95 **232.6 ms**, **0 errors** | **`5.01×` throughput, `4.92×` lower p95** |
| **Concurrent `c=32` (`3q/req`, 192 reqs)** | **0.0 req/s (100% timed out)** | **71.4 req/s (214.2 q/s)**, p95 **463.9 ms**, **0 errors** | **Eliminated load collapse** |

---

## 5. Verification Gates

| Suite | Result |
|---|---|
| `cargo test --release -p laya-core -p laya-cpu -p laya-metal -p laya-server` | **14 passed, 0 failed** (unit + SIMD bit-near-identical + full HTTP/Admin/LoRA/MCP/Skill integration) |
| `ruff check laya/ --select=E9,F63,F7,F82,F401,F811 --line-length=120` + `compileall` | **Pass** |
| `tests/test_criteria.py`, `test_router.py`, `test_hooks.py`, `test_hooks_api.py`, `test_portability.py` | **2,220 passed, 0 failed** |
| `pytest tests/test_onnx.py` | **4 passed, 0 failed** |
| `verify/laya_smoke_test.py --models ./models` (MPS, all 3 checkpoints + presets + Router) | **All checks passed** |
| `laya-server doctor --models-dir ./models` | **PASS** (`Apple M4 (4P+6E)`, `I8MM (smmla)`, `16,384 MB`, `Metal GPU 0: Apple M4`, self-test `3.42 ms`) |

---

## 6. Reproduce on Any Apple Silicon Mac

```bash
# 1. Native Rust doctor + full multi-backend benchmark
cd laya-native && cargo build --release -p laya-server
./target/release/laya-server doctor --models-dir ../models
./target/release/laya-server benchmark --models-dir ../models --models multilingual,english,typed-decisions --devices all

# 2. Python PyTorch MPS/CPU + ONNX + live HTTP concurrency benchmark
.venv/bin/python benchmarks/bench_macos.py \
  --models-dir ./models \
  --models multilingual,english,typed-decisions \
  --sections torch,onnx,http \
  --out benchmarks/results/macos_m4_python_http.json
```
