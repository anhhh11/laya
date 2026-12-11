# `Q4_0` vs `Q8_0` vs `FP16` Hardware Benchmark & Encoder Speedup Roadmap

Real-hardware quantization benchmarks of Laya's `multilingual` (`mmBERT-base`, 322M parameters, 256k vocabulary, 22 layers) across four distinct hardware targets, paired with a 60-source literature synthesis (NotebookLM deep research) on how to make small bidirectional encoder decision models **2×–10× faster** on CPU, CUDA (`sm_75`), WebGPU, and Android ARM64.

---

## 1. Real Artifact Size Reality (`multilingual` 322M)

| Format | Weight File | Size | Delta vs `FP16` | Delta vs `Q8_0` | Why |
|---|---|---:|---:|---:|---|
| **`FP16`** | `model.safetensors` | `615 MiB` | — | — | All weights in FP16 |
| **`Q8_0`** | `model.q8_0.layaq` | `510 MiB` | `-17.1%` (`-105 MiB`) | — | Linear layers Q8_0 (`~117 MB`), `tok_embeddings` F16 (`393 MB`) |
| **`Q4_0`** | `model.q4_0.layaq` | `450 MiB` | `-26.8%` (`-165 MiB`) | **`-11.7%` (`-60 MiB`)** | `256k × 768` F16 `tok_embeddings` (`393 MB`) is **83.4%** of the file |

> **Key Size Insight**: Quantizing only transformer linear layers to `Q4_0` saves just `60 MiB` on `multilingual` because the 256k-token embedding table stays in `F16` (`393 MB`). Quantizing `tok_embeddings` row-wise to `INT8` (zero retraining, cosine `≥ 0.9994`) cuts `~197 MiB` immediately — more than `3×` the space savings of `Q4_0` linear weights with negligible quality loss.

---

## 2. Four-Machine Real Hardware Benchmark (`multilingual` 322M)

All workloads measured via `laya-server benchmark --models multilingual --json` (`zero_nan_inf: true` across every run):

| Host / Backend | Quant | `short_x3` mean (ms) | `long_x3` p50 (ms) | `batch16x3` p50 (ms) | `batch16x3` q/s | Verdict vs `Q8_0` / `FP16` |
|---|---|---:|---:|---:|---:|---|
| **RTX 2060 12GB (`cuda:1`, Turing `sm_75`)** | **`FP16`** | **`3.30`** | **`19.13`** | **`25.15`** | **`1,916.4`** | **Best GPU format** (Tensor Cores) |
| **RTX 2060 12GB (`cuda:1`)** | `W8A16` | `4.49` | `20.38` | `26.60` | `1,806.6` | `-36%` slower on `short_x3` |
| **RTX 2060 12GB (`cuda:1`)** | `Q4_0` *(maps to W8A16)* | `4.74` | `20.30` | `26.53` | `1,808.7` | `-44%` slower on `short_x3` |
| **Intel Xeon E5-2680 v4 (`14T`, AVX2)** | `FP16` | `472.3` | `3,320.3` | `4,511.2` | `10.6` | Baseline |
| **Intel Xeon E5-2680 v4 (`14T`, AVX2)** | **`Q8_0`** | **`156.0`** | **`1,207.9`** | **`1,337.3`** | **`36.2`** | **`3.0–3.4×` faster than `FP16`** |
| **Intel Xeon E5-2680 v4 (`14T`, AVX2)** | `Q4_0` | `405.8` | `1,999.0` | `2,615.8` | `17.0` | **`1.7–2.6×` SLOWER than `Q8_0`** |
| **AMD Ryzen 5 5600G (`6T`, AVX2)** | `FP16` | `414.5` | `5,215.7` | `6,421.9` | `7.5` | Baseline |
| **AMD Ryzen 5 5600G (`6T`, AVX2)** | **`Q8_0`** | **`130.1`** | **`1,715.7`** | **`2,131.3`** | **`23.3`** | **`3.0–3.2×` faster than `FP16`** |
| **AMD Ryzen 5 5600G (`6T`, AVX2)** | `Q4_0` | `230.3` | `2,665.7` | `3,542.2` | `13.6` | **`1.6–1.8×` SLOWER than `Q8_0`** |
| **AMD Radeon Vega 7 (5600G WebGPU)** | **`Q8_0`** | `157.4` | **`1,264.7`** | `1,928.8` | **`24.9`** | Beats 5600G CPU on `long_x3` & `batch16x3` |
| **AMD Radeon Vega 7 (5600G WebGPU)** | `Q4_0` *(dequant to Q8)* | **`155.2`** | `1,266.6` | **`1,919.3`** | **`24.9`** | Identical speed (uses `q8_matmul.wgsl`) |
| **AMD Ryzen 3 2200G (`4T`, AVX2)** | **`Q8_0`** | **`378.6`** | **`4,737.0`** | **`6,422.4`** | **`7.6`** | Best CPU format on 2200G |
| **AMD Ryzen 3 2200G (`4T`, AVX2)** | `Q4_0` | `482.9` | `5,726.9` | `7,468.0` | `6.4` | **`1.16–1.28×` SLOWER than `Q8_0`** |
| **AMD Radeon Vega 8 (2200G host)** | `WebGPU` | — | — | — | — | `/dev/dri/renderD128` present; needs Vulkan ICD (`mesa-vulkan-drivers`) |
| **Snapdragon 855 Android (`4× A76 sdot`)** | **`Q8_0`** | **`382.9`** | **`6,919.4`** | **`6,397.6`** | **`7.3`** | Best mobile format |
| **Snapdragon 855 Android (`4× A76 sdot`)** | `Q4_0` | `774.7` | `9,893.7` | `11,133.0` | `4.3` | **`1.43–2.02×` SLOWER than `Q8_0`** |

---

## 3. Decision Accuracy & Probability Calibration Drift (`FP16` vs `Q8_0` vs `Q4_0`)

Measured live via `laya-server serve --device cpu` across 10 multi-head Vietnamese & English scenarios (18 total `choice` / `score` / `noul` decisions on Ryzen 5 5600G):

| Comparison | HTTP Mean Latency | Argmax Parity | Mean `|Δp|` | Max `|Δp|` | Calibration Impact |
|---|---:|---:|---:|---:|---|
| **`FP16` Reference** | `574.1 ms` | `18/18` (`100%`) | `0.0000` | `0.0000` | Reference |
| **`Q8_0` vs `FP16`** | **`185.6 ms` (`3.09×` faster)** | **`18/18` (`100%`)** | **`0.0082`** | **`0.0451`** | Virtually lossless |
| **`Q4_0` vs `FP16`** | `345.8 ms` (`1.86×` slower than Q8) | `18/18` (`100%`) | `0.0732` (**`8.9×` worse**) | `0.3604` (**`8.0×` worse**) | Severe confidence distortion (breaks `min_confidence` thresholds without recalibration) |

---

## 4. Root Cause: Why `Q4_0` Is Slower Than `Q8_0` on Bidirectional Encoders

1. **Compute-Bound Prefill vs. Memory-Bound Decode**: Autoregressive LLMs decode `M = 1` token at a time (pure memory-bandwidth bound, where 4-bit shines). Bidirectional decision encoders process all `M = 64..966` prompt tokens simultaneously — they are **compute/GEMM-bound**.
2. **Per-Row Nibble Unpacking Without `M×N` Register Tiling**: In `laya-cpu/src/simd.rs`, `gemm_q4_0_avx2` and `gemm_q4_0_arm_dotprod` unpack 4-bit nibbles inside a `1×1` `(ml, n)` loop (`M` redundant unpacks per weight block), whereas `gemm_q8_0_*` uses multi-row register tiling directly over native `u8 × s8` (`AVX2`) and `sdot` (`ARM64`).

---

## 5. Ranked Roadmap for Significant Speedups (`2×–10×`)

Synthesized from 60 papers & native engine studies (`ModernBERT`, `mmBERT`, `Bekko`, `Granite R2`, `PiToMe`, `NarrowBERT`, `MoSE`, `BitNet` / `BitEmbed`, `T-MAC`, `tensai`, `llama.cpp` PR #27402, `MATH_10X_RESEARCH`):

### Tier 1 — Zero-Retraining Engineering Wins (Lowest Risk, Exact or Near-Exact)

| Priority | Optimization | Expected Speedup | Size / RAM Cut | Accuracy Risk | Notes |
|---:|---|---|---|---|---|
| **1** | **Row-wise `INT8` `tok_embeddings` (`256k × 768`)** | Faster cold load & RAM | **`-197 MiB` (`-39%` total `.layaq`)** | Negligible (`cos ≥ 0.9994`) | Cuts `multilingual` `Q8_0` from `510 MiB → ~315 MiB` for Android & Browser WebGPU |
| **2** | **8-Row Tiled `M×N` `Q4_K` / `T-MAC` LUT Prefill Kernels** | **`1.5–4×` CPU prefill** (fixes `Q4_0` regression!) | `-55 MiB` linear weights | Medium (needs recalibration) | Stream/repack weights once per 8 token rows (`tensai` / `llama.cpp` #27402) or LUT `vpshufb`/`vtbl` (`T-MAC`: decode late, multiply once) |
| **3** | **Exact Whole-Input Deduplication** | **`3–16×`** on repeated rubrics | `0%` | **Zero (exact)** | Deduplicate identical prepared `(state, question)` tensors inside multi-question / batch requests |
| **4** | **Enable Vulkan ICD (`mesa-vulkan-drivers`) on AMD iGPU Hosts** | **`1.5–3×` on `long_x3` / `batch16x3`** | `0%` | **Zero** | Unlocks Radeon Vega 8 WebGPU on Linux hosts where `/dev/dri/renderD128` lacks userspace `radv` |

### Tier 2 — Model / Architectural Speedups (`2×–10×` Across Every Hardware Target)

| Priority | Optimization | Expected Speedup | Size / RAM Cut | Accuracy Risk | Notes |
|---:|---|---|---|---|---|
| **5** | **Structural Layer Pruning + Healing (`22 → 12` or `8` layers, `Bekko` recipe)** | **`1.8–3.5×` on ALL backends** (GPU, CPU, Android, WebGPU) | **45–65% active params cut** | Low–Medium (`~96%+` retained if keeping deep Global layer 18) | Best universal lever: drops `5600G` CPU `130 ms → ~55 ms`, Android `383 ms → ~160 ms`, RTX 2060 `3.3 ms → ~1.5 ms` |
| **6** | **Token Merging (`PiToMe`) / `NarrowBERT` Late-Layer Pruning** | **`1.7–3.5×`** on long prompts | `40–60%` fewer FLOPs | Low–Medium (`~0.5–1.3%`) | Protects informative/option marker tokens while merging redundant middle-layer state tokens |
| **7** | **Bi-Encoder + Set-Equivariant Head Distillation** | **Up to `N×`** across `N` questions | Comparable | Medium (needs KD + calibration) | **Important**: standard KV/prefix caching is mathematically invalid for Cross-Encoders (changing any question token alters Layer-0 global softmax for every state token); Bi-Encoder decoupling encodes `state` once and caches criteria embeddings |
| **8** | **Language-Specific Vocab Pruning (`256k → 50k–64k` VI+EN)** | **`~1.2–1.4×`** (lower token fertility) | **`-75%` embedding table (`393 → ~95 MB`)** | Low for target languages | Drops unused scripts while slashing mobile/browser downloads |
| **9** | **BitNet 1.58-bit (`{-1, 0, +1}`) + `T-MAC` LUT Kernels** | **`2.0–4.0×` CPU** | **`60–90%` linear weights** | Medium–High (requires QAT/KD; PTQ collapses) | Replaces MACs with integer add/sub + LUT accumulation |
| **10** | **Multi-Exit Self-Distillation (`MoSE` Early Exit)** | `2–5×` average on easy cards | `0%` | Medium–High | Best for CPU `B=1`; GPU batch divergence requires dynamic compaction |
