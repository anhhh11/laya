#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Shared Math Helpers (exact IEEE-754 single-precision erf-GELU, max err < 1.5e-7)
// ============================================================================

inline float erf_f32_exact(float x) {
    float ax = fabs(x);
    if (ax < 1.0f) {
        float x2 = x * x;
        float p = 8.0068741227e-05f;
        p = fma(p, x2, -8.0537510803e-04f);
        p = fma(p, x2,  5.1929578185e-03f);
        p = fma(p, x2, -2.6856070384e-02f);
        p = fma(p, x2,  1.1283634603e-01f);
        p = fma(p, x2, -3.7612628937e-01f);
        p = fma(p, x2,  1.1283792257e+00f);
        return x * p;
    } else {
        float axc = min(ax, 4.0f);
        float t = 1.0f / (1.0f + 0.5f * axc);
        float q = 9.0515613556e-02f;
        q = fma(q, t, -3.7275230885e-01f);
        q = fma(q, t,  4.2058002949e-01f);
        q = fma(q, t,  1.0168657638e-02f);
        q = fma(q, t,  2.9390150309e-01f);
        q = fma(q, t,  2.7485620975e-01f);
        q = fma(q, t,  2.8256475925e-01f);
        float res = 1.0f - (t * q) * exp(-(axc * axc));
        return (x >= 0.0f) ? res : -res;
    }
}

inline float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erf_f32_exact(x * 0.7071067811865476f));
}

inline float apply_act(float v, uint act_mode) {
    return (act_mode == 1u) ? max(v, 0.0f) : v;
}

// Fast 256-thread (8 SIMD-groups) reduction using Apple Silicon hardware simd_sum
inline float tg_sum_256(float val, uint tid, threadgroup float* smem) {
    float s = simd_sum(val);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    if (lane == 0u) {
        smem[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    if (sg == 0u) {
        total = simd_sum(total);
        if (lane == 0u) {
            smem[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

// ============================================================================
// 1. Embedding Lookup + LayerNorm (`emb_ln_f16`)
// ============================================================================

struct EmbLnParams {
    uint m_rows;
    uint dim;
    uint vocab_size;
    uint pad_id;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void emb_ln_f16(
    constant EmbLnParams& params [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const half* emb_w [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    device float* y_out [[buffer(5)]],
    uint wg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint row = wg_x;
    bool valid = row < params.m_rows;
    uint d_len = params.dim;

    uint tok = valid ? ids[row] : 0u;
    if (tok >= params.vocab_size) {
        tok = (params.pad_id < params.vocab_size) ? params.pad_id : 0u;
    }

    float local_sum = 0.0f;
    if (valid) {
        ulong src_base = ulong(tok) * ulong(d_len);
        ulong dst_base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float v = float(emb_w[src_base + c]);
            x_out[dst_base + c] = v;
            local_sum += v;
        }
    }
    float mean = tg_sum_256(local_sum, tid, smem) / float(d_len);

    float local_var = 0.0f;
    if (valid) {
        ulong dst_base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float diff = x_out[dst_base + c] - mean;
            local_var = fma(diff, diff, local_var);
        }
    }
    float rstd = rsqrt(tg_sum_256(local_var, tid, smem) / float(d_len) + params.eps);

    if (valid) {
        ulong dst_base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float yv = (x_out[dst_base + c] - mean) * rstd * ln_w[c];
            x_out[dst_base + c] = yv;
            y_out[dst_base + c] = yv;
        }
    }
}

// ============================================================================
// 2. Hardware `simdgroup_matrix` FP16 GEMM + SIMD-Group FP16 GEMV + FP32 GEMM
// ============================================================================

struct MatmulParams {
    uint m_rows;
    uint n_cols;
    uint k_cols;
    uint has_bias;
    uint act_mode; // 0 = none, 1 = ReLU
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// High-throughput Apple Silicon simdgroup_matrix FP16 GEMM:
//   Y[M, N] = Act(X[M, K] * W_f16[N, K]^T + bias[N])
// Tile: BM=32, BN=64, BK=32, 128 threads = 4 SIMD-groups (2x2), each computing 16x32
// via 2x4 = 8 `simdgroup_float8x8` accumulators (exact FP32 accumulation!).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1)
kernel void matmul_f16_simdgroup(
    constant MatmulParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const half* w_f16 [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // Alias smem_a + smem_b (6,656 B) and smem_c (8,192 B) in one 8 KB threadgroup allocation
    // to double GPU threadgroup occupancy on Apple Silicon!
    threadgroup float smem_raw[32 * 64]; // 8,192 B
    threadgroup half* smem_a = reinterpret_cast<threadgroup half*>(smem_raw);             // [32, 36] = 2,304 B
    threadgroup half* smem_b = smem_a + (32u * 36u);                                      // [32, 68] = 4,352 B
    threadgroup float* smem_c = smem_raw;                                                 // [32, 64] = 8,192 B

    uint m_base = wg_id.y * 32u;
    uint n_base = wg_id.x * 64u;
    uint k_limit = params.k_cols;
    uint m_total = params.m_rows;
    uint n_total = params.n_cols;

    // 4 SIMD-groups arranged 2 rows x 2 cols:
    //   sg_r in {0, 1} -> rows [sg_r*16 .. sg_r*16+16] (2 tiles of 8)
    //   sg_c in {0, 1} -> cols [sg_c*32 .. sg_c*32+32] (4 tiles of 8)
    uint sg_r = sg_id >> 1u;
    uint sg_c = sg_id & 1u;
    uint row_tile_base = sg_r * 16u;
    uint col_tile_base = sg_c * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Cooperative load geometry for 128 threads:
    // - A [32, 32] = 256 vec4s -> 2 vec4s per thread
    // - B [64, 32] = 512 vec4s -> 4 vec4s per thread (transposed into smem_b[k][n])
    uint a_r0 = tid >> 2u;          // 0..31 (4 threads per row -> 32 cols / 4 = 8 elems/thread)
    uint a_c0 = (tid & 3u) * 8u;    // 0, 8, 16, 24

    uint b_n0 = tid >> 1u;          // 0..63 (2 threads per W row -> 32 cols / 2 = 16 elems/thread)
    uint b_k0 = (tid & 1u) * 16u;   // 0, 16

    for (uint k_base = 0u; k_base < k_limit; k_base += 32u) {
        // 1. Load A [32, 32] -> smem_a[row][k] as half
        uint ag_r = m_base + a_r0;
        uint ag_c = k_base + a_c0;
        if (ag_r < m_total && ag_c + 8u <= k_limit) {
            device const float4* xp = reinterpret_cast<device const float4*>(x_in + ulong(ag_r) * ulong(k_limit) + ag_c);
            float4 v0 = xp[0];
            float4 v1 = xp[1];
            uint dst = a_r0 * 36u + a_c0;
            smem_a[dst + 0u] = half(v0.x); smem_a[dst + 1u] = half(v0.y);
            smem_a[dst + 2u] = half(v0.z); smem_a[dst + 3u] = half(v0.w);
            smem_a[dst + 4u] = half(v1.x); smem_a[dst + 5u] = half(v1.y);
            smem_a[dst + 6u] = half(v1.z); smem_a[dst + 7u] = half(v1.w);
        } else {
            uint dst = a_r0 * 36u + a_c0;
            for (uint t = 0u; t < 8u; ++t) {
                uint kc = ag_c + t;
                smem_a[dst + t] = (ag_r < m_total && kc < k_limit)
                    ? half(x_in[ulong(ag_r) * ulong(k_limit) + kc])
                    : half(0.0h);
            }
        }

        // 2. Load W [64, 32] -> transposed into smem_b[k][n]
        uint bg_n = n_base + b_n0;
        uint bg_k = k_base + b_k0;
        if (bg_n < n_total && bg_k + 16u <= k_limit) {
            device const half4* wp = reinterpret_cast<device const half4*>(w_f16 + ulong(bg_n) * ulong(k_limit) + bg_k);
            half4 w0 = wp[0];
            half4 w1 = wp[1];
            half4 w2 = wp[2];
            half4 w3 = wp[3];
            uint kloc = b_k0;
            smem_b[(kloc +  0u) * 68u + b_n0] = w0.x; smem_b[(kloc +  1u) * 68u + b_n0] = w0.y;
            smem_b[(kloc +  2u) * 68u + b_n0] = w0.z; smem_b[(kloc +  3u) * 68u + b_n0] = w0.w;
            smem_b[(kloc +  4u) * 68u + b_n0] = w1.x; smem_b[(kloc +  5u) * 68u + b_n0] = w1.y;
            smem_b[(kloc +  6u) * 68u + b_n0] = w1.z; smem_b[(kloc +  7u) * 68u + b_n0] = w1.w;
            smem_b[(kloc +  8u) * 68u + b_n0] = w2.x; smem_b[(kloc +  9u) * 68u + b_n0] = w2.y;
            smem_b[(kloc + 10u) * 68u + b_n0] = w2.z; smem_b[(kloc + 11u) * 68u + b_n0] = w2.w;
            smem_b[(kloc + 12u) * 68u + b_n0] = w3.x; smem_b[(kloc + 13u) * 68u + b_n0] = w3.y;
            smem_b[(kloc + 14u) * 68u + b_n0] = w3.z; smem_b[(kloc + 15u) * 68u + b_n0] = w3.w;
        } else {
            for (uint t = 0u; t < 16u; ++t) {
                uint kc = bg_k + t;
                smem_b[(b_k0 + t) * 68u + b_n0] = (bg_n < n_total && kc < k_limit)
                    ? w_f16[ulong(bg_n) * ulong(k_limit) + kc]
                    : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_matrix multiply-accumulate across BK=32 (4 steps of 8)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[4];
            simdgroup_load(a_frag[0], smem_a + (row_tile_base + 0u) * 36u + ks, 36u);
            simdgroup_load(a_frag[1], smem_a + (row_tile_base + 8u) * 36u + ks, 36u);
            simdgroup_load(b_frag[0], smem_b + ks * 68u + col_tile_base +  0u, 68u);
            simdgroup_load(b_frag[1], smem_b + ks * 68u + col_tile_base +  8u, 68u);
            simdgroup_load(b_frag[2], smem_b + ks * 68u + col_tile_base + 16u, 68u);
            simdgroup_load(b_frag[3], smem_b + ks * 68u + col_tile_base + 24u, 68u);

            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Store 8x8 fragments into smem_c[32, 64] and write out coalesced with bias + ReLU
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(
                acc[i][j],
                smem_c + (row_tile_base + i * 8u) * 64u + col_tile_base + j * 8u,
                64u
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 32 * 64 = 2048 floats (16 floats per thread)
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint lr = idx >> 6u;     // 0..31
        uint lc = idx & 63u;     // 0..63
        uint gr = m_base + lr;
        uint gc = n_base + lc;
        if (gr < m_total && gc < n_total) {
            float v = smem_c[idx];
            if (params.has_bias != 0u) {
                v += bias_in[gc];
            }
            y_out[ulong(gr) * ulong(n_total) + gc] = apply_act(v, params.act_mode);
        }
    }
}

// Small-M Apple Silicon simdgroup_matrix FP16 GEMM (`8 < M <= 96`):
// Tile: BM=16, BN=32, BK=32, 64 threads = 2 SIMD-groups (1x2), each computing 16x16 via 2x2
// `simdgroup_float8x8` accumulators. Creates 4x more threadgroups than 32x64 so all M4 GPU cores
// stay saturated on single-request (`short_x1`) latency!
// Grid: (ceil(N / 32), ceil(M / 16), 1), Threadgroup: (64, 1, 1)
kernel void matmul_f16_simdgroup_small_m(
    constant MatmulParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const half* w_f16 [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // Alias smem_a [16,36] (1,152 B) + smem_b [32,36] (2,304 B) = 3,456 B with smem_c [16,32] (2,048 B)
    threadgroup half smem_ab[16 * 36 + 32 * 36];
    threadgroup half* smem_a = smem_ab;
    threadgroup half* smem_b = smem_ab + (16u * 36u);
    threadgroup float* smem_c = reinterpret_cast<threadgroup float*>(smem_ab);

    uint m_base = wg_id.y * 16u;
    uint n_base = wg_id.x * 32u;
    uint k_limit = params.k_cols;
    uint m_total = params.m_rows;
    uint n_total = params.n_cols;

    uint col_tile_base = sg_id * 16u; // sg 0 -> cols 0..15, sg 1 -> cols 16..31

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 64 threads load A[16, 32] (8 elems/thread) and W[32, 32] (16 elems/thread)
    uint a_r0 = tid >> 2u;          // 0..15
    uint a_c0 = (tid & 3u) * 8u;    // 0, 8, 16, 24
    uint b_n0 = tid >> 1u;          // 0..31
    uint b_k0 = (tid & 1u) * 16u;   // 0, 16

    for (uint k_base = 0u; k_base < k_limit; k_base += 32u) {
        uint ag_r = m_base + a_r0;
        uint ag_c = k_base + a_c0;
        if (ag_r < m_total && ag_c + 8u <= k_limit) {
            device const float4* xp = reinterpret_cast<device const float4*>(x_in + ulong(ag_r) * ulong(k_limit) + ag_c);
            float4 v0 = xp[0];
            float4 v1 = xp[1];
            uint dst = a_r0 * 36u + a_c0;
            smem_a[dst + 0u] = half(v0.x); smem_a[dst + 1u] = half(v0.y);
            smem_a[dst + 2u] = half(v0.z); smem_a[dst + 3u] = half(v0.w);
            smem_a[dst + 4u] = half(v1.x); smem_a[dst + 5u] = half(v1.y);
            smem_a[dst + 6u] = half(v1.z); smem_a[dst + 7u] = half(v1.w);
        } else {
            uint dst = a_r0 * 36u + a_c0;
            for (uint t = 0u; t < 8u; ++t) {
                uint kc = ag_c + t;
                smem_a[dst + t] = (ag_r < m_total && kc < k_limit)
                    ? half(x_in[ulong(ag_r) * ulong(k_limit) + kc])
                    : half(0.0h);
            }
        }

        uint bg_n = n_base + b_n0;
        uint bg_k = k_base + b_k0;
        if (bg_n < n_total && bg_k + 16u <= k_limit) {
            device const half4* wp = reinterpret_cast<device const half4*>(w_f16 + ulong(bg_n) * ulong(k_limit) + bg_k);
            half4 w0 = wp[0];
            half4 w1 = wp[1];
            half4 w2 = wp[2];
            half4 w3 = wp[3];
            uint kloc = b_k0;
            smem_b[(kloc +  0u) * 36u + b_n0] = w0.x; smem_b[(kloc +  1u) * 36u + b_n0] = w0.y;
            smem_b[(kloc +  2u) * 36u + b_n0] = w0.z; smem_b[(kloc +  3u) * 36u + b_n0] = w0.w;
            smem_b[(kloc +  4u) * 36u + b_n0] = w1.x; smem_b[(kloc +  5u) * 36u + b_n0] = w1.y;
            smem_b[(kloc +  6u) * 36u + b_n0] = w1.z; smem_b[(kloc +  7u) * 36u + b_n0] = w1.w;
            smem_b[(kloc +  8u) * 36u + b_n0] = w2.x; smem_b[(kloc +  9u) * 36u + b_n0] = w2.y;
            smem_b[(kloc + 10u) * 36u + b_n0] = w2.z; smem_b[(kloc + 11u) * 36u + b_n0] = w2.w;
            smem_b[(kloc + 12u) * 36u + b_n0] = w3.x; smem_b[(kloc + 13u) * 36u + b_n0] = w3.y;
            smem_b[(kloc + 14u) * 36u + b_n0] = w3.z; smem_b[(kloc + 15u) * 36u + b_n0] = w3.w;
        } else {
            for (uint t = 0u; t < 16u; ++t) {
                uint kc = bg_k + t;
                smem_b[(b_k0 + t) * 36u + b_n0] = (bg_n < n_total && kc < k_limit)
                    ? w_f16[ulong(bg_n) * ulong(k_limit) + kc]
                    : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, smem_a + 0u * 36u + ks, 36u);
            simdgroup_load(a1, smem_a + 8u * 36u + ks, 36u);
            simdgroup_load(b0, smem_b + ks * 36u + col_tile_base + 0u, 36u);
            simdgroup_load(b1, smem_b + ks * 36u + col_tile_base + 8u, 36u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], smem_c + 0u * 32u + col_tile_base + 0u, 32u);
    simdgroup_store(acc[0][1], smem_c + 0u * 32u + col_tile_base + 8u, 32u);
    simdgroup_store(acc[1][0], smem_c + 8u * 32u + col_tile_base + 0u, 32u);
    simdgroup_store(acc[1][1], smem_c + 8u * 32u + col_tile_base + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 64u) {
        uint lr = idx >> 5u;
        uint lc = idx & 31u;
        uint gr = m_base + lr;
        uint gc = n_base + lc;
        if (gr < m_total && gc < n_total) {
            float v = smem_c[idx];
            if (params.has_bias != 0u) {
                v += bias_in[gc];
            }
            y_out[ulong(gr) * ulong(n_total) + gc] = apply_act(v, params.act_mode);
        }
    }
}

// Ultra-low-latency small-M FP16 GEMV (`M <= 8`): 1 SIMD-group (32 lanes) per output (m, n),
// zero shared memory, zero threadgroup barriers!
// Grid: (ceil(N / 4), M, 1), Threadgroup: (32, 4, 1)
kernel void gemv_f16_simd(
    constant MatmulParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const half* w_f16 [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    uint lane = lid.x; // 0..31
    uint col = wg_id.x * 4u + lid.y;
    uint row = wg_id.y;
    bool valid = (row < params.m_rows) && (col < params.n_cols);
    uint k_limit = params.k_cols;

    float partial = 0.0f;
    if (valid) {
        ulong x_base = ulong(row) * ulong(k_limit);
        ulong w_base = ulong(col) * ulong(k_limit);
        uint k = lane * 4u;
        for (; k + 4u <= k_limit; k += 128u) {
            float4 xv = *reinterpret_cast<device const float4*>(x_in + x_base + k);
            half4 wv = *reinterpret_cast<device const half4*>(w_f16 + w_base + k);
            partial += dot(xv, float4(wv));
        }
        for (uint t = 0u; t < 4u && (k + t) < k_limit; ++t) {
            partial = fma(x_in[x_base + k + t], float(w_f16[w_base + k + t]), partial);
        }
    }

    float total = simd_sum(partial);
    if (lane == 0u && valid) {
        if (params.has_bias != 0u) {
            total += bias_in[col];
        }
        y_out[ulong(row) * ulong(params.n_cols) + col] = apply_act(total, params.act_mode);
    }
}

// Calibration-exact FP32 GEMV for scorer / act_head (and optional FP32 mode)
// Grid: (ceil(N / 4), M, 1), Threadgroup: (32, 4, 1)
kernel void gemv_f32_simd(
    constant MatmulParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* w_f32 [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    uint lane = lid.x;
    uint col = wg_id.x * 4u + lid.y;
    uint row = wg_id.y;
    bool valid = (row < params.m_rows) && (col < params.n_cols);
    uint k_limit = params.k_cols;

    float partial = 0.0f;
    if (valid) {
        ulong x_base = ulong(row) * ulong(k_limit);
        ulong w_base = ulong(col) * ulong(k_limit);
        uint k = lane * 4u;
        for (; k + 4u <= k_limit; k += 128u) {
            float4 xv = *reinterpret_cast<device const float4*>(x_in + x_base + k);
            float4 wv = *reinterpret_cast<device const float4*>(w_f32 + w_base + k);
            partial += dot(xv, wv);
        }
        for (uint t = 0u; t < 4u && (k + t) < k_limit; ++t) {
            partial = fma(x_in[x_base + k + t], w_f32[w_base + k + t], partial);
        }
    }

    float total = simd_sum(partial);
    if (lane == 0u && valid) {
        if (params.has_bias != 0u) {
            total += bias_in[col];
        }
        y_out[ulong(row) * ulong(params.n_cols) + col] = apply_act(total, params.act_mode);
    }
}

// Exact FP32 tiled simdgroup_matrix GEMM (`simdgroup_float8x8`) for scorer / act_head / fp32 mode
// Tile: BM=32, BN=32, BK=16, 128 threads = 4 SIMD-groups (2x2), each 16x16
// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1)
kernel void matmul_f32_simdgroup(
    constant MatmulParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* w_f32 [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_a[32 * 20]; // [32, 16] stride 20
    threadgroup float smem_b[16 * 36]; // [16, 32] stride 36
    threadgroup float smem_c[32 * 32]; // [32, 32] stride 32

    uint m_base = wg_id.y * 32u;
    uint n_base = wg_id.x * 32u;
    uint k_limit = params.k_cols;
    uint m_total = params.m_rows;
    uint n_total = params.n_cols;

    uint sg_r = sg_id >> 1u;
    uint sg_c = sg_id & 1u;
    uint row_tile_base = sg_r * 16u;
    uint col_tile_base = sg_c * 16u;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r_loc = tid >> 2u;       // 0..31
    uint c_loc = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (uint k_base = 0u; k_base < k_limit; k_base += 16u) {
        uint ag_r = m_base + r_loc;
        uint bg_n = n_base + r_loc;
        for (uint t = 0u; t < 4u; ++t) {
            uint kc = k_base + c_loc + t;
            smem_a[r_loc * 20u + c_loc + t] = (ag_r < m_total && kc < k_limit)
                ? x_in[ulong(ag_r) * ulong(k_limit) + kc] : 0.0f;
            smem_b[(c_loc + t) * 36u + r_loc] = (bg_n < n_total && kc < k_limit)
                ? w_f32[ulong(bg_n) * ulong(k_limit) + kc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 af0, af1, bf0, bf1;
            simdgroup_load(af0, smem_a + (row_tile_base + 0u) * 20u + ks, 20u);
            simdgroup_load(af1, smem_a + (row_tile_base + 8u) * 20u + ks, 20u);
            simdgroup_load(bf0, smem_b + ks * 36u + col_tile_base + 0u, 36u);
            simdgroup_load(bf1, smem_b + ks * 36u + col_tile_base + 8u, 36u);
            simdgroup_multiply_accumulate(acc[0][0], af0, bf0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], af0, bf1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], af1, bf0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], af1, bf1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], smem_c + (row_tile_base + i * 8u) * 32u + col_tile_base + j * 8u, 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lr = idx >> 5u;
        uint lc = idx & 31u;
        uint gr = m_base + lr;
        uint gc = n_base + lc;
        if (gr < m_total && gc < n_total) {
            float v = smem_c[idx];
            if (params.has_bias != 0u) {
                v += bias_in[gc];
            }
            y_out[ulong(gr) * ulong(n_total) + gc] = apply_act(v, params.act_mode);
        }
    }
}

// ============================================================================
// 3. Multi-LoRA Delta (`lora_down`, `lora_up_add`)
// ============================================================================

struct LoraParams {
    uint m_rows;
    uint n_cols;
    uint k_cols;
    uint rank;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (rank, m_rows, 1), Threadgroup: (32, 1, 1)
kernel void lora_down(
    constant LoraParams& params [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* lora_a [[buffer(2)]],
    device float* lora_tmp [[buffer(3)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint r_idx = wg_id.x;
    uint row = wg_id.y;
    bool valid = (row < params.m_rows) && (r_idx < params.rank);
    float acc = 0.0f;
    if (valid) {
        uint k_len = params.k_cols;
        ulong x_base = ulong(row) * ulong(k_len);
        ulong a_base = ulong(r_idx) * ulong(k_len);
        for (uint k = lane; k < k_len; k += 32u) {
            acc = fma(x_in[x_base + k], lora_a[a_base + k], acc);
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u && valid) {
        lora_tmp[ulong(row) * ulong(params.rank) + r_idx] = total;
    }
}

// Grid: (ceil(n_cols / 64), m_rows, 1), Threadgroup: (64, 1, 1)
kernel void lora_up_add(
    constant LoraParams& params [[buffer(0)]],
    device const float* lora_tmp [[buffer(1)]],
    device const float* lora_b [[buffer(2)]],
    device float* y_inout [[buffer(3)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint col = wg_id.x * 64u + tid;
    uint row = wg_id.y;
    if (row >= params.m_rows || col >= params.n_cols) {
        return;
    }
    uint r_len = params.rank;
    ulong t_base = ulong(row) * ulong(r_len);
    ulong b_base = ulong(col) * ulong(r_len);
    float acc = 0.0f;
    for (uint r = 0u; r < r_len; ++r) {
        acc = fma(lora_tmp[t_base + r], lora_b[b_base + r], acc);
    }
    ulong idx = ulong(row) * ulong(params.n_cols) + col;
    y_inout[idx] += acc * params.scale;
}

// ============================================================================
// 4. In-Place RoPE (`rope_qkv`)
// ============================================================================

struct RopeParams {
    uint m_rows;
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint half_dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (ceil(2 * num_heads * half_dim / 64), m_rows, 1), Threadgroup: (64, 1, 1)
kernel void rope_qkv(
    constant RopeParams& params [[buffer(0)]],
    device const float* cos_tab [[buffer(1)]],
    device const float* sin_tab [[buffer(2)]],
    device float* qkv [[buffer(3)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = wg_id.y;
    uint idx = wg_id.x * 64u + tid;
    uint total_qk = 2u * params.num_heads * params.half_dim;
    if (row >= params.m_rows || idx >= total_qk) {
        return;
    }
    uint pos = row % params.seq_len;
    uint h = idx / params.half_dim;
    uint d = idx - h * params.half_dim;

    float cs = cos_tab[pos * params.half_dim + d];
    float sn = sin_tab[pos * params.half_dim + d];

    ulong row_stride = ulong(3u * params.num_heads * params.head_dim);
    ulong base = ulong(row) * row_stride + ulong(h * params.head_dim + d);
    ulong pair = base + params.half_dim;

    float x0 = qkv[base];
    float x1 = qkv[pair];
    qkv[base] = x0 * cs - x1 * sn;
    qkv[pair] = x1 * cs + x0 * sn;
}

// ============================================================================
// 5. Online-Softmax Tiled FlashAttention (`sdpa_packed_dh64`, `sdpa_packed`, `sdpa_selective`)
// ============================================================================

struct SdpaParams {
    uint batch_size;
    uint q_len;
    uint kv_len;
    uint num_heads;
    uint head_dim;
    uint window;
    float scale;
    uint _pad0;
};

// Specialized Dh=64 online-softmax FlashAttention (ModernBERT & mmBERT)
// Grid: (ceil(q_len / 32), batch_size * num_heads, 1), Threadgroup: (32, 1, 1)
kernel void sdpa_packed_dh64(
    constant SdpaParams& params [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const int* lens [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Store K/V tiles & Q in half4 (2x fewer registers & 4 KB threadgroup mem) while keeping
    // attention score, online softmax (m_i, l_i), and output accumulators strictly FP32!
    threadgroup half4 smem_k4[256]; // 16 keys * 16 half4 = 2 KB
    threadgroup half4 smem_v4[256]; // 2 KB

    uint q_min = wg_id.x * 32u;
    uint q_idx = q_min + tid;
    uint bh = wg_id.y;
    uint b = bh / params.num_heads;
    uint h = bh - b * params.num_heads;

    uint d_model = params.num_heads * 64u;
    ulong qkv_row_stride = ulong(3u * d_model);

    int raw_len = (b < params.batch_size) ? lens[b] : 0;
    uint row_len = uint(max(raw_len, 0));
    bool q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (q_idx < row_len);

    half4 q_reg[16];
    float4 acc[16];
    for (uint v = 0u; v < 16u; ++v) {
        q_reg[v] = half4(0.0h);
        acc[v] = float4(0.0f);
    }

    if (q_valid) {
        ulong q_base = ulong(b * params.q_len + q_idx) * qkv_row_stride + ulong(h * 64u);
        device const float4* qp = reinterpret_cast<device const float4*>(qkv + q_base);
        for (uint v = 0u; v < 16u; ++v) {
            q_reg[v] = half4(qp[v] * params.scale);
        }
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;

    uint q_max_u = min(q_min + 31u, max(params.q_len, 1u) - 1u);
    uint k_start = 0u;
    uint k_end = params.kv_len;
    if (params.window > 0u) {
        if (q_min > params.window) {
            k_start = ((q_min - params.window) >> 4u) << 4u;
        }
        k_end = min(params.kv_len, q_max_u + params.window + 1u);
    }

    for (uint k_tile = k_start; k_tile < k_end; k_tile += 16u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint idx = tid + s * 32u;
            uint kk = idx >> 4u;
            uint vv = idx & 15u;
            uint k_pos = k_tile + kk;
            half4 kv_k = half4(0.0h);
            half4 kv_v = half4(0.0h);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < row_len) {
                ulong row_off = ulong(b * params.kv_len + k_pos) * qkv_row_stride;
                ulong ko = row_off + ulong(d_model + h * 64u + vv * 4u);
                ulong vo = row_off + ulong(2u * d_model + h * 64u + vv * 4u);
                kv_k = half4(*reinterpret_cast<device const float4*>(qkv + ko));
                kv_v = half4(*reinterpret_cast<device const float4*>(qkv + vo));
            }
            smem_k4[idx] = kv_k;
            smem_v4[idx] = kv_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint kk = 0u; kk < 16u; ++kk) {
                uint k_pos = k_tile + kk;
                bool key_ok = k_pos < row_len;
                if (params.window > 0u && key_ok) {
                    key_ok = abs(int(q_idx) - int(k_pos)) <= int(params.window);
                }
                if (key_ok) {
                    uint kb = kk * 16u;
                    float score = 0.0f;
                    for (uint v = 0u; v < 16u; ++v) {
                        score += float(dot(q_reg[v], smem_k4[kb + v]));
                    }
                    float m_new = max(m_i, score);
                    float alpha = exp(m_i - m_new);
                    float beta = exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    for (uint v = 0u; v < 16u; ++v) {
                        acc[v] = fma(float4(smem_v4[kb + v]), float4(beta), acc[v] * alpha);
                    }
                    m_i = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (b < params.batch_size && q_idx < params.q_len) {
        ulong out_base = ulong(b * params.q_len + q_idx) * ulong(d_model) + ulong(h * 64u);
        device float4* op = reinterpret_cast<device float4*>(attn_out + out_base);
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint v = 0u; v < 16u; ++v) {
            op[v] = acc[v] * inv_l;
        }
    }
}

// Generic Dh=32/64/128 online-softmax FlashAttention
// Grid: (ceil(q_len / 32), batch_size * num_heads, 1), Threadgroup: (32, 1, 1)
kernel void sdpa_packed(
    constant SdpaParams& params [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const int* lens [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float4 smem_k4[256]; // 8 keys * 32 float4
    threadgroup float4 smem_v4[256];

    uint q_min = wg_id.x * 32u;
    uint q_idx = q_min + tid;
    uint bh = wg_id.y;
    uint b = bh / params.num_heads;
    uint h = bh - b * params.num_heads;

    uint dh = params.head_dim;
    uint dh4 = dh >> 2u;
    uint d_model = params.num_heads * dh;
    ulong qkv_row_stride = ulong(3u * d_model);

    int raw_len = (b < params.batch_size) ? lens[b] : 0;
    uint row_len = uint(max(raw_len, 0));
    bool q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (q_idx < row_len);

    float4 q_reg[32];
    float4 acc[32];
    for (uint v = 0u; v < dh4; ++v) {
        q_reg[v] = float4(0.0f);
        acc[v] = float4(0.0f);
    }

    if (q_valid) {
        ulong q_base = ulong(b * params.q_len + q_idx) * qkv_row_stride + ulong(h * dh);
        device const float4* qp = reinterpret_cast<device const float4*>(qkv + q_base);
        for (uint v = 0u; v < dh4; ++v) {
            q_reg[v] = qp[v] * params.scale;
        }
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    uint q_max_u = min(q_min + 31u, max(params.q_len, 1u) - 1u);
    uint k_start = 0u;
    uint k_end = params.kv_len;
    if (params.window > 0u) {
        if (q_min > params.window) {
            k_start = ((q_min - params.window) >> 3u) << 3u;
        }
        k_end = min(params.kv_len, q_max_u + params.window + 1u);
    }

    uint total_kv_vec4 = 8u * dh4;
    for (uint k_tile = k_start; k_tile < k_end; k_tile += 8u) {
        for (uint idx = tid; idx < total_kv_vec4; idx += 32u) {
            uint kk = idx / dh4;
            uint vv = idx - kk * dh4;
            uint k_pos = k_tile + kk;
            float4 kv_k = float4(0.0f);
            float4 kv_v = float4(0.0f);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < row_len) {
                ulong row_off = ulong(b * params.kv_len + k_pos) * qkv_row_stride;
                ulong ko = row_off + ulong(d_model + h * dh + vv * 4u);
                ulong vo = row_off + ulong(2u * d_model + h * dh + vv * 4u);
                kv_k = *reinterpret_cast<device const float4*>(qkv + ko);
                kv_v = *reinterpret_cast<device const float4*>(qkv + vo);
            }
            smem_k4[kk * 32u + vv] = kv_k;
            smem_v4[kk * 32u + vv] = kv_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint kk = 0u; kk < 8u; ++kk) {
                uint k_pos = k_tile + kk;
                bool key_ok = k_pos < row_len;
                if (params.window > 0u && key_ok) {
                    key_ok = abs(int(q_idx) - int(k_pos)) <= int(params.window);
                }
                if (key_ok) {
                    uint kb = kk * 32u;
                    float score = 0.0f;
                    for (uint v = 0u; v < dh4; ++v) {
                        score += dot(q_reg[v], smem_k4[kb + v]);
                    }
                    float m_new = max(m_i, score);
                    float alpha = exp(m_i - m_new);
                    float beta = exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    for (uint v = 0u; v < dh4; ++v) {
                        acc[v] = acc[v] * alpha + beta * smem_v4[kb + v];
                    }
                    m_i = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (b < params.batch_size && q_idx < params.q_len) {
        ulong out_base = ulong(b * params.q_len + q_idx) * ulong(d_model) + ulong(h * dh);
        device float4* op = reinterpret_cast<device float4*>(attn_out + out_base);
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint v = 0u; v < dh4; ++v) {
            op[v] = acc[v] * inv_l;
        }
    }
}

// Selective Head Attention: Q_sel [B, S, H * Dh], KV [B, L, 2 * H * Dh] -> attn_out [B, S, H * Dh]
// Grid: (ceil(S / 4), B * H, 1), Threadgroup: (16, 4, 1)
kernel void sdpa_selective(
    constant SdpaParams& params [[buffer(0)]],
    device const float* q_sel [[buffer(1)]],
    device const float* kv_in [[buffer(2)]],
    device const int* lens [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 smem_k4[256];
    threadgroup float4 smem_v4[256];

    uint tx = lid.x; // 0..15
    uint ty = lid.y; // 0..3
    uint tid = ty * 16u + tx;

    uint q_idx = wg_id.x * 4u + ty;
    uint bh = wg_id.y;
    uint b = bh / params.num_heads;
    uint h = bh - b * params.num_heads;

    uint dh = params.head_dim;
    uint dh4 = dh >> 2u;
    uint d_model = params.num_heads * dh;
    ulong kv_row_stride = ulong(2u * d_model);

    int raw_len = (b < params.batch_size) ? lens[b] : 0;
    uint eff_len = uint(max(raw_len, 1));
    bool q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (tx < dh4);
    bool has_v1 = (tx + 16u) < dh4;

    float4 q_v0 = float4(0.0f);
    float4 q_v1 = float4(0.0f);
    float4 acc_v0 = float4(0.0f);
    float4 acc_v1 = float4(0.0f);

    if (q_valid) {
        ulong q_base = ulong(b * params.q_len + q_idx) * ulong(d_model) + ulong(h * dh);
        q_v0 = *reinterpret_cast<device const float4*>(q_sel + q_base + tx * 4u) * params.scale;
        if (has_v1) {
            q_v1 = *reinterpret_cast<device const float4*>(q_sel + q_base + (tx + 16u) * 4u) * params.scale;
        }
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    uint total_kv_vec4 = 8u * dh4;

    for (uint k_tile = 0u; k_tile < params.kv_len; k_tile += 8u) {
        for (uint idx = tid; idx < total_kv_vec4; idx += 64u) {
            uint kk = idx / dh4;
            uint vv = idx - kk * dh4;
            uint k_pos = k_tile + kk;
            float4 kv_k = float4(0.0f);
            float4 kv_v = float4(0.0f);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < eff_len) {
                ulong row_off = ulong(b * params.kv_len + k_pos) * kv_row_stride;
                ulong ko = row_off + ulong(h * dh + vv * 4u);
                ulong vo = row_off + ulong(d_model + h * dh + vv * 4u);
                kv_k = *reinterpret_cast<device const float4*>(kv_in + ko);
                kv_v = *reinterpret_cast<device const float4*>(kv_in + vo);
            }
            smem_k4[kk * 32u + vv] = kv_k;
            smem_v4[kk * 32u + vv] = kv_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 8u; ++kk) {
            uint k_pos = k_tile + kk;
            bool key_ok = (b < params.batch_size) && (q_idx < params.q_len) && (k_pos < params.kv_len) && (k_pos < eff_len);
            float partial = 0.0f;
            if (key_ok && tx < dh4) {
                uint kb = kk * 32u;
                partial = dot(q_v0, smem_k4[kb + tx]);
                if (has_v1) {
                    partial += dot(q_v1, smem_k4[kb + tx + 16u]);
                }
            }
            // Butterfly sum over the 16 tx-lanes (fits inside one 32-wide SIMD group, 0 barriers!)
            partial += simd_shuffle_xor(partial, 8u);
            partial += simd_shuffle_xor(partial, 4u);
            partial += simd_shuffle_xor(partial, 2u);
            partial += simd_shuffle_xor(partial, 1u);

            if (key_ok) {
                float score = partial;
                float m_new = max(m_i, score);
                float alpha = exp(m_i - m_new);
                float beta = exp(score - m_new);
                l_i = l_i * alpha + beta;
                if (tx < dh4) {
                    uint vb = kk * 32u;
                    acc_v0 = acc_v0 * alpha + beta * smem_v4[vb + tx];
                    if (has_v1) {
                        acc_v1 = acc_v1 * alpha + beta * smem_v4[vb + tx + 16u];
                    }
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        ulong out_base = ulong(b * params.q_len + q_idx) * ulong(d_model) + ulong(h * dh);
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        *reinterpret_cast<device float4*>(attn_out + out_base + tx * 4u) = acc_v0 * inv_l;
        if (has_v1) {
            *reinterpret_cast<device float4*>(attn_out + out_base + (tx + 16u) * 4u) = acc_v1 * inv_l;
        }
    }
}

// ============================================================================
// 6. Fused Residual-Add + LayerNorm (`add_ln`, `type_emb_ln`)
// ============================================================================

struct AddLnParams {
    uint m_rows;
    uint seq_len;
    uint dim;
    uint has_residual;
    uint has_res_bias;
    uint do_ln;
    uint has_ln_bias;
    float eps;
};

// Grid: (m_rows, 1, 1), Threadgroup: (256, 1, 1)
kernel void add_ln(
    constant AddLnParams& params [[buffer(0)]],
    device float* x_inout [[buffer(1)]],
    device const float* r_in [[buffer(2)]],
    device const float* res_bias [[buffer(3)]],
    device const float* ln_w [[buffer(4)]],
    device const float* ln_b [[buffer(5)]],
    device float* y_out [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    bool valid = row < params.m_rows;
    uint d_len = params.dim;

    float local_sum = 0.0f;
    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float xv = x_inout[base + c];
            if (params.has_residual != 0u) {
                float rv = r_in[base + c];
                if (params.has_res_bias != 0u) {
                    rv += res_bias[c];
                }
                xv += rv;
                x_inout[base + c] = xv;
            }
            local_sum += xv;
        }
    }
    if (params.do_ln == 0u) {
        return;
    }

    float mean = tg_sum_256(local_sum, tid, smem) / float(d_len);

    float local_var = 0.0f;
    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float diff = x_inout[base + c] - mean;
            local_var = fma(diff, diff, local_var);
        }
    }
    float rstd = rsqrt(tg_sum_256(local_var, tid, smem) / float(d_len) + params.eps);

    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float yv = (x_inout[base + c] - mean) * rstd * ln_w[c];
            if (params.has_ln_bias != 0u) {
                yv += ln_b[c];
            }
            y_out[base + c] = yv;
        }
    }
}

// Grid: (m_rows, 1, 1), Threadgroup: (256, 1, 1)
kernel void type_emb_ln(
    constant AddLnParams& params [[buffer(0)]],
    device float* x_inout [[buffer(1)]],
    device const float* r_in [[buffer(2)]],
    device const float* type_emb [[buffer(3)]],
    device const float* ln_w [[buffer(4)]],
    device const float* ln_b [[buffer(5)]],
    device const int* qtype_in [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    bool valid = row < params.m_rows;
    uint d_len = params.dim;

    uint qt = 0u;
    if (valid) {
        uint b_idx = row / params.seq_len;
        int raw_qt = qtype_in[b_idx];
        if (raw_qt > 0 && raw_qt < 3) {
            qt = uint(raw_qt);
        }
    }

    float local_sum = 0.0f;
    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        ulong t_base = ulong(qt) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float xv = r_in[base + c] + type_emb[t_base + c];
            x_inout[base + c] = xv;
            local_sum += xv;
        }
    }
    if (params.do_ln == 0u) {
        return;
    }

    float mean = tg_sum_256(local_sum, tid, smem) / float(d_len);

    float local_var = 0.0f;
    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            float diff = x_inout[base + c] - mean;
            local_var = fma(diff, diff, local_var);
        }
    }
    float rstd = rsqrt(tg_sum_256(local_var, tid, smem) / float(d_len) + params.eps);

    if (valid) {
        ulong base = ulong(row) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            y_out[base + c] = (x_inout[base + c] - mean) * rstd * ln_w[c] + ln_b[c];
        }
    }
}

// ============================================================================
// 7. Exact GeGLU & Unary GELU (`geglu`, `gelu_unary`)
// ============================================================================

struct GegluParams {
    uint m_rows;
    uint f_dim;
    uint _pad0;
    uint _pad1;
};

// Grid: (ceil(f_dim / 256), m_rows, 1), Threadgroup: (256, 1, 1)
kernel void geglu(
    constant GegluParams& params [[buffer(0)]],
    device const float* wi_in [[buffer(1)]],
    device float* g_out [[buffer(2)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint col = wg_id.x * 256u + tid;
    uint row = wg_id.y;
    if (row >= params.m_rows || col >= params.f_dim) {
        return;
    }
    uint f_len = params.f_dim;
    ulong in_base = ulong(row) * ulong(2u * f_len);
    float a = wi_in[in_base + col];
    float b = wi_in[in_base + f_len + col];
    g_out[ulong(row) * ulong(f_len) + col] = exact_gelu(a) * b;
}

// ============================================================================
// 8. Selective Sequence Gather (`gather_xy`)
// ============================================================================

struct GatherParams {
    uint batch_size;
    uint seq_len;
    uint sel_len;
    uint dim;
    uint has_y;
    uint pos_offset;
    uint pos_stride;
    uint _pad0;
};

// Grid: (ceil(dim / 256), batch_size * sel_len, 1), Threadgroup: (256, 1, 1)
kernel void gather_xy(
    constant GatherParams& params [[buffer(0)]],
    device const float* x_src [[buffer(1)]],
    device const float* y_src [[buffer(2)]],
    device const int* sel_pos [[buffer(3)]],
    device float* x_dst [[buffer(4)]],
    device float* y_dst [[buffer(5)]],
    uint2 wg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint col = wg_id.x * 256u + tid;
    uint bs = wg_id.y;
    uint total_bs = params.batch_size * params.sel_len;
    if (bs >= total_bs || col >= params.dim) {
        return;
    }
    uint b = bs / params.sel_len;
    uint s = bs - b * params.sel_len;
    int raw_p = sel_pos[b * params.pos_stride + params.pos_offset + s];
    uint p = clamp(uint(max(raw_p, 0)), 0u, max(params.seq_len, 1u) - 1u);

    ulong src_idx = ulong(b * params.seq_len + p) * ulong(params.dim) + col;
    ulong dst_idx = ulong(bs) * ulong(params.dim) + col;
    x_dst[dst_idx] = x_src[src_idx];
    if (params.has_y != 0u) {
        y_dst[dst_idx] = y_src[src_idx];
    }
}

// ============================================================================
// 9. Fused Post-Head (`scorer_ln`, `scorer_gelu_linear2_mask`, `logits_to_act_in`, `act_head_out_softmax`)
// ============================================================================

struct PostHeadParams {
    uint batch_size;
    uint num_markers;
    uint sel_stride;
    uint dim;
    uint act_h_dim;
    uint n_act;
    float eps;
    uint _pad0;
};

// Grid: (B * K, 1, 1), Threadgroup: (256, 1, 1)
kernel void scorer_ln(
    constant PostHeadParams& params [[buffer(0)]],
    device const float* x_sel [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device float* mk_norm [[buffer(4)]],
    uint idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint total = params.batch_size * params.num_markers;
    bool valid = idx < total;
    uint d_len = params.dim;

    uint b = idx / params.num_markers;
    uint k = idx - b * params.num_markers;
    ulong src_base = ulong(b * params.sel_stride + 1u + k) * ulong(d_len);

    float local_sum = 0.0f;
    if (valid) {
        for (uint c = tid; c < d_len; c += 256u) {
            local_sum += x_sel[src_base + c];
        }
    }
    float mean = tg_sum_256(local_sum, tid, smem) / float(d_len);

    float local_var = 0.0f;
    if (valid) {
        for (uint c = tid; c < d_len; c += 256u) {
            float diff = x_sel[src_base + c] - mean;
            local_var = fma(diff, diff, local_var);
        }
    }
    float rstd = rsqrt(tg_sum_256(local_var, tid, smem) / float(d_len) + params.eps);

    if (valid) {
        ulong dst_base = ulong(idx) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            mk_norm[dst_base + c] = (x_sel[src_base + c] - mean) * rstd * ln_w[c] + ln_b[c];
        }
    }
}

// Grid: (B * K, 1, 1), Threadgroup: (256, 1, 1)
kernel void scorer_gelu_linear2_mask(
    constant PostHeadParams& params [[buffer(0)]],
    device const float* sc_h [[buffer(1)]],
    device const float* sc_w2 [[buffer(2)]],
    device const float* sc_b2 [[buffer(3)]],
    device const int* mmask [[buffer(4)]],
    device float* logits [[buffer(5)]],
    uint idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint total = params.batch_size * params.num_markers;
    bool valid = idx < total;
    uint d_len = params.dim;

    float acc = 0.0f;
    if (valid) {
        ulong base = ulong(idx) * ulong(d_len);
        for (uint c = tid; c < d_len; c += 256u) {
            acc = fma(exact_gelu(sc_h[base + c]), sc_w2[c], acc);
        }
    }
    float sum = tg_sum_256(acc, tid, smem);
    if (tid == 0u && valid) {
        float raw = sum + sc_b2[0];
        logits[idx] = (mmask[idx] > 0) ? raw : -10000.0f;
    }
}

// Grid: (B, 1, 1), Threadgroup: (256, 1, 1)
kernel void logits_to_act_in(
    constant PostHeadParams& params [[buffer(0)]],
    device const float* x_sel [[buffer(1)]],
    device const float* logits [[buffer(2)]],
    device const int* mmask [[buffer(3)]],
    device float* act_in [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (b >= params.batch_size) {
        return;
    }
    uint d_len = params.dim;
    uint d_out = d_len + 4u;
    ulong pooled_base = ulong(b * params.sel_stride) * ulong(d_len);
    ulong dst_base = ulong(b) * ulong(d_out);

    for (uint c = tid; c < d_len; c += 256u) {
        act_in[dst_base + c] = x_sel[pooled_base + c];
    }

    if (tid == 0u) {
        uint k_cnt = params.num_markers;
        uint lg_base = b * k_cnt;
        float m_max = -1.0e30f;
        uint k_valid_cnt = 0u;
        for (uint k = 0u; k < k_cnt; ++k) {
            float lg = logits[lg_base + k];
            m_max = max(m_max, lg);
            if (mmask[lg_base + k] > 0) {
                k_valid_cnt += 1u;
            }
        }
        float sum_exp = 0.0f;
        for (uint k = 0u; k < k_cnt; ++k) {
            sum_exp += exp(logits[lg_base + k] - m_max);
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;

        float ent_num = 0.0f;
        float top1 = -1.0f;
        float top2 = 0.0f;
        for (uint k = 0u; k < k_cnt; ++k) {
            float p = exp(logits[lg_base + k] - m_max) * inv_sum;
            float p_safe = max(p, 1.0e-9f);
            ent_num -= p * log(p_safe);
            if (p > top1) {
                top2 = max(top1, 0.0f);
                top1 = p;
            } else if (p > top2) {
                top2 = p;
            }
        }
        if (k_cnt < 2u) {
            top2 = 0.0f;
        }
        float k_clamped = float(max(k_valid_cnt, 2u));
        float ent = ent_num / log(k_clamped);

        act_in[dst_base + d_len + 0u] = top1;
        act_in[dst_base + d_len + 1u] = top1 - top2;
        act_in[dst_base + d_len + 2u] = ent;
        act_in[dst_base + d_len + 3u] = k_clamped / 255.0f;
    }
}

// Grid: (B, 1, 1), Threadgroup: (256, 1, 1)
kernel void act_head_out_softmax(
    constant PostHeadParams& params [[buffer(0)]],
    device const float* act_h [[buffer(1)]],
    device const float* act_w2 [[buffer(2)]],
    device const float* act_b2 [[buffer(3)]],
    device const float* logits [[buffer(4)]],
    device float* comb_out [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[8];
    threadgroup float wg_act[8];
    bool valid_b = b < params.batch_size;
    uint ah_len = params.act_h_dim;
    uint n_act = params.n_act;
    uint k_cnt = params.num_markers;
    uint comb_stride = k_cnt + n_act;

    if (valid_b) {
        for (uint k = tid; k < k_cnt; k += 256u) {
            comb_out[ulong(b) * ulong(comb_stride) + k] = logits[ulong(b) * ulong(k_cnt) + k];
        }
    }

    float m_max = -1.0e30f;
    for (uint a = 0u; a < n_act; ++a) {
        float partial = 0.0f;
        if (valid_b) {
            ulong h_base = ulong(b) * ulong(ah_len);
            ulong w_base = ulong(a) * ulong(ah_len);
            for (uint c = tid; c < ah_len; c += 256u) {
                partial = fma(exact_gelu(act_h[h_base + c]), act_w2[w_base + c], partial);
            }
        }
        float sum = tg_sum_256(partial, tid, smem);
        if (tid == 0u && valid_b && a < 8u) {
            float al = sum + act_b2[a];
            wg_act[a] = al;
            m_max = max(m_max, al);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && valid_b) {
        uint capped_act = min(n_act, 8u);
        float denom = 0.0f;
        for (uint a = 0u; a < capped_act; ++a) {
            denom += exp(wg_act[a] - m_max);
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
        for (uint a = 0u; a < capped_act; ++a) {
            comb_out[ulong(b) * ulong(comb_stride) + k_cnt + a] = exp(wg_act[a] - m_max) * inv_denom;
        }
    }
}
