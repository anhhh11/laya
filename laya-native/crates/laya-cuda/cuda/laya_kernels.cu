// Self-contained AOT CUDA C++ kernels for Laya Native (`laya-cuda`).
// Targets Turing sm_75 (RTX 2060) SASS + forward-compatible compute_75 PTX (Ampere/Ada/Hopper/Blackwell).
// Zero PyTorch / Triton runtime dependencies; loaded via CUDA Driver API `cuModuleLoadData`.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

// ----------------------------------------------------------------------------- Warp / Block Reductions
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_8[wid] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem_8[threadIdx.x] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem_8[0] = total;
    }
    __syncthreads();
    return smem_8[0];
}

// ----------------------------------------------------------------------------- 1. Embedding + LayerNorm
extern "C" __global__ void laya_emb_ln_f16(
    const int32_t* __restrict__ ids,
    const half* __restrict__ emb_w,
    const float* __restrict__ ln_w,
    float* __restrict__ X_out,
    half* __restrict__ Y_out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    int64_t tok_id = static_cast<int64_t>(ids[row]);
    const half* emb_row = emb_w + tok_id * D;
    size_t base = static_cast<size_t>(row) * D;

    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float v = __half2float(emb_row[c]);
                reg_x[i] = v;
                sum += v;
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float out = (reg_x[i] - mean) * rstd * ln_w[c];
                X_out[base + c] = out;
                Y_out[base + c] = __float2half_rn(out);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        sum += __half2float(emb_row[c]);
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = __half2float(emb_row[c]) - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float out = (__half2float(emb_row[c]) - mean) * rstd * ln_w[c];
        X_out[base + c] = out;
        Y_out[base + c] = __float2half_rn(out);
    }
}

// ----------------------------------------------------------------------------- 2. Residual Add (+ Bias) + LayerNorm
extern "C" __global__ void laya_add_ln_f16(
    float* __restrict__ X,
    const half* __restrict__ R,
    const float* __restrict__ res_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    half* __restrict__ Y_out,
    int M,
    int D,
    float eps,
    int has_residual,
    int has_res_bias,
    int has_ln_bias
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    size_t base = static_cast<size_t>(row) * D;
    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        if (has_residual) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c = threadIdx.x + i * 256;
                if (c < D) {
                    float x = X[base + c] + __half2float(R[base + c]);
                    if (has_res_bias) x += res_bias[c];
                    X[base + c] = x;
                    reg_x[i] = x;
                    sum += x;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c = threadIdx.x + i * 256;
                if (c < D) {
                    float x = X[base + c];
                    reg_x[i] = x;
                    sum += x;
                }
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float y = (reg_x[i] - mean) * rstd * ln_w[c];
                if (has_ln_bias) y += ln_b[c];
                Y_out[base + c] = __float2half_rn(y);
            }
        }
        return;
    }

    float sum = 0.0f;
    if (has_residual) {
        for (int c = threadIdx.x; c < D; c += 256) {
            float x = X[base + c] + __half2float(R[base + c]);
            if (has_res_bias) x += res_bias[c];
            X[base + c] = x;
            sum += x;
        }
    } else {
        for (int c = threadIdx.x; c < D; c += 256) {
            sum += X[base + c];
        }
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = X[base + c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (X[base + c] - mean) * rstd * ln_w[c];
        if (has_ln_bias) y += ln_b[c];
        Y_out[base + c] = __float2half_rn(y);
    }
}

// ----------------------------------------------------------------------------- 3. Head Entry: TypeEmb + LN
extern "C" __global__ void laya_type_emb_ln_f16(
    const half* __restrict__ Y_in,
    const half* __restrict__ type_emb,
    const int32_t* __restrict__ qtype,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ X_out,
    half* __restrict__ Y_out,
    int M,
    int L,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    int b_idx = row / L;
    int64_t qt = static_cast<int64_t>(qtype[b_idx]);
    size_t base = static_cast<size_t>(row) * D;
    const half* te_row = type_emb + qt * D;

    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float x = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
                X_out[base + c] = x;
                reg_x[i] = x;
                sum += x;
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float y = (reg_x[i] - mean) * rstd * ln_w[c] + ln_b[c];
                Y_out[base + c] = __float2half_rn(y);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float x = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
        X_out[base + c] = x;
        sum += x;
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = X_out[base + c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (X_out[base + c] - mean) * rstd * ln_w[c] + ln_b[c];
        Y_out[base + c] = __float2half_rn(y);
    }
}

extern "C" __global__ void laya_type_emb_add_f32(
    const half* __restrict__ Y_in,
    const half* __restrict__ type_emb,
    const int32_t* __restrict__ qtype,
    float* __restrict__ H_out,
    int M,
    int L,
    int D
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int b_idx = row / L;
    int64_t qt = static_cast<int64_t>(qtype[b_idx]);
    size_t base = static_cast<size_t>(row) * D;
    const half* te_row = type_emb + qt * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        H_out[base + c] = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
    }
}

// ----------------------------------------------------------------------------- 4. Residual FP32 Add (+ Bias)
extern "C" __global__ void laya_residual_add_fp32(
    float* __restrict__ X,
    const half* __restrict__ R,
    const float* __restrict__ bias,
    int M,
    int D,
    int has_bias
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = static_cast<size_t>(row) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        float v = X[base + c] + __half2float(R[base + c]);
        if (has_bias) v += bias[c];
        X[base + c] = v;
    }
}

// ----------------------------------------------------------------------------- 5. Fused Bias (+ ReLU) In-Place
extern "C" __global__ void laya_bias_act_inplace_f16(
    half* __restrict__ X,
    const float* __restrict__ bias,
    int M,
    int N,
    int act_relu
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = static_cast<size_t>(row) * N;
    if ((N & 1) == 0) {
        int N2 = N >> 1;
        __half2* X2 = reinterpret_cast<__half2*>(X + base);
        const float2* B2 = reinterpret_cast<const float2*>(bias);
        for (int c2 = blockIdx.y * 256 + threadIdx.x; c2 < N2; c2 += gridDim.y * 256) {
            __half2 hv = X2[c2];
            float2 bv = B2[c2];
            float v0 = __half2float(__low2half(hv)) + bv.x;
            float v1 = __half2float(__high2half(hv)) + bv.y;
            if (act_relu) {
                if (v0 < 0.0f) v0 = 0.0f;
                if (v1 < 0.0f) v1 = 0.0f;
            }
            X2[c2] = __floats2half2_rn(v0, v1);
        }
        return;
    }
    for (int c = blockIdx.y * 256 + threadIdx.x; c < N; c += gridDim.y * 256) {
        float v = __half2float(X[base + c]) + bias[c];
        if (act_relu && v < 0.0f) v = 0.0f;
        X[base + c] = __float2half_rn(v);
    }
}

// ----------------------------------------------------------------------------- 6. Exact erf-GeGLU
extern "C" __global__ void laya_geglu_f16(
    const half* __restrict__ Wi_out,
    half* __restrict__ G_out,
    int M,
    int F
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t in_base = static_cast<size_t>(row) * (2 * F);
    size_t out_base = static_cast<size_t>(row) * F;
    if ((F & 1) == 0) {
        int F2 = F >> 1;
        const __half2* A2 = reinterpret_cast<const __half2*>(Wi_out + in_base);
        const __half2* B2 = reinterpret_cast<const __half2*>(Wi_out + in_base + F);
        __half2* G2 = reinterpret_cast<__half2*>(G_out + out_base);
        for (int c2 = blockIdx.y * 256 + threadIdx.x; c2 < F2; c2 += gridDim.y * 256) {
            __half2 av = A2[c2];
            __half2 bv = B2[c2];
            float a0 = __half2float(__low2half(av));
            float a1 = __half2float(__high2half(av));
            float b0 = __half2float(__low2half(bv));
            float b1 = __half2float(__high2half(bv));
            float g0 = 0.5f * a0 * (1.0f + erff(a0 * 0.7071067811865476f)) * b0;
            float g1 = 0.5f * a1 * (1.0f + erff(a1 * 0.7071067811865476f)) * b1;
            G2[c2] = __floats2half2_rn(g0, g1);
        }
        return;
    }
    for (int c = blockIdx.y * 256 + threadIdx.x; c < F; c += gridDim.y * 256) {
        float a = __half2float(Wi_out[in_base + c]);
        float b = __half2float(Wi_out[in_base + F + c]);
        float gelu_a = 0.5f * a * (1.0f + erff(a * 0.7071067811865476f));
        G_out[out_base + c] = __float2half_rn(gelu_a * b);
    }
}

// ----------------------------------------------------------------------------- 7. In-Place Rotate-Half RoPE on QKV
extern "C" __global__ void laya_rope_qkv_f16(
    half* __restrict__ qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int M,
    int L,
    int H,
    int Dh
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int pos = row % L;
    int half_d = Dh >> 1;
    int total_pairs = 2 * H * half_d;
    size_t row_base = static_cast<size_t>(row) * (3 * H * Dh);
    const float* cs_row = cos_tab + static_cast<size_t>(pos) * half_d;
    const float* sn_row = sin_tab + static_cast<size_t>(pos) * half_d;

    for (int idx = threadIdx.x; idx < total_pairs; idx += 256) {
        int h_idx = idx / half_d;
        int d = idx - h_idx * half_d;
        float cs = cs_row[d];
        float sn = sn_row[d];
        size_t off = row_base + static_cast<size_t>(h_idx) * Dh + d;
        float x0 = __half2float(qkv[off]);
        float x1 = __half2float(qkv[off + half_d]);
        qkv[off]          = __float2half_rn(x0 * cs - x1 * sn);
        qkv[off + half_d] = __float2half_rn(x1 * cs + x0 * sn);
    }
}

// ----------------------------------------------------------------------------- 8. Selective Gather (X & Y)
extern "C" __global__ void laya_gather_xy(
    const float* __restrict__ X,
    const half* __restrict__ Y,
    const int32_t* __restrict__ sel_pos,
    int pos_stride,
    float* __restrict__ X_sel,
    half* __restrict__ Y_sel,
    int B,
    int L,
    int S,
    int D,
    int has_y
) {
    int idx = blockIdx.x;
    int b = idx / S;
    int s = idx - b * S;
    if (b >= B) return;
    int64_t p = static_cast<int64_t>(sel_pos[b * pos_stride + s]);
    if (p < 0) p = 0;
    if (p >= L) p = L - 1;
    size_t src = (static_cast<size_t>(b) * L + static_cast<size_t>(p)) * D;
    size_t dst = static_cast<size_t>(idx) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        X_sel[dst + c] = X[src + c];
        if (has_y) {
            Y_sel[dst + c] = Y[src + c];
        }
    }
}

// ----------------------------------------------------------------------------- 9A. WMMA Zero-Copy FlashAttention v2 (Dh=64, 2 warps/CTA, 4 CTAs/SM, 52 TFLOPS)
// Grid: dim3(cdiv(L, 32), B * H), Block: 64 threads (2 warps, BQ=32, BC=32).
// Pre-scales Q by 1/sqrt(64)=0.125 so intra-tile Q@K^T and convex P@V run on full-rate
// sm_75 FP16 Tensor Cores (52 TFLOPS) while online softmax & cross-tile o_reg[32] stay FP32.
struct FlashAttn64Smem {
    union {
        half Qs[32][72];        // 4,608 B
        half Ss[2][16][40];     // 2,560 B
        half Pv[2][16][72];     // 4,608 B
    } u;
    half Ks[32][72];            // 4,608 B
    half Vs[32][72];            // 4,608 B
    half Ps[32][40];            // 2,560 B
};  // Total = 16,384 B (16 KB -> 4 CTAs / 8 warps per SM on Turing sm_75!)

extern "C" __global__ void __launch_bounds__(64, 4) laya_flash_attn_qkv_d64_f16(
    const half* __restrict__ qkv,
    const int32_t* __restrict__ lens,
    half* __restrict__ O,
    int B,
    int L,
    int H,
    int window
) {
    const int q_block = blockIdx.x * 32;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B || q_block >= L) return;

    const int tid = threadIdx.x;
    const int n_len = lens[b];
    if (n_len <= 0 || q_block >= n_len) {
        for (int idx = tid; idx < 32 * 8; idx += 64) {
            int r = idx >> 3;
            int d8 = (idx & 7) * 8;
            int q_idx = q_block + r;
            if (q_idx < L) {
                *reinterpret_cast<int4*>(O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * 64 + d8) =
                    make_int4(0, 0, 0, 0);
            }
        }
        return;
    }

    __shared__ __align__(16) FlashAttn64Smem smem;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 1;
    const int sub = lane & 1;

    // 1. Load Q[q_block .. q_block+31] * 0.125 into smem.u.Qs, then into register fragments
    const __half2 h_scale = __floats2half2_rn(0.125f, 0.125f);
    for (int idx = tid; idx < 32 * 8; idx += 64) {
        int qr = idx >> 3;
        int d8 = (idx & 7) * 8;
        int q_idx = q_block + qr;
        int4 qv = make_int4(0, 0, 0, 0);
        if (q_idx < n_len) {
            qv = *reinterpret_cast<const int4*>(qkv + ((static_cast<size_t>(b) * L + q_idx) * 3 * H + h) * 64 + d8);
            __half2* h2 = reinterpret_cast<__half2*>(&qv);
            h2[0] = __hmul2(h2[0], h_scale);
            h2[1] = __hmul2(h2[1], h_scale);
            h2[2] = __hmul2(h2[2], h_scale);
            h2[3] = __hmul2(h2[3], h_scale);
        }
        *reinterpret_cast<int4*>(&smem.u.Qs[qr][d8]) = qv;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int d16 = 0; d16 < 4; ++d16) {
        wmma::load_matrix_sync(q_frag[d16], &smem.u.Qs[warp_id * 16][d16 * 16], 72);
    }
    __syncthreads();

    float o_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o_reg[j] = 0.0f;

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    const int q_idx = q_block + warp_id * 16 + r;

    const int k_start = (window > 0) ? max(0, ((q_block - window) / 32) * 32) : 0;
    const int k_end = (window > 0) ? min(n_len, q_block + 31 + window + 1) : n_len;

    for (int k_tile = k_start; k_tile < k_end; k_tile += 32) {
        for (int idx = tid; idx < 32 * 8; idx += 64) {
            int kr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int k_idx = k_tile + kr;
            int4 kv_k = make_int4(0, 0, 0, 0);
            int4 kv_v = make_int4(0, 0, 0, 0);
            if (k_idx < n_len) {
                const half* base = qkv + (static_cast<size_t>(b) * L + k_idx) * (3 * H * 64);
                kv_k = *reinterpret_cast<const int4*>(base + (H + h) * 64 + d8);
                kv_v = *reinterpret_cast<const int4*>(base + (2 * H + h) * 64 + d8);
            }
            *reinterpret_cast<int4*>(&smem.Ks[kr][d8]) = kv_k;
            *reinterpret_cast<int4*>(&smem.Vs[kr][d8]) = kv_v;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, half> s_acc[2];
        wmma::fill_fragment(s_acc[0], __float2half(0.0f));
        wmma::fill_fragment(s_acc[1], __float2half(0.0f));
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smem.Ks[0][d16 * 16], 72);
            wmma::load_matrix_sync(kb1, &smem.Ks[16][d16 * 16], 72);
            wmma::mma_sync(s_acc[0], q_frag[d16], kb0, s_acc[0]);
            wmma::mma_sync(s_acc[1], q_frag[d16], kb1, s_acc[1]);
        }
        wmma::store_matrix_sync(&smem.u.Ss[warp_id][0][0], s_acc[0], 40, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.u.Ss[warp_id][0][16], s_acc[1], 40, wmma::mem_row_major);
        __syncwarp();

        float m_loc = -1.0e30f;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            int k_idx = k_tile + c;
            bool ok = (q_idx < n_len) && (k_idx < n_len) &&
                      (window <= 0 || (k_idx >= q_idx - window && k_idx <= q_idx + window));
            float v = ok ? __half2float(smem.u.Ss[warp_id][r][c]) : -1.0e30f;
            vals[i] = v;
            m_loc = fmaxf(m_loc, v);
        }
        float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
        float m_new = fmaxf(m_prev, m_tile);
        bool has_any = (m_new > -1.0e20f);
        float alpha = has_any ? ((m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f) : 1.0f;
        float l_loc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            float p = (has_any && vals[i] > -1.0e20f) ? expf(vals[i] - m_new) : 0.0f;
            l_loc += p;
            smem.Ps[warp_id * 16 + r][c] = __float2half_rn(p);
        }
        float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
        if (has_any) {
            l_prev = l_prev * alpha + l_tile;
            m_prev = m_new;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
        wmma::load_matrix_sync(pa0, &smem.Ps[warp_id * 16][0], 40);
        wmma::load_matrix_sync(pa1, &smem.Ps[warp_id * 16][16], 40);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv_acc;
            wmma::fill_fragment(pv_acc, __float2half(0.0f));
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::load_matrix_sync(vb0, &smem.Vs[0][d16 * 16], 72);
            wmma::load_matrix_sync(vb1, &smem.Vs[16][d16 * 16], 72);
            wmma::mma_sync(pv_acc, pa0, vb0, pv_acc);
            wmma::mma_sync(pv_acc, pa1, vb1, pv_acc);
            wmma::store_matrix_sync(&smem.u.Pv[warp_id][0][d16 * 16], pv_acc, 72, wmma::mem_row_major);
        }
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            __half2 pv2 = *reinterpret_cast<const __half2*>(&smem.u.Pv[warp_id][r][d]);
            o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + __half2float(__low2half(pv2));
            o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + __half2float(__high2half(pv2));
        }
        __syncthreads();
    }

    if (q_idx < L) {
        float inv_l = (q_idx < n_len && l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        half* out_ptr = O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * 64;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            *reinterpret_cast<__half2*>(out_ptr + d) =
                __floats2half2_rn(o_reg[j * 2 + 0] * inv_l, o_reg[j * 2 + 1] * inv_l);
        }
    }
}

// ----------------------------------------------------------------------------- 9B. WMMA Selective Head FlashAttention v2 (Dh=64, 1 warp/CTA, 5 CTAs/SM)
struct SelAttn64Smem {
    union {
        half Qs[16][72];        // 2,304 B
        half Ss[16][40];        // 1,280 B
        half Pv[16][72];        // 2,304 B
    } u;
    half Ks[32][72];            // 4,608 B
    half Vs[32][72];            // 4,608 B
    half Ps[16][40];            // 1,280 B
};  // Total = 12,800 B (12.5 KB -> 5 CTAs per SM!)

extern "C" __global__ void __launch_bounds__(32, 5) laya_flash_attn_sel_d64_f16(
    const half* __restrict__ Q_sel,
    const half* __restrict__ KV,
    const int32_t* __restrict__ lens,
    half* __restrict__ O_sel,
    int B,
    int S,
    int L,
    int H
) {
    const int s_block = blockIdx.x * 16;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B || s_block >= S) return;

    const int lane = threadIdx.x;
    const int n_len = lens[b];
    if (n_len <= 0) {
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            int sr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int s_idx = s_block + sr;
            if (s_idx < S) {
                *reinterpret_cast<int4*>(O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64 + d8) =
                    make_int4(0, 0, 0, 0);
            }
        }
        return;
    }

    __shared__ __align__(16) SelAttn64Smem smem;
    const int r = lane >> 1;
    const int sub = lane & 1;

    const __half2 h_scale = __floats2half2_rn(0.125f, 0.125f);
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int sr = idx >> 3;
        int d8 = (idx & 7) * 8;
        int s_idx = s_block + sr;
        int4 qv = make_int4(0, 0, 0, 0);
        if (s_idx < S) {
            qv = *reinterpret_cast<const int4*>(Q_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64 + d8);
            __half2* h2 = reinterpret_cast<__half2*>(&qv);
            h2[0] = __hmul2(h2[0], h_scale);
            h2[1] = __hmul2(h2[1], h_scale);
            h2[2] = __hmul2(h2[2], h_scale);
            h2[3] = __hmul2(h2[3], h_scale);
        }
        *reinterpret_cast<int4*>(&smem.u.Qs[sr][d8]) = qv;
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int d16 = 0; d16 < 4; ++d16) {
        wmma::load_matrix_sync(q_frag[d16], &smem.u.Qs[0][d16 * 16], 72);
    }
    __syncwarp();

    float o_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o_reg[j] = 0.0f;

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    const int s_idx = s_block + r;

    for (int k_tile = 0; k_tile < n_len; k_tile += 32) {
        for (int idx = lane; idx < 32 * 8; idx += 32) {
            int kr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int k_idx = k_tile + kr;
            int4 kv_k = make_int4(0, 0, 0, 0);
            int4 kv_v = make_int4(0, 0, 0, 0);
            if (k_idx < n_len) {
                const half* base = KV + (static_cast<size_t>(b) * L + k_idx) * (2 * H * 64);
                kv_k = *reinterpret_cast<const int4*>(base + h * 64 + d8);
                kv_v = *reinterpret_cast<const int4*>(base + (H + h) * 64 + d8);
            }
            *reinterpret_cast<int4*>(&smem.Ks[kr][d8]) = kv_k;
            *reinterpret_cast<int4*>(&smem.Vs[kr][d8]) = kv_v;
        }
        __syncwarp();

        wmma::fragment<wmma::accumulator, 16, 16, 16, half> s_acc[2];
        wmma::fill_fragment(s_acc[0], __float2half(0.0f));
        wmma::fill_fragment(s_acc[1], __float2half(0.0f));
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smem.Ks[0][d16 * 16], 72);
            wmma::load_matrix_sync(kb1, &smem.Ks[16][d16 * 16], 72);
            wmma::mma_sync(s_acc[0], q_frag[d16], kb0, s_acc[0]);
            wmma::mma_sync(s_acc[1], q_frag[d16], kb1, s_acc[1]);
        }
        wmma::store_matrix_sync(&smem.u.Ss[0][0], s_acc[0], 40, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.u.Ss[0][16], s_acc[1], 40, wmma::mem_row_major);
        __syncwarp();

        float m_loc = -1.0e30f;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            int k_idx = k_tile + c;
            bool ok = (s_idx < S) && (k_idx < n_len);
            float v = ok ? __half2float(smem.u.Ss[r][c]) : -1.0e30f;
            vals[i] = v;
            m_loc = fmaxf(m_loc, v);
        }
        float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
        float m_new = fmaxf(m_prev, m_tile);
        bool has_any = (m_new > -1.0e20f);
        float alpha = has_any ? ((m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f) : 1.0f;
        float l_loc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            float p = (has_any && vals[i] > -1.0e20f) ? expf(vals[i] - m_new) : 0.0f;
            l_loc += p;
            smem.Ps[r][c] = __float2half_rn(p);
        }
        float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
        if (has_any) {
            l_prev = l_prev * alpha + l_tile;
            m_prev = m_new;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
        wmma::load_matrix_sync(pa0, &smem.Ps[0][0], 40);
        wmma::load_matrix_sync(pa1, &smem.Ps[0][16], 40);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv_acc;
            wmma::fill_fragment(pv_acc, __float2half(0.0f));
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::load_matrix_sync(vb0, &smem.Vs[0][d16 * 16], 72);
            wmma::load_matrix_sync(vb1, &smem.Vs[16][d16 * 16], 72);
            wmma::mma_sync(pv_acc, pa0, vb0, pv_acc);
            wmma::mma_sync(pv_acc, pa1, vb1, pv_acc);
            wmma::store_matrix_sync(&smem.u.Pv[0][d16 * 16], pv_acc, 72, wmma::mem_row_major);
        }
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            __half2 pv2 = *reinterpret_cast<const __half2*>(&smem.u.Pv[r][d]);
            o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + __half2float(__low2half(pv2));
            o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + __half2float(__high2half(pv2));
        }
        __syncwarp();
    }

    if (s_idx < S) {
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        half* out_ptr = O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            *reinterpret_cast<__half2*>(out_ptr + d) =
                __floats2half2_rn(o_reg[j * 2 + 0] * inv_l, o_reg[j * 2 + 1] * inv_l);
        }
    }
}

// ----------------------------------------------------------------------------- 9C. Generic SIMT Online-Softmax Attention Fallback (Dh != 64, Dh <= 128)
extern "C" __global__ void laya_simt_attn_qkv_f16(
    const half* __restrict__ qkv,
    const int32_t* __restrict__ lens,
    half* __restrict__ O,
    int B,
    int L,
    int H,
    int Dh,
    int window
) {
    // 1 warp (32 threads) per (q_idx, b, h)
    int q_idx = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    if (b >= B || q_idx >= L) return;

    int lane = threadIdx.x;
    int n_len = lens[b];
    half* out_ptr = O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * Dh;
    if (n_len <= 0 || q_idx >= n_len) {
        for (int d = lane; d < Dh; d += 32) out_ptr[d] = __float2half(0.0f);
        return;
    }

    float scale = rsqrtf(static_cast<float>(Dh));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const half* q_ptr = qkv + ((static_cast<size_t>(b) * L + q_idx) * 3 * H + h) * Dh;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) q_reg[i] = __half2float(q_ptr[d]) * scale;
    }

    int k_start = (window > 0) ? max(0, q_idx - window) : 0;
    int k_end = (window > 0) ? min(n_len, q_idx + window + 1) : n_len;
    float m_prev = -1.0e30f;
    float l_prev = 0.0f;

    for (int k_idx = k_start; k_idx < k_end; ++k_idx) {
        const half* base = qkv + (static_cast<size_t>(b) * L + k_idx) * (3 * H * Dh);
        const half* k_ptr = base + (H + h) * Dh;
        const half* v_ptr = base + (2 * H + h) * Dh;
        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) dot += q_reg[i] * __half2float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_prev, dot);
        float alpha = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) o_reg[i] = o_reg[i] * alpha + p * __half2float(v_ptr[d]);
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) out_ptr[d] = __float2half_rn(o_reg[i] * inv_l);
    }
}

extern "C" __global__ void laya_simt_attn_sel_f16(
    const half* __restrict__ Q_sel,
    const half* __restrict__ KV,
    const int32_t* __restrict__ lens,
    half* __restrict__ O_sel,
    int B,
    int S,
    int L,
    int H,
    int Dh
) {
    int s_idx = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    if (b >= B || s_idx >= S) return;

    int lane = threadIdx.x;
    int n_len = lens[b];
    half* out_ptr = O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * Dh;
    if (n_len <= 0) {
        for (int d = lane; d < Dh; d += 32) out_ptr[d] = __float2half(0.0f);
        return;
    }

    float scale = rsqrtf(static_cast<float>(Dh));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const half* q_ptr = Q_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * Dh;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) q_reg[i] = __half2float(q_ptr[d]) * scale;
    }

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    for (int k_idx = 0; k_idx < n_len; ++k_idx) {
        const half* base = KV + (static_cast<size_t>(b) * L + k_idx) * (2 * H * Dh);
        const half* k_ptr = base + h * Dh;
        const half* v_ptr = base + (H + h) * Dh;
        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) dot += q_reg[i] * __half2float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_prev, dot);
        float alpha = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) o_reg[i] = o_reg[i] * alpha + p * __half2float(v_ptr[d]);
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) out_ptr[d] = __float2half_rn(o_reg[i] * inv_l);
    }
}

// ----------------------------------------------------------------------------- 10. Post-Head Kernels (In-Graph)
extern "C" __global__ void laya_scorer_ln_f16(
    const float* __restrict__ MK,
    int mk_stride0,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    half* __restrict__ Y_out,
    int B,
    int K_b,
    int D,
    float eps
) {
    int idx = blockIdx.x;
    int b = idx / K_b;
    int k = idx - b * K_b;
    if (b >= B) return;
    __shared__ float s_red[8];

    const float* src = MK + static_cast<size_t>(b) * mk_stride0 + static_cast<size_t>(k) * D;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) sum += src[c];
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = src[c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    half* dst = Y_out + static_cast<size_t>(idx) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (src[c] - mean) * rstd * ln_w[c] + ln_b[c];
        dst[c] = __float2half_rn(y);
    }
}

extern "C" __global__ void laya_scorer_gelu_linear2(
    const half* __restrict__ H_in,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const int8_t* __restrict__ mmask_i8,
    int mmask_stride,
    float* __restrict__ logits_out,
    int B,
    int K_b,
    int D
) {
    int idx = blockIdx.x;
    int b = idx / K_b;
    int k = idx - b * K_b;
    if (b >= B) return;
    __shared__ float s_red[8];

    const half* row = H_in + static_cast<size_t>(idx) * D;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float x = __half2float(row[c]) + b1[c];
        float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
        acc += g * w2[c];
    }
    float raw = block_reduce_sum_256(acc, s_red) + b2[0];
    if (threadIdx.x == 0) {
        int8_t m_code = mmask_i8[b * mmask_stride + k];
        logits_out[idx] = (m_code > 0) ? raw : -10000.0f;
    }
}

extern "C" __global__ void laya_logits_to_act_in(
    const float* __restrict__ pooled,
    int pooled_stride,
    const float* __restrict__ logits_in,
    const int8_t* __restrict__ mmask_i8,
    int mmask_stride,
    half* __restrict__ act_in_out,
    int B,
    int K_b,
    int D,
    int D_pad
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_feats[4];

    if (threadIdx.x == 0) {
        const float* lg = logits_in + static_cast<size_t>(b) * K_b;
        const int8_t* mm = mmask_i8 + static_cast<size_t>(b) * mmask_stride;
        int any_in = 0;
        int k_valid = 0;
        for (int k = 0; k < K_b; ++k) {
            if (mm[k] >= 0) any_in = 1;
            if (mm[k] > 0) k_valid += 1;
        }
        float m_max = -1.0e30f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm && lg[k] > m_max) m_max = lg[k];
        }
        float sum_ex = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm) sum_ex += expf(lg[k] - m_max);
        }
        float inv_sum = (sum_ex > 0.0f) ? (1.0f / sum_ex) : 0.0f;
        float k_clamped = static_cast<float>(k_valid > 2 ? k_valid : 2);
        float ent_sum = 0.0f;
        float top1 = -1.0f;
        int top1_idx = 0;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm) {
                float p = expf(lg[k] - m_max) * inv_sum;
                float p_safe = fmaxf(p, 1.0e-9f);
                ent_sum -= p * logf(p_safe);
                if (p > top1) {
                    top1 = p;
                    top1_idx = k;
                }
            }
        }
        float top2 = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm && k != top1_idx) {
                float p = expf(lg[k] - m_max) * inv_sum;
                if (p > top2) top2 = p;
            }
        }
        s_feats[0] = top1;
        s_feats[1] = top1 - top2;
        s_feats[2] = ent_sum / logf(k_clamped);
        s_feats[3] = k_clamped / 255.0f;
    }
    __syncthreads();

    const float* p_row = pooled + static_cast<size_t>(b) * pooled_stride;
    half* dst = act_in_out + static_cast<size_t>(b) * D_pad;
    for (int c = threadIdx.x; c < D_pad; c += 256) {
        float val = 0.0f;
        if (c < D) val = p_row[c];
        else if (c < D + 4) val = s_feats[c - D];
        dst[c] = __float2half_rn(val);
    }
}

extern "C" __global__ void laya_act_head_out(
    const half* __restrict__ act_h,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const float* __restrict__ logits_in,
    float* __restrict__ act_logits_out,
    float* __restrict__ comb_out,
    int B,
    int K_b,
    int n_act,
    int act_h_dim
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_red[8];

    const half* h_row = act_h + static_cast<size_t>(b) * act_h_dim;
    for (int a = 0; a < n_act; ++a) {
        const float* w_row = w2 + static_cast<size_t>(a) * act_h_dim;
        float acc = 0.0f;
        for (int c = threadIdx.x; c < act_h_dim; c += 256) {
            float x = __half2float(h_row[c]) + b1[c];
            float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
            acc += g * w_row[c];
        }
        float al = block_reduce_sum_256(acc, s_red) + b2[a];
        if (threadIdx.x == 0) {
            act_logits_out[static_cast<size_t>(b) * n_act + a] = al;
        }
    }
    __syncthreads();

    float* comb_row = comb_out + static_cast<size_t>(b) * (K_b + n_act);
    const float* lg_row = logits_in + static_cast<size_t>(b) * K_b;
    for (int k = threadIdx.x; k < K_b; k += 256) {
        comb_row[k] = lg_row[k];
    }
    if (threadIdx.x == 0) {
        const float* al_row = act_logits_out + static_cast<size_t>(b) * n_act;
        float m_max = -1.0e30f;
        for (int a = 0; a < n_act; ++a) m_max = fmaxf(m_max, al_row[a]);
        float denom = 0.0f;
        for (int a = 0; a < n_act; ++a) denom += expf(al_row[a] - m_max);
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int a = 0; a < n_act; ++a) {
            comb_row[K_b + a] = expf(al_row[a] - m_max) * inv_d;
        }
    }
}

// ----------------------------------------------------------------------------- 11. W8A16 Split-K WMMA + Dequant
__device__ __forceinline__ void fast_s8x4_to_h2x2(uint32_t s8x4, __half2 &out0, __half2 &out1) {
    uint32_t u = s8x4 ^ 0x80808080u;
    const uint32_t hi = 0x00640064u;
    uint32_t p0 = __byte_perm(u, hi, 0x4140u);
    uint32_t p1 = __byte_perm(u, hi, 0x4342u);
    const uint32_t bias_bits = 0x64806480u;
    out0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), *reinterpret_cast<const __half2*>(&bias_bits));
    out1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), *reinterpret_cast<const __half2*>(&bias_bits));
}

extern "C" __global__ void laya_dequant_w8_f16(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale,
    half* __restrict__ w_out,
    int N_rows,
    int K_cols
) {
    if ((K_cols & 3) == 0) {
        uint32_t idx4 = blockIdx.x * 256u + threadIdx.x;
        uint32_t k4 = static_cast<uint32_t>(K_cols) >> 2;
        uint32_t total4 = static_cast<uint32_t>(N_rows) * k4;
        if (idx4 >= total4) return;
        uint32_t n_idx = idx4 / k4;
        uint32_t s8x4 = reinterpret_cast<const uint32_t*>(w_i8)[idx4];
        __half2 h0, h1;
        fast_s8x4_to_h2x2(s8x4, h0, h1);
        __half2 sc2 = __floats2half2_rn(scale[n_idx], scale[n_idx]);
        uint2 out_u2;
        __half2 o0 = __hmul2(h0, sc2);
        __half2 o1 = __hmul2(h1, sc2);
        out_u2.x = *reinterpret_cast<const uint32_t*>(&o0);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&o1);
        reinterpret_cast<uint2*>(w_out)[idx4] = out_u2;
        return;
    }
    size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    size_t total = static_cast<size_t>(N_rows) * K_cols;
    if (idx >= total) return;
    size_t n_idx = idx / static_cast<size_t>(K_cols);
    float v = static_cast<float>(w_i8[idx]) * scale[n_idx];
    w_out[idx] = __float2half_rn(v);
}

template<int BM, int SPLIT_K>
__device__ __forceinline__ void w8a16_sk_body(
    const half* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ scale,
    half* __restrict__ C,
    float* __restrict__ workspace,
    int M, int N, int K
) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    const int m_base = by * BM;
    const int n_base = bx * 64;

    const int k_tiles_total = K / 32;
    const int k_tiles_per_split = (k_tiles_total + SPLIT_K - 1) / SPLIT_K;
    const int st_start = bz * k_tiles_per_split;
    const int st_end = min(k_tiles_total, st_start + k_tiles_per_split);
    if (st_start >= st_end) return;

    __shared__ __align__(16) half As[BM][40];
    __shared__ __align__(16) half Bs[64][40];

    constexpr int M_TILES = BM / 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[M_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        wmma::fill_fragment(acc[mi], 0.0f);
    }

    int r_b = tid >> 1;
    int c_b = (tid & 1) * 16;
    constexpr int A_ITERS = (BM * 4 + 127) / 128;

    int k0 = st_start * 32;
    int4 reg_a[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        int idx = it * 128 + tid;
        if (idx < BM * 4) {
            int gm = m_base + (idx >> 2);
            reg_a[it] = (gm < M)
                ? *reinterpret_cast<const int4*>(A + static_cast<size_t>(gm) * K + k0 + (idx & 3) * 8)
                : make_int4(0, 0, 0, 0);
        }
    }
    uint4 reg_q = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(n_base + r_b) * K + k0 + c_b);

    for (int st = st_start; st < st_end; ++st) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = it * 128 + tid;
            if (idx < BM * 4) {
                *reinterpret_cast<int4*>(&As[idx >> 2][(idx & 3) * 8]) = reg_a[it];
            }
        }
        __half2 h[8];
        fast_s8x4_to_h2x2(reg_q.x, h[0], h[1]);
        fast_s8x4_to_h2x2(reg_q.y, h[2], h[3]);
        fast_s8x4_to_h2x2(reg_q.z, h[4], h[5]);
        fast_s8x4_to_h2x2(reg_q.w, h[6], h[7]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b])     = *reinterpret_cast<int4*>(&h[0]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b + 8]) = *reinterpret_cast<int4*>(&h[4]);
        __syncthreads();

        if (st + 1 < st_end) {
            int kn = (st + 1) * 32;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = it * 128 + tid;
                if (idx < BM * 4) {
                    int gm = m_base + (idx >> 2);
                    reg_a[it] = (gm < M)
                        ? *reinterpret_cast<const int4*>(A + static_cast<size_t>(gm) * K + kn + (idx & 3) * 8)
                        : make_int4(0, 0, 0, 0);
                }
            }
            reg_q = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(n_base + r_b) * K + kn + c_b);
        }

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &Bs[warp_id * 16][ks], 40);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, &As[mi * 16][ks], 40);
                wmma::mma_sync(acc[mi], a_frag, b_frag, acc[mi]);
            }
        }
        __syncthreads();
    }

    float* OutTile = reinterpret_cast<float*>(&Bs[0][0]);
    for (int mi = 0; mi < M_TILES; ++mi) {
        wmma::store_matrix_sync(OutTile + warp_id * 16, acc[mi], 64, wmma::mem_row_major);
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int r = idx >> 5;
            int c2 = (idx & 31) * 2;
            int gm = m_base + mi * 16 + r;
            if (gm < M) {
                int gn = n_base + c2;
                float2 raw = *reinterpret_cast<const float2*>(&OutTile[r * 64 + c2]);
                float v0 = raw.x * scale[gn];
                float v1 = raw.y * scale[gn + 1];
                if constexpr (SPLIT_K == 1) {
                    *reinterpret_cast<__half2*>(C + static_cast<size_t>(gm) * N + gn) = __floats2half2_rn(v0, v1);
                } else {
                    *reinterpret_cast<float2*>(workspace + (static_cast<size_t>(bz) * M + gm) * N + gn) =
                        make_float2(v0, v1);
                }
            }
        }
        __syncthreads();
    }
}

#define DEFINE_W8A16_SK(BM, SK) \
extern "C" __global__ void __launch_bounds__(128, 2) laya_w8a16_sk_##BM##_##SK( \
    const half* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ scale, \
    half* __restrict__ C, float* __restrict__ workspace, int M, int N, int K \
) { w8a16_sk_body<BM, SK>(A, B, scale, C, workspace, M, N, K); }

DEFINE_W8A16_SK(16, 4)
DEFINE_W8A16_SK(16, 2)
DEFINE_W8A16_SK(16, 1)
DEFINE_W8A16_SK(48, 4)
DEFINE_W8A16_SK(48, 2)
DEFINE_W8A16_SK(48, 1)
DEFINE_W8A16_SK(80, 4)
DEFINE_W8A16_SK(80, 2)
DEFINE_W8A16_SK(80, 1)

template<int SPLIT_K>
__device__ __forceinline__ void w8a16_reduce_body(
    const float* __restrict__ workspace,
    half* __restrict__ C,
    int MN
) {
    int idx2 = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx2 < MN) {
        float2 acc = *reinterpret_cast<const float2*>(workspace + idx2);
        #pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float2 p = *reinterpret_cast<const float2*>(workspace + static_cast<size_t>(s) * MN + idx2);
            acc.x += p.x;
            acc.y += p.y;
        }
        *reinterpret_cast<__half2*>(C + idx2) = __floats2half2_rn(acc.x, acc.y);
    }
}

extern "C" __global__ void laya_w8a16_reduce_4(const float* ws, half* C, int MN) { w8a16_reduce_body<4>(ws, C, MN); }
extern "C" __global__ void laya_w8a16_reduce_2(const float* ws, half* C, int MN) { w8a16_reduce_body<2>(ws, C, MN); }

// =============================================================================================
// Multimodal Vision (SigLIP-B/16 + 4x Pixel-Shuffle + SmolLM2 GQA Block-Mask + FP32 Head)
// =============================================================================================

extern "C" __global__ void laya_vis_add_bias_pos_f16(
    half* __restrict__ x,
    const half* __restrict__ bias,
    const half* __restrict__ pos_emb,
    int N_img,
    int NP,
    int D
) {
    int total = N_img * NP * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        int p = (idx / D) % NP;
        float v = __half2float(x[idx]) + __half2float(bias[d]) + __half2float(pos_emb[p * D + d]);
        x[idx] = __float2half_rn(v);
    }
}

extern "C" __global__ void laya_vis_add_bias_f16(
    half* __restrict__ x,
    const half* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        x[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(bias[d]));
    }
}

extern "C" __global__ void laya_vis_bias_gelu_tanh_f16(
    half* __restrict__ x,
    const half* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        float v = __half2float(x[idx]) + __half2float(bias[d]);
        float g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        x[idx] = __float2half_rn(g);
    }
}

extern "C" __global__ void laya_vis_res_add_bias_f16(
    half* __restrict__ x,
    const half* __restrict__ delta,
    const half* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        float v = __half2float(x[idx]) + __half2float(delta[idx]) + (bias ? __half2float(bias[d]) : 0.0f);
        x[idx] = __float2half_rn(v);
    }
}

extern "C" __global__ void laya_vis_ln_f16(
    const half* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    half* __restrict__ out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const half* xr = x + static_cast<size_t>(row) * D;
    half* orow = out + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += __half2float(xr[d]);
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    float mean = 0.0f;
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    mean = smem[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __half2float(xr[d]) - mean;
        var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = (__half2float(xr[d]) - mean) * inv * w[d] + b[d];
        orow[d] = __float2half_rn(y);
    }
}

extern "C" __global__ void laya_vis_rmsnorm_f16(
    const half* __restrict__ x,
    const float* __restrict__ w,
    half* __restrict__ out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const half* xr = x + static_cast<size_t>(row) * D;
    half* orow = out + static_cast<size_t>(row) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(xr[d]);
        ss += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        orow[d] = __float2half_rn(__half2float(xr[d]) * inv * w[d]);
    }
}

extern "C" __global__ void laya_vis_pixel_shuffle_f16(
    const half* __restrict__ x,
    half* __restrict__ out,
    int N_img,
    int grid,
    int sf,
    int Dv
) {
    int out_grid = grid / sf;
    int out_seq = out_grid * out_grid;
    int conn_in = sf * sf * Dv;
    int total = N_img * out_seq * conn_in;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % Dv;
    int rem = idx / Dv;
    int sub = rem % (sf * sf);
    rem /= (sf * sf);
    int out_tok = rem % out_seq;
    int im = rem / out_seq;

    int bh = out_tok / out_grid;
    int bw = out_tok % out_grid;
    int dh = sub / sf;
    int dw = sub % sf;
    int src_patch = (bh * sf + dh) * grid + (bw * sf + dw);
    out[idx] = x[(static_cast<size_t>(im) * (grid * grid) + src_patch) * Dv + d];
}

extern "C" __global__ void laya_vis_emb_splice_f16(
    const int* __restrict__ tok_or_img,
    const half* __restrict__ emb_tok,
    const half* __restrict__ img_feats,
    half* __restrict__ out,
    int M,
    int D,
    int vocab
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx / D;
    int d = idx % D;
    int code = tok_or_img[m];
    if (code < 0) {
        int slot = -code - 1;
        out[idx] = img_feats[static_cast<size_t>(slot) * D + d];
    } else {
        int tid = code < vocab ? code : (vocab - 1);
        out[idx] = emb_tok[static_cast<size_t>(tid) * D + d];
    }
}

extern "C" __global__ void laya_vis_rope_gqa_f16(
    half* __restrict__ Q,
    half* __restrict__ K,
    const int* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int M,
    int Hq,
    int Hkv,
    int Dh
) {
    int half_d = Dh >> 1;
    int total_q = M * Hq * half_d;
    int total_k = M * Hkv * half_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_q) {
        int j = idx % half_d;
        int rem = idx / half_d;
        int h = rem % Hq;
        int m = rem / Hq;
        int pos = pos_ids[m];
        float c = cos_tbl[pos * half_d + j];
        float s = sin_tbl[pos * half_d + j];
        size_t base = (static_cast<size_t>(m) * Hq + h) * Dh;
        float x0 = __half2float(Q[base + j]);
        float x1 = __half2float(Q[base + half_d + j]);
        Q[base + j] = __float2half_rn(x0 * c - x1 * s);
        Q[base + half_d + j] = __float2half_rn(x1 * c + x0 * s);
    }
    if (idx < total_k) {
        int j = idx % half_d;
        int rem = idx / half_d;
        int h = rem % Hkv;
        int m = rem / Hkv;
        int pos = pos_ids[m];
        float c = cos_tbl[pos * half_d + j];
        float s = sin_tbl[pos * half_d + j];
        size_t base = (static_cast<size_t>(m) * Hkv + h) * Dh;
        float x0 = __half2float(K[base + j]);
        float x1 = __half2float(K[base + half_d + j]);
        K[base + j] = __float2half_rn(x0 * c - x1 * s);
        K[base + half_d + j] = __float2half_rn(x1 * c + x0 * s);
    }
}

extern "C" __global__ void laya_vis_swiglu_f16(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float g = __half2float(gate[idx]);
        float u = __half2float(up[idx]);
        float s = g / (1.0f + expf(-g));
        out[idx] = __float2half_rn(s * u);
    }
}

// Warp-cooperative register-resident online-softmax FlashAttention (Dh = 64, FP16 I/O, FP32 accum).
// 4 warps/block = 4 queries/block; cooperative 32-key SMEM tile (8 KB SMEM -> high occupancy).
// mode: 0 = full bidirectional (SigLIP), 1 = causal, 2 = causal + bidirectional option span [s0, s1)
extern "C" __global__ void __launch_bounds__(128, 4) laya_vis_sdpa_d64_f16(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    const int* __restrict__ row_offsets,
    const int* __restrict__ lens,
    const int* __restrict__ span_s0,
    const int* __restrict__ span_s1,
    int B,
    int Hq,
    int Hkv,
    int mode
) {
    int b = blockIdx.z;
    int hq = blockIdx.y;
    if (b >= B || hq >= Hq) return;

    int L = lens[b];
    int r_off = row_offsets[b];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + wid;
    int kv_h = hq / (Hq / Hkv);
    int Dq = Hq * 64;
    int Dkv = Hkv * 64;

    int k_limit = 0;
    if (qi < L) {
        if (mode == 0) {
            k_limit = L;
        } else if (mode == 2) {
            int s0 = span_s0[b];
            int s1 = span_s1[b];
            k_limit = (qi >= s0 && qi < s1) ? (s1 < L ? s1 : L) : (qi + 1);
        } else {
            k_limit = qi + 1;
        }
    }

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < L) {
        const half* qp = Q + static_cast<size_t>(r_off + qi) * Dq + hq * 64;
        q0 = __half2float(qp[lane]) * 0.125f;
        q1 = __half2float(qp[lane + 32]) * 0.125f;
    }

    __shared__ half sK[32][64];
    __shared__ half sV[32][64];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int block_q_end = (blockIdx.x * 4 + 4 < L) ? (blockIdx.x * 4 + 4) : L;
    int block_k_end = L;
    if (mode == 1) {
        block_k_end = block_q_end;
    }

    for (int k0 = 0; k0 < block_k_end; k0 += 32) {
        // Cooperatively load 32 x 64 K and V into SMEM using 128 threads (16 elements/thread -> 4 half2)
        for (int t = threadIdx.x; t < 32 * 64; t += 128) {
            int tk = t >> 6;
            int td = t & 63;
            int gk = k0 + tk;
            if (gk < L) {
                size_t off = static_cast<size_t>(r_off + gk) * Dkv + kv_h * 64 + td;
                sK[tk][td] = K[off];
                sV[tk][td] = V[off];
            } else {
                sK[tk][td] = __float2half_rn(0.0f);
                sV[tk][td] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        if (qi < L && k0 < k_limit) {
            int tile_end = k_limit - k0;
            if (tile_end > 32) tile_end = 32;
            for (int tk = 0; tk < tile_end; ++tk) {
                float dot = q0 * __half2float(sK[tk][lane]) + q1 * __half2float(sK[tk][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_max, dot);
                float alpha = expf(m_max - m_new);
                float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * __half2float(sV[tk][lane]);
                acc1 = acc1 * alpha + p * __half2float(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv = 1.0f / fmaxf(l_sum, 1e-12f);
        half* op = O + static_cast<size_t>(r_off + qi) * Dq + hq * 64;
        op[lane] = __float2half_rn(acc0 * inv);
        op[lane + 32] = __float2half_rn(acc1 * inv);
    }
}

extern "C" __global__ void laya_vis_f16_to_f32_type_emb(
    const half* __restrict__ x,
    const float* __restrict__ type_emb,
    const int* __restrict__ tok_qtype,
    float* __restrict__ out,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int m = idx / D;
        int d = idx % D;
        int qt = tok_qtype[m];
        out[idx] = __half2float(x[idx]) + type_emb[qt * D + d];
    }
}

extern "C" __global__ void laya_vis_ln_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* orow = out + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += xr[d];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = xr[d] - mean;
        var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        orow[d] = (xr[d] - mean) * inv * w[d] + b[d];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) laya_vis_head_sdpa_d64_f32(
    const float* __restrict__ qkv,
    float* __restrict__ O,
    const int* __restrict__ row_offsets,
    const int* __restrict__ lens,
    int B,
    int H
) {
    int b = blockIdx.z;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;

    int L = lens[b];
    int r_off = row_offsets[b];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + wid;
    int D = H * 64;
    int stride3 = 3 * D;

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < L) {
        const float* qp = qkv + static_cast<size_t>(r_off + qi) * stride3 + h * 64;
        q0 = qp[lane] * 0.125f;
        q1 = qp[lane + 32] * 0.125f;
    }

    __shared__ float sK[16][64];
    __shared__ float sV[16][64];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int k0 = 0; k0 < L; k0 += 16) {
        for (int t = threadIdx.x; t < 16 * 64; t += 128) {
            int tk = t >> 6;
            int td = t & 63;
            int gk = k0 + tk;
            if (gk < L) {
                size_t base = static_cast<size_t>(r_off + gk) * stride3 + h * 64 + td;
                sK[tk][td] = qkv[base + D];
                sV[tk][td] = qkv[base + 2 * D];
            } else {
                sK[tk][td] = 0.0f;
                sV[tk][td] = 0.0f;
            }
        }
        __syncthreads();

        if (qi < L) {
            int tile_end = L - k0;
            if (tile_end > 16) tile_end = 16;
            for (int tk = 0; tk < tile_end; ++tk) {
                float dot = q0 * sK[tk][lane] + q1 * sK[tk][lane + 32];
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_max, dot);
                float alpha = expf(m_max - m_new);
                float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * sV[tk][lane];
                acc1 = acc1 * alpha + p * sV[tk][lane + 32];
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv = 1.0f / fmaxf(l_sum, 1e-12f);
        float* op = O + static_cast<size_t>(r_off + qi) * D + h * 64;
        op[lane] = acc0 * inv;
        op[lane + 32] = acc1 * inv;
    }
}

extern "C" __global__ void laya_vis_res_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        x[idx] += delta[idx] + (bias ? bias[d] : 0.0f);
    }
}

extern "C" __global__ void laya_vis_bias_relu_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        float v = x[idx] + bias[d];
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

extern "C" __global__ void laya_vis_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int M,
    int D
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % D;
        x[idx] += bias[d];
    }
}

// =============================================================================================
// Vision Optimization Kernels: GPU Lanczos-3 + Patch Unfold, Fused GQA, Prefix KV-Cache, Q8 Emb
// =============================================================================================

extern "C" __global__ void laya_vis_lanczos_v_u8_to_f32(
    const uint8_t* __restrict__ src_rgb,
    float* __restrict__ tmp_rgb,
    const int* __restrict__ row_lo,
    const int* __restrict__ row_len,
    const int* __restrict__ row_off,
    const float* __restrict__ weights,
    int S,
    int W
) {
    int total = S * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx / W;
    int q = idx - i * W;
    int lo = row_lo[i];
    int len = row_len[i];
    int off = row_off[i];
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int k = 0; k < len; ++k) {
        float c = weights[off + k];
        const uint8_t* p = src_rgb + (static_cast<size_t>(lo + k) * W + q) * 3;
        r += c * static_cast<float>(p[0]);
        g += c * static_cast<float>(p[1]);
        b += c * static_cast<float>(p[2]);
    }
    float* dst = tmp_rgb + static_cast<size_t>(idx) * 3;
    dst[0] = r;
    dst[1] = g;
    dst[2] = b;
}

extern "C" __global__ void laya_vis_lanczos_h_unfold_f16(
    const float* __restrict__ tmp_rgb,
    half* __restrict__ patches_dst,
    const int* __restrict__ col_lo,
    const int* __restrict__ col_len,
    const int* __restrict__ col_off,
    const float* __restrict__ weights,
    int S,
    int W,
    int P
) {
    int total = S * S;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx / S;
    int j = idx - i * S;
    int lo = col_lo[j];
    int len = col_len[j];
    int off = col_off[j];
    const float* row_base = tmp_rgb + static_cast<size_t>(i) * W * 3;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int k = 0; k < len; ++k) {
        float c = weights[off + k];
        const float* p = row_base + (lo + k) * 3;
        r += c * p[0];
        g += c * p[1];
        b += c * p[2];
    }
    const float inv = 1.0f / 127.5f;
    half hr = __float2half_rn((fminf(fmaxf(rintf(r), 0.0f), 255.0f) - 127.5f) * inv);
    half hg = __float2half_rn((fminf(fmaxf(rintf(g), 0.0f), 255.0f) - 127.5f) * inv);
    half hb = __float2half_rn((fminf(fmaxf(rintf(b), 0.0f), 255.0f) - 127.5f) * inv);

    int grid = S / P;
    int p_idx = (i / P) * grid + (j / P);
    int intra = (i % P) * P + (j % P);
    int pp = P * P;
    half* dst = patches_dst + static_cast<size_t>(p_idx) * (3 * pp);
    dst[intra] = hr;
    dst[pp + intra] = hg;
    dst[2 * pp + intra] = hb;
}

extern "C" __global__ void laya_vis_emb_splice_q8_f16(
    const int* __restrict__ tok_or_img,
    const int8_t* __restrict__ emb_i8,
    const float* __restrict__ emb_scale,
    const half* __restrict__ img_feats,
    half* __restrict__ out,
    int M,
    int D,
    int vocab
) {
    int total = M * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx / D;
    int d = idx - m * D;
    int code = tok_or_img[m];
    if (code < 0) {
        int slot = -code - 1;
        out[idx] = img_feats[static_cast<size_t>(slot) * D + d];
    } else {
        int tid = code < vocab ? code : (vocab - 1);
        float v = static_cast<float>(emb_i8[static_cast<size_t>(tid) * D + d]) * emb_scale[tid];
        out[idx] = __float2half_rn(v);
    }
}

extern "C" __global__ void laya_vis_rope_gqa_packed_f16(
    half* __restrict__ qkv,
    const int* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int M,
    int Hq,
    int Hkv,
    int Dh
) {
    int half_d = Dh >> 1;
    int stride = (Hq + 2 * Hkv) * Dh;
    int k_off = Hq * Dh;
    int total_q = M * Hq * half_d;
    int total_k = M * Hkv * half_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_q) {
        int j = idx % half_d;
        int rem = idx / half_d;
        int h = rem % Hq;
        int m = rem / Hq;
        int pos = pos_ids[m];
        float c = cos_tbl[pos * half_d + j];
        float s = sin_tbl[pos * half_d + j];
        size_t base = static_cast<size_t>(m) * stride + h * Dh;
        float x0 = __half2float(qkv[base + j]);
        float x1 = __half2float(qkv[base + half_d + j]);
        qkv[base + j] = __float2half_rn(x0 * c - x1 * s);
        qkv[base + half_d + j] = __float2half_rn(x1 * c + x0 * s);
    }
    if (idx < total_k) {
        int j = idx % half_d;
        int rem = idx / half_d;
        int h = rem % Hkv;
        int m = rem / Hkv;
        int pos = pos_ids[m];
        float c = cos_tbl[pos * half_d + j];
        float s = sin_tbl[pos * half_d + j];
        size_t base = static_cast<size_t>(m) * stride + k_off + h * Dh;
        float x0 = __half2float(qkv[base + j]);
        float x1 = __half2float(qkv[base + half_d + j]);
        qkv[base + j] = __float2half_rn(x0 * c - x1 * s);
        qkv[base + half_d + j] = __float2half_rn(x1 * c + x0 * s);
    }
}

extern "C" __global__ void laya_vis_extract_kv_packed_f16(
    const half* __restrict__ qkv,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int P,
    int Hq,
    int Hkv,
    int Dh
) {
    int Dkv = Hkv * Dh;
    int stride = (Hq + 2 * Hkv) * Dh;
    int k_off = Hq * Dh;
    int v_off = (Hq + Hkv) * Dh;
    int total = P * Dkv;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx / Dkv;
    int d = idx - m * Dkv;
    size_t row = static_cast<size_t>(m) * stride;
    k_out[idx] = qkv[row + k_off + d];
    v_out[idx] = qkv[row + v_off + d];
}

extern "C" __global__ void __launch_bounds__(128, 4) laya_vis_sdpa_gqa_packed_d64_f16(
    const half* __restrict__ qkv,
    half* __restrict__ O,
    const int* __restrict__ row_offsets,
    const int* __restrict__ lens,
    const int* __restrict__ span_s0,
    const int* __restrict__ span_s1,
    int B,
    int Hq,
    int Hkv,
    int mode
) {
    int b = blockIdx.z;
    int hq = blockIdx.y;
    if (b >= B || hq >= Hq) return;

    int L = lens[b];
    int r_off = row_offsets[b];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + wid;
    int kv_h = hq / (Hq / Hkv);
    int Dq = Hq * 64;
    int stride = (Hq + 2 * Hkv) * 64;
    int k_base_h = Dq + kv_h * 64;
    int v_base_h = Dq + (Hkv + kv_h) * 64;

    int k_limit = 0;
    if (qi < L) {
        if (mode == 2) {
            int s0 = span_s0[b];
            int s1 = span_s1[b];
            k_limit = (qi >= s0 && qi < s1) ? (s1 < L ? s1 : L) : (qi + 1);
        } else {
            k_limit = qi + 1;
        }
    }

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < L) {
        const half* qp = qkv + static_cast<size_t>(r_off + qi) * stride + hq * 64;
        q0 = __half2float(qp[lane]) * 0.125f;
        q1 = __half2float(qp[lane + 32]) * 0.125f;
    }

    __shared__ half sK[32][64];
    __shared__ half sV[32][64];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int block_q_end = (blockIdx.x * 4 + 4 < L) ? (blockIdx.x * 4 + 4) : L;
    int block_k_end = (mode == 1) ? block_q_end : L;

    for (int k0 = 0; k0 < block_k_end; k0 += 32) {
        for (int t = threadIdx.x; t < 32 * 64; t += 128) {
            int tk = t >> 6;
            int td = t & 63;
            int gk = k0 + tk;
            if (gk < L) {
                size_t row = static_cast<size_t>(r_off + gk) * stride;
                sK[tk][td] = qkv[row + k_base_h + td];
                sV[tk][td] = qkv[row + v_base_h + td];
            } else {
                sK[tk][td] = __float2half_rn(0.0f);
                sV[tk][td] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        if (qi < L && k0 < k_limit) {
            int tile_end = k_limit - k0;
            if (tile_end > 32) tile_end = 32;
            for (int tk = 0; tk < tile_end; ++tk) {
                float dot = q0 * __half2float(sK[tk][lane]) + q1 * __half2float(sK[tk][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_max, dot);
                float alpha = expf(m_max - m_new);
                float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * __half2float(sV[tk][lane]);
                acc1 = acc1 * alpha + p * __half2float(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv = 1.0f / fmaxf(l_sum, 1e-12f);
        half* op = O + static_cast<size_t>(r_off + qi) * Dq + hq * 64;
        op[lane] = __float2half_rn(acc0 * inv);
        op[lane + 32] = __float2half_rn(acc1 * inv);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) laya_vis_sdpa_prefix_gqa_packed_d64_f16(
    const half* __restrict__ qkv_suf,
    const half* __restrict__ K_pre,
    const half* __restrict__ V_pre,
    half* __restrict__ O_suf,
    const int* __restrict__ row_offsets,
    const int* __restrict__ suf_lens,
    const int* __restrict__ span_s0_suf,
    const int* __restrict__ span_s1_suf,
    int P_len,
    int B,
    int Hq,
    int Hkv,
    int mode
) {
    int b = blockIdx.z;
    int hq = blockIdx.y;
    if (b >= B || hq >= Hq) return;

    int L = suf_lens[b];
    int r_off = row_offsets[b];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + wid;
    int kv_h = hq / (Hq / Hkv);
    int Dq = Hq * 64;
    int Dkv = Hkv * 64;
    int stride = (Hq + 2 * Hkv) * 64;
    int k_base_h = Dq + kv_h * 64;
    int v_base_h = Dq + (Hkv + kv_h) * 64;

    int k_limit = 0;
    if (qi < L) {
        if (mode == 2) {
            int s0 = span_s0_suf[b];
            int s1 = span_s1_suf[b];
            k_limit = (qi >= s0 && qi < s1) ? (s1 < L ? s1 : L) : (qi + 1);
        } else {
            k_limit = qi + 1;
        }
    }

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < L) {
        const half* qp = qkv_suf + static_cast<size_t>(r_off + qi) * stride + hq * 64;
        q0 = __half2float(qp[lane]) * 0.125f;
        q1 = __half2float(qp[lane + 32]) * 0.125f;
    }

    __shared__ half sK[32][64];
    __shared__ half sV[32][64];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    // Phase 1: Attend over all P_len shared prefix keys/values
    for (int p0 = 0; p0 < P_len; p0 += 32) {
        for (int t = threadIdx.x; t < 32 * 64; t += 128) {
            int tk = t >> 6;
            int td = t & 63;
            int gp = p0 + tk;
            if (gp < P_len) {
                size_t off = static_cast<size_t>(gp) * Dkv + kv_h * 64 + td;
                sK[tk][td] = K_pre[off];
                sV[tk][td] = V_pre[off];
            } else {
                sK[tk][td] = __float2half_rn(0.0f);
                sV[tk][td] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        if (qi < L) {
            int tile_end = P_len - p0;
            if (tile_end > 32) tile_end = 32;
            for (int tk = 0; tk < tile_end; ++tk) {
                float dot = q0 * __half2float(sK[tk][lane]) + q1 * __half2float(sK[tk][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_max, dot);
                float alpha = expf(m_max - m_new);
                float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * __half2float(sV[tk][lane]);
                acc1 = acc1 * alpha + p * __half2float(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    // Phase 2: Attend over suffix keys/values
    int block_q_end = (blockIdx.x * 4 + 4 < L) ? (blockIdx.x * 4 + 4) : L;
    int block_k_end = (mode == 1) ? block_q_end : L;
    for (int k0 = 0; k0 < block_k_end; k0 += 32) {
        for (int t = threadIdx.x; t < 32 * 64; t += 128) {
            int tk = t >> 6;
            int td = t & 63;
            int gk = k0 + tk;
            if (gk < L) {
                size_t row = static_cast<size_t>(r_off + gk) * stride;
                sK[tk][td] = qkv_suf[row + k_base_h + td];
                sV[tk][td] = qkv_suf[row + v_base_h + td];
            } else {
                sK[tk][td] = __float2half_rn(0.0f);
                sV[tk][td] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        if (qi < L && k0 < k_limit) {
            int tile_end = k_limit - k0;
            if (tile_end > 32) tile_end = 32;
            for (int tk = 0; tk < tile_end; ++tk) {
                float dot = q0 * __half2float(sK[tk][lane]) + q1 * __half2float(sK[tk][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_max, dot);
                float alpha = expf(m_max - m_new);
                float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * __half2float(sV[tk][lane]);
                acc1 = acc1 * alpha + p * __half2float(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv = 1.0f / fmaxf(l_sum, 1e-12f);
        half* op = O_suf + static_cast<size_t>(r_off + qi) * Dq + hq * 64;
        op[lane] = __float2half_rn(acc0 * inv);
        op[lane + 32] = __float2half_rn(acc1 * inv);
    }
}

extern "C" __global__ void laya_vis_swiglu_packed_f16(
    const half* __restrict__ gu,
    half* __restrict__ out,
    int M,
    int I
) {
    int total = M * I;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx / I;
    int i = idx - m * I;
    size_t base = static_cast<size_t>(m) * (2 * I);
    float g = __half2float(gu[base + i]);
    float u = __half2float(gu[base + I + i]);
    float s = g / (1.0f + expf(-g));
    out[idx] = __float2half_rn(s * u);
}

extern "C" __global__ void laya_vis_merge_prefix_suf_f32(
    const half* __restrict__ h_pre,
    const half* __restrict__ h_suf,
    const float* __restrict__ type_emb,
    const int* __restrict__ full_row_offsets,
    const int* __restrict__ suf_row_offsets,
    const int* __restrict__ full_lens,
    const int* __restrict__ row_qtypes,
    float* __restrict__ out_f32,
    int P_len,
    int B,
    int D
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int L = full_lens[b];
    int total = L * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;
    int f_off = full_row_offsets[b];
    int s_off = suf_row_offsets[b];
    int qt = row_qtypes[b];
    half h_val = (t < P_len)
        ? h_pre[static_cast<size_t>(t) * D + d]
        : h_suf[static_cast<size_t>(s_off + (t - P_len)) * D + d];
    out_f32[static_cast<size_t>(f_off + t) * D + d] = __half2float(h_val) + type_emb[qt * D + d];
}
