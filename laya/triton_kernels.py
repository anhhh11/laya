"""Fused Triton & Turing sm_75 GPU kernels for Laya (ModernBERT / mmBERT + Decision Head).

Engineered for peak performance across NVIDIA CUDA architectures including Turing (sm_75)
and Ampere+ (sm_80+):
- Fused Embedding + FP32 LayerNorm -> FP32 residual + 16-bit activation (1 memory pass, int32/int64 safe).
- Fused FP32 Residual-Add (+ optional linear bias) + FP32 LayerNorm + 16-bit cast (prevents FP16
  overflow on ModernBERT-large residuals ~3e4 while saturating ~98% of DRAM bandwidth).
- Fused in-place rotate-half RoPE on packed [B, L, 3, H, Dh] QKV (~98% DRAM bandwidth) +
  fused single-pass RoPE + chunked sliding-window Q/K/V scatter for L > 512 (zero F.pad/unfold copies).
- Fused exact erf-GeGLU activation (~97% DRAM bandwidth).
- Fused CUDA-Graph-safe post-head kernels (scorer GELU+Linear2+mask, softmax+entropy+top2+concat,
  and act_head GELU+Linear2+softmax) + single-launch CUDA input packer (eliminating ~35 eager launches).
- Optional W8A16 symmetric per-channel INT8 weight quantization with native sm_75 Split-K WMMA
  (when nvcc is available) and pure-Triton fast INT8->16-bit dequantization fallback.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _libdevice
except Exception:  # pragma: no cover
    from triton.language.extra import libdevice as _libdevice

# Finite negative mask value safe in both FP16 (min normal -65504) and BF16; exp(-65500) == 0.0 in FP32.
_NEG_MASK = -65500.0


# ----------------------------------------------------------------------------- Embedding + LayerNorm
@triton.jit
def _emb_ln_kernel(
    IDS_ptr,
    EMB_ptr,
    W_ptr,
    X_ptr,
    Y_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    tok_id = tl.load(IDS_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(EMB_ptr + tok_id * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = diff * rstd * w
    tl.store(X_ptr + row * D + offs, out, mask=mask)
    tl.store(Y_ptr + row * D + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_emb_ln(ids: torch.Tensor, emb_w: torch.Tensor, ln_w: torch.Tensor,
                 X_out: torch.Tensor, Y_out: torch.Tensor, eps: float) -> None:
    """Gather embeddings, run FP32 LayerNorm (no bias), write FP32 X_out and 16-bit Y_out."""
    M = ids.numel()
    D = emb_w.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _emb_ln_kernel[(M,)](
        ids.reshape(-1), emb_w, ln_w, X_out, Y_out, M,
        D=D, BLOCK_D=BLOCK_D, EPS=eps, num_warps=num_warps,
    )


# ----------------------------------------------------------------------------- Residual Add + LayerNorm
@triton.jit
def _add_ln_kernel(
    X_ptr,
    R_ptr,
    RES_B_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_RES_BIAS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * D + offs
    x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES_BIAS:
            rb = tl.load(RES_B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            r = r + rb
        x = x + r
        tl.store(X_ptr + base, x, mask=mask)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * w
    if HAS_BIAS:
        b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y + b
    tl.store(Y_ptr + base, y.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_add_ln(X: torch.Tensor, R: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                 Y: torch.Tensor, eps: float, residual: bool = True, bias: bool = False,
                 res_bias: torch.Tensor = None) -> None:
    """In-place X (fp32) += R (16-bit) (+ res_bias), then Y (16-bit) = LN(X) * w (+ b)."""
    M, D = X.shape
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    has_rb = res_bias is not None
    _add_ln_kernel[(M,)](
        X, R, res_bias if has_rb else w, w, b if bias else w, Y, M,
        D=D, BLOCK_D=BLOCK_D, EPS=eps,
        HAS_RESIDUAL=residual, HAS_RES_BIAS=has_rb, HAS_BIAS=bias,
        num_warps=num_warps,
    )


# ----------------------------------------------------------------------------- Head Entry: TypeEmb + LN
@triton.jit
def _type_emb_ln_kernel(
    Y_in_ptr,
    TYPE_EMB_ptr,
    QTYPE_ptr,
    W_ptr,
    B_ptr,
    X_out_ptr,
    Y_out_ptr,
    M,
    L,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    b_idx = row // L
    qt = tl.load(QTYPE_ptr + b_idx).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * D + offs
    x = tl.load(Y_in_ptr + base, mask=mask, other=0.0).to(tl.float32)
    te = tl.load(TYPE_EMB_ptr + qt * D + offs, mask=mask, other=0.0).to(tl.float32)
    x = x + te
    tl.store(X_out_ptr + base, x, mask=mask)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * w + b
    tl.store(Y_out_ptr + base, y.to(Y_out_ptr.dtype.element_ty), mask=mask)


def fused_type_emb_ln(Y_in: torch.Tensor, type_emb: torch.Tensor, qtype: torch.Tensor,
                      ln_w: torch.Tensor, ln_b: torch.Tensor,
                      X_out: torch.Tensor, Y_out: torch.Tensor, L: int, eps: float = 1e-5) -> None:
    """Compute X_out = Y_in.float() + type_emb[qtype], Y_out = LN(X_out, ln_w, ln_b)."""
    M, D = X_out.shape
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _type_emb_ln_kernel[(M,)](
        Y_in, type_emb, qtype, ln_w, ln_b, X_out, Y_out, M, L,
        D=D, BLOCK_D=BLOCK_D, EPS=eps, num_warps=num_warps,
    )


# ----------------------------------------------------------------------------- Selective Gather (X & Y)
@triton.jit
def _gather_xy_kernel(
    X_ptr,
    Y_ptr,
    POS_ptr,
    POS_STRIDE,
    X_sel_ptr,
    Y_sel_ptr,
    B,
    L,
    S,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_Y: tl.constexpr,
):
    idx = tl.program_id(0)
    b = idx // S
    s = idx % S
    if b >= B:
        return
    p = tl.load(POS_ptr + b * POS_STRIDE + s).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    src = (b * L + p) * D + offs
    dst = idx * D + offs
    x = tl.load(X_ptr + src, mask=mask, other=0.0)
    tl.store(X_sel_ptr + dst, x, mask=mask)
    if HAS_Y:
        y = tl.load(Y_ptr + src, mask=mask, other=0.0)
        tl.store(Y_sel_ptr + dst, y, mask=mask)


def fused_gather_xy(X: torch.Tensor, Y: torch.Tensor, sel_pos: torch.Tensor,
                    X_sel: torch.Tensor, Y_sel: torch.Tensor, B: int, L: int, S: int) -> None:
    """Gather selected sequence positions [B, S] from X (fp32) and optionally Y (16-bit)."""
    D = X.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    has_y = Y is not None and Y_sel is not None
    pos_stride = sel_pos.stride(0) if sel_pos.ndim == 2 else S
    _gather_xy_kernel[(B * S,)](
        X, Y if has_y else X, sel_pos, pos_stride, X_sel, Y_sel if has_y else X_sel, B, L, S,
        D=D, BLOCK_D=BLOCK_D, HAS_Y=has_y, num_warps=num_warps,
    )


# ----------------------------------------------------------------------------- In-place RoPE on packed QKV
@triton.jit
def _rope_qkv_kernel(
    QKV_ptr,
    COS_ptr,
    SIN_ptr,
    M,
    L,
    H: tl.constexpr,
    DH: tl.constexpr,
    HALF: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    pos = row % L
    offs_h = tl.arange(0, 2 * H)
    offs_d = tl.arange(0, HALF)
    cs = tl.load(COS_ptr + pos * HALF + offs_d)[None, :]
    sn = tl.load(SIN_ptr + pos * HALF + offs_d)[None, :]
    base = row * (3 * H * DH) + offs_h[:, None] * DH + offs_d[None, :]
    x0 = tl.load(QKV_ptr + base).to(tl.float32)
    x1 = tl.load(QKV_ptr + base + HALF).to(tl.float32)
    y0 = x0 * cs - x1 * sn
    y1 = x1 * cs + x0 * sn
    dt = QKV_ptr.dtype.element_ty
    tl.store(QKV_ptr + base, y0.to(dt))
    tl.store(QKV_ptr + base + HALF, y1.to(dt))


@triton.jit
def _rope_qkv_generic_kernel(
    QKV_ptr,
    COS_ptr,
    SIN_ptr,
    M,
    L,
    H: tl.constexpr,
    DH: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    pos = row % L
    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < (2 * H)
    offs_d = tl.arange(0, HALF)
    cs = tl.load(COS_ptr + pos * HALF + offs_d)[None, :]
    sn = tl.load(SIN_ptr + pos * HALF + offs_d)[None, :]
    base = row * (3 * H * DH) + offs_h[:, None] * DH + offs_d[None, :]
    mask = h_mask[:, None]
    x0 = tl.load(QKV_ptr + base, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(QKV_ptr + base + HALF, mask=mask, other=0.0).to(tl.float32)
    y0 = x0 * cs - x1 * sn
    y1 = x1 * cs + x0 * sn
    dt = QKV_ptr.dtype.element_ty
    tl.store(QKV_ptr + base, y0.to(dt), mask=mask)
    tl.store(QKV_ptr + base + HALF, y1.to(dt), mask=mask)


def fused_rope_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   L: int, H: int, Dh: int) -> None:
    """Apply rotate-half RoPE in place to Q and K of packed qkv [M, 3*H*Dh]."""
    M = qkv.shape[0]
    HALF = Dh // 2
    BLOCK_H = triton.next_power_of_2(2 * H)
    num_warps = 4
    if BLOCK_H == 2 * H:
        _rope_qkv_kernel[(M,)](
            qkv, cos, sin, M, L, H=H, DH=Dh, HALF=HALF, num_warps=num_warps,
        )
    else:
        _rope_qkv_generic_kernel[(M,)](
            qkv, cos, sin, M, L, H=H, DH=Dh, HALF=HALF, BLOCK_H=BLOCK_H, num_warps=num_warps,
        )


# ----------------------------------------------------------------------------- Fused RoPE + Chunked QKV Scatter (L > 512)
@triton.jit
def _rope_and_pack_chunk_qkv_kernel(
    QKV_ptr,
    COS_ptr,
    SIN_ptr,
    QC_ptr,
    KC_ptr,
    VC_ptr,
    B,
    L,
    CHUNKS,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DH: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    RADIUS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Single-pass RoPE + halo scatter into [B*CHUNKS, BLOCK_Q/WIDTH, H, DH] for zero-copy CUTLASS SDPA."""
    row = tl.program_id(0)
    if row >= B * L:
        return
    b = row // L
    pos = row % L
    c = pos // BLOCK_Q
    q_local = pos - c * BLOCK_Q

    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_d = tl.arange(0, HALF)
    cs = tl.load(COS_ptr + pos * HALF + offs_d)[None, :]
    sn = tl.load(SIN_ptr + pos * HALF + offs_d)[None, :]

    row_base = row * (3 * H * DH)
    dt = QC_ptr.dtype.element_ty

    # Rotate Q and write directly to QC[b * CHUNKS + c, q_local, h, :]
    q0 = tl.load(QKV_ptr + row_base + offs_h[:, None] * DH + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(QKV_ptr + row_base + offs_h[:, None] * DH + HALF + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    rq0 = (q0 * cs - q1 * sn).to(dt)
    rq1 = (q1 * cs + q0 * sn).to(dt)
    qc_base = (((b * CHUNKS + c) * BLOCK_Q + q_local) * H + offs_h[:, None]) * DH
    tl.store(QC_ptr + qc_base + offs_d[None, :], rq0, mask=h_mask[:, None])
    tl.store(QC_ptr + qc_base + HALF + offs_d[None, :], rq1, mask=h_mask[:, None])

    # Rotate K, load V
    k0 = tl.load(QKV_ptr + row_base + (H + offs_h[:, None]) * DH + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(QKV_ptr + row_base + (H + offs_h[:, None]) * DH + HALF + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    rk0 = (k0 * cs - k1 * sn).to(dt)
    rk1 = (k1 * cs + k0 * sn).to(dt)
    v0 = tl.load(QKV_ptr + row_base + (2 * H + offs_h[:, None]) * DH + offs_d[None, :], mask=h_mask[:, None], other=0.0)
    v1 = tl.load(QKV_ptr + row_base + (2 * H + offs_h[:, None]) * DH + HALF + offs_d[None, :], mask=h_mask[:, None], other=0.0)

    # Center chunk c
    w0 = RADIUS + q_local
    kv_base0 = (((b * CHUNKS + c) * WIDTH + w0) * H + offs_h[:, None]) * DH
    tl.store(KC_ptr + kv_base0 + offs_d[None, :], rk0, mask=h_mask[:, None])
    tl.store(KC_ptr + kv_base0 + HALF + offs_d[None, :], rk1, mask=h_mask[:, None])
    tl.store(VC_ptr + kv_base0 + offs_d[None, :], v0, mask=h_mask[:, None])
    tl.store(VC_ptr + kv_base0 + HALF + offs_d[None, :], v1, mask=h_mask[:, None])

    # Right halo of chunk c - 1
    if (c > 0) & (q_local < RADIUS):
        w_prev = RADIUS + BLOCK_Q + q_local
        kv_prev = (((b * CHUNKS + c - 1) * WIDTH + w_prev) * H + offs_h[:, None]) * DH
        tl.store(KC_ptr + kv_prev + offs_d[None, :], rk0, mask=h_mask[:, None])
        tl.store(KC_ptr + kv_prev + HALF + offs_d[None, :], rk1, mask=h_mask[:, None])
        tl.store(VC_ptr + kv_prev + offs_d[None, :], v0, mask=h_mask[:, None])
        tl.store(VC_ptr + kv_prev + HALF + offs_d[None, :], v1, mask=h_mask[:, None])

    # Left halo of chunk c + 1
    if (c + 1 < CHUNKS) & (q_local >= BLOCK_Q - RADIUS):
        w_next = q_local - (BLOCK_Q - RADIUS)
        kv_next = (((b * CHUNKS + c + 1) * WIDTH + w_next) * H + offs_h[:, None]) * DH
        tl.store(KC_ptr + kv_next + offs_d[None, :], rk0, mask=h_mask[:, None])
        tl.store(KC_ptr + kv_next + HALF + offs_d[None, :], rk1, mask=h_mask[:, None])
        tl.store(VC_ptr + kv_next + offs_d[None, :], v0, mask=h_mask[:, None])
        tl.store(VC_ptr + kv_next + HALF + offs_d[None, :], v1, mask=h_mask[:, None])


def fused_rope_and_pack_chunk_qkv(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qc_buf: torch.Tensor,
    kc_buf: torch.Tensor,
    vc_buf: torch.Tensor,
    B: int,
    L: int,
    chunks: int,
    H: int,
    Dh: int,
    block: int,
    radius: int,
) -> None:
    """Fuse rotate-half RoPE and sliding-window chunk packing into one memory pass (1.8-2.6x faster)."""
    BH = triton.next_power_of_2(H)
    width = block + 2 * radius
    _rope_and_pack_chunk_qkv_kernel[(B * L,)](
        qkv, cos, sin, qc_buf, kc_buf, vc_buf, B, L, chunks,
        H=H, BLOCK_H=BH, DH=Dh, HALF=Dh // 2,
        BLOCK_Q=block, RADIUS=radius, WIDTH=width, num_warps=4,
    )


# ----------------------------------------------------------------------------- Fused GeGLU
@triton.jit
def _geglu_kernel(
    WI_ptr,
    G_ptr,
    M,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    if row >= M:
        return
    offs = col_block * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs < F
    base_in = row * (2 * F)
    a = tl.load(WI_ptr + base_in + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(WI_ptr + base_in + F + offs, mask=mask, other=0.0).to(tl.float32)
    gelu_a = 0.5 * a * (1.0 + _libdevice.erf(a * 0.7071067811865476))
    out = gelu_a * b
    tl.store(G_ptr + row * F + offs, out.to(G_ptr.dtype.element_ty), mask=mask)


def fused_geglu(wi_out: torch.Tensor, g_out: torch.Tensor, F: int) -> None:
    """Compute g_out[m, j] = gelu(wi_out[m, j]) * wi_out[m, F + j] in one pass."""
    M = wi_out.shape[0]
    BLOCK_F = 512
    grid = (M, triton.cdiv(F, BLOCK_F))
    _geglu_kernel[grid](wi_out, g_out, M, F=F, BLOCK_F=BLOCK_F, num_warps=4)


# ----------------------------------------------------------------------------- Fused Bias (+ ReLU)
@triton.jit
def _bias_act_inplace_kernel(
    X_ptr,
    B_ptr,
    M,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACT_RELU: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    if row >= M:
        return
    offs = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    addr = row * N + offs
    x = tl.load(X_ptr + addr, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = x + b
    if ACT_RELU:
        x = tl.maximum(x, 0.0)
    tl.store(X_ptr + addr, x.to(X_ptr.dtype.element_ty), mask=mask)


def fused_bias_act_inplace(X: torch.Tensor, bias: torch.Tensor, relu: bool = False) -> None:
    """Add FP32 bias (and optional ReLU) in place on 16-bit matrix X [M, N]."""
    M, N = X.shape
    BLOCK_N = 512
    grid = (M, triton.cdiv(N, BLOCK_N))
    _bias_act_inplace_kernel[grid](
        X, bias, M, N=N, BLOCK_N=BLOCK_N, ACT_RELU=relu, num_warps=4,
    )


# ----------------------------------------------------------------------------- Fused Residual FP32 Add (+ Bias)
@triton.jit
def _residual_add_fp32_kernel(
    X_ptr,
    R_ptr,
    N_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_elem
    x = tl.load(X_ptr + offs, mask=mask, other=0.0)
    r = tl.load(R_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(X_ptr + offs, x + r, mask=mask)


@triton.jit
def _residual_add_bias_fp32_kernel(
    X_ptr,
    R_ptr,
    B_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * D + offs
    x = tl.load(X_ptr + base, mask=mask, other=0.0)
    r = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(X_ptr + base, x + r + b, mask=mask)


def fused_residual_add_fp32(X: torch.Tensor, R: torch.Tensor, bias: torch.Tensor = None) -> None:
    """In-place X (fp32) += R (16-bit) (+ optional bias [D])."""
    if bias is None:
        n = X.numel()
        BLOCK = 1024
        _residual_add_fp32_kernel[(triton.cdiv(n, BLOCK),)](X, R, n, BLOCK=BLOCK, num_warps=4)
    else:
        M, D = X.shape
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 4 if BLOCK_D <= 1024 else 8
        _residual_add_bias_fp32_kernel[(M,)](X, R, bias, M, D=D, BLOCK_D=BLOCK_D, num_warps=num_warps)


# ----------------------------------------------------------------------------- SDPA Mask Builders (CUDA-Graph Safe)
@triton.jit
def _build_full_mask_kernel(
    LENS_ptr,
    MASK_ptr,
    B,
    L,
    BLOCK_L: tl.constexpr,
    NEG: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return
    n = tl.load(LENS_ptr + b)
    dt = MASK_ptr.dtype.element_ty
    for start in range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        in_b = offs < L
        # Keep token 0 unmasked when n == 0 (padding row) so SDPA softmax stays finite (no NaN)
        ok = (offs < n) | ((n <= 0) & (offs == 0))
        val = tl.where(ok, 0.0, NEG).to(dt)
        tl.store(MASK_ptr + b * L + offs, val, mask=in_b)


def build_full_sdpa_mask(lens: torch.Tensor, out_mask: torch.Tensor) -> None:
    """Populate [B, 1, 1, L] additive 16-bit mask from int32 lens [B] (CUDA-graph safe)."""
    B, _, _, L = out_mask.shape
    BLOCK_L = min(1024, triton.next_power_of_2(max(16, L)))
    _build_full_mask_kernel[(B,)](lens, out_mask.view(-1), B, L, BLOCK_L=BLOCK_L, NEG=_NEG_MASK, num_warps=4)


@triton.jit
def _build_win_mask_4d_kernel(
    LENS_ptr,
    MASK_ptr,
    B,
    L,
    WINDOW: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NEG: tl.constexpr,
):
    q = tl.program_id(0)
    b = tl.program_id(1)
    if b >= B or q >= L:
        return
    n = tl.load(LENS_ptr + b)
    dt = MASK_ptr.dtype.element_ty
    row_base = (b * L + q) * L
    for start in range(0, L, BLOCK_L):
        k = start + tl.arange(0, BLOCK_L)
        in_b = k < L
        dist = q - k
        in_win = (dist >= -WINDOW) & (dist <= WINDOW)
        # Valid queries attend to valid keys within |q - k| <= WINDOW; padded queries attend to key 0 (finite)
        ok = tl.where(q < n, (k < n) & in_win, k == 0)
        val = tl.where(ok, 0.0, NEG).to(dt)
        tl.store(MASK_ptr + row_base + k, val, mask=in_b)


def build_win_sdpa_mask_4d(lens: torch.Tensor, out_mask: torch.Tensor, window: int) -> None:
    """Populate [B, 1, L, L] additive 16-bit sliding-window mask for L <= 512 (CUDA-graph safe)."""
    B, _, L, _ = out_mask.shape
    BLOCK_L = min(512, triton.next_power_of_2(max(16, L)))
    _build_win_mask_4d_kernel[(L, B)](
        lens, out_mask.view(-1), B, L, WINDOW=window, BLOCK_L=BLOCK_L, NEG=_NEG_MASK, num_warps=4,
    )


@triton.jit
def _build_chunked_win_mask_kernel(
    LENS_ptr,
    MASK_ptr,
    B,
    L,
    CHUNKS,
    BLOCK_Q: tl.constexpr,
    RADIUS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NEG: tl.constexpr,
):
    """Build [B * CHUNKS, 1, BLOCK_Q, WIDTH] additive sliding-window mask for O(L) chunked SDPA."""
    bc = tl.program_id(0)
    q_local = tl.program_id(1)
    b = bc // CHUNKS
    c = bc % CHUNKS
    if b >= B:
        return
    n = tl.load(LENS_ptr + b)
    q_global = c * BLOCK_Q + q_local
    k_base = c * BLOCK_Q - RADIUS  # global key index corresponding to w = 0
    offs_w = tl.arange(0, BLOCK_W)
    in_w = offs_w < WIDTH
    k_global = k_base + offs_w
    dist = q_global - k_global
    k_valid = (k_global >= 0) & (k_global < n)
    in_win = (dist >= -RADIUS) & (dist <= RADIUS)
    # Padded query rows attend to w = RADIUS (within-block key 0) so softmax stays strictly finite
    ok = tl.where(q_global < n, k_valid & in_win, offs_w == RADIUS)
    dt = MASK_ptr.dtype.element_ty
    val = tl.where(ok, 0.0, NEG).to(dt)
    out_base = (bc * BLOCK_Q + q_local) * WIDTH
    tl.store(MASK_ptr + out_base + offs_w, val, mask=in_w)


def build_chunked_win_sdpa_mask(lens: torch.Tensor, out_mask: torch.Tensor,
                                B: int, L: int, block: int, radius: int) -> None:
    """Populate [B*chunks, 1, block, block+2*radius] additive sliding-window mask for L > 512."""
    chunks = (L + block - 1) // block
    width = block + 2 * radius
    BLOCK_W = triton.next_power_of_2(width)
    _build_chunked_win_mask_kernel[(B * chunks, block)](
        lens, out_mask.view(-1), B, L, chunks,
        BLOCK_Q=block, RADIUS=radius, WIDTH=width, BLOCK_W=BLOCK_W,
        NEG=_NEG_MASK, num_warps=4,
    )


# ----------------------------------------------------------------------------- Fused CUDA-Graph Post-Head Kernels
@triton.jit
def _scorer_ln_kernel(
    MK_ptr,
    MK_STRIDE0,
    W_ptr,
    B_ptr,
    Y_ptr,
    B,
    K_B: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    """LayerNorm over strided [B, K_B, D] marker representations -> contiguous 16-bit [B * K_B, D]."""
    idx = tl.program_id(0)
    b = idx // K_B
    k = idx % K_B
    if b >= B:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(MK_ptr + b * MK_STRIDE0 + k * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * w + bias
    tl.store(Y_ptr + idx * D + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scorer_gelu_linear2_kernel(
    H_ptr,
    B1_ptr,
    W2_ptr,
    B2_ptr,
    MMASK_ptr,
    MMASK_ROW_STRIDE,
    LOGITS_ptr,
    B,
    K_B: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute scorer[2:] = Linear2(erf_gelu(H + b1)) + b2 and apply -1e4 mask in one pass."""
    idx = tl.program_id(0)
    b = idx // K_B
    k = idx % K_B
    if b >= B:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    h = tl.load(H_ptr + idx * D + offs, mask=mask, other=0.0).to(tl.float32)
    b1 = tl.load(B1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = h + b1
    g = 0.5 * x * (1.0 + _libdevice.erf(x * 0.7071067811865476))
    w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b2 = tl.load(B2_ptr).to(tl.float32)
    raw = tl.sum(g * w2, axis=0) + b2
    # 3-state mmask_i8: 1 = valid marker, 0 = caller-masked (< K, fill -1e4), -1 = bucket pad (>= K, fill -1e4)
    m_code = tl.load(MMASK_ptr + b * MMASK_ROW_STRIDE + k)
    logit = tl.where(m_code > 0, raw, -10000.0)
    tl.store(LOGITS_ptr + idx, logit)


@triton.jit
def _logits_to_act_in_kernel(
    POOLED_ptr,
    POOLED_STRIDE,
    LOGITS_ptr,
    MMASK_ptr,
    MMASK_ROW_STRIDE,
    ACT_IN_ptr,
    B,
    K_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact FP32 softmax + normalized entropy + top2 + concat([pooled, feats]) -> 16-bit ACT_IN."""
    b = tl.program_id(0)
    if b >= B:
        return
    offs_k = tl.arange(0, BLOCK_K)
    k_in_buf = offs_k < K_B
    m_code = tl.load(MMASK_ptr + b * MMASK_ROW_STRIDE + offs_k, mask=k_in_buf, other=-1)
    # Slots with m_code >= 0 belong to caller's [0..K-1] (either valid 1 or caller-masked 0 at -1e4);
    # slots with m_code < 0 are internal bucket padding (>= K) and excluded from softmax.
    in_caller_k = k_in_buf & (m_code >= 0)
    # Guard degenerate row where all slots are < 0 by enabling slot 0
    any_in = tl.max(in_caller_k.to(tl.int32), axis=0) > 0
    in_sm = tl.where(any_in, in_caller_k, offs_k == 0)

    lg = tl.load(LOGITS_ptr + b * K_B + offs_k, mask=k_in_buf, other=-1.0e30)
    lg_sm = tl.where(in_sm, lg, -1.0e30)
    m_max = tl.max(lg_sm, axis=0)
    ex = tl.where(in_sm, tl.exp(lg_sm - m_max), 0.0)
    p = ex / tl.sum(ex, axis=0)

    k_valid = tl.sum((k_in_buf & (m_code > 0)).to(tl.int32), axis=0)
    k_clamped = tl.maximum(k_valid, 2).to(tl.float32)
    p_safe = tl.maximum(p, 1.0e-9)
    ent = -tl.sum(tl.where(in_sm, p * tl.log(p_safe), 0.0), axis=0) / tl.log(k_clamped)

    p_for_top1 = tl.where(in_sm, p, -1.0)
    top1 = tl.max(p_for_top1, axis=0)
    top1_idx = tl.argmax(p_for_top1, axis=0)
    p_for_top2 = tl.where(in_sm & (offs_k != top1_idx), p, 0.0)
    top2 = tl.max(p_for_top2, axis=0)

    dt = ACT_IN_ptr.dtype.element_ty
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    pooled = tl.load(POOLED_ptr + b * POOLED_STRIDE + offs_d, mask=d_mask, other=0.0).to(dt)
    out_base = b * D_PAD
    tl.store(ACT_IN_ptr + out_base + offs_d, pooled, mask=d_mask)
    tl.store(ACT_IN_ptr + out_base + D + 0, top1.to(dt))
    tl.store(ACT_IN_ptr + out_base + D + 1, (top1 - top2).to(dt))
    tl.store(ACT_IN_ptr + out_base + D + 2, ent.to(dt))
    tl.store(ACT_IN_ptr + out_base + D + 3, (k_clamped / 255.0).to(dt))


@triton.jit
def _act_head_out_kernel(
    ACT_H_ptr,
    B1_ptr,
    W2_ptr,
    B2_ptr,
    LOGITS_ptr,
    ACT_LOGITS_ptr,
    COMB_OUT_ptr,
    B,
    K_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_ACT: tl.constexpr,
    ACT_H: tl.constexpr,
    BLOCK_AH: tl.constexpr,
):
    """Compute act_head[1:] = Linear2(erf_gelu(act_h + b1)) + b2, act_probs, and pack [logits, act_probs]."""
    b = tl.program_id(0)
    if b >= B:
        return
    offs_h = tl.arange(0, BLOCK_AH)
    h_mask = offs_h < ACT_H
    h = tl.load(ACT_H_ptr + b * ACT_H + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    b1 = tl.load(B1_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    x = h + b1
    g = tl.where(h_mask, 0.5 * x * (1.0 + _libdevice.erf(x * 0.7071067811865476)), 0.0)

    # Compute act_logits [N_ACT] and online max/sum for softmax
    m_max = -1.0e30
    for a in range(N_ACT):
        w = tl.load(W2_ptr + a * ACT_H + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        ba = tl.load(B2_ptr + a).to(tl.float32)
        al = tl.sum(g * w, axis=0) + ba
        tl.store(ACT_LOGITS_ptr + b * N_ACT + a, al)
        m_max = tl.maximum(m_max, al)

    denom = 0.0
    for a in range(N_ACT):
        al = tl.load(ACT_LOGITS_ptr + b * N_ACT + a)
        denom += tl.exp(al - m_max)

    comb_base = b * (K_B + N_ACT)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K_B
    lg = tl.load(LOGITS_ptr + b * K_B + offs_k, mask=k_mask, other=-10000.0)
    tl.store(COMB_OUT_ptr + comb_base + offs_k, lg, mask=k_mask)

    for a in range(N_ACT):
        al = tl.load(ACT_LOGITS_ptr + b * N_ACT + a)
        prob = tl.exp(al - m_max) / denom
        tl.store(COMB_OUT_ptr + comb_base + K_B + a, prob)


def fused_post_head(
    pooled: torch.Tensor,
    mk: torch.Tensor,
    mmask_i8: torch.Tensor,
    scorer_ln_w: torch.Tensor,
    scorer_ln_b: torch.Tensor,
    scorer_ln_eps: float,
    scorer_w1_fn,
    scorer_b1: torch.Tensor,
    scorer_w2: torch.Tensor,
    scorer_b2: torch.Tensor,
    act_w1_fn,
    act_b1: torch.Tensor,
    act_w2: torch.Tensor,
    act_b2: torch.Tensor,
    mk_16_buf: torch.Tensor,
    sc_h_buf: torch.Tensor,
    act_in_buf: torch.Tensor,
    act_h_buf: torch.Tensor,
    logits_out: torch.Tensor,
    act_logits_out: torch.Tensor,
    comb_out: torch.Tensor,
) -> None:
    """Execute scorer + masked_fill + softmax/entropy/top2 + act_head + act_softmax inside a CUDA Graph."""
    B, K_b, D = mk.shape
    n_act = act_b2.shape[0]
    act_h_dim = act_b1.shape[0]
    D_pad = act_in_buf.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_K = triton.next_power_of_2(max(2, K_b))
    BLOCK_AH = triton.next_power_of_2(max(16, act_h_dim))
    num_warps_d = 4 if BLOCK_D <= 1024 else 8

    _scorer_ln_kernel[(B * K_b,)](
        mk, mk.stride(0), scorer_ln_w, scorer_ln_b, mk_16_buf,
        B, K_B=K_b, D=D, BLOCK_D=BLOCK_D, EPS=scorer_ln_eps, num_warps=num_warps_d,
    )
    scorer_w1_fn(mk_16_buf, sc_h_buf)

    _scorer_gelu_linear2_kernel[(B * K_b,)](
        sc_h_buf, scorer_b1, scorer_w2, scorer_b2,
        mmask_i8, mmask_i8.stride(0), logits_out,
        B, K_B=K_b, D=D, BLOCK_D=BLOCK_D, num_warps=num_warps_d,
    )
    _logits_to_act_in_kernel[(B,)](
        pooled, pooled.stride(0), logits_out, mmask_i8, mmask_i8.stride(0), act_in_buf,
        B, K_B=K_b, BLOCK_K=BLOCK_K, D=D, D_PAD=D_pad, BLOCK_D=BLOCK_D, num_warps=num_warps_d,
    )
    act_w1_fn(act_in_buf, act_h_buf)
    _act_head_out_kernel[(B,)](
        act_h_buf, act_b1, act_w2, act_b2,
        logits_out, act_logits_out, comb_out,
        B, K_B=K_b, BLOCK_K=BLOCK_K, N_ACT=n_act, ACT_H=act_h_dim, BLOCK_AH=BLOCK_AH, num_warps=4,
    )


# ----------------------------------------------------------------------------- Single-Launch CUDA Input Packer
@triton.jit
def _pack_cuda_inputs_kernel(
    IDS_in_ptr,
    ATT_in_ptr,
    QT_in_ptr,
    MPOS_in_ptr,
    MMASK_in_ptr,
    LENS_in_ptr,
    IDS_out_ptr,
    LENS_out_ptr,
    QT_out_ptr,
    SEL_out_ptr,
    MMASK_out_ptr,
    N,
    L0,
    K,
    B,
    L: tl.constexpr,
    S_BUF: tl.constexpr,
    K_B: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_LENS: tl.constexpr,
):
    """Pack CUDA tensors into planar contiguous graph input views in 1 launch (replaces 8 eager ops)."""
    b = tl.program_id(0)
    if b >= B:
        return
    valid_row = b < N

    # 1. Copy/pad input_ids [B, L] and reduce attention_mask if lens not supplied
    row_len = tl.zeros([], dtype=tl.int32)
    for start in range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        in_l = offs < L
        in_l0 = valid_row & (offs < L0)
        tok = tl.load(IDS_in_ptr + b * L0 + offs, mask=in_l0, other=0).to(tl.int32)
        tl.store(IDS_out_ptr + b * L + offs, tok, mask=in_l)
        if not HAS_LENS:
            att = tl.load(ATT_in_ptr + b * L0 + offs, mask=in_l0, other=0).to(tl.int32)
            row_len += tl.sum(att, axis=0)

    if HAS_LENS:
        row_len = tl.load(LENS_in_ptr + b, mask=valid_row, other=0).to(tl.int32)
    qt = tl.load(QT_in_ptr + b, mask=valid_row, other=0).to(tl.int32)
    tl.store(LENS_out_ptr + b, row_len)
    tl.store(QT_out_ptr + b, qt)

    # 2. Pack sel_pos [B, S_BUF]: slot 0 = 0 ([CLS]), slots 1..K = clamp(marker_pos, min=0)
    tl.store(SEL_out_ptr + b * S_BUF, 0)
    offs_k = tl.arange(0, BLOCK_K)
    k_in_kb = offs_k < K_B
    k_in_k = valid_row & (offs_k < K)
    mp = tl.load(MPOS_in_ptr + b * K + offs_k, mask=k_in_k, other=0).to(tl.int32)
    mp = tl.maximum(mp, 0)
    if S_BUF > 1:
        tl.store(SEL_out_ptr + b * S_BUF + 1 + offs_k, mp, mask=offs_k < (S_BUF - 1))

    # 3. Pack 3-state mmask_i8 [B, K_B]
    mm_bool = tl.load(MMASK_in_ptr + b * K + offs_k, mask=k_in_k, other=0).to(tl.int8)
    # Valid rows: < K -> 1 or 0, >= K -> -1; padded rows (b >= N): slot 0 -> 0, rest -> -1
    m_code = tl.where(
        valid_row,
        tl.where(offs_k < K, tl.where(mm_bool != 0, 1, 0), -1),
        tl.where(offs_k == 0, 0, -1),
    ).to(tl.int8)
    tl.store(MMASK_out_ptr + b * K_B + offs_k, m_code, mask=k_in_kb)


def pack_cuda_graph_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    qtype: torch.Tensor,
    marker_pos: torch.Tensor,
    marker_mask: torch.Tensor,
    lens: torch.Tensor,
    s_ids: torch.Tensor,
    s_lens: torch.Tensor,
    s_qt: torch.Tensor,
    s_sel: torch.Tensor,
    s_mmask_i8: torch.Tensor,
) -> None:
    """Pack CUDA input tensors into planar contiguous static graph buffers in 1 launch."""
    input_ids = input_ids.contiguous()
    qtype = qtype.contiguous()
    marker_pos = marker_pos.contiguous()
    marker_mask = marker_mask.contiguous()
    has_lens = lens is not None
    if has_lens:
        lens = lens.contiguous()
    else:
        attention_mask = attention_mask.contiguous()
    N, L0 = input_ids.shape
    K = marker_pos.shape[1]
    B, L = s_ids.shape
    S_buf = s_sel.shape[1]
    K_b = s_mmask_i8.shape[1]
    BLOCK_L = min(512, triton.next_power_of_2(max(16, L)))
    BLOCK_K = triton.next_power_of_2(max(2, max(K_b, S_buf)))
    _pack_cuda_inputs_kernel[(B,)](
        input_ids, attention_mask if not has_lens else input_ids, qtype, marker_pos, marker_mask,
        lens if has_lens else qtype,
        s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
        N, L0, K, B,
        L=L, S_BUF=S_buf, K_B=K_b,
        BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K, HAS_LENS=has_lens,
        num_warps=4,
    )


# ----------------------------------------------------------------------------- W8A16 Quantization & Split-K / Dequant
@triton.jit
def _dequant_w8_per_channel_kernel(
    W_i8_ptr,
    SCALE_ptr,
    W_out_ptr,
    N_rows,
    K_cols: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Dequantize [N_rows, K_cols] int8 row-major (== [K_cols, N_rows] col-major) to 16-bit."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N_rows * K_cols
    mask = offs < total
    n_idx = offs // K_cols
    q = tl.load(W_i8_ptr + offs, mask=mask, other=0).to(tl.float32)
    sc = tl.load(SCALE_ptr + n_idx, mask=mask, other=1.0).to(tl.float32)
    tl.store(W_out_ptr + offs, (q * sc).to(W_out_ptr.dtype.element_ty), mask=mask)


def quantize_weight_per_channel(w_out_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization of [N, K] linear weight."""
    wf = w_out_in.detach().float()
    scale = (wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0).contiguous()
    w_i8 = torch.round(wf / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, scale


def dequant_w8_to_16(w_i8: torch.Tensor, scale: torch.Tensor, out_nk: torch.Tensor) -> torch.Tensor:
    """Fast Triton INT8 -> 16-bit dequantization into out_nk [N, K]; returns col-major .t() [K, N] view."""
    N_rows, K_cols = w_i8.shape
    BLOCK = 1024
    _dequant_w8_per_channel_kernel[(triton.cdiv(N_rows * K_cols, BLOCK),)](
        w_i8, scale, out_nk, N_rows, K_cols=K_cols, BLOCK=BLOCK, num_warps=4,
    )
    return out_nk.t()


_W8A16_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

__device__ __forceinline__ void fast_s8x4_to_h2x2(uint32_t s8x4, __half2 &out0, __half2 &out1) {
    uint32_t u = s8x4 ^ 0x80808080u;
    const uint32_t hi = 0x00640064u;
    uint32_t p0 = __byte_perm(u, hi, 0x4140u);
    uint32_t p1 = __byte_perm(u, hi, 0x4342u);
    const uint32_t bias_bits = 0x64806480u;
    out0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), *reinterpret_cast<const __half2*>(&bias_bits));
    out1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), *reinterpret_cast<const __half2*>(&bias_bits));
}

template<int BM, int SPLIT_K>
__global__ void __launch_bounds__(128, 2) laya_w8a16_sk_kernel(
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
            reg_a[it] = (gm < M) ? *reinterpret_cast<const int4*>(A + (size_t)gm * K + k0 + (idx & 3) * 8) : make_int4(0,0,0,0);
        }
    }
    uint4 reg_q = *reinterpret_cast<const uint4*>(B + (size_t)(n_base + r_b) * K + k0 + c_b);

    for (int st = st_start; st < st_end; ++st) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = it * 128 + tid;
            if (idx < BM * 4) {
                *reinterpret_cast<int4*>(&As[idx >> 2][(idx & 3) * 8]) = reg_a[it];
            }
        }
        __half2 h[8];
        fast_s8x4_to_h2x2(reg_q.x, h[0], h[1]); fast_s8x4_to_h2x2(reg_q.y, h[2], h[3]);
        fast_s8x4_to_h2x2(reg_q.z, h[4], h[5]); fast_s8x4_to_h2x2(reg_q.w, h[6], h[7]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b]) = *reinterpret_cast<int4*>(&h[0]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b + 8]) = *reinterpret_cast<int4*>(&h[4]);
        __syncthreads();

        if (st + 1 < st_end) {
            int kn = (st + 1) * 32;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = it * 128 + tid;
                if (idx < BM * 4) {
                    int gm = m_base + (idx >> 2);
                    reg_a[it] = (gm < M) ? *reinterpret_cast<const int4*>(A + (size_t)gm * K + kn + (idx & 3) * 8) : make_int4(0,0,0,0);
                }
            }
            reg_q = *reinterpret_cast<const uint4*>(B + (size_t)(n_base + r_b) * K + kn + c_b);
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
                    *reinterpret_cast<__half2*>(C + (size_t)gm * N + gn) = __floats2half2_rn(v0, v1);
                } else {
                    *reinterpret_cast<float2*>(workspace + ((size_t)bz * M + gm) * N + gn) = make_float2(v0, v1);
                }
            }
        }
        __syncthreads();
    }
}

template<int SPLIT_K>
__global__ void laya_w8a16_reduce_kernel(
    const float* __restrict__ workspace,
    half* __restrict__ C,
    int MN
) {
    int idx2 = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx2 < MN) {
        float2 acc = *reinterpret_cast<const float2*>(workspace + idx2);
        #pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float2 p = *reinterpret_cast<const float2*>(workspace + (size_t)s * MN + idx2);
            acc.x += p.x;
            acc.y += p.y;
        }
        *reinterpret_cast<__half2*>(C + idx2) = __floats2half2_rn(acc.x, acc.y);
    }
}

extern "C" void laya_w8a16_dispatch(
    const void* A, const void* B, const void* scale, void* C, void* workspace,
    int M, int N, int K, int split_k, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const half* a_p = reinterpret_cast<const half*>(A);
    const int8_t* b_p = reinterpret_cast<const int8_t*>(B);
    const float* s_p = reinterpret_cast<const float*>(scale);
    half* c_p = reinterpret_cast<half*>(C);
    float* ws_p = reinterpret_cast<float*>(workspace);

    if (M <= 16) {
        dim3 grid(N / 64, 1, split_k);
        if (split_k == 4) laya_w8a16_sk_kernel<16, 4><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else if (split_k == 2) laya_w8a16_sk_kernel<16, 2><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else laya_w8a16_sk_kernel<16, 1><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
    } else if (M <= 48) {
        dim3 grid(N / 64, 1, split_k);
        if (split_k == 4) laya_w8a16_sk_kernel<48, 4><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else if (split_k == 2) laya_w8a16_sk_kernel<48, 2><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else laya_w8a16_sk_kernel<48, 1><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
    } else {
        dim3 grid(N / 64, (M + 79) / 80, split_k);
        if (split_k == 4) laya_w8a16_sk_kernel<80, 4><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else if (split_k == 2) laya_w8a16_sk_kernel<80, 2><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
        else laya_w8a16_sk_kernel<80, 1><<<grid, 128, 0, stream>>>(a_p, b_p, s_p, c_p, ws_p, M, N, K);
    }
    if (split_k > 1) {
        int mn = M * N;
        int blocks = (mn / 2 + 255) / 256;
        if (split_k == 4) laya_w8a16_reduce_kernel<4><<<blocks, 256, 0, stream>>>(ws_p, c_p, mn);
        else if (split_k == 2) laya_w8a16_reduce_kernel<2><<<blocks, 256, 0, stream>>>(ws_p, c_p, mn);
    }
}
"""

_W8A16_LIB_LOCK = threading.Lock()
_W8A16_LIBS: dict[str, object] = {}


def _get_w8a16_cuda_lib(dev: torch.device):
    """Lazily compile & cache native WMMA Split-K W8A16 library when nvcc is present; None otherwise."""
    maj, min_ = torch.cuda.get_device_capability(dev)
    if maj < 7:
        return None
    arch = f"sm_{maj}{min_}"
    with _W8A16_LIB_LOCK:
        if arch in _W8A16_LIBS:
            return _W8A16_LIBS[arch]
        nvcc = shutil.which("nvcc")
        if nvcc is None and os.path.isfile("/usr/local/cuda/bin/nvcc"):
            nvcc = "/usr/local/cuda/bin/nvcc"
        if nvcc is None:
            _W8A16_LIBS[arch] = None
            return None
        cache_root = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "laya", "cuda")
        try:
            os.makedirs(cache_root, exist_ok=True)
            digest = hashlib.sha256((arch + "|" + _W8A16_CUDA_SRC).encode("utf-8")).hexdigest()[:16]
            so_path = os.path.join(cache_root, f"laya_w8a16_{arch}_{digest}.so")
            if not os.path.isfile(so_path):
                fd_cu, tmp_cu = tempfile.mkstemp(dir=cache_root, prefix=".w8a16_", suffix=".cu")
                fd_so, tmp_so = tempfile.mkstemp(dir=cache_root, prefix=".w8a16_", suffix=".so")
                os.close(fd_so)
                try:
                    with os.fdopen(fd_cu, "w") as f:
                        f.write(_W8A16_CUDA_SRC)
                    subprocess.check_call(
                        [nvcc, "-O3", f"-arch={arch}", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC", tmp_cu, "-o", tmp_so],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    os.replace(tmp_so, so_path)
                finally:
                    for p in (tmp_cu, tmp_so):
                        if os.path.exists(p):
                            try:
                                os.unlink(p)
                            except OSError:
                                pass
            lib = ctypes.CDLL(so_path)
            lib.laya_w8a16_dispatch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            _W8A16_LIBS[arch] = lib
            return lib
        except Exception:
            _W8A16_LIBS[arch] = None
            return None


def w8a16_linear(
    A: torch.Tensor,
    w_i8: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    scratch_16: torch.Tensor,
    cuda_lib=None,
) -> None:
    """Compute out [M, N] = A [M, K] @ (w_i8 [N, K] * scale [N])^T using Split-K WMMA for small M or dequant+cuBLAS."""
    M, K = A.shape
    N = w_i8.shape[0]
    if (
        cuda_lib is not None
        and A.dtype == torch.float16
        and M <= 80
        and (N % 64 == 0)
        and (K % 32 == 0)
    ):
        tiles_n = N // 64
        k_tiles = K // 32
        if M <= 16:
            split_k = 4 if tiles_n <= 16 else 2
        else:
            split_k = 4 if tiles_n <= 16 else 1
        while split_k > 1 and k_tiles < split_k:
            split_k //= 2
        while split_k > 1 and (scratch_16.numel() * scratch_16.element_size()) < (split_k * M * N * 4):
            split_k //= 2
        stream_ptr = torch.cuda.current_stream(A.device).cuda_stream
        cuda_lib.laya_w8a16_dispatch(
            A.data_ptr(), w_i8.data_ptr(), scale.data_ptr(), out.data_ptr(), scratch_16.data_ptr(),
            M, N, K, split_k, stream_ptr,
        )
        return
    w_tmp = scratch_16[: N * K].view(N, K)
    w_kn = dequant_w8_to_16(w_i8, scale, w_tmp)
    torch.mm(A, w_kn, out=out)
