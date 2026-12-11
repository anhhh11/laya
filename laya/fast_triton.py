"""High-performance CUDA backend for Laya: Fused Triton + CUTLASS SDPA + cuBLAS + Static CUDA Graphs.

    agent = laya.load("convaiinnovations/laya", backend="triton")

Key optimizations tailored for NVIDIA Turing (sm_75, RTX 2060) and Ampere+ GPUs:
1. Resident 16-bit (or optional W8A16 INT8) weights with offloading of unused FP32 eager modules
   to host RAM (~2-3x lower GPU VRAM, zero per-request FP32->FP16 weight-casting traffic).
2. FP32 residual stream + bandwidth-saturated (~98% DRAM roofline) fused Triton kernels for
   Embedding+LN, ResidualAdd(+Bias)+LN, RoPE on packed QKV, single-pass RoPE + chunked window
   scatter for L > 512, exact erf-GeGLU, and Bias+ReLU.
3. Zero-copy CUTLASS Memory-Efficient SDPA directly on packed QKV views (8-14x faster than generic
   Triton attention on Turing sm_75), using O(L) chunked sliding-window SDPA for L > 512 (scales
   to 8,192 tokens without quadratic mask memory) and cached GPU-built masks for L <= 512.
4. Turing sm_75 2x FP16-accumulation Tensor Core GEMMs (`allow_fp16_accumulation=True`, scoped
   strictly to dense projections while keeping attention, softmax, and residuals in FP32), plus
   optional `LAYA_QUANT=w8a16` Split-K WMMA / fast Triton INT8 dequantization.
5. Selective final Decision Head layer + fused post-head (`scorer`, softmax/entropy/top2, `act_head`,
   action softmax) captured INSIDE the CUDA Graph, with single-transfer pinned H2D/D2H (`forward_probs`).
6. Tensor-Core-aligned shape bucketing + Static CUDA Graphs sharing one unified per-GPU graph pool
   across all loaded models, saving ~1.1-1.4 GB VRAM per GPU while eliminating ~780+ launches/call.
"""
from collections import OrderedDict
from contextlib import contextmanager
import os
import sys
import threading

import numpy as np
import torch
import torch.nn.functional as F

from . import triton_kernels as TK

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_MAX_ROPE_LEN = 8192
_GRAPH_MAX_M = 16384  # Cap static graph capture size to avoid pinning huge scratchpads
_MAX_GRAPHS = 128
_CHUNK_WIN_THRESHOLD = 512
_CHUNK_WIN_BLOCK = 64
_ROW_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)

_FP16_ACCUM_LOCK = threading.Lock()
_FP16_ACCUM_DEPTH = 0
_FP16_ACCUM_SAVED = False
# PyTorch documents that only one CUDA graph capture may be active per process at once;
# graph replay runs fully in parallel across distinct GPUs without holding this lock.
_GRAPH_CAPTURE_LOCK = threading.Lock()

# Shared per-CUDA-device transient graph memory pools and replay locks so multiple preloaded
# models on the same GPU reuse one scratch pool (~1.1-1.4 GB VRAM saved/GPU) safely.
_DEVICE_META_LOCK = threading.Lock()
_DEVICE_GRAPH_POOLS: dict[int, object] = {}
_DEVICE_LOCKS: dict[int, threading.RLock] = {}
_DEVICE_STREAM_STATE: dict[int, dict] = {}


def _get_device_resources(dev: torch.device, use_graphs: bool):
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with _DEVICE_META_LOCK:
        lock = _DEVICE_LOCKS.get(dev_idx)
        if lock is None:
            lock = threading.RLock()
            _DEVICE_LOCKS[dev_idx] = lock
        state = _DEVICE_STREAM_STATE.get(dev_idx)
        if state is None:
            with torch.cuda.device(dev):
                ev = torch.cuda.Event(enable_timing=False)
            state = {"last_stream": None, "event": ev}
            _DEVICE_STREAM_STATE[dev_idx] = state
        pool = None
        if use_graphs:
            pool = _DEVICE_GRAPH_POOLS.get(dev_idx)
            if pool is None:
                with torch.cuda.device(dev):
                    pool = torch.cuda.graphs.graph_pool_handle()
                _DEVICE_GRAPH_POOLS[dev_idx] = pool
    return pool, lock, state


@contextmanager
def _fp16_accum_scope(enabled: bool):
    """Thread-safe refcounted scope for process-global cuBLAS FP16 accumulation on Turing."""
    global _FP16_ACCUM_DEPTH, _FP16_ACCUM_SAVED
    if not enabled:
        yield
        return
    with _FP16_ACCUM_LOCK:
        if _FP16_ACCUM_DEPTH == 0:
            _FP16_ACCUM_SAVED = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        _FP16_ACCUM_DEPTH += 1
    try:
        yield
    finally:
        with _FP16_ACCUM_LOCK:
            _FP16_ACCUM_DEPTH -= 1
            if _FP16_ACCUM_DEPTH == 0:
                torch.backends.cuda.matmul.allow_fp16_accumulation = _FP16_ACCUM_SAVED


def _bucket_rows_fine(n: int) -> int:
    """Coarsened low-waste row bucketing covering single, 3-question, and microbatch sizes."""
    n = max(1, int(n))
    for b in _ROW_BUCKETS:
        if n <= b:
            return b
    return ((n + 31) // 32) * 32


def _bucket_tokens_fine(n_tokens: int, max_len: int) -> int:
    """Tensor-Core-aligned token bucketing: 8-aligned <= 128, 32 <= 256, 64 <= 1024, 128 beyond."""
    n_tokens = max(1, int(n_tokens))
    if n_tokens <= 128:
        g = 8
    elif n_tokens <= 256:
        g = 32
    elif n_tokens <= 1024:
        g = 64
    else:
        g = 128
    return min(max_len, ((n_tokens + g - 1) // g) * g)


def _bucket_markers(k: int) -> int:
    """Bucket option marker count K so K_b + 1 is a power-of-2 selective width (8, 16, 32, ...)."""
    k = max(1, int(k))
    if k <= 7:
        return 7
    if k <= 15:
        return 15
    return (1 << k.bit_length()) - 1


def _bucket_sel(s: int) -> int:
    """Bucket selective query count S = K + 1 for the final decision head layer."""
    return _bucket_markers(max(1, int(s) - 1)) + 1


class FastTritonLaya:
    def __init__(
        self,
        model,
        max_len: int = 1024,
        use_graphs: bool = True,
        verbose: bool = False,
        dtype: torch.dtype = torch.float16,
        offload_eager: bool = True,
        fp16_accumulation=None,
        device=None,
        quant=None,
    ):
        if dtype not in _SUPPORTED_DTYPES:
            raise ValueError("FastTritonLaya supports torch.float16 and torch.bfloat16, got %s" % (dtype,))
        self.dtype = dt = dtype
        self.m = model
        enc = model.encoder
        cfg = enc.config
        dev = torch.device(device) if device is not None else next(model.parameters()).device
        if dev.type != "cuda":
            raise RuntimeError("FastTritonLaya requires a CUDA device, got %s" % (dev,))
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.dev = dev
        self.use_graphs = bool(use_graphs)
        self.verbose = bool(verbose)

        raw_q = (quant if quant is not None else os.environ.get("LAYA_QUANT", "")).strip().lower()
        if raw_q in ("", "auto", "fp16", "16", "none", "off"):
            self.quant = "fp16"
        elif raw_q in ("w8a16", "int8", "w8"):
            self.quant = "w8a16"
        else:
            raise ValueError("Unsupported LAYA_QUANT mode %r (expected auto, fp16, or w8a16)" % (raw_q,))

        # On Turing (sm_75, e.g. RTX 2060), GeForce FP16 Tensor Cores run at 2x throughput with
        # FP16 accumulation (52 vs 26 TFLOPS) while our attention, softmax, norms, and residual
        # stream remain strictly FP32. Auto-enable on sm < 8 with fp16 when PyTorch supports it;
        # LAYA_FP16_ACCUM=0|false|off opts out for strict FP32 accumulation.
        has_fp16_acc = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
        if fp16_accumulation is None:
            env_acc = os.environ.get("LAYA_FP16_ACCUM", "").strip().lower()
            if env_acc in ("0", "false", "no", "off"):
                self.fp16_accumulation = False
            elif env_acc in ("1", "true", "yes", "on"):
                self.fp16_accumulation = bool(has_fp16_acc and dt == torch.float16)
            else:
                try:
                    major = torch.cuda.get_device_capability(dev)[0]
                except Exception:
                    major = 8
                self.fp16_accumulation = bool(has_fp16_acc and dt == torch.float16 and major < 8)
        else:
            self.fp16_accumulation = bool(fp16_accumulation and has_fp16_acc and dt == torch.float16)

        self.H = cfg.num_attention_heads
        self.D = cfg.hidden_size
        self.Dh = self.D // self.H
        if self.Dh % 2 != 0 or self.Dh not in (32, 64, 128):
            raise ValueError("FastTritonLaya requires head_dim in (32, 64, 128), got %d" % self.Dh)
        self.H_head = max(1, self.D // 64)
        self.Dh_head = self.D // self.H_head
        if self.Dh_head not in (32, 64, 128):
            raise ValueError("FastTritonLaya requires head attention dim in (32, 64, 128), got %d" % self.Dh_head)
        self.F = cfg.intermediate_size
        self.eps = float(cfg.norm_eps)
        pos_limit = int(getattr(cfg, "max_position_embeddings", _MAX_ROPE_LEN) or _MAX_ROPE_LEN)
        self.max_len = max(int(max_len), min(pos_limit, _MAX_ROPE_LEN))

        head_layers = list(model.head.layers) if model.head is not None else []
        for lyr in head_layers:
            if not getattr(lyr, "norm_first", False):
                raise ValueError("FastTritonLaya requires norm_first=True decision head layers")
            if getattr(lyr, "activation", None) is not F.relu:
                raise ValueError("FastTritonLaya requires ReLU decision head layers")

        f32 = lambda t: t.detach().to(device=dev, dtype=torch.float32).contiguous()
        w16 = lambda t: t.detach().to(device=dev, dtype=dt).contiguous()
        use_w8 = self.quant == "w8a16"
        max_w8_nk = 0

        def q8(t: torch.Tensor):
            nonlocal max_w8_nk
            w_i8_cpu, w_s_cpu = TK.quantize_weight_per_channel(t.detach().cpu())
            # Ensure scratch holds both full [N, K] 16-bit dequant and 4-split [4, 80, N] float32 partials
            max_w8_nk = max(max_w8_nk, w_i8_cpu.numel(), 4 * 80 * int(w_i8_cpu.shape[0]) * 2)
            return (
                w_i8_cpu.to(device=dev, non_blocking=True),
                w_s_cpu.to(device=dev, dtype=torch.float32, non_blocking=True),
            )

        # --- Encoder weights
        self.emb_w = enc.embeddings.tok_embeddings.weight.detach().to(device=dev, dtype=torch.float16).contiguous()
        self.emb_ln = f32(enc.embeddings.norm.weight)
        win = getattr(cfg, "sliding_window", None) or (cfg.local_attention // 2)
        self.sliding_window = int(win)
        self.layers = []
        for i, lyr in enumerate(enc.layers):
            entry = {
                "attn_ln": None if i == 0 else f32(lyr.attn_norm.weight),
                "mlp_ln": f32(lyr.mlp_norm.weight),
                "window": int(win) if lyr.attention_type == "sliding_attention" else 0,
                "ltype": lyr.attention_type,
            }
            if use_w8:
                entry["wqkv_q"] = q8(lyr.attn.Wqkv.weight)
                entry["wo_q"] = q8(lyr.attn.Wo.weight)
                entry["wi_q"] = q8(lyr.mlp.Wi.weight)
                entry["wo2_q"] = q8(lyr.mlp.Wo.weight)
            else:
                entry["wqkv_t"] = w16(lyr.attn.Wqkv.weight).t()
                entry["wo_t"] = w16(lyr.attn.Wo.weight).t()
                entry["wi_t"] = w16(lyr.mlp.Wi.weight).t()
                entry["wo2_t"] = w16(lyr.mlp.Wo.weight).t()
            self.layers.append(entry)
        self.has_sliding = any(ly["window"] > 0 for ly in self.layers)
        self.final_ln = f32(enc.final_norm.weight)

        # --- Rotary tables (precomputed up to self.max_len, rounded through dt like HF ModernBERT)
        rot = enc.rotary_emb
        pos = torch.arange(self.max_len, device=dev, dtype=torch.float32)
        self.rope = {}
        for lt in set(cfg.layer_types):
            inv = getattr(rot, f"{lt}_inv_freq").detach().to(device=dev, dtype=torch.float32)
            scl = float(getattr(rot, f"{lt}_attention_scaling"))
            fr = torch.outer(pos, inv)
            cos_t = (fr.cos() * scl).to(dt).float().contiguous()
            sin_t = (fr.sin() * scl).to(dt).float().contiguous()
            self.rope[lt] = (cos_t, sin_t)

        # --- Decision head weights
        self.type_emb = w16(model.type_emb.weight)
        self.head = []
        for lyr in head_layers:
            sa = lyr.self_attn
            in_b = f32(sa.in_proj_bias)
            in_b_16 = w16(sa.in_proj_bias)
            h_entry = {
                "n1w": f32(lyr.norm1.weight),
                "n1b": f32(lyr.norm1.bias),
                "n2w": f32(lyr.norm2.weight),
                "n2b": f32(lyr.norm2.bias),
                "in_b": in_b,
                "in_b_16": in_b_16,
                "q_b": in_b[: self.D].contiguous(),
                "q_b_16": in_b_16[: self.D].contiguous(),
                "kv_b": in_b[self.D :].contiguous(),
                "kv_b_16": in_b_16[self.D :].contiguous(),
                "out_b": f32(sa.out_proj.bias),
                "l1b": f32(lyr.linear1.bias),
                "l2b": f32(lyr.linear2.bias),
            }
            if use_w8:
                in_q, in_s = q8(sa.in_proj_weight)
                h_entry["in_q"] = (in_q, in_s)
                h_entry["q_q"] = (in_q[: self.D], in_s[: self.D])
                h_entry["kv_q"] = (in_q[self.D :], in_s[self.D :])
                h_entry["out_q"] = q8(sa.out_proj.weight)
                h_entry["l1_q"] = q8(lyr.linear1.weight)
                h_entry["l2_q"] = q8(lyr.linear2.weight)
            else:
                in_w_t = w16(sa.in_proj_weight).t()
                h_entry["in_w_t"] = in_w_t
                h_entry["q_w_t"] = in_w_t[:, : self.D]
                h_entry["kv_w_t"] = in_w_t[:, self.D :]
                h_entry["out_w_t"] = w16(sa.out_proj.weight).t()
                h_entry["l1w_t"] = w16(lyr.linear1.weight).t()
                h_entry["l2w_t"] = w16(lyr.linear2.weight).t()
            self.head.append(h_entry)

        # --- Scorer & Action Head weights (kept in FP16/BF16 + FP32 for zero calibration drift)
        sc_ln, sc_l1, sc_l2 = model.scorer[0], model.scorer[1], model.scorer[3]
        self.scorer_ln_w = f32(sc_ln.weight)
        self.scorer_ln_b = f32(sc_ln.bias)
        self.scorer_ln_eps = float(sc_ln.eps)
        self.scorer_w1_t = w16(sc_l1.weight).t()
        self.scorer_b1 = f32(sc_l1.bias)
        self.scorer_w2 = f32(sc_l2.weight).view(-1)
        self.scorer_b2 = f32(sc_l2.bias).view(-1)

        ah_l1, ah_l2 = model.act_head[0], model.act_head[2]
        self.act_h_dim = int(ah_l1.out_features)
        self.n_act = int(ah_l2.out_features)
        self.act_in_pad = ((self.D + 4 + 31) // 32) * 32
        act_w1_pad = torch.zeros((self.act_h_dim, self.act_in_pad), device=dev, dtype=dt)
        act_w1_pad[:, : self.D + 4] = w16(ah_l1.weight)
        self.act_w1_t = act_w1_pad.t()
        self.act_b1 = f32(ah_l1.bias)
        self.act_w2 = f32(ah_l2.weight)
        self.act_b2 = f32(ah_l2.bias)

        self._w_scratch = torch.empty((max_w8_nk,), device=dev, dtype=dt) if use_w8 and max_w8_nk > 0 else None
        self._w8_cuda_lib = TK._get_w8a16_cuda_lib(dev) if (use_w8 and dt == torch.float16) else None

        # Offload unused FP32 encoder/head/type_emb/scorer/act_head modules to host RAM.
        self._offloaded = False
        if offload_eager:
            try:
                model.encoder.to("cpu")
                if model.head is not None:
                    model.head.to("cpu")
                model.type_emb.to("cpu")
                model.scorer.to("cpu")
                model.act_head.to("cpu")
                self._offloaded = True
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
            except Exception:
                self._offloaded = False

        self._graph_pool, self._forward_lock, self._dev_state = _get_device_resources(dev, self.use_graphs)
        self.graphs: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._pin_in: torch.Tensor = None
        self._pin_out: torch.Tensor = None

    def close(self) -> None:
        """Release CUDA graphs and fast weight copies; restore offloaded eager modules."""
        with self._forward_lock:
            self.graphs.clear()
            self._graph_pool = None
            self._pin_in = None
            self._pin_out = None
            self._w_scratch = None
            if self._offloaded:
                try:
                    self.m.encoder.to(self.dev)
                    if self.m.head is not None:
                        self.m.head.to(self.dev)
                    self.m.type_emb.to(self.dev)
                    self.m.scorer.to(self.dev)
                    self.m.act_head.to(self.dev)
                except Exception:
                    pass
                self._offloaded = False
            self.layers = []
            self.head = []
            self.emb_w = None
            self.rope = {}
            if torch.cuda.is_available():
                with torch.cuda.device(self.dev):
                    torch.cuda.empty_cache()

    def _get_pin_in(self, min_i32: int) -> torch.Tensor:
        if self._pin_in is None or self._pin_in.numel() < min_i32:
            cap = max(min_i32, 4096)
            self._pin_in = torch.zeros((cap,), dtype=torch.int32, pin_memory=True)
        return self._pin_in

    def _get_pin_out(self, min_f32: int) -> torch.Tensor:
        if self._pin_out is None or self._pin_out.numel() < min_f32:
            cap = max(min_f32, 2048)
            self._pin_out = torch.empty((cap,), dtype=torch.float32, pin_memory=True)
        return self._pin_out

    # ------------------------------------------------------------------ Linear & Attention helpers
    def _lin(self, A: torch.Tensor, entry: dict, key_base: str, out: torch.Tensor) -> None:
        if self.quant == "w8a16":
            w_i8, w_s = entry[f"{key_base}_q"]
            TK.w8a16_linear(A, w_i8, w_s, out, self._w_scratch, self._w8_cuda_lib)
        else:
            torch.mm(A, entry[f"{key_base}_t"], out=out)

    def _lin_bias(self, A: torch.Tensor, h: dict, key_base: str, bias_key: str, out: torch.Tensor) -> None:
        if self.quant == "w8a16":
            w_i8, w_s = h[f"{key_base}_q"]
            TK.w8a16_linear(A, w_i8, w_s, out, self._w_scratch, self._w8_cuda_lib)
            TK.fused_bias_act_inplace(out, h[bias_key], relu=False)
        else:
            torch.addmm(h[f"{bias_key}_16"], A, h[f"{key_base}_w_t"], out=out)

    @staticmethod
    def _sdpa_full(qkv: torch.Tensor, full_mask: torch.Tensor, B: int, L: int, H: int, Dh: int) -> torch.Tensor:
        q, k, v = qkv.view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=full_mask).transpose(1, 2).contiguous().view(B * L, H * Dh)

    @staticmethod
    def _sdpa_win_4d(qkv: torch.Tensor, win_mask: torch.Tensor, B: int, L: int, H: int, Dh: int) -> torch.Tensor:
        q, k, v = qkv.view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask).transpose(1, 2).contiguous().view(B * L, H * Dh)

    @staticmethod
    def _sdpa_win_chunked(
        qkv: torch.Tensor,
        chunk_mask: torch.Tensor,
        B: int,
        L: int,
        H: int,
        Dh: int,
        radius: int,
        block: int = _CHUNK_WIN_BLOCK,
    ) -> torch.Tensor:
        """Fallback chunked sliding-window CUTLASS SDPA when L > 512 is not a multiple of block."""
        q, k, v = qkv.view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        chunks = (L + block - 1) // block
        tail = chunks * block - L
        width = block + 2 * radius
        if tail:
            q_pad = F.pad(q, (0, 0, 0, tail))
            k_pad = F.pad(k, (0, 0, radius, radius + tail))
            v_pad = F.pad(v, (0, 0, radius, radius + tail))
        else:
            q_pad = q
            k_pad = F.pad(k, (0, 0, radius, radius))
            v_pad = F.pad(v, (0, 0, radius, radius))
        qc = q_pad.reshape(B, H, chunks, block, Dh).permute(0, 2, 1, 3, 4).reshape(B * chunks, H, block, Dh)
        kc = k_pad.unfold(2, width, block).permute(0, 2, 1, 4, 3).reshape(B * chunks, H, width, Dh)
        vc = v_pad.unfold(2, width, block).permute(0, 2, 1, 4, 3).reshape(B * chunks, H, width, Dh)
        out = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=chunk_mask)
        out = out.reshape(B, chunks, H, block, Dh).permute(0, 1, 3, 2, 4).reshape(B, chunks * block, H * Dh)
        if tail:
            out = out[:, :L, :].contiguous()
        return out.reshape(B * L, H * Dh)

    # ------------------------------------------------------------------ Encoder + Head + Post-Head Forward
    def _encode_body(
        self,
        ids: torch.Tensor,
        lens: torch.Tensor,
        qtype: torch.Tensor,
        sel_pos: torch.Tensor,
        mmask_i8: torch.Tensor,
        use_selective: bool,
        K_b: int,
        logits_out: torch.Tensor,
        act_logits_out: torch.Tensor,
        comb_out: torch.Tensor,
    ) -> None:
        B, L = ids.shape
        M, D, F_dim = B * L, self.D, self.F
        dev, dt = self.dev, self.dtype

        # Build reusable SDPA masks ONCE on GPU (inside CUDA graph, ~6 us)
        full_mask = torch.empty((B, 1, 1, L), device=dev, dtype=dt)
        TK.build_full_sdpa_mask(lens, full_mask)

        use_chunked_win = self.has_sliding and (L > _CHUNK_WIN_THRESHOLD)
        fast_chunked_win = use_chunked_win and (L % _CHUNK_WIN_BLOCK == 0)
        win_mask = None
        qc_buf = kc_buf = vc_buf = None
        chunks = 0
        if self.has_sliding:
            if use_chunked_win:
                chunks = (L + _CHUNK_WIN_BLOCK - 1) // _CHUNK_WIN_BLOCK
                width = _CHUNK_WIN_BLOCK + 2 * self.sliding_window
                win_mask = torch.empty((B * chunks, 1, _CHUNK_WIN_BLOCK, width), device=dev, dtype=dt)
                TK.build_chunked_win_sdpa_mask(lens, win_mask, B, L, _CHUNK_WIN_BLOCK, self.sliding_window)
                if fast_chunked_win:
                    qc_buf = torch.empty((B * chunks, _CHUNK_WIN_BLOCK, self.H, self.Dh), device=dev, dtype=dt)
                    kc_buf = torch.zeros((B * chunks, width, self.H, self.Dh), device=dev, dtype=dt)
                    vc_buf = torch.zeros((B * chunks, width, self.H, self.Dh), device=dev, dtype=dt)
            else:
                win_mask = torch.empty((B, 1, L, L), device=dev, dtype=dt)
                TK.build_win_sdpa_mask_4d(lens, win_mask, self.sliding_window)

        X = torch.empty((M, D), device=dev, dtype=torch.float32)
        Y = torch.empty((M, D), device=dev, dtype=dt)
        qkv = torch.empty((M, 3 * D), device=dev, dtype=dt)
        Wi_out = torch.empty((M, 2 * F_dim), device=dev, dtype=dt)
        G = torch.empty((M, F_dim), device=dev, dtype=dt)

        # Scope allow_fp16_accumulation strictly to this forward (captured into CUDA graph cuBLAS calls)
        with _fp16_accum_scope(self.fp16_accumulation):
            TK.fused_emb_ln(ids, self.emb_w, self.emb_ln, X, Y, self.eps)

            nl = len(self.layers)
            for i, ly in enumerate(self.layers):
                self._lin(Y, ly, "wqkv", qkv)
                cos_t, sin_t = self.rope[ly["ltype"]]
                if ly["window"] > 0:
                    if fast_chunked_win:
                        TK.fused_rope_and_pack_chunk_qkv(
                            qkv, cos_t, sin_t, qc_buf, kc_buf, vc_buf,
                            B, L, chunks, self.H, self.Dh, _CHUNK_WIN_BLOCK, ly["window"],
                        )
                        O = F.scaled_dot_product_attention(
                            qc_buf.transpose(1, 2), kc_buf.transpose(1, 2), vc_buf.transpose(1, 2),
                            attn_mask=win_mask,
                        ).transpose(1, 2).contiguous().view(M, D)
                    elif use_chunked_win:
                        TK.fused_rope_qkv(qkv, cos_t, sin_t, L, self.H, self.Dh)
                        O = self._sdpa_win_chunked(qkv, win_mask, B, L, self.H, self.Dh, ly["window"])
                    else:
                        TK.fused_rope_qkv(qkv, cos_t, sin_t, L, self.H, self.Dh)
                        O = self._sdpa_win_4d(qkv, win_mask, B, L, self.H, self.Dh)
                else:
                    TK.fused_rope_qkv(qkv, cos_t, sin_t, L, self.H, self.Dh)
                    O = self._sdpa_full(qkv, full_mask, B, L, self.H, self.Dh)
                self._lin(O, ly, "wo", Y)
                TK.fused_add_ln(X, Y, ly["mlp_ln"], None, Y, self.eps, residual=True, bias=False)
                self._lin(Y, ly, "wi", Wi_out)
                TK.fused_geglu(Wi_out, G, F_dim)
                self._lin(G, ly, "wo2", Y)
                nxt_ln = self.layers[i + 1]["attn_ln"] if i + 1 < nl else self.final_ln
                TK.fused_add_ln(X, Y, nxt_ln, None, Y, self.eps, residual=True, bias=False)

            del Wi_out, G, win_mask, qc_buf, kc_buf, vc_buf

            n_head = len(self.head)
            if n_head == 0:
                H_full = (Y.view(B, L, D).float() + self.type_emb.index_select(0, qtype.long()).float()[:, None, :]).contiguous()
                pooled = H_full[:, 0, :]
                mk = torch.empty((B, K_b, D), device=dev, dtype=torch.float32)
                TK.fused_gather_xy(H_full.view(M, D), None, sel_pos[:, 1 : 1 + K_b], mk.view(B * K_b, D), None, B, L, K_b)
            else:
                h0 = self.head[0]
                TK.fused_type_emb_ln(Y, self.type_emb, qtype, h0["n1w"], h0["n1b"], X, Y, L, eps=1e-5)

                full_count = n_head - 1 if use_selective else n_head
                if full_count > 0:
                    F1 = torch.empty((M, 4 * D), device=dev, dtype=dt)
                    for j in range(full_count):
                        h = self.head[j]
                        self._lin_bias(Y, h, "in", "in_b", qkv)
                        O = self._sdpa_full(qkv, full_mask, B, L, self.H_head, self.Dh_head)
                        if self.quant == "w8a16":
                            self._lin(O, h, "out", Y)
                        else:
                            torch.mm(O, h["out_w_t"], out=Y)
                        TK.fused_add_ln(X, Y, h["n2w"], h["n2b"], Y, eps=1e-5, residual=True, bias=True, res_bias=h["out_b"])
                        if self.quant == "w8a16":
                            self._lin(Y, h, "l1", F1)
                        else:
                            torch.mm(Y, h["l1w_t"], out=F1)
                        TK.fused_bias_act_inplace(F1, h["l1b"], relu=True)
                        if self.quant == "w8a16":
                            self._lin(F1, h, "l2", Y)
                        else:
                            torch.mm(F1, h["l2w_t"], out=Y)
                        if j + 1 < n_head:
                            nxt = self.head[j + 1]
                            TK.fused_add_ln(X, Y, nxt["n1w"], nxt["n1b"], Y, eps=1e-5, residual=True, bias=True, res_bias=h["l2b"])
                        else:
                            TK.fused_residual_add_fp32(X, Y, bias=h["l2b"])
                    del F1

                if not use_selective:
                    h_full = X.view(B, L, D)
                    pooled = h_full[:, 0, :]
                    mk = torch.empty((B, K_b, D), device=dev, dtype=torch.float32)
                    TK.fused_gather_xy(X, None, sel_pos[:, 1 : 1 + K_b], mk.view(B * K_b, D), None, B, L, K_b)
                else:
                    # --- Selective final Decision Head layer: ONLY [CLS] + option markers (exact math!)
                    h_last = self.head[-1]
                    S = sel_pos.shape[1]
                    MS = B * S

                    kv = qkv.view(-1)[: M * 2 * D].view(M, 2 * D)
                    self._lin_bias(Y, h_last, "kv", "kv_b", kv)

                    X_sel = torch.empty((MS, D), device=dev, dtype=torch.float32)
                    Y_sel = torch.empty((MS, D), device=dev, dtype=dt)
                    TK.fused_gather_xy(X, Y, sel_pos, X_sel, Y_sel, B, L, S)

                    Q_sel = torch.empty((MS, D), device=dev, dtype=dt)
                    F1_sel = torch.empty((MS, 4 * D), device=dev, dtype=dt)

                    self._lin_bias(Y_sel, h_last, "q", "q_b", Q_sel)

                    q_v = Q_sel.view(B, S, self.H_head, self.Dh_head).transpose(1, 2)
                    k_v, v_v = kv.view(B, L, 2, self.H_head, self.Dh_head).permute(2, 0, 3, 1, 4).unbind(0)
                    O_sel = F.scaled_dot_product_attention(q_v, k_v, v_v, attn_mask=full_mask).transpose(1, 2).contiguous().view(MS, D)

                    if self.quant == "w8a16":
                        self._lin(O_sel, h_last, "out", Y_sel)
                    else:
                        torch.mm(O_sel, h_last["out_w_t"], out=Y_sel)
                    TK.fused_add_ln(
                        X_sel, Y_sel, h_last["n2w"], h_last["n2b"], Y_sel,
                        eps=1e-5, residual=True, bias=True, res_bias=h_last["out_b"],
                    )
                    if self.quant == "w8a16":
                        self._lin(Y_sel, h_last, "l1", F1_sel)
                    else:
                        torch.mm(Y_sel, h_last["l1w_t"], out=F1_sel)
                    TK.fused_bias_act_inplace(F1_sel, h_last["l1b"], relu=True)
                    if self.quant == "w8a16":
                        self._lin(F1_sel, h_last, "l2", Y_sel)
                    else:
                        torch.mm(F1_sel, h_last["l2w_t"], out=Y_sel)
                    TK.fused_residual_add_fp32(X_sel, Y_sel, bias=h_last["l2b"])

                    h_sel = X_sel.view(B, S, D)
                    pooled = h_sel[:, 0, :]
                    mk = h_sel[:, 1 : 1 + K_b, :]

            # --- Fused Post-Head (scorer + mask + softmax/entropy/top2 + act_head + act_softmax)
            mk_16_buf = torch.empty((B * K_b, D), device=dev, dtype=dt)
            sc_h_buf = torch.empty((B * K_b, D), device=dev, dtype=dt)
            act_in_buf = torch.zeros((B, self.act_in_pad), device=dev, dtype=dt)
            act_h_buf = torch.empty((B, self.act_h_dim), device=dev, dtype=dt)
            TK.fused_post_head(
                pooled, mk, mmask_i8,
                self.scorer_ln_w, self.scorer_ln_b, self.scorer_ln_eps,
                lambda a, o: torch.mm(a, self.scorer_w1_t, out=o),
                self.scorer_b1, self.scorer_w2, self.scorer_b2,
                lambda a, o: torch.mm(a, self.act_w1_t, out=o),
                self.act_b1, self.act_w2, self.act_b2,
                mk_16_buf, sc_h_buf, act_in_buf, act_h_buf,
                logits_out, act_logits_out, comb_out,
            )

    def _alloc_io_buffers(self, B: int, L: int, K_b: int):
        dev = self.dev
        S_buf = K_b + 1
        mm_i32 = (B * K_b + 3) // 4
        total_i32 = B * L + 2 * B + B * S_buf + mm_i32
        s_flat_in = torch.zeros((total_i32,), dtype=torch.int32, device=dev)
        o1 = B * L
        s_ids = s_flat_in[0:o1].view(B, L)
        s_lens = s_flat_in[o1 : o1 + B]
        s_qt = s_flat_in[o1 + B : o1 + 2 * B]
        o2 = o1 + 2 * B + B * S_buf
        s_sel = s_flat_in[o1 + 2 * B : o2].view(B, S_buf)
        s_mmask_i8 = s_flat_in[o2:].view(torch.int8)[: B * K_b].view(B, K_b)
        s_lens.fill_(L)
        s_mmask_i8.fill_(1)
        s_logits = torch.empty((B, K_b), dtype=torch.float32, device=dev)
        s_act_logits = torch.empty((B, self.n_act), dtype=torch.float32, device=dev)
        s_comb = torch.empty((B, K_b + self.n_act), dtype=torch.float32, device=dev)
        return s_flat_in, s_ids, s_lens, s_qt, s_sel, s_mmask_i8, s_logits, s_act_logits, s_comb

    def _get_or_capture_graph(self, B: int, L: int, K_b: int, use_sel: bool):
        key = (B, L, K_b, use_sel)
        entry = self.graphs.get(key)
        if entry is not None:
            self.graphs.move_to_end(key)
            return entry

        while len(self.graphs) >= _MAX_GRAPHS:
            self.graphs.popitem(last=False)

        dev = self.dev
        (
            s_flat_in, s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
            s_logits, s_act_logits, s_comb,
        ) = self._alloc_io_buffers(B, L, K_b)

        with _GRAPH_CAPTURE_LOCK:
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._encode_body(
                        s_ids, s_lens, s_qt, s_sel, s_mmask_i8, use_sel, K_b,
                        s_logits, s_act_logits, s_comb,
                    )
            torch.cuda.current_stream(dev).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            # Always pass an explicit per-device stream + thread_local capture mode:
            # - default_capture_stream is a class singleton bound to whichever GPU captured first;
            # - capture_error_mode="global" (default) blocks CUDA ops on sibling GPU threads!
            with torch.cuda.graph(
                graph, pool=self._graph_pool, stream=stream, capture_error_mode="thread_local"
            ):
                self._encode_body(
                    s_ids, s_lens, s_qt, s_sel, s_mmask_i8, use_sel, K_b,
                    s_logits, s_act_logits, s_comb,
                )

        entry = (graph, s_flat_in, s_ids, s_lens, s_qt, s_sel, s_mmask_i8, s_logits, s_act_logits, s_comb)
        self.graphs[key] = entry
        if self.verbose:
            print(
                f"[fast_triton] captured CUDA graph for shape (B={B}, L={L}, K_b={K_b}, sel={use_sel})",
                file=sys.stderr,
            )
        return entry

    def _pack_cpu_to_pinned(
        self, input_ids, attention_mask, marker_pos, marker_mask, qtype, lens, B: int, L: int, K_b: int
    ) -> torch.Tensor:
        N, L0 = input_ids.shape
        K = marker_pos.shape[1]
        S_buf = K_b + 1
        mm_i32 = (B * K_b + 3) // 4
        total_i32 = B * L + 2 * B + B * S_buf + mm_i32
        pin_t = self._get_pin_in(total_i32)[:total_i32]
        pin_np = pin_t.numpy()

        o1 = B * L
        p_ids = pin_np[0:o1].reshape(B, L)
        ids_np = input_ids.detach().numpy() if torch.is_tensor(input_ids) else np.asarray(input_ids)
        p_ids[:N, :L0] = ids_np
        if L0 < L:
            p_ids[:N, L0:] = 0
        if N < B:
            p_ids[N:, :] = 0

        p_lens = pin_np[o1 : o1 + B]
        if lens is not None:
            lens_np = lens.detach().numpy() if torch.is_tensor(lens) else np.asarray(lens)
            p_lens[:N] = lens_np
        else:
            att_np = attention_mask.detach().numpy() if torch.is_tensor(attention_mask) else np.asarray(attention_mask)
            p_lens[:N] = att_np.sum(axis=1)
        if N < B:
            p_lens[N:] = 0

        p_qt = pin_np[o1 + B : o1 + 2 * B]
        qt_np = qtype.detach().numpy() if torch.is_tensor(qtype) else np.asarray(qtype)
        p_qt[:N] = qt_np
        if N < B:
            p_qt[N:] = 0

        o2 = o1 + 2 * B + B * S_buf
        p_sel = pin_np[o1 + 2 * B : o2].reshape(B, S_buf)
        p_sel.fill(0)
        if K > 0:
            mpos_np = marker_pos.detach().numpy() if torch.is_tensor(marker_pos) else np.asarray(marker_pos)
            p_sel[:N, 1 : 1 + K] = mpos_np
            np.maximum(p_sel[:N, 1 : 1 + K], 0, out=p_sel[:N, 1 : 1 + K])

        p_mm = pin_np[o2:].view(np.int8)[: B * K_b].reshape(B, K_b)
        if K > 0:
            mm_np = marker_mask.detach().numpy() if torch.is_tensor(marker_mask) else np.asarray(marker_mask)
            p_mm[:N, :K] = np.where(mm_np != 0, np.int8(1), np.int8(0))
        if K < K_b:
            p_mm[:N, K:] = -1
        if N < B:
            p_mm[N:, 0] = 0
            if K_b > 1:
                p_mm[N:, 1:] = -1
        return pin_t

    def _run_core(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=None):
        dev = self.dev
        N, L0 = input_ids.shape
        K = marker_pos.shape[1]
        if L0 > self.max_len:
            raise ValueError(
                "the triton backend was built for max_len=%d; this request needs %d tokens"
                % (self.max_len, L0)
            )
        B = _bucket_rows_fine(N)
        L = _bucket_tokens_fine(L0, self.max_len)
        K_b = _bucket_markers(K)
        S_cand = K_b + 1
        use_sel = (len(self.head) > 0) and (S_cand < L)

        cur_stream = torch.cuda.current_stream(dev)
        last_stream = self._dev_state["last_stream"]
        if last_stream is not None and last_stream != cur_stream:
            cur_stream.wait_event(self._dev_state["event"])

        is_cpu_in = torch.is_tensor(input_ids) and not input_ids.is_cuda
        can_graph = self.use_graphs and (B * L <= _GRAPH_MAX_M)

        if can_graph:
            (
                graph, s_flat_in, s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
                s_logits, s_act_logits, s_comb,
            ) = self._get_or_capture_graph(B, L, K_b, use_sel)
            if is_cpu_in:
                pin_in = self._pack_cpu_to_pinned(
                    input_ids, attention_mask, marker_pos, marker_mask, qtype, lens, B, L, K_b
                )
                s_flat_in.copy_(pin_in, non_blocking=True)
            else:
                if lens is not None and not lens.is_cuda:
                    lens = lens.to(device=dev, dtype=torch.int32)
                TK.pack_cuda_graph_inputs(
                    input_ids, attention_mask, qtype, marker_pos, marker_mask, lens,
                    s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
                )
            graph.replay()
        else:
            (
                s_flat_in, s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
                s_logits, s_act_logits, s_comb,
            ) = self._alloc_io_buffers(B, L, K_b)
            if is_cpu_in:
                pin_in = self._pack_cpu_to_pinned(
                    input_ids, attention_mask, marker_pos, marker_mask, qtype, lens, B, L, K_b
                )
                s_flat_in.copy_(pin_in, non_blocking=True)
            else:
                if lens is not None and not lens.is_cuda:
                    lens = lens.to(device=dev, dtype=torch.int32)
                TK.pack_cuda_graph_inputs(
                    input_ids, attention_mask, qtype, marker_pos, marker_mask, lens,
                    s_ids, s_lens, s_qt, s_sel, s_mmask_i8,
                )
            self._encode_body(
                s_ids, s_lens, s_qt, s_sel, s_mmask_i8, use_sel, K_b,
                s_logits, s_act_logits, s_comb,
            )

        return N, K, K_b, cur_stream, s_logits, s_act_logits, s_comb

    # ------------------------------------------------------------------ DecisionModel.forward & forward_probs
    @torch.no_grad()
    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder=False):
        if input_ids.shape[0] == 0:
            K = marker_pos.shape[1]
            return (
                torch.empty((0, K), dtype=torch.float32, device=self.dev),
                torch.empty((0, self.n_act), dtype=torch.float32, device=self.dev),
            )
        with self._forward_lock, torch.cuda.device(self.dev):
            N, K, _, cur_stream, s_logits, s_act_logits, _ = self._run_core(
                input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=None
            )
            out = (s_logits[:N, :K].clone(), s_act_logits[:N].clone())
            self._dev_state["event"].record(cur_stream)
            self._dev_state["last_stream"] = cur_stream
            return out

    @torch.no_grad()
    def forward_probs(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=None):
        """End-to-end pinned H2D + CUDA Graph + single pinned D2H returning CPU float32 (logits, act_probs)."""
        if input_ids.shape[0] == 0:
            K = marker_pos.shape[1]
            return torch.empty((0, K), dtype=torch.float32), torch.empty((0, self.n_act), dtype=torch.float32)
        with self._forward_lock, torch.cuda.device(self.dev):
            N, K, K_b, cur_stream, _, _, s_comb = self._run_core(
                input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=lens
            )
            W_out = K_b + self.n_act
            pin_out_2d = self._get_pin_out(N * W_out)[: N * W_out].view(N, W_out)
            pin_out_2d.copy_(s_comb[:N], non_blocking=True)
            cur_stream.synchronize()
            self._dev_state["last_stream"] = None
            out_np = pin_out_2d.numpy()
            logits_cpu = torch.from_numpy(out_np[:, :K].copy())
            act_probs_cpu = torch.from_numpy(out_np[:, K_b : K_b + self.n_act].copy())
            return logits_cpu, act_probs_cpu
