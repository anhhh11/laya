"""Per-operator CUDA-event micro-profiler & Turing sm_75 optimization probe for FastTritonLaya."""
import os
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import laya
from laya import triton_kernels as TK
from laya.common import QTYPES, build_sequence, collate_items


def time_cuda(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/opt/laya/models"
    sub = sys.argv[2] if len(sys.argv) > 2 else None
    agent = laya.load(ckpt, subfolder=sub, device="cuda")

    Q = {
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {"billing": "invoices", "technical": "bugs", "sales": "pricing", "shipping": "delivery"},
        },
        "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "med", "high"]},
        "churn": {"type": "noul", "instructions": "Does the user threaten to cancel?"},
    }
    short = {"subject": "Duplicate charge", "body": "We were billed twice for March. Please refund or we cancel."}
    long_ = {"subject": "Outage", "body": "Since yesterday nobody can log in, dashboard returns 502 errors. " * 40}

    def mk(st, q):
        items = []
        for qid in q:
            qq = agent._to_internal(q[qid])
            seq, m = build_sequence(agent.tok, st, qq, agent.cfg["max_len"], agent.cfg["head_max_len"])
            items.append({"ids": seq, "markers": m, "qtype": QTYPES[qq["t"]]})
        b = collate_items([items], agent.tok.pad_token_id)
        return {k: v.to(agent.device) for k, v in b.items() if torch.is_tensor(v)}

    cases = [
        ("short_x3", mk(short, Q)),
        ("long_x3", mk(long_, Q)),
        ("long_x15", mk(long_, {f"{k}{i}": v for i in range(5) for k, v in Q.items()})),
    ]

    # FP32 references
    refs = {}
    for name, b in cases:
        with torch.no_grad():
            l32, _ = agent.model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"])
            refs[name] = torch.softmax(l32.float(), -1).cpu()

    agent.set_backend("triton", strict=True)
    ft = agent.backend_object.fast

    print("\n=== 1. Component Breakdown (28/22 encoder layers + head) ===")
    for name, b in cases:
        B, L = b["input_ids"].shape
        M, D, F_dim = B * L, ft.D, ft.F
        dev, dt = ft.dev, ft.dtype
        X = torch.randn((M, D), device=dev, dtype=torch.float32)
        Y = torch.randn((M, D), device=dev, dtype=dt)
        qkv = torch.randn((M, 3 * D), device=dev, dtype=dt)
        O = torch.empty((M, D), device=dev, dtype=dt)
        Wi = torch.empty((M, 2 * F_dim), device=dev, dtype=dt)
        G = torch.empty((M, F_dim), device=dev, dtype=dt)
        lens = b["attention_mask"].sum(1, dtype=torch.int32)
        ly_full = ft.layers[0]
        ly_win = ft.layers[1]
        cos_f, sin_f = ft.rope[ly_full["ltype"]]
        n_full = sum(1 for x in ft.layers if x["window"] == 0)
        n_win = sum(1 for x in ft.layers if x["window"] > 0)
        nl = len(ft.layers)

        for allow_fp16_acc in (False, True):
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = allow_fp16_acc
            t_qkv = time_cuda(lambda: torch.mm(Y, ly_full["wqkv_t"], out=qkv)) * nl
            t_wo = time_cuda(lambda: torch.mm(O, ly_full["wo_t"], out=Y)) * nl
            t_wi = time_cuda(lambda: torch.mm(Y, ly_full["wi_t"], out=Wi)) * nl
            t_wo2 = time_cuda(lambda: torch.mm(G, ly_full["wo2_t"], out=Y)) * nl
            t_gemm = t_qkv + t_wo + t_wi + t_wo2
            if not allow_fp16_acc:
                t_rope = time_cuda(lambda: TK.fused_rope_qkv(qkv, cos_f, sin_f, L, ft.H, ft.Dh)) * nl
                t_attn_f = time_cuda(lambda: TK.flash_attn_qkv(qkv, lens, O, B, L, ft.H, ft.Dh, window=0)) * n_full
                t_attn_w = time_cuda(lambda: TK.flash_attn_qkv(qkv, lens, O, B, L, ft.H, ft.Dh, window=ly_win["window"])) * n_win
                t_ln = time_cuda(lambda: TK.fused_add_ln(X, Y, ly_full["mlp_ln"], None, Y, ft.eps, True, False)) * (2 * nl)
                t_geglu = time_cuda(lambda: TK.fused_geglu(Wi, G, F_dim)) * nl

                # Compare PyTorch SDPA (full attention only) vs our Triton full attention
                qkv_v = qkv.view(B, L, 3, ft.H, ft.Dh)
                q_sdpa = qkv_v[:, :, 0].transpose(1, 2).contiguous()
                k_sdpa = qkv_v[:, :, 1].transpose(1, 2).contiguous()
                v_sdpa = qkv_v[:, :, 2].transpose(1, 2).contiguous()
                t_sdpa_f = time_cuda(lambda: F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa)) * n_full
                print(
                    f"\n[{name} exact B={B} L={L} M={M}] (fp16_acc=False):\n"
                    f"  GEMMs total : {t_gemm:6.2f} ms (qkv={t_qkv:.2f} wo={t_wo:.2f} wi={t_wi:.2f} wo2={t_wo2:.2f})\n"
                    f"  Triton Attn : {t_attn_f + t_attn_w:6.2f} ms (full x{n_full}={t_attn_f:.2f}, win x{n_win}={t_attn_w:.2f}) | SDPA full x{n_full}={t_sdpa_f:.2f}ms\n"
                    f"  RoPE        : {t_rope:6.2f} ms\n"
                    f"  Add+LN x{2*nl}  : {t_ln:6.2f} ms\n"
                    f"  GeGLU x{nl}   : {t_geglu:6.2f} ms\n"
                    f"  Sum         : {t_gemm + t_attn_f + t_attn_w + t_rope + t_ln + t_geglu:6.2f} ms"
                )
            else:
                print(
                    f"  [fp16_acc=True] GEMMs total: {t_gemm:6.2f} ms "
                    f"(qkv={t_qkv:.2f} wo={t_wo:.2f} wi={t_wi:.2f} wo2={t_wo2:.2f})"
                )

    print("\n=== 2. End-to-End Parity & Speed with allow_fp16_accumulation=True ===")
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        for flag in (False, True):
            torch.backends.cuda.matmul.allow_fp16_accumulation = flag
            ft.graphs.clear()
            print(f"\n  allow_fp16_accumulation={flag}:")
            for name, b in cases:
                with torch.no_grad():
                    out, act = agent.model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"])
                    p = torch.softmax(out.float(), -1).cpu()
                    dp = (p - refs[name]).abs().max().item()
                    agree = (p.argmax(-1) == refs[name].argmax(-1)).float().mean().item()
                    finite = bool(torch.isfinite(out).all() and torch.isfinite(act).all())
                    ms = time_cuda(lambda: agent.model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"]))
                    print(f"    {name:10s}: {ms:7.2f} ms | max_dp_fp32={dp:.6f} | agree={agree:.2f} | finite={finite}")


if __name__ == "__main__":
    main()
