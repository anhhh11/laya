"""Comprehensive benchmark & parity harness for Laya on RTX 2060 (Turing sm_75).

Measures forward latency, end-to-end predict() latency, batched throughput, VRAM footprint,
cold load + warmup time, and FP32 numerical parity across checkpoints and backends.

Usage:
    CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_rtx2060.py \
        --checkpoint-dir /opt/laya/models \
        --backends eager compile \
        --models english multilingual typed-decisions \
        --json /opt/laya/benchmarks/baseline_rtx2060.json
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import laya
from laya.common import QTYPES, build_sequence, collate_items

Q = {
    "department": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {
            "billing": "invoices, refunds",
            "technical": "bugs, outages",
            "sales": "pricing",
            "shipping": "delivery",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["not urgent", "soon", "blocking"],
    },
    "churn": {
        "type": "noul",
        "instructions": "Does the user threaten to cancel?",
    },
}


def qs(n: int):
    return {f"{k}{i}": v for i in range(n) for k, v in Q.items()}


SHORT_STATE = {
    "subject": "Duplicate charge on invoice 4411",
    "body": "We were billed twice for March. Please refund the duplicate or we're moving to a competitor.",
}
LONG_STATE = {
    "subject": "Outage report",
    "body": (
        "Since yesterday our whole team cannot log in, the dashboard returns 502 errors "
        "and our release is blocked. "
    ) * 40,
}

CASES = [
    ("short_x1", SHORT_STATE, {"department": Q["department"]}),
    ("short_x3", SHORT_STATE, Q),
    ("short_x10", SHORT_STATE, dict(list(qs(4).items())[:10])),
    ("short_x30", SHORT_STATE, qs(10)),
    ("long_x3", LONG_STATE, Q),
    ("long_x15", LONG_STATE, qs(5)),
]


def make_batch(agent, state, questions):
    items = []
    for qid in questions:
        qq = agent._to_internal(questions[qid])
        seq, m = build_sequence(
            agent.tok, state, qq, agent.cfg["max_len"], agent.cfg["head_max_len"]
        )
        items.append({"ids": seq, "markers": m, "qtype": QTYPES[qq["t"]]})
    b = collate_items([items], agent.tok.pad_token_id)
    return {k: v.to(agent.device) for k, v in b.items() if torch.is_tensor(v)}


def run_forward(agent, b, amp=True):
    with torch.no_grad(), torch.autocast(
        "cuda", dtype=agent.dtype, enabled=amp and agent.amp_enabled
    ):
        return agent.model(
            b["input_ids"],
            b["attention_mask"],
            b["marker_pos"],
            b["marker_mask"],
            b["qtype"],
        )


def bench_fn(fn, warmup=5, iters=30, repeats=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) / iters * 1000.0)
    return statistics.median(samples)


def bench_model_backend(ckpt_dir: str, model_name: str, backend_name: str, iters: int):
    subfolder = None if model_name == "english" else model_name
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    agent = laya.load(ckpt_dir, subfolder=subfolder, device="cuda")
    load_s = time.perf_counter() - t_load0

    # Collect FP32 reference outputs while still eager
    refs = {}
    batches = {}
    for cname, st, q in CASES:
        b = make_batch(agent, st, q)
        batches[cname] = b
        l32, a32 = run_forward(agent, b, amp=False)
        refs[cname] = (
            torch.softmax(l32.float(), -1).cpu(),
            torch.softmax(a32.float(), -1).cpu(),
        )
    torch.cuda.synchronize()

    t_be0 = time.perf_counter()
    actual_backend = agent.set_backend(backend_name, strict=True)
    # Warm up all case shapes if backend uses CUDA graphs or JIT
    if actual_backend != "eager":
        for cname, _, _ in CASES:
            b = batches[cname]
            for _ in range(3):
                run_forward(agent, b, amp=True)
        torch.cuda.synchronize()
    backend_init_s = time.perf_counter() - t_be0

    vram_alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
    vram_reserved_mb = torch.cuda.memory_reserved() / (1024 * 1024)

    rows = []
    for cname, st, q in CASES:
        b = batches[cname]
        N, L = int(b["input_ids"].shape[0]), int(b["input_ids"].shape[1])
        logits, act = run_forward(agent, b, amp=True)
        p = torch.softmax(logits.float(), -1).cpu()
        p_ref = refs[cname][0]
        finite = bool(torch.isfinite(logits).all() and torch.isfinite(act).all())
        max_dp = float((p - p_ref).abs().max().item())
        agree = float((p.argmax(-1) == p_ref.argmax(-1)).float().mean().item())

        fwd_ms = bench_fn(lambda: run_forward(agent, b, amp=True), warmup=5, iters=iters)
        e2e_ms = bench_fn(lambda: agent.predict(st, q), warmup=3, iters=max(10, iters // 2))
        qps = (N / (e2e_ms / 1000.0)) if e2e_ms > 0 else 0.0
        rows.append(
            {
                "case": cname,
                "N": N,
                "L": L,
                "fwd_ms": round(fwd_ms, 3),
                "e2e_ms": round(e2e_ms, 3),
                "qps": round(qps, 1),
                "max_dp_fp32": round(max_dp, 6),
                "argmax_agree": round(agree, 4),
                "finite": finite,
            }
        )

    # Batched throughput: 16 states x 3 questions = 48 questions
    batch_states = [SHORT_STATE for _ in range(16)]
    batch_ms = bench_fn(
        lambda: agent.predict_batch(batch_states, Q, batch_size=16),
        warmup=3,
        iters=max(5, iters // 3),
    )
    batch_qps = round(48.0 / (batch_ms / 1000.0), 1)
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)

    res = {
        "model": model_name,
        "backend": actual_backend,
        "dtype": str(agent.dtype),
        "load_s": round(load_s, 3),
        "backend_init_s": round(backend_init_s, 3),
        "vram_alloc_mb": round(vram_alloc_mb, 1),
        "vram_reserved_mb": round(vram_reserved_mb, 1),
        "peak_alloc_mb": round(peak_alloc_mb, 1),
        "peak_reserved_mb": round(peak_reserved_mb, 1),
        "batch16x3_ms": round(batch_ms, 3),
        "batch16x3_qps": batch_qps,
        "cases": rows,
    }
    del agent
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--models", nargs="+", default=["english", "multilingual", "typed-decisions"])
    ap.add_argument("--backends", nargs="+", default=["eager"])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu} (sm_{cap[0]}{cap[1]}), torch={torch.__version__}, cuda={torch.version.cuda}")
    results = []
    for m in args.models:
        for b in args.backends:
            print(f"\n=== {m} | backend={b} ===", flush=True)
            try:
                r = bench_model_backend(args.checkpoint_dir, m, b, args.iters)
                results.append(r)
                print(
                    f"  load={r['load_s']}s init={r['backend_init_s']}s "
                    f"vram={r['vram_alloc_mb']}/{r['vram_reserved_mb']}MB "
                    f"peak={r['peak_alloc_mb']}/{r['peak_reserved_mb']}MB "
                    f"batch16x3={r['batch16x3_ms']}ms ({r['batch16x3_qps']} q/s)"
                )
                for row in r["cases"]:
                    print(
                        f"  {row['case']:10s} N={row['N']:2d} L={row['L']:4d} "
                        f"fwd={row['fwd_ms']:7.2f}ms e2e={row['e2e_ms']:7.2f}ms "
                        f"({row['qps']:6.1f} q/s) dp={row['max_dp_fp32']:.5f} "
                        f"agree={row['argmax_agree']:.2f} finite={row['finite']}"
                    )
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                results.append({"model": m, "backend": b, "error": f"{type(e).__name__}: {e}"})

    payload = {
        "gpu": gpu,
        "compute_cap": f"{cap[0]}.{cap[1]}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "results": results,
    }
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved benchmark results to {args.json}")


if __name__ == "__main__":
    main()
