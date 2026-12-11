"""Full 288-question parity suite across all 3 Laya checkpoints for backend='triton' vs FP32 & stock FP16."""
import argparse
import json
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import laya
from benchmarks.parity_fast import batch, probs, states


def run_parity(ckpt_dir: str, subfolder, fp16_acc: bool):
    agent = laya.load(ckpt_dir, subfolder=subfolder, device="cuda")
    # Collect FP32 and stock FP16 references first
    refs = []
    for name, st, qs in states():
        b, meta = batch(agent, st, qs)
        p32 = probs(agent, b, meta, amp=False)
        pst = probs(agent, b, meta, amp=True)
        refs.append((name, b, meta, p32, pst))

    agent.set_backend("triton", strict=True, fp16_accumulation=fp16_acc)
    by_t = {}
    non_finite = 0
    for name, b, meta, p32, pst in refs:
        pfa = probs(agent, b, meta, amp=True)
        for (qid, t, k), x, y, z in zip(meta, p32, pst, pfa):
            xa, ya, za = np.array(x), np.array(y), np.array(z)
            if not np.all(np.isfinite(za)):
                non_finite += 1
            d = by_t.setdefault(
                t,
                {
                    "n": 0,
                    "d_triton_fp32": 0.0,
                    "d_stock_fp32": 0.0,
                    "d_triton_stock": 0.0,
                    "agree_triton_fp32": 0,
                    "agree_stock_fp32": 0,
                    "agree_triton_stock": 0,
                },
            )
            d["n"] += 1
            d["d_triton_fp32"] = max(d["d_triton_fp32"], float(np.abs(za - xa).max()))
            d["d_stock_fp32"] = max(d["d_stock_fp32"], float(np.abs(ya - xa).max()))
            d["d_triton_stock"] = max(d["d_triton_stock"], float(np.abs(za - ya).max()))
            d["agree_triton_fp32"] += int(za.argmax() == xa.argmax())
            d["agree_stock_fp32"] += int(ya.argmax() == xa.argmax())
            d["agree_triton_stock"] += int(za.argmax() == ya.argmax())

    agent.deaccelerate()
    del agent
    torch.cuda.empty_cache()
    return by_t, non_finite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--models", nargs="+", default=["english", "multilingual", "typed-decisions"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    out = {}
    for m in args.models:
        sub = None if m == "english" else m
        for acc in (True, False):
            tag = f"{m}|fp16_acc={acc}"
            by_t, nf = run_parity(args.checkpoint_dir, sub, acc)
            out[tag] = {"non_finite": nf, "summary": by_t}
            print(f"\n=== PARITY {tag} (non_finite={nf}) ===", flush=True)
            print(
                f"{'type':8s} {'n':>4s} {'max|tri-fp32|':>14s} {'max|stk-fp32|':>14s} "
                f"{'max|tri-stk|':>13s} {'tri=fp32':>10s} {'stk=fp32':>10s} {'tri=stk':>10s}"
            )
            for t, d in sorted(by_t.items()):
                print(
                    f"{t:8s} {d['n']:4d} {d['d_triton_fp32']:14.5f} {d['d_stock_fp32']:14.5f} "
                    f"{d['d_triton_stock']:13.5f} {d['agree_triton_fp32']:>6d}/{d['n']:<3d} "
                    f"{d['agree_stock_fp32']:>6d}/{d['n']:<3d} {d['agree_triton_stock']:>6d}/{d['n']:<3d}"
                )
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
