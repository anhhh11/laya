#!/usr/bin/env python3
"""Comprehensive macOS / Apple Silicon benchmark & parity harness for Laya.

Covers every inference path on macOS with identical workloads to `laya-server benchmark`
(`short_x1`, `short_x3`, `long_x3`, `batch16x3`) plus numerical parity vs FP32 reference:

  1. Python PyTorch (`cpu`, `mps-default`, `mps-fp32`, `mps-fp16`, `mps-bf16`)
  2. Python ONNX Runtime (`onnx-auto`, `onnx-cpu`, `onnx-coreml`)
  3. Live HTTP server (`laya-server serve`: sequential x1/x3 + concurrent c=16 / c=32)

Usage:
    .venv/bin/python benchmarks/bench_macos.py \
        --models-dir ./models \
        --models multilingual,english,typed-decisions \
        --sections torch,onnx,http \
        --out benchmarks/results/macos_m4.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import laya  # noqa: E402


Q1 = {
    "dept": {
        "type": "choice",
        "instructions": "Route ticket",
        "criteria": {
            "billing": "Payment/refund",
            "tech": "Bug/crash",
            "sales": "Upgrade",
        },
    }
}

Q3 = {
    "dept": {
        "type": "choice",
        "instructions": "Route ticket",
        "criteria": {
            "billing": "Payment/refund",
            "tech": "Bug/crash",
            "sales": "Upgrade",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "Urgency level",
        "criteria": ["low", "medium", "high", "critical"],
    },
    "escalate": {
        "type": "noul",
        "instructions": "Needs immediate human escalation?",
    },
}

SHORT_STATE = "We were charged twice on enterprise invoice #8841 and SSO login fails."
LONG_STATE = (
    "Production incident report: "
    + (
        "Customer checkout API returned HTTP 502 across EU-West gateways while billing "
        "webhook retries queued duplicate ledger entries. "
    )
    * 18
)
BATCH16_STATES = [
    f"Ticket #{i}: duplicate invoice charge and API timeout under load."
    for i in range(16)
]

MODEL_DIRS = {
    "english": "laya",
    "multilingual": "laya-multilingual",
    "typed-decisions": "laya-typed-decisions",
}


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def collect_host_info() -> Dict[str, Any]:
    try:
        import onnxruntime as ort
        ort_ver = ort.__version__
        ort_providers = ort.get_available_providers()
    except Exception:
        ort_ver = None
        ort_providers = []
    import transformers
    return {
        "os": platform.platform(),
        "macos_version": platform.mac_ver()[0],
        "arch": platform.machine(),
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "logical_cores": int(_sysctl("hw.ncpu") or os.cpu_count() or 1),
        "p_cores": int(_sysctl("hw.perflevel0.physicalcpu") or 0),
        "e_cores": int(_sysctl("hw.perflevel1.physicalcpu") or 0),
        "ram_gb": round(int(_sysctl("hw.memsize") or 0) / (1024 ** 3), 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "transformers": transformers.__version__,
        "onnxruntime": ort_ver,
        "ort_providers": ort_providers,
        "laya": laya.__version__,
    }


def _sync_device(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _extract_decisions(res: Dict[str, Any]) -> List[Tuple[Any, List[float]]]:
    out = []
    for qid in sorted(res["answers"].keys()):
        a = res["answers"][qid]
        qtype = a["type"]
        if qtype == "choice":
            val = a["choice"]
            probs = list(a["probabilities"].values())
        elif qtype == "score":
            probs = [float(x) for x in a["probabilities"]]
            val = int(max(range(len(probs)), key=lambda i: probs[i])) if probs else a["score"]
        else:
            raw_p = a.get("probabilities")
            if isinstance(raw_p, dict):
                p = float(raw_p.get("true", raw_p.get(True, a.get("probability", a["noul"]))))
            else:
                p = float(a.get("probability", a["noul"]))
            val = p >= 0.5
            probs = [1.0 - p, p]
        out.append((val, [float(x) for x in probs]))
    return out


def _compare_to_ref(
    ref_list: List[Dict[str, Any]], cand_list: List[Dict[str, Any]]
) -> Tuple[float, float]:
    total = 0
    matched = 0
    max_dp = 0.0
    for r, c in zip(ref_list, cand_list):
        rd = _extract_decisions(r)
        cd = _extract_decisions(c)
        for (rv, rp), (cv, cp) in zip(rd, cd):
            total += 1
            if rv == cv:
                matched += 1
            for a, b in zip(rp, cp):
                max_dp = max(max_dp, abs(a - b))
    pct = 100.0 * matched / max(total, 1)
    return round(pct, 2), round(max_dp, 6)


def _bench_agent(
    agent: Any,
    device_sync: str,
    warmup: int,
    iters: int,
    ref_outputs: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], float, float]:
    workloads = [
        ("short_x1", [SHORT_STATE], Q1, 1),
        ("short_x3", [SHORT_STATE], Q3, 3),
        ("long_x3", [LONG_STATE], Q3, 3),
        ("batch16x3", BATCH16_STATES, Q3, 48),
    ]
    metrics = []
    captured: Dict[str, List[Dict[str, Any]]] = {}
    all_ref: List[Dict[str, Any]] = []
    all_cand: List[Dict[str, Any]] = []

    for name, states, questions, n_decisions in workloads:
        for _ in range(warmup):
            if len(states) == 1:
                agent.predict(states[0], questions)
            else:
                agent.predict_batch(states, questions)
            _sync_device(device_sync)

        times_ms: List[float] = []
        last_out: List[Dict[str, Any]] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if len(states) == 1:
                last_out = [agent.predict(states[0], questions)]
            else:
                last_out = agent.predict_batch(states, questions)
            _sync_device(device_sync)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = statistics.median(times_ms)
        p95 = _percentile(times_ms, 95)
        mean = statistics.mean(times_ms)
        qps = n_decisions / (p50 / 1000.0) if p50 > 0 else 0.0
        metrics.append(
            {
                "workload": name,
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "mean_ms": round(mean, 2),
                "decisions_per_sec": round(qps, 1),
            }
        )
        captured[name] = last_out
        if ref_outputs is not None and name in ref_outputs:
            all_ref.extend(ref_outputs[name])
            all_cand.extend(last_out)

    if ref_outputs is not None:
        agree_pct, max_dp = _compare_to_ref(all_ref, all_cand)
    else:
        agree_pct, max_dp = 100.0, 0.0
    return metrics, captured, agree_pct, max_dp


def run_torch_section(
    models_dir: Path,
    model_names: List[str],
    modes: List[str],
    warmup: int,
    iters: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    results = []
    refs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    p_cores = int(_sysctl("hw.perflevel0.physicalcpu") or 4)

    for mname in model_names:
        mpath = str(models_dir / MODEL_DIRS[mname])
        print(f"\n[torch] === Model: {mname} ({mpath}) ===", flush=True)

        # Always capture CPU FP32 reference first for parity
        torch.set_num_threads(max(1, p_cores))
        t_load = time.perf_counter()
        cpu_agent = laya.load(mpath, device="cpu")
        load_ms = (time.perf_counter() - t_load) * 1000.0
        cpu_metrics, cpu_out, _, _ = _bench_agent(cpu_agent, "cpu", warmup, iters, ref_outputs=None)
        refs[mname] = cpu_out
        if "cpu" in modes:
            entry = {
                "model": mname,
                "backend": f"torch-cpu-fp32-{p_cores}t",
                "device": "cpu",
                "dtype": "float32",
                "load_ms": round(load_ms, 1),
                "argmax_agreement_pct": 100.0,
                "max_abs_dp_vs_ref": 0.0,
                "workloads": cpu_metrics,
            }
            results.append(entry)
            _print_entry(entry)
        del cpu_agent
        gc.collect()

        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            continue

        for mode in modes:
            if mode == "cpu":
                continue
            t_load = time.perf_counter()
            agent = laya.load(mpath, device="mps")
            load_ms = (time.perf_counter() - t_load) * 1000.0
            if mode == "mps-default":
                dtype_label = f"auto(min_rows={agent.mps_amp_min_rows},{agent.dtype})"
            elif mode == "mps-fp32":
                agent.amp_enabled = False
                agent.dtype = torch.float32
                dtype_label = "float32"
            elif mode == "mps-fp16":
                agent.amp_enabled = True
                agent.dtype = torch.float16
                agent.mps_amp_min_rows = 1
                dtype_label = "float16"
            elif mode == "mps-bf16":
                agent.amp_enabled = True
                agent.dtype = torch.bfloat16
                agent.mps_amp_min_rows = 1
                dtype_label = "bfloat16"
            else:
                del agent
                continue

            try:
                metrics, _, agree, max_dp = _bench_agent(agent, "mps", warmup, iters, ref_outputs=refs[mname])
                entry = {
                    "model": mname,
                    "backend": f"torch-{mode}",
                    "device": "mps",
                    "dtype": dtype_label,
                    "load_ms": round(load_ms, 1),
                    "argmax_agreement_pct": agree,
                    "max_abs_dp_vs_ref": max_dp,
                    "workloads": metrics,
                }
                results.append(entry)
                _print_entry(entry)
            except Exception as exc:
                print(f"  [SKIP] {mname} {mode}: {exc}", flush=True)
            del agent
            gc.collect()
            torch.mps.empty_cache()

    return results, refs


def run_onnx_section(
    models_dir: Path,
    model_names: List[str],
    refs: Dict[str, Dict[str, List[Dict[str, Any]]]],
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    import onnxruntime as ort
    from laya.onnx_agent import ONNXAgent

    results = []
    onnx_dir = models_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    export_script = REPO_ROOT / "scripts" / "export_onnx.py"

    for mname in model_names:
        mpath = str(models_dir / MODEL_DIRS[mname])
        onnx_path = onnx_dir / f"{mname}.onnx"
        if not onnx_path.exists():
            print(f"\n[onnx] Exporting {mname} -> {onnx_path} ...", flush=True)
            subprocess.check_call(
                [sys.executable, str(export_script), "--model", mpath, "--out", str(onnx_path)],
                cwd=str(REPO_ROOT),
            )

        # 1. Default ONNXAgent (uses whatever providers ONNXAgent selects by default)
        t_load = time.perf_counter()
        agent = ONNXAgent(mpath, onnx_path=str(onnx_path))
        load_ms = (time.perf_counter() - t_load) * 1000.0
        active_providers = agent.session.get_providers()
        metrics, _, agree, max_dp = _bench_agent(agent, "cpu", warmup, iters, ref_outputs=refs.get(mname))
        entry = {
            "model": mname,
            "backend": "onnx-default",
            "providers": active_providers,
            "load_ms": round(load_ms, 1),
            "argmax_agreement_pct": agree,
            "max_abs_dp_vs_ref": max_dp,
            "workloads": metrics,
        }
        results.append(entry)
        _print_entry(entry)
        del agent
        gc.collect()

        # 2. Explicit CPU-only vs CoreML comparison if CoreML is available
        available = ort.get_available_providers()
        if "CoreMLExecutionProvider" in available and "CoreMLExecutionProvider" not in active_providers:
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                t_load = time.perf_counter()
                agent_cm = ONNXAgent(mpath, onnx_path=str(onnx_path))
                agent_cm.session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=so,
                    providers=[
                        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                        "CPUExecutionProvider",
                    ],
                )
                load_ms = (time.perf_counter() - t_load) * 1000.0
                metrics, _, agree, max_dp = _bench_agent(agent_cm, "cpu", warmup, iters, ref_outputs=refs.get(mname))
                entry = {
                    "model": mname,
                    "backend": "onnx-coreml-probe",
                    "providers": agent_cm.session.get_providers(),
                    "load_ms": round(load_ms, 1),
                    "argmax_agreement_pct": agree,
                    "max_abs_dp_vs_ref": max_dp,
                    "workloads": metrics,
                }
                results.append(entry)
                _print_entry(entry)
                del agent_cm
                gc.collect()
            except Exception as exc:
                print(f"  [WARN] onnx-coreml-probe failed for {mname}: {exc}", flush=True)

    return results


def _http_post_json(url: str, payload: bytes) -> Tuple[int, float]:
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()
        code = resp.status
    return code, (time.perf_counter() - t0) * 1000.0


def run_http_section(
    server_bin: Path,
    models_dir: Path,
    device: str = "auto",
    port: int = 17885,
) -> Dict[str, Any]:
    if not server_bin.exists():
        return {"skipped": f"binary not found: {server_bin}"}

    cmd = [
        str(server_bin),
        "serve",
        "--models-dir",
        str(models_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        device,
        "--preload",
        "multilingual",
    ]
    print(f"\n[http] Launching {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base_url = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        ready = False
        while time.perf_counter() - t0 < 60.0:
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        health = json.loads(r.read().decode())
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        if not ready:
            raise RuntimeError("laya-server did not become healthy within 60s")
        boot_s = round(time.perf_counter() - t0, 2)

        payload_x1 = json.dumps({"state": SHORT_STATE, "questions": Q1, "model": "multilingual"}).encode()
        payload_x3 = json.dumps({"state": SHORT_STATE, "questions": Q3, "model": "multilingual"}).encode()
        url = f"{base_url}/v1/systemone"

        # Warmup
        for _ in range(5):
            _http_post_json(url, payload_x1)
            _http_post_json(url, payload_x3)

        # Sequential x1 & x3
        seq_x1 = [_http_post_json(url, payload_x1)[1] for _ in range(25)]
        seq_x3 = [_http_post_json(url, payload_x3)[1] for _ in range(25)]

        # Concurrent c=16 and c=32 (3 questions per request)
        conc_results = {}
        for conc, total_reqs in ((16, 128), (32, 192)):
            latencies = []
            errors = 0
            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [ex.submit(_http_post_json, url, payload_x3) for _ in range(total_reqs)]
                for f in concurrent.futures.as_completed(futs):
                    try:
                        code, ms = f.result()
                        if code == 200:
                            latencies.append(ms)
                        else:
                            errors += 1
                    except Exception:
                        errors += 1
            wall_s = time.perf_counter() - t_start
            req_s = len(latencies) / max(wall_s, 1e-6)
            conc_results[f"c{conc}_x3"] = {
                "requests": total_reqs,
                "errors": errors,
                "req_per_sec": round(req_s, 1),
                "decisions_per_sec": round(req_s * 3.0, 1),
                "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
                "p95_ms": round(_percentile(latencies, 95), 2) if latencies else 0.0,
            }

        # Read server RSS via psutil
        rss_mb = 0.0
        try:
            import psutil
            rss_mb = round(psutil.Process(proc.pid).memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass

        out = {
            "device": device,
            "boot_s": boot_s,
            "rss_mb": rss_mb,
            "health": health,
            "seq_multilingual_x1": {
                "p50_ms": round(statistics.median(seq_x1), 2),
                "min_ms": round(min(seq_x1), 2),
                "p95_ms": round(_percentile(seq_x1, 95), 2),
            },
            "seq_multilingual_x3": {
                "p50_ms": round(statistics.median(seq_x3), 2),
                "min_ms": round(min(seq_x3), 2),
                "p95_ms": round(_percentile(seq_x3, 95), 2),
            },
            "concurrent": conc_results,
        }
        print(
            f"  [http:{device}] boot={boot_s}s rss={rss_mb}MB | "
            f"seq_x1={out['seq_multilingual_x1']['p50_ms']}ms "
            f"seq_x3={out['seq_multilingual_x3']['p50_ms']}ms | "
            f"c16={conc_results['c16_x3']['req_per_sec']}req/s (p95={conc_results['c16_x3']['p95_ms']}ms) "
            f"c32={conc_results['c32_x3']['req_per_sec']}req/s (p95={conc_results['c32_x3']['p95_ms']}ms)",
            flush=True,
        )
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _print_entry(e: Dict[str, Any]) -> None:
    ws = ", ".join(
        f"{w['workload']}={w['p50_ms']:.2f}ms ({w['decisions_per_sec']:.1f}q/s)"
        for w in e["workloads"]
    )
    print(
        f"  {e['model']:16s} {e['backend']:20s} parity={e['argmax_agreement_pct']:5.1f}% "
        f"max|dp|={e['max_abs_dp_vs_ref']:.5f} | {ws}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Comprehensive macOS / Apple Silicon Laya benchmark suite")
    ap.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    ap.add_argument("--models", default="multilingual,english,typed-decisions")
    ap.add_argument("--sections", default="torch,onnx,http")
    ap.add_argument("--torch-modes", default="cpu,mps-default,mps-fp32,mps-fp16,mps-bf16")
    ap.add_argument("--http-device", default="auto")
    ap.add_argument("--http-port", type=int, default=17885)
    ap.add_argument("--server-bin", type=Path, default=REPO_ROOT / "laya-native/target/release/laya-server")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    sections = {s.strip().lower() for s in args.sections.split(",") if s.strip()}
    torch_modes = [m.strip() for m in args.torch_modes.split(",") if m.strip()]

    report: Dict[str, Any] = {
        "host": collect_host_info(),
        "torch": [],
        "onnx": [],
        "http": {},
    }
    print("Host:", json.dumps(report["host"], indent=2), flush=True)

    refs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    if "torch" in sections:
        report["torch"], refs = run_torch_section(args.models_dir, model_names, torch_modes, args.warmup, args.iters)
    if "onnx" in sections:
        report["onnx"] = run_onnx_section(args.models_dir, model_names[:1], refs, args.warmup, args.iters)
    if "http" in sections:
        report["http"] = run_http_section(args.server_bin, args.models_dir, device=args.http_device, port=args.http_port)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
