#!/usr/bin/env python3
"""Zero-dependency Calibration / LoRA / Fine-Tune runner & hot-reloader for Laya.

Supports:
  1. Remote server API (`POST /v1/admin/train` -> poll `GET /v1/admin/train/{id}` -> `/v1/admin/reload`)
  2. Local worker execution (`--local`, streaming JSONL events from `scripts/laya_train_worker.py`)
Prints live progress, before/after accuracy + ECE comparison, and triggers zero-downtime hot-reload.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset_tool import _detect_format, load_questions_spec, validate_dataset  # noqa: E402
from laya_client import DEFAULT_LAYA_URL, LayaClient, LayaHttpError  # noqa: E402


def _infer_questions_from_jsonl(dataset_path: str) -> Optional[Dict[str, Any]]:
    for line in Path(dataset_path).read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("questions"), dict) and obj["questions"]:
            return obj["questions"]
    return None


def _format_metric(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _format_delta(before: Any, after: Any, higher_is_better: bool) -> str:
    try:
        b = float(before)
        a = float(after)
    except (TypeError, ValueError):
        return "—"
    d = a - b
    sign = "+" if d >= 0 else ""
    good = (d >= 0) if higher_is_better else (d <= 0)
    tag = "improved" if good else "regressed"
    return f"{sign}{d:.4f} ({tag})"


def print_metrics_summary(result: Dict[str, Any], target_model: str) -> None:
    before = result.get("before") or {}
    after = result.get("after") or {}

    b_acc = before.get("val_acc", before.get("acc"))
    a_acc = after.get("val_acc", after.get("acc", result.get("val_acc")))
    b_ece = before.get("val_ece", before.get("ece"))
    a_ece = after.get("val_ece", after.get("ece"))
    b_nll = before.get("val_nll", before.get("nll"))
    a_nll = after.get("val_nll", after.get("nll"))

    print("\n=== Laya Training & Calibration Summary ===", file=sys.stderr)
    print(f"  Target Model : {target_model}", file=sys.stderr)
    print(f"  Mode         : {result.get('mode', '—')}", file=sys.stderr)
    print(f"  Val Accuracy : {_format_metric(b_acc)} -> {_format_metric(a_acc)}  [{_format_delta(b_acc, a_acc, True)}]", file=sys.stderr)
    print(f"  Val ECE      : {_format_metric(b_ece)} -> {_format_metric(a_ece)}  [{_format_delta(b_ece, a_ece, False)}]", file=sys.stderr)
    print(f"  Val NLL      : {_format_metric(b_nll)} -> {_format_metric(a_nll)}  [{_format_delta(b_nll, a_nll, False)}]", file=sys.stderr)
    if result.get("recommended_min_confidence") is not None:
        print(f"  Rec. min_conf: {result['recommended_min_confidence']}", file=sys.stderr)
    if result.get("artifact_path"):
        print(f"  Artifact     : {result['artifact_path']}", file=sys.stderr)
    print(f"  Hot-Reloaded : {bool(result.get('reloaded', False))}", file=sys.stderr)
    print("===========================================\n", file=sys.stderr)


def run_remote_train(
    client: LayaClient,
    args: argparse.Namespace,
    questions: Dict[str, Any],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "base_model": args.base_model,
        "adapter_name": args.adapter,
        "mode": args.mode,
        "device": args.device,
        "questions": questions,
        "rank": args.rank,
        "alpha": args.alpha,
        "epochs": args.epochs,
        "lr": args.lr,
        "auto_reload": not args.no_reload,
    }
    if args.lang:
        payload["lang"] = args.lang

    if args.dataset_name:
        payload["dataset_name"] = args.dataset_name
    else:
        fmt, _ = _detect_format(args.dataset)
        content = Path(args.dataset).read_text(encoding="utf-8-sig")
        payload[fmt] = content

    submit_out, _, _ = client.request_json("POST", "/v1/admin/train", payload, timeout=120.0)
    job_id = submit_out.get("job_id") or submit_out.get("id")
    if not job_id:
        return submit_out

    print(f"[train] Submitted job {job_id} (mode={args.mode}, base={args.base_model}, adapter={args.adapter})", file=sys.stderr)
    deadline = time.monotonic() + args.timeout
    last_marker: Optional[Tuple[Any, ...]] = None

    while time.monotonic() < deadline:
        status_out, _, _ = client.request_json("GET", f"/v1/admin/train/{job_id}")
        st = status_out.get("status", "unknown")
        marker = (
            st,
            status_out.get("epoch"),
            status_out.get("step"),
            status_out.get("loss"),
            status_out.get("val_acc"),
        )
        if marker != last_marker:
            last_marker = marker
            print(
                f"[train] status={st} epoch={status_out.get('epoch', '—')}/{status_out.get('epochs', args.epochs)} "
                f"step={status_out.get('step', '—')}/{status_out.get('total_steps', '—')} "
                f"loss={_format_metric(status_out.get('loss'))} val_acc={_format_metric(status_out.get('val_acc'))}",
                file=sys.stderr,
            )
        if st in ("completed", "succeeded", "done"):
            return status_out
        if st in ("failed", "error"):
            err_msg = status_out.get("error") or status_out.get("detail") or status_out
            raise RuntimeError(f"Training job {job_id} failed: {err_msg}")
        time.sleep(args.poll_interval)

    raise TimeoutError(f"Training job {job_id} did not finish within {args.timeout}s.")


def run_local_worker(args: argparse.Namespace, questions: Dict[str, Any]) -> Dict[str, Any]:
    python_bin = args.python or os.environ.get("LAYA_TRAIN_PYTHON") or sys.executable
    default_worker = SCRIPT_DIR.parent.parent.parent / "scripts" / "laya_train_worker.py"
    worker_script = Path(args.worker_script or os.environ.get("LAYA_TRAIN_SCRIPT") or default_worker)
    if not worker_script.is_file():
        raise FileNotFoundError(f"Local training worker not found at '{worker_script}'.")
    if not args.base_model_dir or not args.output_dir:
        raise ValueError("--local requires --base-model-dir and --output-dir.")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    q_tmp = Path(args.output_dir) / f".{args.adapter}_questions.json"
    q_tmp.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [
        python_bin,
        str(worker_script),
        "--base-model-dir",
        args.base_model_dir,
        "--dataset",
        args.dataset,
        "--questions-json",
        str(q_tmp),
        "--mode",
        args.mode,
        "--device",
        args.device,
        "--output-dir",
        args.output_dir,
        "--adapter-name",
        args.adapter,
        "--rank",
        str(args.rank),
        "--alpha",
        str(args.alpha),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
    ]
    if args.lang:
        cmd.extend(["--lang", args.lang])
    if not args.no_reload and args.url:
        cmd.extend(["--reload-url", args.url])

    done_event: Optional[Dict[str, Any]] = None
    baseline_event: Dict[str, Any] = {}
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                print(f"[worker] {line}", file=sys.stderr)
                continue
            kind = ev.get("event")
            if kind == "validated":
                print(
                    f"[worker] validated total={ev.get('total')} train={ev.get('train')} val={ev.get('val')}",
                    file=sys.stderr,
                )
            elif kind == "baseline":
                baseline_event = ev
                print(
                    f"[worker] baseline val_acc={_format_metric(ev.get('val_acc'))} "
                    f"val_ece={_format_metric(ev.get('val_ece'))} val_nll={_format_metric(ev.get('val_nll'))}",
                    file=sys.stderr,
                )
            elif kind == "progress":
                print(
                    f"[worker] epoch={ev.get('epoch')}/{ev.get('epochs')} "
                    f"step={ev.get('step')}/{ev.get('total_steps')} "
                    f"loss={_format_metric(ev.get('loss'))} val_acc={_format_metric(ev.get('val_acc'))}",
                    file=sys.stderr,
                )
            elif kind == "done":
                done_event = ev
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Local training worker exited with code {rc}.")
    finally:
        if q_tmp.exists():
            q_tmp.unlink()

    if done_event is None:
        return {"status": "completed", "mode": args.mode, "before": baseline_event}
    done_event.setdefault("status", "completed")
    return done_event


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_and_reload.py",
        description="Submit/run Calibration, LoRA, or Fine-Tune jobs, inspect ECE/Acc, and hot-reload Laya.",
    )
    p.add_argument("--url", default=None, help=f"Laya server URL (default: $LAYA_URL or {DEFAULT_LAYA_URL})")
    p.add_argument("--api-key", default=None, help="Bearer API key (default: $LAYA_API_KEY)")
    p.add_argument("--base-model", default="multilingual", help="Base checkpoint name (default: multilingual)")
    p.add_argument("--adapter", required=True, help="Adapter / output checkpoint name (e.g. vi-support)")
    p.add_argument(
        "--mode",
        choices=["calibrate", "lora", "lora+calibrate", "finetune"],
        default="lora+calibrate",
        help="Training mode (default: lora+calibrate)",
    )
    p.add_argument("--dataset", default=None, help="Local .csv (UTF-8 BOM) or .jsonl dataset path")
    p.add_argument("--dataset-name", default=None, help="Named server feedback dataset (instead of --dataset)")
    p.add_argument("--questions", default=None, help="Questions JSON string or path (required for CSV)")
    p.add_argument("--device", default="auto", help="Training device: auto | cuda:0 | cuda:1 | cpu")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank r (default: 8)")
    p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (default: 16.0)")
    p.add_argument("--epochs", type=int, default=3, help="Epochs (default: 3)")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    p.add_argument("--lang", default=None, help="Language code for per-language temperatures (e.g. vi)")
    p.add_argument("--poll-interval", type=float, default=1.0, help="Status poll interval in seconds")
    p.add_argument("--timeout", type=float, default=1800.0, help="Max wait seconds (default: 1800)")
    p.add_argument("--no-reload", action="store_true", help="Skip automatic hot-reload after completion")
    p.add_argument("--verify-state", default=None, help="Optional state text to smoke-test after hot-reload")

    p.add_argument("--local", action="store_true", help="Run local scripts/laya_train_worker.py directly")
    p.add_argument("--python", default=None, help="Python executable for --local mode")
    p.add_argument("--worker-script", default=None, help="Path to laya_train_worker.py for --local mode")
    p.add_argument("--base-model-dir", default=None, help="Local base checkpoint directory for --local")
    p.add_argument("--output-dir", default=None, help="Local adapter/checkpoint output directory for --local")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.dataset and not args.dataset_name:
        parser.error("Provide either `--dataset <path>` or `--dataset-name <name>`.")

    try:
        questions = load_questions_spec(args.questions)
        if questions is None and args.dataset:
            fmt, _ = _detect_format(args.dataset)
            if fmt == "jsonl":
                questions = _infer_questions_from_jsonl(args.dataset)
        if questions is None:
            raise ValueError("`--questions <questions.json>` is required (could not infer from dataset).")

        if args.dataset:
            val_report, _, _ = validate_dataset(args.dataset, questions=questions)
            if not val_report["valid"]:
                raise ValueError(
                    f"Dataset failed pre-flight validation ({len(val_report['errors'])} error(s)): "
                    f"{val_report['errors'][:5]}"
                )
            print(
                f"[preflight] Validated {val_report['valid_rows']} rows ({val_report['format']}).",
                file=sys.stderr,
            )

        target_model = args.adapter if args.mode == "finetune" else f"{args.base_model}:{args.adapter}"
        client = LayaClient(base_url=args.url, api_key=args.api_key)

        if args.local:
            result = run_local_worker(args, questions)
        else:
            result = run_remote_train(client, args, questions)

        passed_gate = result.get("passed_gate", True)
        if not args.no_reload and passed_gate and not result.get("reloaded", False):
            reload_out = client.reload(model=target_model)
            result["reloaded"] = True
            result["reload_response"] = reload_out

        print_metrics_summary(result, target_model=target_model)

        if args.verify_state and not args.no_reload and passed_gate:
            smoke = client.decide(
                state=args.verify_state,
                questions=questions,
                model=target_model,
                min_confidence=result.get("recommended_min_confidence"),
                lang=args.lang,
            )
            result["smoke_verification"] = smoke

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (LayaHttpError, ConnectionError, ValueError, RuntimeError, TimeoutError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
