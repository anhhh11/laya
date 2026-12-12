#!/usr/bin/env python3
"""Local FastAPI sidecar worker serving Laya Vision (image + optional text) for laya-server.

Runs strictly on the local machine (default 127.0.0.1:7886) using PyTorch + `laya.vlm`
(`thaitea/laya-vision` SmolVLM-201M or `ModernVBERT-250M`), automatically selecting Turing-safe
FP16 on sm_75 GPUs and BF16 on sm_80+ GPUs, and exposing:

  * GET  /health
  * GET  /v1/admin/models
  * POST /v1/admin/models/load
  * POST /v1/admin/models/unload
  * POST /v1/systemone           (image URL / data-URI / base64 + optional text -> typed decisions)
  * POST /v1/systemone/batch     (batch of image+text states)
  * POST /v1/vision/step         (cached StaticStep CUDA Graph endpoint for fixed-question game loops)
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from laya.vlm import DEFAULT_VLM_MODEL, VLMAgent, load_image, load_vlm  # noqa: E402
from laya.vlm_static_step import StaticStep  # noqa: E402


class VisionWorkerState:
    def __init__(
        self,
        model_path: str,
        device: str,
        dtype: str,
        preprocess: str,
        allow_url: bool,
        allow_local_paths: bool,
        preload: bool,
        idle_unload_secs: int,
    ) -> None:
        self.model_path = model_path
        self.device_spec = device
        self.dtype_spec = dtype
        self.preprocess = preprocess
        self.allow_url = allow_url
        self.allow_local_paths = allow_local_paths
        self.idle_unload_secs = max(0, int(idle_unload_secs))
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="laya-vision-gpu")
        self.agent: Optional[VLMAgent] = None
        self.static_steps: Dict[str, StaticStep] = {}
        self.last_used: float = 0.0
        self.loaded_at: Optional[float] = None
        if preload:
            self.ensure_loaded()

    def ensure_loaded(self) -> VLMAgent:
        if self.agent is None:
            t0 = time.perf_counter()
            self.agent = load_vlm(
                self.model_path,
                device=self.device_spec,
                dtype=self.dtype_spec,
                preprocess=self.preprocess,
                allow_url=self.allow_url,
                allow_local_path=self.allow_local_paths,
            )
            self.loaded_at = time.time()
            dt = (time.perf_counter() - t0) * 1000.0
            print(
                f"[laya-vision-worker] loaded {self.model_path} on {self.agent.device} "
                f"dtype={self.agent.dtype} preprocess={self.agent.prep.backend} in {dt:.1f} ms",
                flush=True,
            )
        self.last_used = time.time()
        return self.agent

    def unload(self) -> bool:
        if self.agent is None:
            return False
        self.static_steps.clear()
        dev = self.agent.device
        self.agent = None
        self.loaded_at = None
        gc.collect()
        if dev.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()
        print("[laya-vision-worker] unloaded vision checkpoint and released VRAM", flush=True)
        return True

    def memory_mb(self) -> float:
        if self.agent is None:
            return 0.0
        total_bytes = sum(p.numel() * p.element_size() for p in self.agent.model.parameters())
        total_bytes += sum(b.numel() * b.element_size() for b in self.agent.model.buffers())
        return round(total_bytes / (1024.0 * 1024.0), 2)

    def get_static_step(self, question: Dict[str, Any], frames: int = 1) -> StaticStep:
        agent = self.ensure_loaded()
        key_raw = json.dumps({"q": question, "frames": frames}, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
        step = self.static_steps.get(key)
        if step is None:
            if len(self.static_steps) >= 8:
                self.static_steps.clear()
            step = StaticStep(agent, question, frames=frames, batch=1)
            self.static_steps[key] = step
        return step


def _normalize_single_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("'questions' is required and must be a non-empty object")
    state = body.get("state")
    image = body.get("image")
    images = body.get("images")
    if state is None and image is None and not images:
        raise ValueError("'state' or 'image'/'images' is required")
    return {
        "state": state,
        "image": image,
        "images": images,
        "questions": questions,
        "n_permutations": int(body.get("n_permutations", 1)),
        "min_confidence": body.get("min_confidence"),
        "max_len": body.get("max_len"),
        "head_max_len": body.get("head_max_len"),
        "strict": bool(body.get("strict", False)),
        "truncate_left": bool(body.get("truncate_left", False)),
    }


def create_app(worker: VisionWorkerState) -> FastAPI:
    app = FastAPI(title="Laya Vision Worker", version="0.1.0")

    async def _reap_loop() -> None:
        while True:
            await asyncio.sleep(15)
            if worker.idle_unload_secs > 0 and worker.agent is not None:
                idle = time.time() - worker.last_used
                if idle >= worker.idle_unload_secs:
                    with worker.lock:
                        if worker.agent is not None and (time.time() - worker.last_used) >= worker.idle_unload_secs:
                            worker.unload()

    @app.on_event("startup")
    async def _startup() -> None:
        if worker.idle_unload_secs > 0:
            asyncio.create_task(_reap_loop())

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        loaded = worker.agent is not None
        return {
            "status": "ok",
            "kind": "vision",
            "loaded": ["vision"] if loaded else [],
            "model_path": worker.model_path,
            "device": str(worker.agent.device) if loaded else worker.device_spec,
            "dtype": str(worker.agent.dtype).replace("torch.", "") if loaded else worker.dtype_spec,
            "preprocess": worker.agent.prep.backend if loaded else worker.preprocess,
            "memory_mb": worker.memory_mb(),
            "static_graphs_cached": len(worker.static_steps),
        }

    @app.get("/v1/admin/models")
    async def admin_models() -> Dict[str, Any]:
        loaded = worker.agent is not None
        idle = round(time.time() - worker.last_used, 1) if loaded and worker.last_used > 0 else None
        return {
            "models": [
                {
                    "name": "vision",
                    "kind": "vision",
                    "status": "loaded" if loaded else "unloaded",
                    "device": str(worker.agent.device) if loaded else None,
                    "quant": str(worker.agent.dtype).replace("torch.", "") if loaded else None,
                    "memory_mb": worker.memory_mb(),
                    "idle_secs": idle,
                    "version": None,
                    "rank": None,
                    "path": worker.model_path,
                }
            ]
        }

    @app.post("/v1/admin/models/load")
    async def admin_load() -> Dict[str, Any]:
        def _run() -> Dict[str, Any]:
            with worker.lock:
                agent = worker.ensure_loaded()
                return {
                    "status": "loaded",
                    "model": "vision",
                    "device": str(agent.device),
                    "dtype": str(agent.dtype).replace("torch.", ""),
                    "memory_mb": worker.memory_mb(),
                }

        return await asyncio.get_running_loop().run_in_executor(worker.executor, _run)

    @app.post("/v1/admin/models/unload")
    async def admin_unload() -> Dict[str, Any]:
        def _run() -> Dict[str, Any]:
            with worker.lock:
                removed = worker.unload()
                return {"status": "unloaded" if removed else "not_loaded", "model": "vision"}

        return await asyncio.get_running_loop().run_in_executor(worker.executor, _run)

    @app.post("/v1/systemone")
    async def systemone(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            norm = _normalize_single_payload(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _infer() -> Dict[str, Any]:
            with worker.lock:
                agent = worker.ensure_loaded()
                t0 = time.perf_counter()
                out = agent.predict(
                    norm["state"],
                    norm["questions"],
                    image=norm["image"],
                    images=norm["images"],
                    n_permutations=norm["n_permutations"],
                    min_confidence=norm["min_confidence"],
                    max_len=norm["max_len"],
                    head_max_len=norm["head_max_len"],
                    strict=norm["strict"],
                    truncate_left=norm["truncate_left"],
                )
                infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                out["infer_ms"] = infer_ms
                out["model"] = body.get("model") or "vision"
                return out

        try:
            res = await asyncio.get_running_loop().run_in_executor(worker.executor, _infer)
        except (ValueError, TypeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"vision inference failed: {exc}") from exc
        return JSONResponse(res)

    @app.post("/v1/systemone/batch")
    async def systemone_batch(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            states = body.get("states")
            questions = body.get("questions")
            if not isinstance(states, list) or not states:
                raise ValueError("'states' is required and must be a non-empty array")
            if not isinstance(questions, dict) or not questions:
                raise ValueError("'questions' is required and must be a non-empty object")
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _infer_batch() -> Dict[str, Any]:
            with worker.lock:
                agent = worker.ensure_loaded()
                t0 = time.perf_counter()
                results: List[Dict[str, Any]] = []
                for st in states:
                    res = agent.predict(
                        st,
                        questions,
                        n_permutations=int(body.get("n_permutations", 1)),
                        min_confidence=body.get("min_confidence"),
                        max_len=body.get("max_len"),
                        head_max_len=body.get("head_max_len"),
                        strict=bool(body.get("strict", False)),
                        truncate_left=bool(body.get("truncate_left", False)),
                    )
                    results.append(res)
                infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "results": results,
                    "model": body.get("model") or "vision",
                    "infer_ms": infer_ms,
                }

        try:
            res = await asyncio.get_running_loop().run_in_executor(worker.executor, _infer_batch)
        except (ValueError, TypeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"vision batch inference failed: {exc}") from exc
        return JSONResponse(res)

    @app.post("/v1/vision/step")
    async def vision_step(request: Request) -> JSONResponse:
        """Fast StaticStep CUDA Graph endpoint for fixed-question real-time game/camera frames."""
        try:
            body = await request.json()
            image = body.get("image")
            prev_image = body.get("prev_image")
            question = body.get("question")
            if image is None:
                raise ValueError("'image' is required (URL, data URI, or base64)")
            if not isinstance(question, dict):
                raise ValueError("'question' is required and must be a choice question object")
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _run_step() -> Dict[str, Any]:
            with worker.lock:
                frames = 2 if prev_image is not None else 1
                step = worker.get_static_step(question, frames=frames)
                im = load_image(
                    image,
                    allow_url=worker.allow_url,
                    allow_local_path=worker.allow_local_paths,
                )
                arr = np.asarray(im, dtype=np.uint8)
                prev_arr = None
                if prev_image is not None:
                    pim = load_image(
                        prev_image,
                        allow_url=worker.allow_url,
                        allow_local_path=worker.allow_local_paths,
                    )
                    prev_arr = np.asarray(pim, dtype=np.uint8)
                t0 = time.perf_counter()
                ans = step.answer(arr, prev_frame=prev_arr)
                infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "answer": ans,
                    "infer_ms": infer_ms,
                    "cuda_graph": step.graph is not None,
                    "calls": step.calls,
                    "model": "vision",
                }

        try:
            res = await asyncio.get_running_loop().run_in_executor(worker.executor, _run_step)
        except (ValueError, TypeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"vision step failed: {exc}") from exc
        return JSONResponse(res)

    return app


def main() -> int:
    p = argparse.ArgumentParser(description="Local FastAPI worker for Laya Vision (image + text)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7886)
    p.add_argument("--model", default=DEFAULT_VLM_MODEL, help="Local checkpoint dir or HF repo ID")
    p.add_argument("--device", default="auto", help="cuda:0, cuda:1, cpu, or auto")
    p.add_argument("--dtype", default="auto", help="auto (fp16 on Turing, bf16 on Ampere+), fp16, bf16, fp32")
    p.add_argument("--preprocess", default="gpu", choices=["gpu", "processor"])
    p.add_argument("--lazy", action="store_true", help="Defer model load until first vision request")
    p.add_argument("--idle-unload-secs", type=int, default=0, help="Auto-unload VRAM after N idle seconds (0=never)")
    p.add_argument("--disable-url", action="store_true", help="Disallow http(s):// image URLs")
    p.add_argument("--allow-local-paths", action="store_true", help="Allow local filesystem image paths over HTTP")
    args = p.parse_args()

    # Keep CPU fallback on processor if running without CUDA
    preprocess = args.preprocess
    if args.device == "cpu" or (args.device == "auto" and not torch.cuda.is_available()):
        preprocess = "gpu" if args.preprocess == "gpu" else "processor"

    worker = VisionWorkerState(
        model_path=args.model,
        device=args.device,
        dtype=args.dtype,
        preprocess=preprocess,
        allow_url=not args.disable_url,
        allow_local_paths=args.allow_local_paths,
        preload=not args.lazy,
        idle_unload_secs=args.idle_unload_secs,
    )
    app = create_app(worker)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
