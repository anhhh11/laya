"""Tests for the Triton + CUTLASS + CUDA Graphs backend and serving optimizations.

Covers:
1. Backend registry wiring (`triton`, aliases, `auto_policy`).
2. Opt-in cross-request question token cache (`LAYA_QUESTION_CACHE_SIZE`).
3. HTTP serving knobs (`LAYA_BACKEND`, `LAYA_MICROBATCH_MS` coalescing & error isolation,
   `LAYA_DEVICES` multi-worker dispatch).
4. Optional CUDA integration smoke when running on a CUDA GPU with local checkpoints.
"""
import asyncio
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from laya import backends
from laya.common import (
    _PERSISTENT_Q_CACHE,
    _encode_question_text,
    _persistent_question_cache_limit,
)


class _CountingTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(text)
        toks = [1000 + (abs(hash(w)) % 5000) for w in text.split()] or [1001]
        return {"input_ids": toks}


class TestTritonRegistry(unittest.TestCase):
    def test_aliases_and_names(self):
        self.assertIn("triton", backends.NAMES)
        for alias in ("triton", "TRITON", "fast-triton", "cuda-triton"):
            self.assertEqual(backends.normalise(alias), "triton")

    def test_auto_policy_prefers_triton_when_tilelang_absent(self):
        import types
        import torch

        fake_agent = types.SimpleNamespace(
            parallel_options=False,
            device=torch.device("cuda:0"),
            dtype=torch.float16,
            model=types.SimpleNamespace(
                encoder=types.SimpleNamespace(config=types.SimpleNamespace(model_type="modernbert"))
            ),
        )
        with mock.patch("laya.backends.tilelang_available", return_value=False), \
             mock.patch("laya.backends.triton_available", return_value=True):
            chosen = backends.auto_policy(fake_agent)
            self.assertEqual(chosen, "triton")

        with mock.patch("laya.backends.tilelang_available", return_value=False), \
             mock.patch("laya.backends.triton_available", return_value=False):
            chosen = backends.auto_policy(fake_agent)
            self.assertEqual(chosen, "compile")


class TestQuestionTokenCache(unittest.TestCase):
    def tearDown(self):
        _PERSISTENT_Q_CACHE.clear()

    def test_disabled_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LAYA_QUESTION_CACHE_SIZE", None)
            _PERSISTENT_Q_CACHE.clear()
            self.assertEqual(_persistent_question_cache_limit(), 0)
            tok = _CountingTokenizer()
            _encode_question_text(tok, "Pick intent", add_special_tokens=False)
            n1 = len(tok.calls)
            _encode_question_text(tok, "Pick intent", add_special_tokens=False)
            self.assertEqual(len(tok.calls), 2 * n1)
            self.assertEqual(len(_PERSISTENT_Q_CACHE), 0)

    def test_enabled_reuses_and_bounds_lru(self):
        with mock.patch.dict(os.environ, {"LAYA_QUESTION_CACHE_SIZE": "2"}):
            _PERSISTENT_Q_CACHE.clear()
            tok = _CountingTokenizer()

            p1a = _encode_question_text(tok, "Intent one", add_special_tokens=False)
            calls_after_q1 = len(tok.calls)
            p1b = _encode_question_text(tok, "Intent one", add_special_tokens=False)
            self.assertEqual(len(tok.calls), calls_after_q1)
            self.assertEqual(p1a, p1b)
            # Returned lists must be isolated copies (mutating one cannot corrupt cache)
            p1a.append(999999)
            self.assertNotIn(999999, _encode_question_text(tok, "Intent one", add_special_tokens=False))

            # LRU eviction at maxsize=2
            _encode_question_text(tok, "Intent two", add_special_tokens=False)
            _encode_question_text(tok, "Confidence score", add_special_tokens=False)
            self.assertEqual(len(_PERSISTENT_Q_CACHE), 2)
            # "Intent one" was evicted, so encoding it again invokes tokenizer
            before = len(tok.calls)
            _encode_question_text(tok, "Intent one", add_special_tokens=False)
            self.assertGreater(len(tok.calls), before)


class TestServeOptimizations(unittest.TestCase):
    def test_resolve_backend_validation(self):
        from laya.serve import _resolve_backend

        with mock.patch.dict(os.environ, {"LAYA_BACKEND": "triton"}):
            self.assertEqual(_resolve_backend(), "triton")
        with mock.patch.dict(os.environ, {"LAYA_BACKEND": "auto"}):
            self.assertEqual(_resolve_backend(), "auto")
        with mock.patch.dict(os.environ, {"LAYA_BACKEND": "not-a-backend"}):
            with self.assertRaises(SystemExit):
                _resolve_backend()

    def test_microbatch_coalescing_and_error_isolation(self):
        try:
            import httpx
        except ImportError:
            self.skipTest("httpx not installed")
        from laya.serve import create_app

        class BatchFakeRouter:
            loaded = ["english"]
            loaded_revisions = {"english": "test"}

            def __init__(self):
                self.batch_sizes = []
                self.single_calls = 0

            def predict(self, state, questions, model=None, **kwargs):
                self.single_calls += 1
                if state == "BAD":
                    raise ValueError("bad state")
                return {
                    "model": model or "english",
                    "answers": {k: {"type": "choice", "choice": "yes", "confidence": 0.9,
                                    "probabilities": {"yes": 0.9, "no": 0.1}}
                                for k in questions},
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                }

            def predict_batch(self, requests, **kwargs):
                self.batch_sizes.append(len(requests))
                time.sleep(0.01)
                out = []
                for req in requests:
                    if req["state"] == "BAD":
                        raise ValueError("bad state")
                    out.append({
                        "model": req.get("model") or "english",
                        "answers": {k: {"type": "choice", "choice": "yes", "confidence": 0.9,
                                        "probabilities": {"yes": 0.9, "no": 0.1}}
                                    for k in req["questions"]},
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    })
                return out

        fake = BatchFakeRouter()
        q = {"q1": {"type": "choice", "instructions": "Proceed?", "criteria": {"yes": None, "no": None}}}

        async def _run():
            with mock.patch.dict(os.environ, {"LAYA_MICROBATCH_MS": "15", "LAYA_MAX_CONCURRENT": "16"}):
                app = create_app(fake)
                async with app.router.lifespan_context(app):
                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        # Prime to exit idle state (>50ms skip)
                        r0 = await client.post("/v1/systemone", json={"state": "warm", "questions": q})
                        self.assertEqual(r0.status_code, 200)

                        # Fire 4 concurrent valid requests -> should coalesce
                        rs = await asyncio.gather(*[
                            client.post("/v1/systemone", json={"state": f"ok-{i}", "questions": q})
                            for i in range(4)
                        ])
                        self.assertTrue(all(r.status_code == 200 for r in rs))
                        self.assertTrue(any(sz > 1 for sz in fake.batch_sizes),
                                        f"expected coalesced batch > 1, got {fake.batch_sizes}")

                        # Fire 1 failing + 2 valid concurrently -> error isolated to the bad item
                        r_mix = await asyncio.gather(
                            client.post("/v1/systemone", json={"state": "BAD", "questions": q}),
                            client.post("/v1/systemone", json={"state": "good-1", "questions": q}),
                            client.post("/v1/systemone", json={"state": "good-2", "questions": q}),
                        )
                        self.assertEqual(r_mix[0].status_code, 422)
                        self.assertEqual(r_mix[1].status_code, 200)
                        self.assertEqual(r_mix[2].status_code, 200)

        asyncio.run(_run())

    def test_multi_device_dispatch(self):
        try:
            import httpx
        except ImportError:
            self.skipTest("httpx not installed")
        from laya.serve import create_app

        class WorkerFakeRouter:
            loaded = ["english"]
            loaded_revisions = {"english": "test"}

            def __init__(self, dev):
                self.dev = dev
                self.count = 0
                self.lock = threading.Lock()

            def predict(self, state, questions, model=None, **kwargs):
                time.sleep(0.03)
                with self.lock:
                    self.count += 1
                return {
                    "model": self.dev,
                    "answers": {k: {"type": "choice", "choice": "yes", "confidence": 0.9,
                                    "probabilities": {"yes": 0.9, "no": 0.1}}
                                for k in questions},
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                }

        built = []

        def _fake_build(device_override=None):
            r = WorkerFakeRouter(device_override or "cpu")
            built.append(r)
            return r

        q = {"q1": {"type": "choice", "instructions": "Proceed?", "criteria": {"yes": None, "no": None}}}

        async def _run():
            with mock.patch.dict(os.environ, {"LAYA_DEVICES": "cpu,cpu", "LAYA_MICROBATCH_MS": "0"}), \
                 mock.patch("laya.serve.build_router", side_effect=_fake_build):
                app = create_app()
                async with app.router.lifespan_context(app):
                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        rs = await asyncio.gather(*[
                            client.post("/v1/systemone", json={"state": f"s-{i}", "questions": q})
                            for i in range(4)
                        ])
                        self.assertTrue(all(r.status_code == 200 for r in rs))
                        self.assertEqual(len(built), 2)
                        self.assertGreater(built[0].count, 0)
                        self.assertGreater(built[1].count, 0)

        asyncio.run(_run())


class TestForwardProbsIntegration(unittest.TestCase):
    def test_collate_inference_produces_int32_lens_and_agent_calls_forward_probs(self):
        import numpy as np
        import torch
        from laya.agent import Agent
        from laya.common import collate_items

        batch = collate_items(
            [[{"ids": [101, 200, 102], "markers": [1, 2], "qtype": 0}]],
            pad_id=0,
            inference=True,
        )
        self.assertIn("lens", batch)
        self.assertEqual(batch["lens"].dtype, torch.int32)
        self.assertEqual(batch["lens"].tolist(), [3])

        captured = {}

        class FakeTritonBackend:
            name = "triton"
            max_len = 512

            def forward_probs(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=None):
                captured["lens"] = lens.tolist() if lens is not None else None
                captured["is_cpu"] = not input_ids.is_cuda
                logits = torch.tensor([[1.5, -0.5]], dtype=torch.float32)
                act_probs = torch.tensor([[0.8, 0.1, 0.1]], dtype=torch.float32)
                return logits, act_probs

        dummy = Agent.__new__(Agent)
        dummy._backend = FakeTritonBackend()
        dummy.device = torch.device("cuda:0")
        dummy._amp_failures = 2
        from contextlib import nullcontext

        class _DummyGate:
            read_lock = staticmethod(nullcontext)

        dummy._gate = _DummyGate()
        logits_np, act_np = dummy._forward(batch)
        self.assertEqual(captured["lens"], [3])
        self.assertTrue(captured["is_cpu"])
        self.assertEqual(dummy._amp_failures, 0)
        np.testing.assert_allclose(logits_np, [[1.5, -0.5]], rtol=1e-6)
        np.testing.assert_allclose(act_np, [[0.8, 0.1, 0.1]], rtol=1e-6)


class TestTritonCudaSmoke(unittest.TestCase):
    def test_triton_cuda_parity_and_uninstall(self):
        import numpy as np
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        ckpt = Path("/opt/laya/models")
        if not ckpt.is_dir():
            self.skipTest("local checkpoint not present")
        from laya import Agent
        from laya.fast_triton import _DEVICE_GRAPH_POOLS

        agent = Agent(str(ckpt), device="cuda:0", backend="eager")
        q = {
            "intent": {
                "type": "choice",
                "instructions": "What does the user want?",
                "criteria": {"refund": "wants money back", "status": "asks order status", "upgrade": "wants plan upgrade"},
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["low", "normal", "elevated", "high", "critical"],
            },
        }
        state = "My order #4421 arrived broken and I want my money back right away."
        ref = agent.predict(state, q)
        ref_batch = agent.predict_batch([state, "Where is my shipment #9910?"], q)
        agent.set_backend("triton")
        self.assertEqual(agent.backend, "triton")
        self.assertIn(0, _DEVICE_GRAPH_POOLS)
        tri = agent.predict(state, q)
        tri_batch = agent.predict_batch([state, "Where is my shipment #9910?"], q)
        self.assertEqual(ref["answers"]["intent"]["choice"], tri["answers"]["intent"]["choice"])
        self.assertAlmostEqual(ref["answers"]["urgency"]["score"], tri["answers"]["urgency"]["score"], delta=0.05)
        for rb, tb in zip(ref_batch, tri_batch):
            self.assertEqual(rb["answers"]["intent"]["choice"], tb["answers"]["intent"]["choice"])

        # Direct forward vs forward_probs parity on the active TritonBackend
        from laya.common import QTYPES, build_sequence, collate_items

        items = []
        for qid in q:
            qq = agent._to_internal(q[qid])
            seq, m = build_sequence(agent.tok, state, qq, agent.cfg["max_len"], agent.cfg["head_max_len"])
            items.append({"ids": seq, "markers": m, "qtype": QTYPES[qq["t"]]})
        b = collate_items([items], agent.tok.pad_token_id, inference=True)
        lg_cpu, ap_cpu = agent._backend.forward_probs(
            b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"], lens=b["lens"]
        )
        lg_gpu, al_gpu = agent._backend.forward(
            b["input_ids"].to("cuda:0"),
            b["attention_mask"].to("cuda:0"),
            b["marker_pos"].to("cuda:0"),
            b["marker_mask"].to("cuda:0"),
            b["qtype"].to("cuda:0"),
        )
        np.testing.assert_allclose(lg_cpu.numpy(), lg_gpu.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(ap_cpu.numpy(), torch.softmax(al_gpu.float(), -1).cpu().numpy(), atol=1e-4, rtol=1e-4)

        agent.set_backend("eager")
        self.assertEqual(agent.backend, "eager")
        post = agent.predict(state, q)
        self.assertEqual(ref["answers"]["intent"]["choice"], post["answers"]["intent"]["choice"])


if __name__ == "__main__":
    unittest.main()
