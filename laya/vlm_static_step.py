"""Single-CUDA-Graph fixed-question vision stepping for real-time game loops.

Adapted from r33drichards/laya-vision (Apache 2.0). When every frame asks the same `choice`
question (fixed instructions and button criteria), every tensor shape is constant, so resize ->
SigLIP -> connector -> image splice -> SmolLM2 -> decision head can be captured once into a
single CUDA Graph and replayed per frame (`3.4x-5.0x` faster at batch 1 in FP16/BF16).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .common import QTYPES, answer_confidence, confidence_from_probs, temp_bucket
from .confidence import jev_confidence
from .vlm import (
    PREFIX_TEXT,
    VLMAgent,
    _render_vlm_options,
    build_vlm_inputs,
    collate_vlm,
    option_block_mask,
    vlm_prefix,
)
from .vlm_preprocess import prefix_ids


class StaticStep:
    """Captured CUDA Graph stepper for one fixed `choice` question and fixed frame shape."""

    def __init__(
        self,
        agent: VLMAgent,
        question: Dict[str, Any],
        frames: int = 1,
        batch: int = 1,
        capture: Optional[bool] = None,
    ):
        model, enc = agent.model, agent.model.encoder
        if model.readout != "terminator" or not hasattr(enc, "connector"):
            raise ValueError("StaticStep supports causal SmolVLM checkpoints (readout='terminator') only")
        if agent.prep.split_edge:
            raise ValueError("StaticStep requires image_split_edge=0 (one view per image)")
        self.agent = agent
        self.model = model
        self.enc = enc
        self.prep = agent.prep
        self.frames = int(frames)
        self.batch = int(batch)
        self.dev = agent.device
        self.capture = (agent.device.type == "cuda") if capture is None else bool(capture)

        q = VLMAgent._to_internal(question)
        if q["t"] != "choice":
            raise ValueError("StaticStep requires a 'choice' question, got %r" % q["t"])
        self.k = len(_render_vlm_options(q))
        self.keys = list(q["crit"].keys()) if isinstance(q["crit"], dict) else [str(x) for x in q["crit"]]

        ids = prefix_ids(agent.processor, PREFIX_TEXT, self.frames, agent.prep.image_seq_len)
        prefix = {"ids": ids, "pixel_values": None, "pixel_attention_mask": None, "n_images": self.frames}
        max_len = int(agent.cfg.get("max_len", 1024))
        head_max_len = int(agent.cfg.get("head_max_len", 256))
        it = build_vlm_inputs(agent.processor, {}, q, max_len, head_max_len, prefix=prefix, readout="terminator")
        it["qtype"] = QTYPES["choice"]

        pad_id = agent.processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = agent.processor.tokenizer.eos_token_id or 0
        b = collate_vlm([it] * self.batch, pad_id, with_pixels=False)
        self.b = {k: v.to(self.dev) for k, v in b.items() if torch.is_tensor(v)}
        self.ids = self.b["input_ids"]
        self.img_pos = (self.ids[0] == enc.config.image_token_id).nonzero()[:, 0]
        self.position_ids = torch.arange(self.ids.shape[1], device=self.dev)[None].expand(self.batch, -1)
        self.attn = None
        if model.option_attention == "block":
            self.attn = option_block_mask(self.b["attention_mask"], self.b["option_span"], enc.dtype)

        t = agent.temperature_by_options.get(temp_bucket(QTYPES["choice"], self.k), agent.temperature[QTYPES["choice"]])
        self.t = max(1e-3, float(t))
        self._shape: Optional[tuple] = None
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.out: Optional[tuple] = None
        self.calls = 0

    def _setup(self, shape: tuple) -> None:
        S, n = self.prep.image_size, self.batch * self.frames
        if self.prep.on_gpu:
            self.inp = torch.zeros((n,) + tuple(shape), dtype=torch.uint8, device=self.dev)
        else:
            self.inp = torch.zeros((n, 3, S, S), dtype=self.enc.dtype, device=self.dev)
        pv = torch.ones((1, 1, 3, S, S), dtype=self.enc.dtype, device=self.dev)
        got: Dict[str, torch.Tensor] = {}
        emb = self.enc.vision_model.embeddings.position_embedding
        hook = emb.register_forward_hook(lambda _m, inp, _o: got.update(pos=inp[0][:1].clone()))
        try:
            self.model._image_features(pv, torch.ones((1, 1, S, S), dtype=torch.bool, device=self.dev))
        finally:
            hook.remove()
        self.pos = got["pos"]
        self.text_emb = self.enc.get_input_embeddings()(self.ids)
        self._shape = tuple(shape)
        self.graph = None

    def _pixels(self) -> torch.Tensor:
        if self.prep.on_gpu:
            pv, _ = self.prep.pixel_values(self.inp, dtype=self.enc.dtype)
            return pv
        return self.inp

    def _step(self):
        enc, model, b = self.enc, self.model, self.b
        vm = enc.vision_model
        x = vm.embeddings.patch_embedding(self._pixels()).flatten(2).transpose(1, 2)
        x = vm.encoder(inputs_embeds=x + vm.embeddings.position_embedding(self.pos)).last_hidden_state
        x = vm.post_layernorm(x)
        feats = enc.connector(x).reshape(self.batch, -1, self.text_emb.shape[-1])
        emb = self.text_emb.clone()
        emb[:, self.img_pos] = feats.to(emb.dtype)
        h = enc.text_model(
            inputs_embeds=emb,
            attention_mask=self.attn,
            position_ids=self.position_ids,
            use_cache=False,
        ).last_hidden_state

        attention_mask, marker_pos, marker_mask = b["attention_mask"], b["marker_pos"], b["marker_mask"]
        h = h.float() + model.type_emb(b["qtype"])[:, None, :]
        if model.head is not None:
            pad = ~attention_mask.bool()
            for layer in model.head.layers:
                h = layer(h, src_key_padding_mask=pad)
        m = torch.gather(h, 1, marker_pos[:, :, None].expand(-1, -1, h.size(-1)))
        logits = model.scorer(m).squeeze(-1).float().masked_fill(~marker_mask, -1e4)
        p = torch.softmax(logits, dim=-1)
        k = marker_mask.sum(dim=-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1) / torch.log(k)
        top2 = p.topk(2, dim=-1).values
        feats_act = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], dim=-1)
        last = attention_mask.sum(dim=-1) - 1
        pooled = h[torch.arange(h.size(0), device=h.device), last]
        act = model.act_head(torch.cat([pooled, feats_act], dim=-1))
        return (torch.softmax(logits[:, : self.k] / self.t, dim=-1), torch.softmax(act.float(), dim=-1)[:, 0])

    def _capture(self) -> None:
        with torch.cuda.device(self.dev):
            s = torch.cuda.Stream(self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream(self.dev).wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._step()

    def _load(self, images: List[np.ndarray]) -> None:
        if self.prep.on_gpu:
            src = torch.stack([torch.from_numpy(np.array(f, dtype=np.uint8, copy=True)) for f in images])
            self.inp.copy_(src, non_blocking=True)
        else:
            pv = torch.cat([vlm_prefix(self.agent.processor, [f], self.prep)["pixel_values"] for f in images])
            self.inp.copy_(pv.to(self.enc.dtype), non_blocking=True)

    @torch.no_grad()
    def probs(
        self,
        frames: Sequence[np.ndarray],
        prev_frames: Optional[Sequence[np.ndarray]] = None,
        return_act: bool = False,
    ):
        if len(frames) != self.batch:
            raise ValueError("StaticStep built for batch=%d, got %d frames" % (self.batch, len(frames)))
        if (prev_frames is not None) != (self.frames == 2):
            raise ValueError("StaticStep built for %d frame(s) per decision" % self.frames)
        images = [
            f
            for j in range(len(frames))
            for f in ((frames[j],) if prev_frames is None else (prev_frames[j], frames[j]))
        ]
        shape = np.asarray(images[0]).shape
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)
        if shape != self._shape:
            self._setup(shape)
        self._load(images)
        if self.capture and self.graph is None:
            self._capture()
        if self.graph is not None:
            self.graph.replay()
            p, act = self.out
        else:
            p, act = self._step()
        self.calls += 1
        p_np = p.cpu().numpy()
        return (p_np, act.cpu().numpy()) if return_act else p_np

    def answer(self, frame: np.ndarray, prev_frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        p, act = self.probs([frame], None if prev_frame is None else [prev_frame], return_act=True)
        p0 = p[0].astype(np.float64)
        ans: Dict[str, Any] = {
            "type": "choice",
            "choice": self.keys[int(p0.argmax())],
            "probabilities": {kk: round(float(v), 4) for kk, v in zip(self.keys, p0)},
            "confidence": round(float(confidence_from_probs(p0, self.k)), 4),
            "answer_confidence": round(float(answer_confidence(p0, self.k)), 4),
            "action": {"act_probability": round(float(act[0]), 4)},
        }
        jev = jev_confidence(ans)
        if jev is not None:
            ans["x_jev_confidence"] = round(float(jev), 4)
        return ans


__all__ = ["StaticStep"]
