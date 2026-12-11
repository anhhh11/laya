"""Backend adapter for the Fused Triton + cuBLAS + Static CUDA Graphs fast path."""
import torch

from .base import Backend, BackendUnavailable

# Common single, 3-question, and coalesced microbatch shapes to pre-capture CUDA graphs at startup
DEFAULT_WARMUP_SHAPES = (
    (1, 72, 4),
    (3, 72, 4),
    (4, 128, 4),
    (12, 72, 4),
    (24, 72, 4),
    (48, 72, 4),
    (4, 256, 4),
    (4, 512, 4),
)


class TritonBackend(Backend):
    name = "triton"

    def __init__(self, agent, use_graphs: bool = True, verbose: bool = False,
                 offload_eager: bool = True, fp16_accumulation=None, quant=None):
        super().__init__(agent)
        self.use_graphs = bool(use_graphs)
        self.verbose = bool(verbose)
        self.offload_eager = bool(offload_eager)
        self.fp16_accumulation = fp16_accumulation
        self.quant = quant
        self.fast = None

    def _install(self):
        agent = self.agent
        if agent.device.type != "cuda":
            raise BackendUnavailable("needs a CUDA device")
        if agent.dtype not in (torch.bfloat16, torch.float16):
            raise BackendUnavailable(
                "the Triton kernels need bf16 or fp16 and the agent runs %s" % (agent.dtype,)
            )
        if getattr(getattr(self.model.encoder, "config", None), "model_type", None) != "modernbert":
            raise BackendUnavailable(
                "the kernels implement a ModernBERT-family encoder, got %r"
                % getattr(self.model.encoder.config, "model_type", None)
            )
        try:
            import triton  # noqa: F401
        except Exception as e:
            raise BackendUnavailable("triton is not installed: %s" % e)
        try:
            from ..fast_triton import FastTritonLaya

            self.fast = FastTritonLaya(
                self.model,
                max_len=agent.cfg.get("max_len", 512),
                use_graphs=self.use_graphs,
                verbose=self.verbose,
                dtype=agent.dtype,
                offload_eager=self.offload_eager,
                fp16_accumulation=self.fp16_accumulation,
                device=agent.device,
                quant=self.quant,
            )
        except Exception as e:
            raise BackendUnavailable(e)
        self.max_len = self.fast.max_len

    def _uninstall(self):
        if self.fast is not None:
            self.fast.close()
            self.fast = None

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder=False):
        return self.fast.forward(input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder)

    def forward_probs(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=None):
        return self.fast.forward_probs(input_ids, attention_mask, marker_pos, marker_mask, qtype, lens=lens)

    def warmup(self, shapes=None) -> float:
        return self.agent.warmup(shapes if shapes is not None else DEFAULT_WARMUP_SHAPES)
