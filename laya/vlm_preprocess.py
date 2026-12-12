"""Fast device-side image preprocessing for Laya Vision (SmolVLM / ModernVBERT).

Adapted from r33drichards/laya-vision (Apache 2.0). Both SmolVLM and ModernVBERT use
Idefics3 image preprocessing (512-pixel tiles, mean = std = 0.5, patch 16, pixel shuffle 4,
64 image tokens per tile).

Instead of running Hugging Face's two-hop CPU LANCZOS resize (`H×W -> 2048 -> 512`, ~12.7 ms),
`ImagePrep` composes both separable linear filters into a single cached `(Wh, Ww)` matrix pair
and executes `torch.einsum("ip,ncpq,jq->ncij", wh, x, ww)` directly on the model's device
(~0.4 ms on GPU).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

BACKENDS = ("processor", "gpu")
LINEAR_INTERPOLATIONS = ("processor", "lanczos")
TV_INTERPOLATIONS = ("bicubic", "bilinear", "nearest")
INTERPOLATIONS = LINEAR_INTERPOLATIONS + TV_INTERPOLATIONS

RESCALE_FACTOR = 1.0 / 255.0
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5
STAGE1 = 2048


@dataclass(frozen=True)
class ImagePrep:
    """Image resizing and normalization configuration persisted in `vlm_agent_config.json`."""

    image_size: int = 512
    backend: str = "gpu"
    interpolation: str = "processor"
    patch_size: int = 16
    scale_factor: int = 4
    split_edge: int = 0

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError("backend must be one of %s, got %r" % (BACKENDS, self.backend))
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError("interpolation must be one of %s, got %r" % (INTERPOLATIONS, self.interpolation))
        step = self.patch_size * self.scale_factor
        if self.image_size % step:
            raise ValueError("image_size %d must be a multiple of patch_size * scale_factor = %d"
                             % (self.image_size, step))
        if self.split_edge:
            if self.split_edge < self.image_size:
                raise ValueError("split_edge %d is below image_size %d; use 0 to turn splitting off"
                                 % (self.split_edge, self.image_size))
            if self.backend != "processor":
                raise ValueError("image splitting runs through the Hugging Face processor; pass preprocess='processor'")

    @property
    def image_seq_len(self) -> int:
        """Language-model tokens per image tile after pixel shuffle."""
        return (self.image_size // self.patch_size) ** 2 // (self.scale_factor ** 2)

    @property
    def on_gpu(self) -> bool:
        return self.backend == "gpu"

    @property
    def max_tiles(self) -> int:
        if not self.split_edge:
            return 1
        return math.ceil(self.split_edge / self.image_size) ** 2 + 1

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], default_backend: str = "gpu") -> "ImagePrep":
        split_edge = int(cfg.get("image_split_edge") or 0)
        return cls(
            image_size=int(cfg.get("image_size", 512)),
            backend=cfg.get("preprocess") or ("processor" if split_edge else default_backend),
            interpolation=cfg.get("image_interpolation", "processor"),
            split_edge=split_edge,
        )

    def to_config(self) -> Dict[str, Any]:
        return {
            "image_size": self.image_size,
            "preprocess": self.backend,
            "image_interpolation": self.interpolation,
            "image_split_edge": self.split_edge,
        }

    def apply(self, processor: Any) -> "ImagePrep":
        """Align the Hugging Face processor's token expansion and max image size with this prep."""
        processor.image_processor.max_image_size = {"longest_edge": self.image_size}
        processor.image_processor.size = {"longest_edge": self.split_edge or STAGE1}
        processor.image_seq_len = self.image_seq_len
        processor.laya_prep = self
        return self

    def check(self, processor: Any) -> None:
        """Validate that the loaded processor matches Idefics3 / SmolVLM / ModernVBERT normalization."""
        ip = processor.image_processor
        mean, std = np.atleast_1d(ip.image_mean), np.atleast_1d(ip.image_std)
        flat = lambda v: float(v.min()) if v.min() == v.max() else tuple(v)  # noqa: E731
        expected = [
            ("do_resize", ip.do_resize, True),
            ("do_rescale", ip.do_rescale, True),
            ("do_normalize", ip.do_normalize, True),
            ("do_convert_rgb", ip.do_convert_rgb, True),
            ("rescale_factor", float(ip.rescale_factor), RESCALE_FACTOR),
            ("image_mean", flat(mean), IMAGE_MEAN),
            ("image_std", flat(std), IMAGE_STD),
            ("max_image_size", ip.max_image_size.get("longest_edge"), self.image_size),
            ("size", _longest_edge(ip.size), self.split_edge or STAGE1),
            ("image_seq_len", processor.image_seq_len, self.image_seq_len),
        ]
        wrong = ["%s=%r (expected %r)" % (k, got, want) for k, got, want in expected if got != want]
        if wrong:
            raise ValueError(
                "device-side preprocessing assumes Idefics3 processor settings (SmolVLM / ModernVBERT); "
                + ", ".join(wrong)
            )

    def pixel_values(
        self,
        images: Any,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert uint8 image(s) (`[..., H, W, 3]` or `[..., 3, H, W]`) to normalized pixel_values + mask."""
        x = as_uint8_chw(images, device)
        lead, (c, h, w) = x.shape[:-3], x.shape[-3:]
        x = self._resize(x.reshape(-1, c, h, w))
        x = (x.to(dtype) - (IMAGE_MEAN / RESCALE_FACTOR)) / (IMAGE_STD / RESCALE_FACTOR)
        s = self.image_size
        mask = torch.ones(x.shape[0], s, s, dtype=torch.bool, device=x.device)
        return x.reshape(*lead, c, s, s), mask.reshape(*lead, s, s)

    def _resize(self, x: torch.Tensor) -> torch.Tensor:
        """Resize uint8 `[n, 3, H, W]` -> uint8 `[n, 3, image_size, image_size]`."""
        if self.interpolation in LINEAR_INTERPOLATIONS:
            wh, ww = resize_operator(
                x.shape[-2],
                x.shape[-1],
                self.image_size,
                self.interpolation,
                device=x.device,
                dtype=torch.float32,
            )
            y = torch.einsum("ip,ncpq,jq->ncij", wh, x.to(torch.float32), ww)
            return y.round_().clamp_(0, 255).to(torch.uint8)

        import torchvision.transforms.v2.functional as tvF
        from torchvision.transforms import InterpolationMode

        mode = {
            "bicubic": InterpolationMode.BICUBIC,
            "bilinear": InterpolationMode.BILINEAR,
            "nearest": InterpolationMode.NEAREST_EXACT,
        }[self.interpolation]
        return tvF.resize(x, [self.image_size, self.image_size], interpolation=mode, antialias=True)


def _longest_edge(size: Any) -> Optional[int]:
    if isinstance(size, dict):
        return size.get("longest_edge")
    return getattr(size, "longest_edge", None)


def _lanczos(x: torch.Tensor, a: float = 3.0) -> torch.Tensor:
    x = x.abs()
    out = torch.zeros_like(x)
    at_zero = x < 1e-12
    out[at_zero] = 1.0
    inside = (~at_zero) & (x < a)
    xs = x[inside]
    out[inside] = torch.sinc(xs) * torch.sinc(xs / a)
    return out


def _axis_weights(n_in: int, n_out: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if n_in == n_out:
        return torch.eye(n_in, dtype=dtype)
    scale = n_in / n_out
    stretch = max(1.0, scale)
    support = 3.0 * stretch
    centre = (torch.arange(n_out, dtype=dtype) + 0.5) * scale
    span = int(math.ceil(support)) * 2 + 2
    lo = torch.floor(centre - support + 0.5).clamp(min=0)
    idx = lo[:, None] + torch.arange(span, dtype=dtype)[None, :]
    w = _lanczos((idx + 0.5 - centre[:, None]) / stretch) * (idx < n_in)
    out = torch.zeros(n_out, n_in, dtype=dtype)
    out.scatter_add_(1, idx.clamp(0, n_in - 1).long(), w)
    return out / out.sum(1, keepdim=True)


def _stage1_size(h: int, w: int, longest: int = STAGE1) -> Tuple[int, int]:
    if h >= w:
        return longest, max(1, int(round(w * (longest / h))))
    return max(1, int(round(h * (longest / w)))), longest


@functools.lru_cache(maxsize=64)
def _resize_operator_cpu(h: int, w: int, size: int, interpolation: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if interpolation == "processor":
        h1, w1 = _stage1_size(h, w, STAGE1)
        wh = _axis_weights(h1, size) @ _axis_weights(h, h1)
        ww = _axis_weights(w1, size) @ _axis_weights(w, w1)
    elif interpolation == "lanczos":
        wh = _axis_weights(h, size)
        ww = _axis_weights(w, size)
    else:
        raise ValueError("not a linear interpolation: %r" % interpolation)
    return wh.float(), ww.float()


@functools.lru_cache(maxsize=64)
def _resize_operator_device(
    h: int, w: int, size: int, interpolation: str, device_str: str, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    wh, ww = _resize_operator_cpu(h, w, size, interpolation)
    dev = torch.device(device_str)
    return wh.to(device=dev, dtype=dtype), ww.to(device=dev, dtype=dtype)


def resize_operator(
    h: int,
    w: int,
    size: int,
    interpolation: str = "processor",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev_str = str(device) if device is not None else "cpu"
    return _resize_operator_device(int(h), int(w), int(size), interpolation, dev_str, dtype)


def _single_to_chw(img: Any) -> torch.Tensor:
    if torch.is_tensor(img):
        t = img
    else:
        arr = np.array(img, dtype=np.uint8, copy=True)
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.ndim != 3:
        raise ValueError("expected 3D image tensor (HWC or CHW), got shape %r" % (tuple(t.shape),))
    if t.shape[0] == 3:
        return t.contiguous()
    if t.shape[-1] == 3:
        return t.permute(2, 0, 1).contiguous()
    if t.shape[-1] == 4:
        return t[..., :3].permute(2, 0, 1).contiguous()
    raise ValueError("expected 3-channel RGB image, got shape %r" % (tuple(t.shape),))


def as_uint8_chw(images: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """Normalize PIL image, ndarray, torch tensor, or sequence of images into uint8 `[..., 3, H, W]`."""
    if torch.is_tensor(images):
        t = images
        if t.dtype != torch.uint8:
            raise TypeError("expected uint8 tensor, got %r" % (t.dtype,))
        if t.ndim >= 3 and t.shape[-1] == 3 and t.shape[-3] != 3:
            perm = list(range(t.ndim - 3)) + [t.ndim - 1, t.ndim - 3, t.ndim - 2]
            t = t.permute(*perm)
        t = t.contiguous()
        return t.to(device) if device is not None else t
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            t = _single_to_chw(images)
        else:
            t = torch.from_numpy(np.ascontiguousarray(images))
            if t.shape[-1] == 3 and t.shape[-3] != 3:
                perm = list(range(t.ndim - 3)) + [t.ndim - 1, t.ndim - 3, t.ndim - 2]
                t = t.permute(*perm).contiguous()
        return t.to(device) if device is not None else t
    if isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("images list must not be empty")
        stacked = torch.stack([_single_to_chw(im) for im in images], dim=0)
        return stacked.to(device) if device is not None else stacked
    t = _single_to_chw(images)
    return t.to(device) if device is not None else t


def prefix_ids(processor: Any, prefix_text: str, n_images: int, image_seq_len: int) -> List[int]:
    """Build exact Idefics3 / SmolVLM / ModernVBERT prefix token ids without touching pixels."""
    tok = processor.tokenizer
    fake_wrap = getattr(processor, "fake_image_token", "<fake_token_around_image>")
    global_tag = getattr(processor, "global_image_tag", "<global-img>")
    img_tok = getattr(processor, "image_token", "<image>")
    img_block = f"{fake_wrap}{global_tag}{img_tok * image_seq_len}{fake_wrap}"
    prompt = prefix_text + (img_block * n_images)
    return list(tok(prompt, add_special_tokens=False)["input_ids"])


__all__ = [
    "BACKENDS",
    "IMAGE_MEAN",
    "IMAGE_STD",
    "INTERPOLATIONS",
    "LINEAR_INTERPOLATIONS",
    "RESCALE_FACTOR",
    "STAGE1",
    "TV_INTERPOLATIONS",
    "ImagePrep",
    "as_uint8_chw",
    "prefix_ids",
    "resize_operator",
]
