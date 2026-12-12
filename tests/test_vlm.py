"""Unit tests for Laya Vision preprocessing, URL/base64/PIL image loading, block masks, and lazy imports.

Run: python tests/test_vlm.py
"""
from __future__ import annotations

import base64
import http.server
import io
import os
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import laya  # noqa: E402
from laya.vlm import (  # noqa: E402
    load_image,
    option_block_mask,
    resolve_vlm_dtype,
    shared_prefix_len,
    split_state,
)
from laya.vlm_preprocess import ImagePrep, as_uint8_chw  # noqa: E402


def _png_bytes(w: int = 32, h: int = 24, color=(200, 40, 20)) -> bytes:
    im = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_lazy_exports():
    assert "VLMAgent" in laya.__all__
    assert "load_vlm" in laya.__all__
    assert "StaticStep" in laya.__all__
    assert callable(laya.load_vlm)


def test_load_image_all_formats_including_url():
    png = _png_bytes(40, 30, (12, 180, 90))
    b64 = base64.b64encode(png).decode("ascii")
    data_uri = "data:image/png;base64," + b64

    # PIL
    pil = Image.open(io.BytesIO(png))
    assert load_image(pil).size == (40, 30)

    # ndarray
    arr = np.zeros((24, 32, 3), dtype=np.uint8)
    out_arr = load_image(arr)
    assert isinstance(out_arr, np.ndarray) and out_arr.shape == (24, 32, 3)

    # bytes
    assert load_image(png).size == (40, 30)

    # data URI & raw base64
    assert load_image(data_uri).size == (40, 30)
    assert load_image(b64).size == (40, 30)

    # local file path
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png)
        fpath = tf.name
    try:
        assert load_image(fpath).size == (40, 30)
        # allow_local_path=False must block filesystem paths
        blocked = False
        try:
            load_image(fpath, allow_local_path=False)
        except ValueError:
            blocked = True
        assert blocked, "expected ValueError when allow_local_path=False"
    finally:
        os.unlink(fpath)

    # http:// URL via ephemeral local HTTP server
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/img.png":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/img.png"
        loaded = load_image(url, allow_local_path=False)
        assert loaded.size == (40, 30)
        assert loaded.getpixel((5, 5)) == (12, 180, 90)

        imgs, text = split_state({"image": url, "text": "check status"}, allow_local_path=False)
        assert len(imgs) == 1 and imgs[0].size == (40, 30)
        assert text == "check status"

        # Invalid URL returns ValueError
        bad = False
        try:
            load_image(f"http://127.0.0.1:{port}/missing.png", allow_local_path=False)
        except ValueError:
            bad = True
        assert bad, "expected ValueError on 404 image URL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_image_prep_and_masks():
    prep = ImagePrep(image_size=512, backend="gpu", interpolation="processor")
    assert prep.image_seq_len == 64
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    chw = as_uint8_chw([frame])
    assert tuple(chw.shape) == (1, 3, 120, 160)
    pv, pam = prep.pixel_values(chw, dtype=torch.float32)
    assert tuple(pv.shape) == (1, 3, 512, 512)
    assert tuple(pam.shape) == (1, 512, 512)
    assert pam.all()
    assert abs(float(pv.mean()) - ((128.0 - 127.5) / 127.5)) < 1e-2

    # option_block_mask: causal prefix + bidirectional option block [4, 7)
    attn = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.long)
    span = torch.tensor([[4, 7]], dtype=torch.long)
    mask = option_block_mask(attn, span, torch.float32)
    assert tuple(mask.shape) == (1, 1, 8, 8)
    # Prefix token 1 cannot see token 2
    assert mask[0, 0, 1, 2] < -1e20
    # Option token 4 CAN see option token 6 (bidirectional block!)
    assert mask[0, 0, 4, 6] == 0.0
    # Padding column 7 is always masked
    assert (mask[0, 0, :, 7] < -1e20).all()

    # shared_prefix_len stops before option span under block attention
    rows = [
        {"ids": [1, 2, 3, 4, 5, 6, 7], "option_span": (4, 7)},
        {"ids": [1, 2, 3, 4, 6, 5, 7], "option_span": (4, 7)},
    ]
    assert shared_prefix_len(rows, n_min=2, block=True) == 4
    assert resolve_vlm_dtype("fp16", torch.device("cpu")) == torch.float32


if __name__ == "__main__":
    test_lazy_exports()
    test_load_image_all_formats_including_url()
    test_image_prep_and_masks()
    print("tests/test_vlm.py: ALL PASSED")
