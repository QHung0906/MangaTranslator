import numpy as np
import pytest
from PIL import Image

import core.outside_text_processor as otp
from core import pipeline
from core.config import MangaTranslatorConfig, RenderingConfig
from utils.exceptions import RenderingError

BOX = (100, 100, 220, 180)
CORNERS = [(102, 102), (217, 102), (102, 177), (217, 177)]
CENTER = (160, 140)
WHITE = 255


def _page():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(110, 190, size=(300, 400, 3), dtype=np.uint8))


def _item_with_pending_fill(tilt_deg: float = 20.0):
    return {
        "bbox": BOX,
        "tilt_deg": tilt_deg,
        "tilt_conf": 1.0,
        "pending_fill": otp._PendingOsbFill(
            color=(255, 255, 255),
            box=BOX,
            tilt_deg=tilt_deg,
            bubble_mask=None,
        ),
    }


def _is_white(arr: np.ndarray, x: int, y: int) -> bool:
    return bool((arr[y, x] == WHITE).all())


def test_fill_turns_upright_when_only_upright_text_fits(monkeypatch):
    def fake_render(pil_image, rotation_deg=0.0, layout_only=False, **kwargs):
        if abs(rotation_deg) > 0.01:
            raise RenderingError("Text too large at tilted angle")
        return Image.new("RGBA", (1, 1))

    monkeypatch.setattr(pipeline, "render_text_skia", fake_render)
    page = _page()
    item = _item_with_pending_fill(20.0)
    out_img, attempts = pipeline._select_and_paint_osb_fill(
        pil_image=page,
        bubble=item,
        text="HELLO",
        bbox=BOX,
        font_dir="./fonts",
        cleaned_mask=None,
        bubble_color_bgr=(255, 255, 255),
        render_config=RenderingConfig(),
        verbose=False,
        bubble_id="1",
        rotation_deg=20.0,
        vertical_stack=False,
        text_color_rgb=(0, 0, 0),
        text_bg_rgb=None,
        osb_padding_pixels=4.0,
    )
    out = np.asarray(out_img.convert("RGB"))
    assert attempts[0][0] == 0.0
    x0, y0, x1, y1 = BOX
    assert (out[y0:y1, x0:x1] == WHITE).all()
    assert "pending_fill" not in item


def test_fill_follows_tilt_when_tilted_text_fits(monkeypatch):
    monkeypatch.setattr(
        pipeline, "render_text_skia", lambda **kwargs: Image.new("RGBA", (1, 1))
    )
    page = _page()
    item = _item_with_pending_fill(20.0)
    out_img, attempts = pipeline._select_and_paint_osb_fill(
        pil_image=page,
        bubble=item,
        text="HELLO",
        bbox=BOX,
        font_dir="./fonts",
        cleaned_mask=None,
        bubble_color_bgr=(255, 255, 255),
        render_config=RenderingConfig(),
        verbose=False,
        bubble_id="1",
        rotation_deg=20.0,
        vertical_stack=False,
        text_color_rgb=(0, 0, 0),
        text_bg_rgb=None,
        osb_padding_pixels=4.0,
    )
    out = np.asarray(out_img.convert("RGB"))
    assert attempts[0] == (20.0, False)
    assert _is_white(out, *CENTER)
    assert not any(_is_white(out, x, y) for x, y in CORNERS)


def test_unrendered_text_painted_at_detected_tilt():
    page = _page()
    item = _item_with_pending_fill(20.0)
    out = np.asarray(otp.paint_pending_osb_fills(page, [item]).convert("RGB"))
    assert _is_white(out, *CENTER)
    assert not any(_is_white(out, x, y) for x, y in CORNERS)


@pytest.mark.parametrize("rot", [20.0, -25.0])
def test_tilted_fill_clipped_strictly_to_text_box(rot):
    page = _page()
    item = _item_with_pending_fill(rot)
    out = np.asarray(otp.paint_pending_osb_fill(page, item, rot).convert("RGB"))
    orig = np.asarray(page)
    x0, y0, x1, y1 = BOX
    outside = np.ones(orig.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    np.testing.assert_array_equal(out[outside], orig[outside])


def test_restored_original_patch_clears_pending_fill():
    item = _item_with_pending_fill(20.0)
    item.pop("pending_fill", None)
    page = _page()
    out = otp.paint_pending_osb_fill(page, item, 0.0)
    assert out is page
