from pathlib import Path

import numpy as np
import pytest
import skia

from core.image.image_utils import estimate_glyph_size, padded_safe_area_mask
from core.services import translation as tr
from core.text import layout_engine as le, text_processing as tp, text_renderer as renderer
from core.text.drawing_engine import load_font_resources


def test_em_dash_and_non_cjk_punctuation():
    assert tp._split_after_em_dash("Không—gì") == [
        "Không—",
        tp.NO_SPACE_BEFORE_MARKER + "gì",
    ]
    assert tp._split_after_em_dash("—gì") == ["—gì"]
    assert tp._split_after_em_dash("Không—!") == ["Không—!"]
    assert tp._split_after_em_dash("A——B") == [
        "A——",
        tp.NO_SPACE_BEFORE_MARKER + "B",
    ]
    assert tp.tokenize_styled_text("**Khoan—đi!**") == [
        ("**Khoan—**", True),
        (tp.NO_SPACE_BEFORE_MARKER + "**đi!**", True),
    ]
    assert (
        tr._normalize_translation_punctuation("Chờ đã… ư～ ‥", "Vietnamese")
        == "Chờ đã... ư~ .."
    )
    assert tr._normalize_translation_punctuation("待って… わ〜", "Japanese") == "待って… わ〜"
    assert 'text.replace("—", "-")' not in Path("core/text/text_renderer.py").read_text(
        encoding="utf-8"
    )


def test_real_skia_harfbuzz_glyph_ink_spike_collision():
    font_candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\DejaVuSans.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), None)
    if font_path is None:
        pytest.skip("No system TTF font available")
    _, typeface, hb_face = load_font_resources(font_path)

    safe_clean = np.zeros((160, 220), dtype=np.uint8)
    safe_clean[20:140, 20:200] = 255
    padded_ok = padded_safe_area_mask(safe_clean, 4.0)
    assert padded_ok[22, 100] == 0 and padded_ok[80, 100] == 255

    safe_spike = padded_ok.copy()
    safe_spike[75:140, 102:118] = 0

    metrics = skia.Font(typeface, 28).getMetrics()
    line_w = le.calculate_styled_line_width("ẮỔỂ", 28, {"regular": hb_face}, {})
    ink_path = le._styled_line_ink_path("ẮỔỂ", line_w, 28, {"regular": hb_face}, {})
    assert ink_path is not None and not ink_path.isEmpty()

    lines_data = [{"text_with_markers": "ẮỔỂ", "width": line_w}]
    assert (
        le._check_collision(
            lines_data, [ink_path], (40, 40), padded_ok, 34.0, metrics, (140, 80)
        )
        is False
    )
    assert (
        le._check_collision(
            lines_data, [ink_path], (40, 40), safe_spike, 34.0, metrics, (140, 80)
        )
        is True
    )


def test_cjk_auto_vertical_guard_and_thin_ink_contrast():
    assert renderer._is_pure_ellipsis_text("…") is True
    assert renderer._is_pure_ellipsis_text("......") is True
    assert renderer._is_pure_ellipsis_text("a...") is False
    assert renderer._is_cjk_vertical_text("大丈夫") is True
    assert renderer._is_cjk_vertical_text("Đi!") is False
    assert renderer._should_try_auto_vertical_text("Đi!", 50, 200) is False
    assert renderer._should_try_auto_vertical_text("大丈夫", 50, 200) is True
    assert renderer._should_try_auto_vertical_text("...", 50, 200) is True

    gray = np.full((80, 80), 250, dtype=np.uint8)
    gray[25:45, 30:36] = 160
    bmask = np.full((80, 80), 255, dtype=np.uint8)
    assert estimate_glyph_size(gray, (0, 0, 80, 80), bmask, full_width=True) is not None
    assert estimate_glyph_size(gray, (0, 0, 80, 80), bmask, full_width=False) is None
