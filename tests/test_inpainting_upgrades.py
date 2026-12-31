import base64
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
import torch
from PIL import Image

from core.image import inpainting as inp
from core.services import gemini_session_manager as gsm
from ui import settings_manager as sm
from utils.endpoints import _http, google as g_ep, image_edit
from utils.exceptions import TranslationError


def test_google_continuation_and_retry_statuses():
    expected_codes = {
        408,
        429,
        500,
        502,
        503,
        504,
        520,
        521,
        522,
        523,
        524,
        525,
        526,
        529,
    }
    assert expected_codes.issubset(_http.RETRY_STATUSES)

    r1 = MagicMock()
    r1.raise_for_status.return_value = None
    r1.json.return_value = {
        "candidates": [
            {
                "finishReason": "CONTINUATION",
                "continuationToken": "tok-123",
                "content": {
                    "parts": [
                        {"text": "think...", "thought": True},
                        {"text": "Part 1 "},
                    ]
                },
            }
        ]
    }
    r2 = MagicMock()
    r2.raise_for_status.return_value = None
    r2.json.return_value = {
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": "Part 2"}]}}
        ]
    }
    seen_payloads = []

    def fake_post(url, headers=None, json=None, timeout=None):
        seen_payloads.append(dict(json))
        return r1 if len(seen_payloads) == 1 else r2

    with patch("utils.endpoints.google.requests.post", side_effect=fake_post):
        out = g_ep.call_gemini_endpoint("key", "gemini-4-neon", [{"text": "hi"}], {})
    assert out == "Part 1 Part 2"
    assert seen_payloads[1]["continuationToken"] == "tok-123"

    r429 = MagicMock(status_code=429, text="quota")
    r429.raise_for_status.side_effect = requests.exceptions.HTTPError(response=r429)
    with patch("utils.endpoints.google.requests.post", return_value=r429) as mp, patch(
        "utils.endpoints.google.time.sleep"
    ):
        with pytest.raises(TranslationError):
            g_ep.call_gemini_endpoint(
                "key", "gemini-4-neon", [{"text": "hi"}], {}, max_retries=3
            )
        assert mp.call_count == 1

    sess_http = MagicMock()
    c1 = MagicMock(status_code=200)
    c1.json.return_value = {
        "candidates": [
            {
                "finishReason": "CONTINUATION",
                "continuationToken": "t1",
                "content": {
                    "parts": [{"text": "thought", "thought": True}, {"text": "A"}]
                },
            }
        ]
    }
    c2 = MagicMock(status_code=200)
    c2.json.return_value = {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "B"}]}}]
    }
    sess_http.post.side_effect = [c1, c2]
    _, text_cont = gsm._post_gemini_following_continuations(
        sess_http, "https://example.com", {"contents": []}, (5, 5)
    )
    assert text_cont == "AB" and sess_http.post.call_count == 2


def test_lama_manga_and_api_inpainter():
    assert sm.DEFAULT_SETTINGS["outside_text_inpainting_method"] == "flux_klein_4b"
    assert inp.LamaInpainter.RESOLUTION_MULTIPLE == 1
    assert inp.LamaInpainter.LAMA_MODULO == 8
    assert inp.LamaInpainter.PARKS_TEXT_SAM is False

    paper = np.full((80, 80, 3), 252, dtype=np.uint8)
    paper[30:50, 30:50] = 20
    mask_r = np.zeros((80, 80), dtype=bool)
    mask_r[30:50, 30:50] = True
    paper[28:30, 30:50] = 247
    suppressed = inp._suppress_lama_boundary_ringing(paper, mask_r)
    assert int(suppressed[29, 40, 0]) == 252
    assert int(suppressed[40, 40, 0]) == 20

    lama = inp.LamaInpainter(device=torch.device("cpu"))
    seen_shapes = []

    def fake_raw_gen(img_t, mask_t):
        seen_shapes.append(tuple(img_t.shape))
        return torch.full_like(img_t, 0.9)

    fake_pipe = MagicMock()
    fake_pipe.device = torch.device("cpu")
    fake_pipe.model.model = fake_raw_gen
    lama.pipeline = fake_pipe
    crop_img = Image.new("RGB", (53, 61), (240, 240, 240))
    crop_mask = np.zeros((61, 53), dtype=bool)
    crop_mask[20:40, 15:35] = True
    gen_patch = lama._generate_patch(crop_img, crop_mask, 53, 61, 1, False)
    assert seen_shapes == [(1, 3, 64, 56)]
    assert gen_patch.size == (53, 61)

    tiny = Image.new("RGB", (32, 32), (10, 200, 30))
    buf = io.BytesIO()
    tiny.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    assert (
        image_edit._parse_google_image_response(
            {"candidates": [{"content": {"parts": [{"inlineData": {"data": b64}}]}}]},
            False,
        ).size
        == (32, 32)
    )
    api_inp = inp.make_flux_inpainter(
        "api", api_provider="Google", api_model="gemini-nano-banana-3", api_key="k"
    )
    assert isinstance(api_inp, inp.ApiInpainter)


def test_tone_stratified_luminance_and_flat_seam():
    orig = np.full((120, 120, 3), 240, dtype=np.uint8)
    orig[:, :60] = 25
    gen = np.full((120, 120, 3), 225, dtype=np.uint8)
    gen[:, :60] = 40
    m_two = np.zeros((120, 120), dtype=bool)
    m_two[40:80, 40:80] = True
    gen[:, :, 1] = np.clip(gen[:, :, 1].astype(int) + 4, 0, 255).astype(np.uint8)

    corr = np.asarray(
        inp.apply_boundary_luminance_correction(
            Image.fromarray(gen), Image.fromarray(orig), m_two, verbose=False
        )
    )
    dark_mean = float(corr[45:75, 42:58, 0].mean())
    bright_mean = float(corr[45:75, 62:78, 0].mean())
    assert abs(dark_mean - 25.0) < abs(40.0 - 25.0)
    assert abs(bright_mean - 240.0) < abs(225.0 - 240.0)
    assert int(np.max(np.abs(corr[m_two, 0].astype(int) - corr[m_two, 1].astype(int)))) <= 1

    flat_orig = np.full((100, 100, 3), 252, dtype=np.uint8)
    flat_gen = np.full((100, 100, 3), 247, dtype=np.uint8)
    fm = np.zeros((100, 100), dtype=bool)
    fm[30:70, 30:70] = True
    flat_corr = np.asarray(
        inp.apply_boundary_luminance_correction(
            Image.fromarray(flat_gen), Image.fromarray(flat_orig), fm, verbose=False
        )
    )
    assert float(flat_corr[fm, 0].mean()) >= 250.5


def test_all_endpoints_share_retry_statuses():
    for fname in (
        "anthropic.py",
        "deepseek.py",
        "google.py",
        "meta_model.py",
        "mimo.py",
        "moonshot.py",
        "openai.py",
        "openai_compatible.py",
        "opencode.py",
        "openrouter.py",
        "qwencloud.py",
        "spacexai.py",
        "zai.py",
    ):
        src = (Path("utils/endpoints") / fname).read_text(encoding="utf-8")
        assert "from utils.endpoints._http import RETRY_STATUSES" in src
        assert "status_code in RETRY_STATUSES" in src
