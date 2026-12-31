from unittest.mock import MagicMock, patch

import torch
from PIL import Image

import core.outside_text_processor as otp
from core.config import TranslationConfig
from core.image import ocr_detection as ocr
from core.ml.model_manager import ModelManager, ModelType
from core.services import translation as tr
from ui import callbacks, utils


def test_local_ocr_methods_and_ui_provider_filtering():
    for method in (
        "manga-ocr",
        "paddleocr-vl-1.6",
        "hayai-ocr-v2.5-nova",
        "baberu-ocr",
    ):
        assert method in tr.LOCAL_OCR_METHODS
        assert "DeepSeek" in utils.get_available_providers(method)
        upd = callbacks.handle_translation_mode_change("one-step", method)
        assert upd["value"] == "LLM" and upd["interactive"] is False

    assert "DeepSeek" not in utils.get_available_providers("LLM")


def test_hayai_normalization_preserves_korean_spaces():
    assert ocr._normalize_hayai_ocr_text("こ ん に ち は") == "こんにちは"
    assert ocr._normalize_hayai_ocr_text("안녕 하세요") == "안녕 하세요"
    assert ocr._normalize_hayai_ocr_text("Ｈｅｌｌｏ") == "Hello"


def test_baberu_run_cap_limits_content_and_symbol_runs():
    content_ids = {10}
    input_ids = torch.tensor([[10] * 12], dtype=torch.long)
    scores = torch.zeros((1, 50), dtype=torch.float32)
    capped = ocr._apply_baberu_run_cap(
        input_ids, scores.clone(), content_ids, max_run=12, max_symbol_run=16
    )
    assert capped[0, 10] == float("-inf")

    sym_ids = torch.tensor([[20] * 12], dtype=torch.long)
    not_capped = ocr._apply_baberu_run_cap(
        sym_ids, scores.clone(), content_ids, max_run=12, max_symbol_run=16
    )
    assert not_capped[0, 20] == 0.0

    sym_ids_16 = torch.tensor([[20] * 16], dtype=torch.long)
    sym_capped = ocr._apply_baberu_run_cap(
        sym_ids_16, scores.clone(), content_ids, max_run=12, max_symbol_run=16
    )
    assert sym_capped[0, 20] == float("-inf")


def test_score_crops_with_hayai_ocr_uncertainty_and_fail_open():
    fake_tok = MagicMock(bos_token_id=1, eos_token_id=2)
    fake_tok.encode.return_value = [10, 11]
    fake_proc = MagicMock(
        return_value={
            "pixel_values": torch.zeros((1, 3, 8, 8)),
            "pixel_attention_mask": torch.ones((1, 1)),
            "spatial_shapes": torch.ones((1, 2)),
        }
    )
    fake_model = MagicMock(device=torch.device("cpu"))
    fake_model.generate.return_value = ["hello"]
    fake_model.forward.return_value = torch.zeros((1, 3, 20))

    fake_mgr = MagicMock()
    fake_mgr.get_hayai_ocr.return_value = (fake_proc, fake_tok, fake_model)
    with patch("core.image.ocr_detection.get_model_manager", return_value=fake_mgr):
        scores = ocr.score_crops_with_hayai_ocr(
            [Image.new("RGB", (20, 20)), None], verbose=False
        )
    assert scores[0] is not None
    assert scores[0].text == "hello"
    assert abs(scores[0].step0_eos_prob - 0.05) < 1e-5
    assert scores[0].mean_entropy > 2.9
    assert scores[1] is None


def test_osb_false_positive_rules_and_filtering():
    assert otp._has_readable_osb_text("...") is False
    assert otp._has_readable_osb_text("!") is True
    assert otp._has_readable_osb_text("あ") is True
    assert otp._is_page_number("Page 20") is True
    assert otp._is_page_number("- １２ -") is True
    assert otp._is_page_number("Chapter 3") is False

    # Margin page number dropped
    pn = otp.HayaiOcrScore("Page 12", 0.0001, 0.2)
    assert otp._is_false_positive_ocr_result(pn, (10, 10, 60, 40), 1000, 1000) == "page number"
    # Center number kept
    assert otp._is_false_positive_ocr_result(pn, (400, 480, 460, 520), 1000, 1000) is None
    # Non-text symbol dropped
    sym = otp.HayaiOcrScore("…", 0.0001, 0.2)
    assert otp._is_false_positive_ocr_result(sym, (400, 480, 460, 520), 1000, 1000) == "no readable text"
    # Uncertain art FP dropped (0.002 * 3.5 = 0.007 >= 0.0032 and entropy >= 3.0)
    art = otp.HayaiOcrScore("noise", 0.002, 3.5)
    assert "uncertain OCR" in otp._is_false_positive_ocr_result(
        art, (400, 480, 460, 520), 1000, 1000
    )
    # Fail-open on None
    assert otp._is_false_positive_ocr_result(None, (400, 480, 460, 520), 1000, 1000) is None

    img = Image.new("RGB", (1000, 1000), (255, 255, 255))
    results = [
        ([400, 480, 500, 540], 0.9),
        ([10, 10, 60, 40], 0.7),
    ]
    with patch(
        "core.outside_text_processor.score_crops_with_hayai_ocr",
        return_value=[otp.HayaiOcrScore("HELLO", 0.0001, 0.2), pn],
    ):
        kept = otp._drop_false_positive_osb_regions(img, results, 1000, 1000, False)
    assert len(kept) == 1 and kept[0] is results[0]


def test_translation_dispatch_for_hayai_and_baberu():
    assert tr._join_ocr_lines("hello world\nsecond line") == "hello world second line"
    with patch(
        "core.services.translation.extract_text_with_hayai_ocr",
        return_value=["こ ん に ち は\n世界"],
    ):
        out_h = tr._perform_hayai_ocr(["aGVsbG8="], [{"is_outside_text": False}], False)
    assert out_h == ["こ ん に ち は 世界"]

    with patch(
        "core.services.translation.extract_text_with_baberu_ocr",
        return_value=["line 1\nline 2"],
    ):
        out_b = tr._perform_baberu_ocr(["d29ybGQ="], [{"is_outside_text": False}], False)
    assert out_b == ["line 1 line 2"]


def test_model_manager_registers_baberu_and_hayai():
    mgr = ModelManager()
    assert ModelType.HAYAI_OCR in mgr.model_paths
    assert ModelType.BABERU_OCR in mgr.model_paths
    assert (
        mgr.model_hf_repos[ModelType.HAYAI_OCR]["repo_id"]
        == "JustANormalTinkerer/hayai-ocr-v2.5-nova"
    )
    assert mgr.model_hf_repos[ModelType.BABERU_OCR]["ignore_patterns"] == [
        "onnx/*",
        "*.onnx",
        "assets/*",
    ]
