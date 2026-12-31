from unittest.mock import patch

import pytest

from core import terminology as term
from core.caching import get_cache
from core.config import TranslationConfig
from core.pipeline import _check_glossary_path
from core.services import translation as tr
from utils.exceptions import ValidationError


def test_normalize_and_split_new_terms():
    assert term.normalize_source("猫猫(マオマオ)") == "猫猫"
    head, pairs = term.split_new_terms(
        "1: Xin chào\n2: Tạm biệt\n```\nNEW TERMS:\n- 猫猫 -> Miêu Miêu\n* 壬氏(ジンシ) → Nhâm Thị"
    )
    assert head == "1: Xin chào\n2: Tạm biệt"
    assert pairs == [("猫猫", "Miêu Miêu"), ("壬氏(ジンシ)", "Nhâm Thị")]
    assert term.split_new_terms("1: New terms apply here") == (
        "1: New terms apply here",
        [],
    )


def test_record_new_terms_first_wins_and_verifies_source(tmp_path):
    gp = tmp_path / "series.txt"
    added, rejected = term.record_new_terms(
        gp,
        [("猫猫", "Miêu Miêu"), ("偽物", "Kẻ giả mạo"), ("猫猫(マオマオ)", "Duplicate")],
        ["猫猫は言った。"],
    )
    assert added == [("猫猫", "Miêu Miêu")]
    assert rejected == [("偽物", "Kẻ giả mạo")]
    assert term.load_terms(gp) == {"猫猫": "Miêu Miêu"}

    term.record_new_terms(gp, [("猫猫", "Tên khác")], ["猫猫"])
    assert term.load_terms(gp) == {"猫猫": "Miêu Miêu"}
    assert "<glossary>\n猫猫 -> Miêu Miêu\n</glossary>" in term.format_glossary_section(
        term.load_terms(gp)
    )


def test_xml_prompts_and_ellipsis_normalization():
    assert (
        tr._normalize_translation_punctuation("Chờ đã…… nhé… ～", "Vietnamese")
        == "Chờ đã... nhé... ~"
    )
    assert tr._normalize_translation_punctuation("……", "Vietnamese") == "......"
    assert tr._normalize_translation_punctuation("……。", "Vietnamese") == "......"
    assert tr._normalize_translation_punctuation("……。", "Japanese") == "……。"

    ocr_sys = tr._build_system_prompt_ocr("Japanese", "rtl")
    assert "bouten" in ocr_sys and "宇宙(そら)" in ocr_sys

    t_sys = tr._build_system_prompt_translation(
        "Vietnamese",
        mode="two-step",
        reading_direction="rtl",
        full_page_context=True,
        previous_context_text_count=2,
        ocr_correction=True,
        enable_do_like_osb=True,
        input_language="Japanese",
        terminology_memory=True,
    )
    for marker in (
        "<glossary>",
        "<previous_pages>",
        "<custom_instructions>",
        "1 back",
        "bouten",
        "NEW TERMS:",
        "[NO TEXT]",
        "[Do_like_OSB]",
    ):
        assert marker in t_sys

    prev_block = tr._format_previous_context_texts([["line a"], ["line b"]])
    assert "### Previous page, 2 back" in prev_block
    assert "### Previous page, 1 back" in prev_block

    vi_cfg = TranslationConfig(output_language="Vietnamese", special_instructions=None)
    assert "<custom_instructions>" in tr._format_special_instructions(vi_cfg)

    rosetta = tr._build_rosetta_instruction(
        "Vietnamese", "Keep rules", {"猫猫": "Miêu Miêu"}
    )
    assert "- 猫猫 -> Miêu Miêu" in rosetta and "[OCR FAILED]" in rosetta


def test_two_step_and_one_step_terminology_cache_replay(tmp_path):
    gp = tmp_path / "api_test.txt"
    cfg_two = TranslationConfig(
        provider="Google",
        model_name="gemini-3.8-flash",
        input_language="Japanese",
        output_language="Vietnamese",
        translation_mode="two-step",
        ocr_method="manga-ocr",
        send_full_page_context=False,
        previous_context_text_count=1,
        terminology_memory=True,
        terminology_memory_path=str(gp),
        temperature=0.0,
    )
    captured = []

    def fake_endpoint(
        config, parts, prompt, debug, system_prompt=None, prompt_cache_key=None
    ):
        captured.append((prompt, system_prompt))
        return "1: Chào Miêu Miêu……\n2: ……。\nNEW TERMS:\n猫猫 -> Miêu Miêu\n幻覚 -> Ảo giác"

    with patch(
        "core.services.translation._perform_manga_ocr",
        return_value=["猫猫だよ", "……。"],
    ), patch(
        "core.services.translation._call_llm_endpoint", side_effect=fake_endpoint
    ):
        ocr_out = []
        res = tr.call_translation_api_batch(
            cfg_two,
            ["aGVsbG8=", "d29ybGQ="],
            "",
            ["image/png", "image/png"],
            "image/png",
            [{"is_outside_text": False}, {"is_outside_text": False}],
            previous_context_texts=[["前のページ"]],
            ocr_texts_output=ocr_out,
        )

    assert res == ["Chào Miêu Miêu...", "......"]
    assert ocr_out == ["猫猫だよ", "……。"]
    assert term.load_terms(gp) == {"猫猫": "Miêu Miêu"}
    assert "<input_data>" in captured[0][0]
    assert "<previous_pages>" in captured[0][0]
    assert "<custom_instructions>" in captured[0][0]

    gp.unlink()
    with patch(
        "core.services.translation._perform_manga_ocr",
        side_effect=AssertionError("should hit cache"),
    ), patch(
        "core.services.translation._call_llm_endpoint",
        side_effect=AssertionError("should hit cache"),
    ):
        res_cached = tr.call_translation_api_batch(
            cfg_two,
            ["aGVsbG8=", "d29ybGQ="],
            "",
            ["image/png", "image/png"],
            "image/png",
            [{"is_outside_text": False}, {"is_outside_text": False}],
            previous_context_texts=[["前のページ"]],
        )
    assert res_cached == ["Chào Miêu Miêu...", "......"]
    assert term.load_terms(gp) == {"猫猫": "Miêu Miêu"}


def test_cache_key_changes_with_glossary_and_path_validation(tmp_path):
    gp = tmp_path / "ck.txt"
    gp.write_text("A -> Alpha\n", encoding="utf-8")
    cache = get_cache()
    cfg = TranslationConfig(
        terminology_memory=True,
        terminology_memory_path=str(gp),
        temperature=0.0,
    )
    k1 = cache.get_translation_cache_key(["img1"], "", cfg)
    gp.write_text("A -> Beta\n", encoding="utf-8")
    k2 = cache.get_translation_cache_key(["img1"], "", cfg)
    assert k1 != k2

    with pytest.raises(ValidationError):
        _check_glossary_path(tmp_path)
    new_file = tmp_path / "sub" / "ok.txt"
    _check_glossary_path(new_file)
    assert new_file.exists()
