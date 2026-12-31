import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

from core import terminology as term
from core.services import batch_chat_memory as bcm
from core.services.gemini_session_manager import GeminiChatSession
from ui import callbacks


def test_split_chat_metadata_and_sidecar_state(tmp_path):
    raw_mixed = (
        "001.png:\n"
        "[Bubble] 1: 猫猫 || Miêu Miêu ơi\n"
        "[Bubble] 2: 元気？ || Khỏe không?\n"
        "```\n"
        "BATCH SUMMARY:\n"
        "1. Miêu Miêu gặp Nhâm Thị.\n"
        "2. Hai người đang nói chuyện trong phủ.\n"
        "ADDRESSING TABLE:\n"
        "- Nhâm Thị -> Miêu Miêu: Ta - Ngươi\n"
        "NEW TERMS:\n"
        "猫猫 -> Miêu Miêu\n"
        "```"
    )
    clean, nt, addr, summ = bcm.split_chat_metadata(raw_mixed)
    assert "BATCH SUMMARY" not in clean
    assert "NEW TERMS" not in clean
    assert "ADDRESSING TABLE" not in clean
    assert nt == [("猫猫", "Miêu Miêu")]
    assert "Ta - Ngươi" in addr
    assert "Miêu Miêu gặp Nhâm Thị." in summ

    last_name, last_block = bcm.extract_last_page_block(clean)
    assert last_name == "001.png" and "Miêu Miêu ơi" in last_block
    ctx_xml = bcm.format_bounded_batch_context(
        {"猫猫": "Miêu Miêu"}, addr, summ, last_name, last_block
    )
    for tag in (
        "<glossary>",
        "<addressing_rules>",
        "<story_summary>",
        "<previous_pages>",
        "1 back (001.png)",
    ):
        assert tag in ctx_xml

    gp = tmp_path / "chat.txt"
    bcm.save_chat_context_state(
        gp,
        addressing_table=addr,
        story_summary=summ,
        last_page_name=last_name,
        last_page_text=last_block,
    )
    loaded = bcm.load_chat_context_state(gp)
    assert loaded["addressing_table"] == addr
    assert loaded["last_page_name"] == "001.png"
    assert len(bcm.cap_story_summary("line\n" * 500, max_chars=200)) <= 200


def test_gemini_session_use_history_false_and_reset():
    sess = GeminiChatSession(fallback_api_key="test-key", model_name="gemini-3.8-flash")
    sess.history = [
        {"role": "user", "parts": [{"text": "old"}]},
        {"role": "model", "parts": [{"text": "old reply"}]},
    ]
    captured_payloads = []
    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "001.png:\n[Bubble] 1: A || B\nBATCH SUMMARY:\n- test"}]
                }
            }
        ]
    }

    def fake_post(self, url, json=None, timeout=None):
        captured_payloads.append(json)
        return fake_resp

    with patch(
        "core.services.gemini_session_manager.get_shared_api_keys", return_value=["k1"]
    ), patch("core.services.gemini_session_manager.requests.Session.post", fake_post):
        replies = list(
            sess.send_message_stream(
                "bounded prompt", expect_translation=True, use_history=False
            )
        )

    assert len(captured_payloads[0]["contents"]) == 1
    assert len(sess.history) == 2
    assert replies[-1][1] is not None

    sess.glossary_path = "x.txt"
    sess.story_summary = "sum"
    sess.addressing_table = "addr"
    sess.last_page_name = "p1.png"
    sess.last_page_text = "t1"
    sess.reset()
    assert sess.glossary_path is None
    assert sess.story_summary == ""
    assert sess.addressing_table == ""
    assert sess.last_page_name == ""


def test_batch_chat_auto_translate_bounded_flow(tmp_path):
    gp = tmp_path / "series_test.txt"
    mock_sess = GeminiChatSession(
        fallback_api_key="test-key", model_name="gemini-3.8-flash"
    )
    seen_calls = []

    def fake_stream(prompt, expect_translation=None, use_history=True, **kwargs):
        seen_calls.append((prompt, expect_translation, use_history))
        if len(seen_calls) == 1:
            reply = (
                "Phân tích bối cảnh xong.\n"
                "ADDRESSING TABLE:\n- Anh A <-> Em B: Anh - Em\n"
                "NEW TERMS:\n太郎 -> Taro\n偽物 -> Fake\n"
                "BATCH SUMMARY:\n- Taro gặp B ở phòng khách."
            )
        elif len(seen_calls) == 2:
            reply = (
                "001.png:\n[Bubble] 1: 太郎だよ || Anh là Taro đây\n"
                "BATCH SUMMARY:\n- Taro giới thiệu bản thân với B."
            )
        else:
            reply = (
                "002.png:\n[Bubble] 1: こんにちは || Chào anh ạ\n"
                "NEW TERMS:\n花子 -> Hanako\n"
                "BATCH SUMMARY:\n- Hanako chào lại Taro."
            )
        yield "ok", reply

    mock_sess.send_message_stream = fake_stream
    sample_manual = (
        "001.png:\n[Bubble] 1: 太郎だよ || \n\n002.png:\n[Bubble] 1: こんにちは 花子 || "
    )
    with patch.object(
        callbacks, "get_batch_gemini_session", return_value=mock_sess
    ), patch.object(
        callbacks.settings_manager,
        "get_saved_settings",
        return_value={"batch_terminology_memory": True, "batch_glossary_file": str(gp)},
    ), patch.object(
        callbacks,
        "review_and_fix_chunk_ai",
        side_effect=lambda **kw: kw["initial_trans_text"],
    ):
        final_hist = None
        for hist, _, _ in callbacks.handle_batch_chat_auto_translate_all(
            sample_manual,
            [],
            "gemini-3.8-flash",
            chunk_size=1,
            thinking_level="low",
            skip_bubble_sfx=False,
        ):
            final_hist = hist

    assert len(seen_calls) == 3
    assert all(call[2] is False for call in seen_calls)
    assert mock_sess.history == []
    chunk2_prompt = seen_calls[2][0]
    assert "<glossary>\n太郎 -> Taro\n</glossary>" in chunk2_prompt
    assert "<addressing_rules>" in chunk2_prompt
    assert "<story_summary>" in chunk2_prompt
    assert "1 back (001.png)" in chunk2_prompt
    assert term.load_terms(gp) == {"太郎": "Taro", "花子": "Hanako"}

    applied, _ = callbacks.handle_batch_chat_apply(final_hist, sample_manual)
    assert "Anh là Taro đây" in applied and "Chào anh ạ" in applied
    assert "BATCH SUMMARY" not in applied and "NEW TERMS" not in applied


def test_ui_wiring_component_list_lengths():
    ltree = ast.parse(Path("ui/layout.py").read_text(encoding="utf-8"))
    ctree = ast.parse(Path("ui/callbacks.py").read_text(encoding="utf-8"))
    list_lens = {}
    for node in ast.walk(ltree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id
            in ("save_config_inputs", "reset_outputs", "translate_inputs", "batch_inputs")
        ):
            list_lens[node.targets[0].id] = len(node.value.elts)

    cb_save = next(
        n
        for n in ctree.body
        if isinstance(n, ast.FunctionDef) and n.name == "handle_save_config_click"
    )
    cb_reset = next(
        n
        for n in ctree.body
        if isinstance(n, ast.FunctionDef) and n.name == "handle_reset_defaults_click"
    )
    save_unpack = next(
        n
        for n in cb_save.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Tuple)
        and len(n.targets[0].elts) > 40
    )
    reset_ret = next(
        n
        for n in ast.walk(cb_reset)
        if isinstance(n, ast.Return) and isinstance(n.value, ast.List)
    )
    cfg_unpack = next(
        n
        for n in ast.walk(ctree)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Tuple)
        and any(
            isinstance(e, ast.Name) and e.id == "batch_terminology_memory_val"
            for e in n.targets[0].elts
        )
        and n.lineno < 400
    )
    assert list_lens["save_config_inputs"] == len(save_unpack.targets[0].elts)
    assert list_lens["reset_outputs"] == len(reset_ret.value.elts)
    assert list_lens["translate_inputs"] == len(cfg_unpack.targets[0].elts) + 2
    assert list_lens["batch_inputs"] == len(cfg_unpack.targets[0].elts) + 3
