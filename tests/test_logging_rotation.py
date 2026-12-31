from pathlib import Path

from core import component_order_debug
from utils import logging as app_logging


def test_two_session_log_rotation_and_verbose_capture(tmp_path, capsys):
    try:
        app_logging.init_file_logging(log_dir=tmp_path, force_reinit=True)
        app_logging.log_message("session1-verbose", verbose=False, always_print=False)
        app_logging.log_message("session1-info", verbose=False, always_print=True)
        captured = capsys.readouterr()
        assert "session1-verbose" not in captured.out
        assert "session1-info" in captured.out

        curr = tmp_path / app_logging.CURRENT_LOG_NAME
        prev = tmp_path / app_logging.PREVIOUS_LOG_NAME
        assert curr.exists() and not prev.exists()
        text1 = curr.read_text(encoding="utf-8")
        assert "session1-verbose" in text1 and "session1-info" in text1

        # Second session rotates current -> prev
        app_logging.init_file_logging(log_dir=tmp_path, force_reinit=True)
        app_logging.log_message("session2-only", verbose=False, always_print=False)
        assert prev.exists()
        assert "session1-verbose" in prev.read_text(encoding="utf-8")
        assert "session2-only" in curr.read_text(encoding="utf-8")
        assert "session1-verbose" not in curr.read_text(encoding="utf-8")

        # Third session replaces prev with session2
        app_logging.init_file_logging(log_dir=tmp_path, force_reinit=True)
        assert "session2-only" in prev.read_text(encoding="utf-8")
    finally:
        app_logging.close_file_logging()


def test_component_order_debug_module_imports():
    assert callable(component_order_debug.write_component_order_debug)
    assert isinstance(Path(component_order_debug.__file__), Path)
