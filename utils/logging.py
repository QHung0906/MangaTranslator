import atexit
import threading
import time
from pathlib import Path
from typing import Optional, TextIO

CURRENT_LOG_NAME = "mangatranslator.log"
PREVIOUS_LOG_NAME = "mangatranslator.prev.log"

_log_lock = threading.Lock()
_log_file: Optional[TextIO] = None
_log_initialized = False


def init_file_logging(
    log_dir: Optional[Path | str] = None, force_reinit: bool = False
) -> None:
    """Initialize file logging in log_dir with rotation (current and one previous)."""
    global _log_file, _log_initialized

    with _log_lock:
        if _log_initialized and not force_reinit:
            return

        if _log_file is not None and not _log_file.closed:
            _log_file.close()
            _log_file = None

        target_dir = (
            Path(__file__).resolve().parent.parent if log_dir is None else Path(log_dir)
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        curr_log = target_dir / CURRENT_LOG_NAME
        prev_log = target_dir / PREVIOUS_LOG_NAME

        if curr_log.exists():
            try:
                if prev_log.exists():
                    prev_log.unlink()
                curr_log.replace(prev_log)
            except OSError:
                # Another process (e.g. running WebUI) may hold the log file open on Windows.
                pass

        try:
            _log_file = open(curr_log, "a", encoding="utf-8")
        except OSError:
            _log_file = None
        _log_initialized = True


def close_file_logging() -> None:
    """Close the current log file and reset initialization state."""
    global _log_file, _log_initialized

    with _log_lock:
        if _log_file is not None and not _log_file.closed:
            _log_file.close()
        _log_file = None
        _log_initialized = False


atexit.register(close_file_logging)


def log_message(message, verbose=False, always_print=False):
    """Log a message to file (always, including verbose) and optionally console."""
    if not _log_initialized:
        init_file_logging()

    with _log_lock:
        if _log_file is not None and not _log_file.closed:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            level = "INFO" if always_print else "VERBOSE"
            _log_file.write(f"[{timestamp}] [{level}] {message}\n")
            _log_file.flush()

        if verbose or always_print:
            print(f"{message}")
