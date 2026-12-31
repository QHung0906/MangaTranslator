import os
import re
import shutil
import subprocess
from typing import Optional

ANSI_ESCAPE_PATTERN = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def clean_ansi(text: str) -> str:
    """Loại bỏ mã điều khiển màu sắc ANSI từ output terminal."""
    if not text:
        return ""
    return ANSI_ESCAPE_PATTERN.sub("", text)


def get_opencode_binary() -> Optional[str]:
    """Tìm đường dẫn thực thi của opencode trên hệ thống."""
    bin_path = shutil.which("opencode")
    if bin_path and os.path.exists(bin_path):
        return bin_path

    # Kiểm tra đường dẫn mặc định của npm trên Windows
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        default_npm_cmd = os.path.join(appdata, "npm", "opencode.cmd")
        if os.path.exists(default_npm_cmd):
            return default_npm_cmd

    userprofile = os.environ.get("USERPROFILE", "")
    if userprofile:
        fallback_npm = os.path.join(userprofile, "AppData", "Roaming", "npm", "opencode.cmd")
        if os.path.exists(fallback_npm):
            return fallback_npm

    return None


def is_opencode_available() -> bool:
    """Kiểm tra OpenCode CLI có sẵn trên máy hay không."""
    return get_opencode_binary() is not None


def send_opencode_message(
    prompt: str,
    model_name: str = "opencode/beam-free",
    system_instruction: str = "",
    timeout: int = 120,
) -> str:
    """
    Gửi prompt tới OpenCode CLI cục bộ qua stdin và trả về kết quả văn bản sạch sẽ.
    """
    opencode_bin = get_opencode_binary()
    if not opencode_bin:
        raise RuntimeError(
            "Không tìm thấy công cụ OpenCode trên máy tính. "
            "Vui lòng đảm bảo đã cài đặt OpenCode qua npm hoặc bun."
        )

    # Ghép system instruction vào đầu prompt nếu có
    full_prompt = prompt
    if system_instruction and system_instruction.strip():
        full_prompt = f"{system_instruction.strip()}\n\n---\n\n{prompt}"

    cmd = [
        opencode_bin,
        "run",
        "-m",
        model_name,
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=(os.name == "nt"),
        )
        stdout_data, stderr_data = process.communicate(input=full_prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except Exception:
            pass
        raise RuntimeError(f"Yêu cầu tới OpenCode ({model_name}) bị quá thời gian chờ ({timeout}s).")
    except Exception as e:
        raise RuntimeError(f"Lỗi khi thực thi OpenCode CLI: {str(e)}")

    if process.returncode != 0:
        err_msg = clean_ansi(stderr_data or stdout_data or "").strip()
        raise RuntimeError(f"OpenCode trả về lỗi (mã {process.returncode}): {err_msg[:200]}")

    result_text = clean_ansi(stdout_data or "").strip()
    return result_text
