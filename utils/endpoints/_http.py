import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

import requests

from utils.cancellation import raise_if_cancelled
from utils.exceptions import TranslationError
from utils.logging import log_message

T = TypeVar("T")

COMMON_STATUS_HINTS = {
    400: "Check payload",
    401: "Check API key",
    403: "Permission denied, check API key/plan",
}
RETRY_STATUSES = {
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


def api_error(error: Any, label: str) -> TranslationError:
    """Build the error to raise for the `error` a response body carries."""
    message = (
        error.get("message", "Unknown error") if isinstance(error, dict) else str(error)
    )
    return TranslationError(f"{label} API returned error: {message}")


def post_with_retries(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    parse: Callable[[dict[str, Any]], T],
    *,
    label: str,
    debug: bool = False,
    timeout: int = 300,
    max_retries: int = 3,
    base_delay: float = 1.0,
    status_hints: dict[int, str] | None = None,
    data: dict[str, Any] | None = None,
    files: Any = None,
) -> T:
    """POST `payload` (or multipart `data`/`files`) with exponential backoff retries."""
    attempts = max_retries + 1
    for attempt in range(attempts):
        raise_if_cancelled()
        delay = min(base_delay * (2**attempt), 16.0)
        can_retry = attempt < max_retries
        log_message(
            f"{label} API request to {url} (attempt {attempt + 1}/{attempts})",
            verbose=debug,
        )
        try:
            if files is not None:
                response = requests.post(
                    url, headers=headers, data=data, files=files, timeout=timeout
                )
            else:
                response = requests.post(
                    url, headers=headers, json=payload, timeout=timeout
                )
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code
            error_text = e.response.text[:500]
            if status_code not in RETRY_STATUSES:
                reason = f"Status {status_code}: {error_text}"
                hint = (status_hints or {}).get(status_code)
                if hint:
                    reason += f" ({hint})"
                raise TranslationError(f"{label} API HTTP Error: {reason}") from e
            if not can_retry:
                if status_code == 429:
                    raise TranslationError(
                        f"{label} API HTTP Error: Rate limited after {attempts} attempts: {error_text}"
                    ) from e
                raise TranslationError(
                    f"{label} API HTTP Error: Status {status_code} after {attempts} attempts: {error_text}"
                ) from e
            log_message(f"HTTP {status_code}, retrying in {delay:.1f}s", verbose=debug)
        except requests.exceptions.RequestException as e:
            if not can_retry:
                raise TranslationError(
                    f"{label} API Connection Error after retries: {e!s}"
                ) from e
            log_message(
                f"Connection error, retrying in {delay:.1f}s: {e!s}", verbose=debug
            )
        else:
            log_message(f"Processing {label} response", verbose=debug)
            try:
                return parse(response.json())
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                raise TranslationError(
                    f"Error processing successful {label} API response: {e!s}"
                ) from e
        time.sleep(delay)

    raise TranslationError(
        f"Failed to get response from {label} API after {attempts} attempts."
    )
