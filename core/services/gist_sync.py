import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

logger = logging.getLogger("manga_translator.gist_sync")


def sanitize_gist_id(gist_input: str) -> str:
    cleaned = (gist_input or "").strip()
    if "/" in cleaned:
        cleaned = cleaned.rstrip("/").split("/")[-1]
    return cleaned


def fetch_gist_cloudflare_url(
    gist_id: str,
    github_token: Optional[str] = None,
    timeout: float = 4.0,
) -> Tuple[bool, str, str]:
    clean_id = sanitize_gist_id(gist_id)
    if not clean_id:
        return False, "", "Gist ID is empty or invalid"

    api_url = f"https://api.github.com/gists/{clean_id}"
    headers = {
        "User-Agent": "MangaTranslator-GistSync/1.0",
        "Accept": "application/vnd.github+json",
    }
    if github_token and github_token.strip():
        token = github_token.strip()
        auth_prefix = "Bearer " if token.startswith("ghp_") or token.startswith("github_pat_") else "token "
        headers["Authorization"] = f"{auth_prefix}{token}"

    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))

        files = payload.get("files", {})
        if not files:
            return False, "", "No files found in GitHub Gist"

        target_file = None
        for name, data in files.items():
            if name.lower() in ("cloudflare_url.txt", "url.txt", "server_url.txt"):
                target_file = data
                break
        if not target_file:
            target_file = next(iter(files.values()))

        raw_content = target_file.get("content", "")
        if not raw_content and "raw_url" in target_file:
            raw_req = urllib.request.Request(target_file["raw_url"], headers={"User-Agent": headers["User-Agent"]})
            with urllib.request.urlopen(raw_req, timeout=timeout) as raw_resp:
                raw_content = raw_resp.read().decode("utf-8")

        urls = []
        for line in raw_content.splitlines():
            line_str = line.strip()
            if not line_str or line_str.startswith("#"):
                continue
            if re.match(r"^https?://[^\s/$.?#].[^\s]*$", line_str, re.IGNORECASE):
                urls.append(line_str)

        if not urls:
            return False, "", "No valid HTTP/HTTPS URLs found in Gist content"

        return True, "\n".join(urls), ""

    except urllib.error.HTTPError as exc:
        msg = f"GitHub API error {exc.code}: {exc.reason}"
        if exc.code == 404:
            msg = f"Gist '{clean_id}' not found. Please verify Gist ID or ensure Token has access."
        elif exc.code == 401 or exc.code == 403:
            msg = f"GitHub authentication error ({exc.code}). Token might be expired or lacking 'gist' scope."
        logger.warning("Gist fetch failed: %s", msg)
        return False, "", msg
    except urllib.error.URLError as exc:
        msg = f"Network connection error while reaching GitHub: {exc.reason}"
        logger.warning("Gist fetch failed: %s", msg)
        return False, "", msg
    except TimeoutError:
        msg = f"Timed out after {timeout}s while fetching GitHub Gist"
        logger.warning("Gist fetch failed: %s", msg)
        return False, "", msg
    except Exception as exc:
        msg = f"Unexpected error reading Gist: {exc}"
        logger.exception("Gist fetch failed unexpectedly")
        return False, "", msg


def push_gist_cloudflare_url(
    gist_id: str,
    github_token: str,
    tunnel_url: str,
    filename: str = "cloudflare_url.txt",
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    clean_id = sanitize_gist_id(gist_id)
    if not clean_id:
        return False, "Gist ID is empty or invalid"
    if not github_token or not github_token.strip():
        return False, "GitHub Personal Access Token is required to update Gist"

    token = github_token.strip()
    auth_prefix = "Bearer " if token.startswith("ghp_") or token.startswith("github_pat_") else "token "

    api_url = f"https://api.github.com/gists/{clean_id}"
    headers = {
        "User-Agent": "MangaTranslator-Kaggle/1.0",
        "Accept": "application/vnd.github+json",
        "Authorization": f"{auth_prefix}{token}",
        "Content-Type": "application/json",
    }

    body = {
        "description": "MangaTranslator Cloudflare Tunnel URL Relay",
        "files": {
            filename: {
                "content": tunnel_url.strip()
            }
        }
    }

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(api_url, data=data, headers=headers, method="PATCH")

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status in (200, 201):
                return True, ""
            return False, f"Unexpected GitHub API response code: {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"GitHub API error {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, f"Failed to push URL to Gist: {exc}"

