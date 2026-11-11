import io
import json
import base64
import time
import requests
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple, Dict, Any, List
from PIL import Image

from utils.logging import log_message
from utils.exceptions import ModelError


# Shared concurrency state across all RemoteClientManager instances and worker threads
_GLOBAL_SERVER_SEMAPHORES: Dict[str, threading.Semaphore] = {}
_GLOBAL_SERVER_CAPACITY: Dict[str, int] = {}
_GLOBAL_RR_INDEX: int = 0
_GLOBAL_POOL_LOCK = threading.Lock()
_FAILED_SERVER_COOLDOWN: Dict[str, float] = {}
_SESSION_DEAD_SERVERS: set = set()
_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT_FUTURE = None
_LAST_CHECK_TS: float = 0.0
_LAST_CHECKED_INPUT: str = ""
_RUNTIME_GIST_URLS: List[str] = []


def get_runtime_gist_urls() -> List[str]:
    """Get active ephemeral Cloudflare URLs synced from GitHub Gist during this session."""
    return list(_RUNTIME_GIST_URLS)


def set_runtime_gist_urls(urls: List[str]):
    """Set active ephemeral Cloudflare URLs synced from GitHub Gist."""
    global _RUNTIME_GIST_URLS
    _RUNTIME_GIST_URLS = [str(u).strip().rstrip("/") for u in urls if str(u).strip()]


def merge_cluster_urls(local_urls: Any, extra_urls: Optional[Any] = None) -> List[str]:
    """Merge persistent local cluster URLs with ephemeral URLs without duplicates."""
    from core.image.cluster_renderer import parse_cluster_urls
    base = parse_cluster_urls(local_urls) if local_urls else []
    extra = parse_cluster_urls(extra_urls) if extra_urls else []
    merged = list(base)
    for u in extra:
        if u not in merged:
            merged.append(u)
    return merged


class RemoteClientManager:
    """Manages connection and inpainting requests to one or more remote GPU servers (Colab, Kaggle, VPS)."""

    def __init__(self, server_url: str = "", verbose: bool = False):
        self.raw_input = server_url or ""
        self.verbose = verbose
        self.server_urls = self._parse_urls(self.raw_input)
        self.server_url = self.server_urls[0] if self.server_urls else ""

    @classmethod
    def reset_dead_servers(cls):
        """Reset the list of dead servers for the current session."""
        _SESSION_DEAD_SERVERS.clear()

    @classmethod
    def trigger_background_preflight(cls, server_url: str, force: bool = False, coordinator: Any = None, config: Any = None):
        """Trigger a non-blocking background check for all servers.
        
        Runs during early pipeline steps (Detect/OCR/Translate) so by the time
        inpainting starts, dead servers are already identified without slowing down the pipeline.
        """
        global _PREFLIGHT_FUTURE, _LAST_CHECK_TS, _LAST_CHECKED_INPUT
        raw_text = (server_url or "").strip()
        if not raw_text:
            return

        with _PREFLIGHT_LOCK:
            now = time.time()
            if not force and raw_text == _LAST_CHECKED_INPUT and (now - _LAST_CHECK_TS) < 120:
                return

            if _PREFLIGHT_FUTURE is not None and not _PREFLIGHT_FUTURE.done():
                if not force:
                    return

            manager = cls(server_url=raw_text)
            if not manager.has_server():
                return

            _LAST_CHECKED_INPUT = raw_text

            def _background_worker():
                global _LAST_CHECK_TS
                _LAST_CHECK_TS = time.time()
                manager.test_connection()
                alive = [u for u in manager.server_urls if u not in _SESSION_DEAD_SERVERS]
                alive_count = len(alive)
                total_slots = sum(_GLOBAL_SERVER_CAPACITY.get(u, 1) for u in alive)
                if coordinator is not None and total_slots > 0:
                    if hasattr(coordinator, "update_capacity"):
                        coordinator.update_capacity(total_slots)
                    else:
                        coordinator.max_requests = total_slots
                elif config is not None and total_slots >= 2 and getattr(config, "request_coordinator", None) is None:
                    from core.batch_coordinator import BatchRequestCoordinator
                    config.request_coordinator = BatchRequestCoordinator(
                        max_requests=total_slots,
                        cancellation_manager=getattr(config, "cancellation_manager", None),
                    )
                log_message(
                    f"[Remote Cluster] Cluster ready: {alive_count}/{len(manager.server_urls)} workers online ({total_slots} parallel GPU slots).",
                    always_print=True,
                )

            executor = ThreadPoolExecutor(max_workers=1)
            _PREFLIGHT_FUTURE = executor.submit(_background_worker)

    def ensure_checked(self, timeout: float = 3.5):
        """Wait for any running background preflight check, or execute test_connection if never run."""
        global _PREFLIGHT_FUTURE
        with _PREFLIGHT_LOCK:
            fut = _PREFLIGHT_FUTURE

        if fut is not None and not fut.done():
            try:
                fut.result(timeout=timeout)
                return
            except Exception:
                pass

        global _LAST_CHECK_TS
        if _LAST_CHECK_TS == 0.0 and self.has_server():
            self.test_connection()

    def _parse_urls(self, text: str) -> List[str]:
        if not text:
            return []
        urls = []
        # Support newline, comma, semicolon separation
        cleaned = text.replace(",", "\n").replace(";", "\n")
        for line in cleaned.splitlines():
            u = line.strip().rstrip("/")
            if u and u.startswith("http"):
                if u not in urls:
                    urls.append(u)
        return urls

    def has_server(self) -> bool:
        return len(self.server_urls) > 0

    @staticmethod
    def _normalize_model_name(name: Optional[str]) -> str:
        if not name:
            return "flux_klein_4b"
        s = name.lower()
        if "9b" in s:
            return "flux_klein_9b"
        if "4b" in s:
            return "flux_klein_4b"
        return s.strip()

    def _check_single_server(self, url: str) -> Tuple[bool, str]:
        health_url = f"{url}/health"
        try:
            resp = requests.get(health_url, timeout=3.5)
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    gpu = data.get("gpu", "N/A")
                    model = data.get("model", data.get("loaded_model", "N/A"))
                    num_gpus = data.get("server_capacity") or len(data.get("gpus", {}))
                    if num_gpus < 1:
                        num_gpus = 2 if ("2x" in data.get("server", "").lower() or "x2" in str(gpu).lower()) else 1
                    new_cap = max(1, num_gpus)
                    _GLOBAL_SERVER_CAPACITY[url] = new_cap
                    with _GLOBAL_POOL_LOCK:
                        _GLOBAL_SERVER_SEMAPHORES[url] = threading.Semaphore(new_cap)
                    return True, f"Online (GPU: {gpu} | Model: {model})"
                except Exception:
                    return True, "Online (200 OK)"
            return False, f"HTTP {resp.status_code}: {resp.text[:80]}"
        except requests.exceptions.Timeout:
            return False, "Timed out"
        except Exception as e:
            return False, f"Connection error ({type(e).__name__})"

    def _switch_single_server(self, url: str, model_name: str, timeout: float = 60.0) -> Tuple[bool, str]:
        switch_url = f"{url}/switch_model"
        norm_model = self._normalize_model_name(model_name)
        try:
            resp = requests.post(switch_url, data={"model_name": norm_model}, timeout=(2.5, timeout))
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    gpu = data.get("gpu", "N/A")
                    model = data.get("model", data.get("loaded_model", norm_model))
                    num_gpus = data.get("server_capacity") or len(data.get("gpus", {}))
                    if num_gpus < 1:
                        num_gpus = 2 if ("2x" in data.get("server", "").lower() or "x2" in str(gpu).lower()) else 1
                    new_cap = max(1, num_gpus)
                    _GLOBAL_SERVER_CAPACITY[url] = new_cap
                    with _GLOBAL_POOL_LOCK:
                        _GLOBAL_SERVER_SEMAPHORES[url] = threading.Semaphore(new_cap)
                    return True, f"Online (GPU: {gpu} | Model: {model})"
                except Exception:
                    return True, "Online (200 OK)"
            if resp.status_code == 404:
                return self._check_single_server(url)
            return False, f"HTTP {resp.status_code}: {resp.text[:80]}"
        except requests.exceptions.Timeout:
            return False, "Timed out (Model preload timeout)"
        except Exception as e:
            return False, f"Connection error ({type(e).__name__})"

    def switch_model(self, model_name: str, timeout: float = 60.0) -> Tuple[bool, str]:
        """Broadcast model switch request to remote GPU server(s)."""
        if not self.has_server():
            return False, "No remote cluster server URL provided"

        results = {}
        with ThreadPoolExecutor(max_workers=max(1, len(self.server_urls))) as executor:
            future_to_url = {
                executor.submit(self._switch_single_server, url, model_name, timeout): url for url in self.server_urls
            }
            for future in as_completed(future_to_url):
                u = future_to_url[future]
                try:
                    results[u] = future.result()
                except Exception as ex:
                    results[u] = (False, str(ex))

        online_count = sum(1 for ok, _ in results.values() if ok)
        total_count = len(self.server_urls)

        for url in self.server_urls:
            ok, _ = results.get(url, (False, ""))
            if ok:
                _SESSION_DEAD_SERVERS.discard(url)
            else:
                _SESSION_DEAD_SERVERS.add(url)

        if total_count == 1:
            ok, msg = results[self.server_urls[0]]
            if ok:
                return True, f"Connected successfully: {msg}"
            return False, f"Connection failed: {msg}"

        report_lines = [f"Cluster Status ({online_count}/{total_count} online):"]
        for url in self.server_urls:
            ok, msg = results.get(url, (False, "Pending"))
            icon = "✅" if ok else "❌"
            display_url = url.replace("https://", "").replace("http://", "")
            report_lines.append(f"{icon} {display_url}: {msg}")

        overall_ok = online_count > 0
        return overall_ok, "\n".join(report_lines)

    def test_connection(self, target_model: Optional[str] = None) -> Tuple[bool, str]:
        """Test if remote cluster server(s) are reachable, optionally preloading a model."""
        if not self.has_server():
            return False, "Please enter Remote Server URL (e.g. http://100.x.y.z:8000 or https://xxxx.trycloudflare.com)"

        if target_model:
            return self.switch_model(target_model)

        results = {}
        with ThreadPoolExecutor(max_workers=max(1, len(self.server_urls))) as executor:
            future_to_url = {
                executor.submit(self._check_single_server, url): url for url in self.server_urls
            }
            for future in as_completed(future_to_url):
                u = future_to_url[future]
                try:
                    results[u] = future.result()
                except Exception as ex:
                    results[u] = (False, str(ex))

        online_count = sum(1 for ok, _ in results.values() if ok)
        total_count = len(self.server_urls)

        # Update session dead servers set
        for url in self.server_urls:
            ok, _ = results.get(url, (False, ""))
            if ok:
                _SESSION_DEAD_SERVERS.discard(url)
            else:
                _SESSION_DEAD_SERVERS.add(url)

        if total_count == 1:
            ok, msg = results[self.server_urls[0]]
            if ok:
                return True, f"Connected successfully: {msg}"
            return False, f"Connection failed: {msg}"

        # Multi-server report
        report_lines = [f"Cluster Status ({online_count}/{total_count} online):"]
        for url in self.server_urls:
            ok, msg = results.get(url, (False, "Pending"))
            icon = "✅" if ok else "❌"
            display_url = url.replace("https://", "").replace("http://", "")
            report_lines.append(f"{icon} {display_url}: {msg}")

        overall_ok = online_count > 0
        return overall_ok, "\n".join(report_lines)

    def _acquire_server(self, exclude_urls: Optional[set] = None) -> Tuple[str, threading.Semaphore]:
        """Find an idle server, or wait on the least-congested one, prioritizing alive servers."""
        global _GLOBAL_RR_INDEX
        with _GLOBAL_POOL_LOCK:
            if not self.server_urls:
                raise ModelError("No Remote Cluster URLs configured.")

            now = time.time()
            # 1. Highest priority: Online servers that are NOT marked dead and NOT in cooldown
            healthy_servers = [
                u for u in self.server_urls
                if u not in _SESSION_DEAD_SERVERS and _FAILED_SERVER_COOLDOWN.get(u, 0.0) < now
            ]

            # 2. Secondary priority: Servers that are NOT marked dead (even if cooldown active)
            if not healthy_servers:
                healthy_servers = [
                    u for u in self.server_urls
                    if u not in _SESSION_DEAD_SERVERS
                ]

            # 3. Last resort fallback: If ALL servers are marked dead, try cooldown-expired servers
            base_pool = healthy_servers if healthy_servers else [
                u for u in self.server_urls
                if _FAILED_SERVER_COOLDOWN.get(u, 0.0) < now
            ]
            if not base_pool:
                base_pool = list(self.server_urls)

            available = [u for u in base_pool if not exclude_urls or u not in exclude_urls]
            if not available:
                available = list(base_pool)

            n = len(available)
            start_idx = _GLOBAL_RR_INDEX % n
            _GLOBAL_RR_INDEX = (_GLOBAL_RR_INDEX + 1) % n

            ordered_urls = [available[(start_idx + i) % n] for i in range(n)]

            # 1. Try to acquire an idle server without blocking starting from rotated index
            for u in ordered_urls:
                cap = _GLOBAL_SERVER_CAPACITY.get(u, 1)
                if u not in _GLOBAL_SERVER_SEMAPHORES:
                    _GLOBAL_SERVER_SEMAPHORES[u] = threading.Semaphore(cap)
                sem = _GLOBAL_SERVER_SEMAPHORES[u]
                if sem.acquire(blocking=False):
                    return u, sem

            # 2. All are busy: pick rotated server to wait on
            selected_url = ordered_urls[0]
            cap = _GLOBAL_SERVER_CAPACITY.get(selected_url, 1)
            if selected_url not in _GLOBAL_SERVER_SEMAPHORES:
                _GLOBAL_SERVER_SEMAPHORES[selected_url] = threading.Semaphore(cap)
            sem = _GLOBAL_SERVER_SEMAPHORES[selected_url]

        # Block waiting for the selected server to be free
        sem.acquire(blocking=True)
        return selected_url, sem

    def run_inference(
        self,
        model_name: str,
        image_pil: Image.Image,
        mask_pil: Optional[Image.Image] = None,
        prompt: str = "clean background, remove text",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        guidance_scale: float = 1.0,
        seed: int = -1,
        timeout: int = 180,
    ) -> Image.Image:
        """Send image and mask to remote GPU cluster for inpainting with automatic failover."""
        if not self.has_server():
            raise ModelError(
                "No Remote Cluster URLs configured. Please enter remote server URLs in settings."
            )

        # Convert image to PNG bytes
        img_buffer = io.BytesIO()
        image_pil.save(img_buffer, format="PNG")
        img_bytes = img_buffer.getvalue()

        mask_bytes = None
        if mask_pil is not None:
            mask_buffer = io.BytesIO()
            mask_pil.save(mask_buffer, format="PNG")
            mask_bytes = mask_buffer.getvalue()

        data = {
            "prompt": prompt,
            "width": str(width),
            "height": str(height),
            "num_inference_steps": str(max(1, min(50, int(num_inference_steps)))),
            "guidance_scale": str(float(guidance_scale)),
            "seed": str(int(seed)),
            "model_name": model_name,
        }

        # We will attempt servers in the cluster with automatic failover
        self.ensure_checked()
        last_error = None
        tried_urls = set()

        alive_candidates = [u for u in self.server_urls if u not in _SESSION_DEAD_SERVERS]
        target_pool = alive_candidates if alive_candidates else list(self.server_urls)
        max_attempts = len(target_pool)

        while len(tried_urls) < max_attempts:
            selected_url, sem = self._acquire_server(exclude_urls=tried_urls)
            tried_urls.add(selected_url)
            try:
                url = f"{selected_url}/inpaint"
                files = {
                    "image": ("image.png", img_bytes, "image/png"),
                }
                if mask_bytes:
                    files["mask"] = ("mask.png", mask_bytes, "image/png")

                log_message(
                    f"[Remote Cluster] Sending request to {url} (Image: {width}x{height}, Model: {model_name}, Steps: {num_inference_steps})...",
                    verbose=self.verbose,
                    always_print=self.verbose,
                )
                resp = requests.post(url, files=files, data=data, timeout=(2.5, timeout))

                if resp.status_code == 200:
                    _SESSION_DEAD_SERVERS.discard(selected_url)
                    _FAILED_SERVER_COOLDOWN.pop(selected_url, None)
                    content = resp.content
                    if content.startswith(b"\x89PNG") or content.startswith(b"\xff\xd8"):
                        log_message(
                            f"[Remote Cluster] Inpainting success 200 OK from {selected_url}",
                            verbose=self.verbose,
                            always_print=self.verbose,
                        )
                        return Image.open(io.BytesIO(content)).convert("RGB")

                    # Try parsing base64 if returned as JSON
                    try:
                        res_json = resp.json()
                        if "image" in res_json:
                            return Image.open(io.BytesIO(base64.b64decode(res_json["image"]))).convert("RGB")
                    except Exception:
                        pass

                    try:
                        return Image.open(io.BytesIO(content)).convert("RGB")
                    except Exception as e:
                        raise ModelError(f"Failed to parse image from Remote Server {selected_url}: {e}")

                raise ModelError(
                    f"Remote Server {selected_url} returned HTTP {resp.status_code}: {resp.text[:300]}"
                )

            except requests.exceptions.Timeout as e:
                if len(self.server_urls) > 1:
                    _FAILED_SERVER_COOLDOWN[selected_url] = time.time() + 900.0
                    _SESSION_DEAD_SERVERS.add(selected_url)
                last_error = ModelError(
                    f"Remote Server {selected_url} timed out after {timeout}s."
                )
                log_message(
                    f"[Remote Cluster] Timeout on {selected_url}.",
                    always_print=True,
                )
            except Exception as e:
                if len(self.server_urls) > 1:
                    _FAILED_SERVER_COOLDOWN[selected_url] = time.time() + 900.0
                    _SESSION_DEAD_SERVERS.add(selected_url)
                last_error = ModelError(
                    f"Failed to dispatch inpainting task to remote worker {selected_url}: {e}"
                )
                log_message(
                    f"[Remote Cluster] Connection error to {selected_url} ({e}).",
                    always_print=True,
                )
            finally:
                sem.release()

        raise last_error or ModelError("All remote cluster workers failed.")


# Backward compatibility alias
ColabClientManager = RemoteClientManager

__all__ = [
    "RemoteClientManager",
    "ColabClientManager",
    "get_runtime_gist_urls",
    "set_runtime_gist_urls",
    "merge_cluster_urls",
]

