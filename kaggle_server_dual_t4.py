# ==============================================================================
# FLUX.2 Klein Dual-GPU Inpainting Server (Kaggle Tesla T4 x2 Native)
# High-Performance Parallel Inpainting Backend with Anti-Timeout Heartbeat
# ==============================================================================

# @title Kaggle Server Configuration & Startup
MODEL_CHOICE = "flux_klein_4b"  # @param ["flux_klein_4b", "flux_klein_9b"]
HF_TOKEN = ""  # @param {type:"string"}
GITHUB_TOKEN = ""  # @param {type:"string"}
GIST_ID = ""  # @param {type:"string"}
ZROK_ENABLE_TOKEN = ""  # @param {type:"string"}
ZROK_UNIQUE_NAME = "kaggleflux1"  # @param {type:"string"}
PRELOAD_ON_BOOT = False  # @param {type:"boolean"}

import os
import sys
import time
import gc
import re
import io
import asyncio
import subprocess
import urllib.request
import base64
import importlib
from typing import Optional, List
from contextlib import nullcontext
from PIL import Image

# Setup Kaggle native working environment
if os.path.exists("/kaggle"):
    BASE_DIR = "/kaggle/working"
elif os.path.exists("/content"):
    BASE_DIR = "/content"
else:
    BASE_DIR = os.path.abspath("./kaggle_working")

os.makedirs(BASE_DIR, exist_ok=True)
if os.path.exists("/kaggle") or os.path.exists("/content"):
    os.chdir(BASE_DIR)

# Block torchao import to prevent FqnToConfig conflict
sys.modules['torchao'] = None
sys.modules['torchao.quantization'] = None

# Configure PyTorch & Diffusers runtime
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["DIFFUSERS_SDNQ_TRANSFORMERS"] = "1"
os.environ["DIFFUSERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

if HF_TOKEN and HF_TOKEN.strip():
    token_val = HF_TOKEN.strip()
    if not token_val.startswith("hf_"):
        token_val = "hf_" + token_val
    os.environ["HF_TOKEN"] = token_val

os.system("pkill -9 cloudflared 2>/dev/null || true")
os.system("pkill -9 zrok 2>/dev/null || true")
os.system("pkill -9 zrok2 2>/dev/null || true")

# Uninstall incompatible torchao if present in cloud environments
if os.path.exists("/kaggle") or os.path.exists("/content"):
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

# Install required dependencies
try:
    import sdnq
    import fastapi
    import uvicorn
    import diffusers
except ImportError:
    if os.path.exists("/kaggle") or os.path.exists("/content"):
        print("[Setup] Installing required dependencies on Kaggle...", flush=True)
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q",
            "fastapi", "uvicorn", "python-multipart", "gdown",
            "diffusers>=0.33.0", "transformers", "accelerate", "sdnq>=0.2.2", "sentencepiece", "protobuf", "nest_asyncio"
        ], check=True)
        import sdnq
        import fastapi
        import uvicorn
        import diffusers
    else:
        sdnq = None
        diffusers = None
        import fastapi
        import uvicorn

import torch
if not torch.cuda.is_available():
    raise RuntimeError("[CUDA] No GPU detected! Please go to Kaggle Session options -> Accelerator -> Select 'GPU T4 x2'.")

num_devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
AVAILABLE_GPUS = [f"cuda:{i}" for i in range(num_devices)] if num_devices > 0 else ["cpu"]
print(f"[Engine] Detected {num_devices} CUDA device(s): {', '.join(AVAILABLE_GPUS)}", flush=True)
for i in range(num_devices):
    props = torch.cuda.get_device_properties(i)
    total_gb = round(props.total_memory / (1024**3), 2)
    print(f"  - Device {i}: {props.name} ({total_gb} GB VRAM)", flush=True)

if torch.cuda.is_available():
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

if diffusers is not None:
    # Disable torchao & xformers checks in diffusers
    import diffusers.utils.import_utils as diff_import_utils
    diff_import_utils._xformers_available = False
    diff_import_utils.is_xformers_available = lambda: False
    diff_import_utils._torchao_available = False
    diff_import_utils.is_torchao_available = lambda: False

    if sdnq is not None:
        import sdnq.quantizer
        importlib.reload(sdnq.quantizer)
        importlib.reload(sdnq)
        import diffusers.quantizers.auto as diff_auto_q
        diff_auto_q.AUTO_QUANTIZER_MAPPING["sdnq"] = sdnq.quantizer.SDNQQuantizer
        diff_auto_q.AUTO_QUANTIZATION_CONFIG_MAPPING["sdnq"] = sdnq.quantizer.SDNQConfig
        diff_auto_q.AUTO_QUANTIZER_MAPPING["sdnq_training"] = sdnq.quantizer.SDNQQuantizer
        diff_auto_q.AUTO_QUANTIZATION_CONFIG_MAPPING["sdnq_training"] = sdnq.quantizer.SDNQConfig

    # Allow assign_to_params_buffers=True in Diffusers model loading for PyTorch 2.6
    import diffusers.models.model_loading_utils as diff_mlu
    diff_mlu.check_support_param_buffer_assignment = lambda *args, **kwargs: True

    import diffusers.models.attention_dispatch as attn_dispatch
    from diffusers import Flux2KleinPipeline, AutoencoderKLFlux2
else:
    attn_dispatch = None
    Flux2KleinPipeline = None
    AutoencoderKLFlux2 = None

from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import Response, JSONResponse

def fast_full_attention(query, key, value, *args, **kwargs):
    orig_dtype = query.dtype
    needs_cast = (query.dtype == torch.bfloat16)
    q = query.to(torch.float16) if needs_cast else query
    k = key.to(torch.float16) if needs_cast else key
    v = value.to(torch.float16) if needs_cast else value
    attn_mask = kwargs.get("attn_mask", kwargs.get("attn_bias", None))
    if attn_mask is not None and attn_mask.dtype == torch.bfloat16:
        attn_mask = attn_mask.to(torch.float16)
    sdpa_kwargs = {
        "dropout_p": kwargs.get("dropout_p", 0.0),
        "is_causal": kwargs.get("is_causal", False)
    }
    if attn_mask is not None:
        sdpa_kwargs["attn_mask"] = attn_mask
    if kwargs.get("scale") is not None:
        sdpa_kwargs["scale"] = kwargs["scale"]
    q_p, k_p, v_p = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
    out_p = torch.nn.functional.scaled_dot_product_attention(q_p, k_p, v_p, **sdpa_kwargs)
    out = out_p.permute(0, 2, 1, 3)
    return out.to(orig_dtype) if needs_cast else out

def safe_sliced_attention(query, key, value, *args, **kwargs):
    orig_dtype = query.dtype
    needs_cast = (query.dtype == torch.bfloat16)
    q = query.to(torch.float16) if needs_cast else query
    k = key.to(torch.float16) if needs_cast else key
    v = value.to(torch.float16) if needs_cast else value
    attn_mask = kwargs.get("attn_mask", kwargs.get("attn_bias", None))
    if attn_mask is not None and attn_mask.dtype == torch.bfloat16:
        attn_mask = attn_mask.to(torch.float16)
    sdpa_kwargs = {
        "dropout_p": kwargs.get("dropout_p", 0.0),
        "is_causal": kwargs.get("is_causal", False)
    }
    if attn_mask is not None:
        sdpa_kwargs["attn_mask"] = attn_mask
    if kwargs.get("scale") is not None:
        sdpa_kwargs["scale"] = kwargs["scale"]
    try:
        q_p, k_p, v_p = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        out_p = torch.nn.functional.scaled_dot_product_attention(q_p, k_p, v_p, **sdpa_kwargs)
        out = out_p.permute(0, 2, 1, 3)
        return out.to(orig_dtype) if needs_cast else out
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        torch.cuda.empty_cache()
        H = q.shape[2]
        chunks = []
        for i in range(H):
            qi_p = q[:, :, i:i+1, :].permute(0, 2, 1, 3)
            ki_p = k[:, :, i:i+1, :].permute(0, 2, 1, 3)
            vi_p = v[:, :, i:i+1, :].permute(0, 2, 1, 3)
            chunk_p = torch.nn.functional.scaled_dot_product_attention(qi_p, ki_p, vi_p, **sdpa_kwargs)
            chunks.append(chunk_p.permute(0, 2, 1, 3))
        out = torch.cat(chunks, dim=2)
        return out.to(orig_dtype) if needs_cast else out

def setup_attention_dispatcher(model_choice: str):
    if attn_dispatch is None:
        return
    active_fn = fast_full_attention if model_choice == "flux_klein_4b" else safe_sliced_attention
    attn_dispatch._native_attention = active_fn
    attn_dispatch.dispatch_attention_fn = active_fn
    if hasattr(attn_dispatch, "_AttentionBackendRegistry"):
        for b_name in list(attn_dispatch._AttentionBackendRegistry._backends.keys()):
            attn_dispatch._AttentionBackendRegistry._backends[b_name] = active_fn
        attn_dispatch._AttentionBackendRegistry.set_active_backend(attn_dispatch.AttentionBackendName.NATIVE)

MODEL_CONFIGS = {
    "flux_klein_4b": {
        "repo_id": "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic",
        "embeds_file": "flux4b_manga_embeds.pt",
        "name": "FLUX.2 Klein 4B",
    },
    "flux_klein_9b": {
        "repo_id": "Disty0/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32",
        "embeds_file": "flux9b_manga_embeds.pt",
        "name": "FLUX.2 Klein 9B",
    }
}

PRIMARY_HF_URLS = {
    "flux4b_manga_embeds.pt": "https://huggingface.co/HungAI966/manga-flux-embeds/resolve/main/flux4b_manga_embeds.pt",
    "flux9b_manga_embeds.pt": "https://huggingface.co/HungAI966/manga-flux-embeds/resolve/main/flux9b_manga_embeds.pt",
}

FALLBACK_DRIVE_IDS = {
    "flux4b_manga_embeds.pt": "14LTQz8OtJBZiKP1MWIPmMjj5CAsb3Xxp",
    "flux9b_manga_embeds.pt": "1XdiNH4daPo0B5ECux32-OpnKWzUBN0v8",
}

def locate_embeds_file(filename: str) -> str:
    dest_path = os.path.join(BASE_DIR, filename)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
        return dest_path

    # Tier 1: Hugging Face Direct CDN
    if filename in PRIMARY_HF_URLS and PRIMARY_HF_URLS[filename]:
        hf_url = PRIMARY_HF_URLS[filename]
        print(f"[Embeddings] Downloading '{filename}' from Hugging Face CDN...", flush=True)
        try:
            req = urllib.request.Request(hf_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f_out:
                f_out.write(resp.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                file_mb = round(os.path.getsize(dest_path) / (1024 * 1024), 2)
                print(f"[Embeddings] Downloaded '{filename}' ({file_mb} MB)", flush=True)
                return dest_path
        except Exception as e_hf:
            print(f"[Embeddings] Hugging Face download failed ({e_hf}). Trying Google Drive fallback...", flush=True)

    # Tier 2: Google Drive Public fallback
    if filename in FALLBACK_DRIVE_IDS and FALLBACK_DRIVE_IDS[filename]:
        fid = FALLBACK_DRIVE_IDS[filename]
        print(f"[Embeddings] Downloading '{filename}' from Google Drive (ID: {fid})...", flush=True)
        download_url = f"https://drive.google.com/uc?id={fid}&export=download"
        try:
            req = urllib.request.Request(download_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f_out:
                f_out.write(resp.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                file_mb = round(os.path.getsize(dest_path) / (1024 * 1024), 2)
                print(f"[Embeddings] Downloaded '{filename}' from Google Drive ({file_mb} MB)", flush=True)
                return dest_path
        except Exception:
            try:
                import gdown
                gdown.download(f"https://drive.google.com/uc?id={fid}", dest_path, quiet=False)
                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                    return dest_path
            except Exception:
                pass

    raise FileNotFoundError(f"[Embeddings] Could not locate or download '{filename}'.")

dtype = torch.float16 if torch.cuda.is_available() else torch.float32
EMBEDS_CACHE = {}

def get_cached_embeds(model_key: str, device: str):
    cache_key = f"{model_key}_{device}"
    if cache_key not in EMBEDS_CACHE:
        fpath = locate_embeds_file(MODEL_CONFIGS[model_key]["embeds_file"])
        raw = torch.load(fpath, map_location=device)
        if isinstance(raw, dict):
            raw = raw.get("prompt_embeds", raw)
        if isinstance(raw, torch.Tensor):
            raw = raw.to(dtype=dtype, device=device)
        EMBEDS_CACHE[cache_key] = raw
    return EMBEDS_CACHE[cache_key]

app = FastAPI(title="MangaTranslator Dual-GPU Kaggle Inpainting Server")

# Dual-GPU Worker Pool Management
GPU_WORKER_QUEUE: Optional[asyncio.Queue] = None
DEVICE_LOCKS: dict = {}

def get_gpu_worker_queue() -> asyncio.Queue:
    global GPU_WORKER_QUEUE
    if GPU_WORKER_QUEUE is None:
        GPU_WORKER_QUEUE = asyncio.Queue()
        for dev in AVAILABLE_GPUS:
            GPU_WORKER_QUEUE.put_nowait(dev)
    return GPU_WORKER_QUEUE

def get_device_lock(dev: str) -> asyncio.Lock:
    global DEVICE_LOCKS
    if dev not in DEVICE_LOCKS:
        DEVICE_LOCKS[dev] = asyncio.Lock()
    return DEVICE_LOCKS[dev]

PIPELINES: dict = {dev: {"pipe": None, "model": None} for dev in AVAILABLE_GPUS}
ACTIVE_MODEL_CHOICE: str = MODEL_CHOICE
TOTAL_REQUESTS_PROCESSED: int = 0
SERVER_START_TIME: float = time.time()

def build_single_pipeline(target_model: str, target_device: str):
    cfg = MODEL_CONFIGS[target_model]
    setup_attention_dispatcher(target_model)
    dev_idx = int(target_device.split(":")[-1]) if ":" in target_device else 0
    use_cuda = torch.cuda.is_available() and target_device.startswith("cuda")
    if use_cuda:
        torch.cuda.set_device(dev_idx)

    # Allow specific cuda device string in diffusers pipeline (e.g. "cuda:0", "cuda:1")
    if diffusers is not None:
        import diffusers.pipelines.pipeline_utils as diff_pu
        if target_device not in diff_pu.SUPPORTED_DEVICE_MAP:
            diff_pu.SUPPORTED_DEVICE_MAP.append(target_device)

    dev_ctx = torch.cuda.device(dev_idx) if use_cuda else nullcontext()
    with dev_ctx:
        # Pre-load VAE with real checkpoint weights to avoid PyTorch 2.6 meta-tensor zeroing bug
        vae = None
        if AutoencoderKLFlux2 is not None:
            vae = AutoencoderKLFlux2.from_pretrained(
                cfg["repo_id"],
                subfolder="vae",
                torch_dtype=dtype,
                token=os.environ.get("HF_TOKEN"),
            )
            if use_cuda:
                vae = vae.to(target_device)

        pipe = Flux2KleinPipeline.from_pretrained(
            cfg["repo_id"],
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            device_map=target_device if use_cuda else None,
            token=os.environ.get("HF_TOKEN"),
        )
    if hasattr(pipe.transformer, "set_attention_backend"):
        try:
            pipe.transformer.set_attention_backend("native")
        except Exception:
            pass

    if target_model == "flux_klein_4b":
        for attr in ["disable_attention_slicing", "disable_tiling", "disable_slicing"]:
            for obj in [pipe, getattr(pipe, "vae", None)]:
                if obj and hasattr(obj, attr):
                    try:
                        getattr(obj, attr)()
                    except Exception:
                        pass
    else:
        if hasattr(pipe, "vae") and pipe.vae is not None:
            for attr in ["enable_tiling", "enable_slicing"]:
                if hasattr(pipe.vae, attr):
                    try:
                        getattr(pipe.vae, attr)()
                    except Exception:
                        pass

    pipe._model_name = target_model
    pipe._target_device = target_device
    return pipe

async def ensure_pipeline(target_model: str, device_id: str):
    global PIPELINES
    current = PIPELINES[device_id]
    if current["pipe"] is not None and current["model"] == target_model:
        return current["pipe"]

    dev_idx = int(device_id.split(":")[-1]) if ":" in device_id else 0
    if current["pipe"] is not None:
        print(f"[Model | {device_id}] Offloading previous model '{current['model']}' from VRAM...", flush=True)
        del current["pipe"]
        current["pipe"] = None
        current["model"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cfg = MODEL_CONFIGS[target_model]
    print(f"[Model | {device_id}] Loading {cfg['name']} onto {device_id}...", flush=True)
    pipe = await asyncio.to_thread(build_single_pipeline, target_model, device_id)
    current["pipe"] = pipe
    current["model"] = target_model
    get_cached_embeds(target_model, device_id)
    vram_used = round(torch.cuda.memory_allocated(dev_idx) / (1024**3), 2) if torch.cuda.is_available() else 0
    print(f"[Model | {device_id}] Ready: {cfg['name']} (VRAM allocated: {vram_used} GB)", flush=True)
    return pipe

# Preload initial model on boot
if PRELOAD_ON_BOOT and MODEL_CHOICE in MODEL_CONFIGS:
    print(f"[Startup] Preloading {MODEL_CONFIGS[MODEL_CHOICE]['name']} across available GPUs...", flush=True)
    for dev in AVAILABLE_GPUS:
        pipe = build_single_pipeline(MODEL_CHOICE, dev)
        PIPELINES[dev]["pipe"] = pipe
        PIPELINES[dev]["model"] = MODEL_CHOICE
        get_cached_embeds(MODEL_CHOICE, dev)
        dev_idx = int(dev.split(":")[-1]) if ":" in dev else 0
        vram_used = round(torch.cuda.memory_allocated(dev_idx) / (1024**3), 2)
        print(f"  - {dev} loaded: {MODEL_CONFIGS[MODEL_CHOICE]['name']} (VRAM: {vram_used} GB)", flush=True)
else:
    print("[Startup] Server in Standby mode. Models will load dynamically on first request.", flush=True)

@app.get("/")
@app.get("/health")
def health_check():
    gpu_stats = {}
    total_vram_used = 0.0
    for i in range(torch.cuda.device_count()):
        dev_name = f"cuda:{i}"
        vram = round(torch.cuda.memory_allocated(i) / (1024**3), 2)
        total_vram_used += vram
        gpu_stats[dev_name] = {
            "vram_gb": vram,
            "max_vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
            "loaded_model": PIPELINES.get(dev_name, {}).get("model") or "None (Standby)",
        }
    uptime_mins = round((time.time() - SERVER_START_TIME) / 60, 1)
    primary_model = PIPELINES.get("cuda:0", {}).get("model") or ACTIVE_MODEL_CHOICE
    model_display = MODEL_CONFIGS.get(primary_model, {}).get("name", primary_model)
    return {
        "status": "ok",
        "server": f"Kaggle Dual-T4 ({len(AVAILABLE_GPUS)}x GPU)",
        "server_capacity": max(1, len(AVAILABLE_GPUS)),
        "model": model_display,
        "loaded_model": model_display,
        "active_model_key": primary_model,
        "vram_gb": total_vram_used,
        "gpu": f"Tesla T4 x{len(AVAILABLE_GPUS)} ({total_vram_used} GB total used)",
        "gpus": gpu_stats,
        "uptime_mins": uptime_mins,
        "total_requests": TOTAL_REQUESTS_PROCESSED,
    }

@app.post("/switch_model")
@app.get("/switch_model")
async def switch_model_endpoint(model_name: Optional[str] = Form(None)):
    global ACTIVE_MODEL_CHOICE
    target = (model_name or "").strip()
    if not target or target not in MODEL_CONFIGS:
        target = ACTIVE_MODEL_CHOICE

    ACTIVE_MODEL_CHOICE = target
    model_display = MODEL_CONFIGS[target]["name"]
    # Switch on all available GPUs sequentially to avoid CUDA multi-thread context conflicts
    for dev in AVAILABLE_GPUS:
        await ensure_pipeline(target, dev)
    resp_data = health_check()
    resp_data.update({
        "status": "ok",
        "message": f"All GPUs switched to {model_display}",
        "model": model_display,
        "loaded_model": model_display,
        "active_model_key": target,
    })
    return resp_data

@app.post("/inpaint")
async def inpaint_endpoint(
    request: Request,
    image: UploadFile = File(...),
    mask: UploadFile = File(None),
    prompt: str = Form(""),
    width: int = Form(1024),
    height: int = Form(1024),
    num_inference_steps: int = Form(4),
    guidance_scale: float = Form(1.0),
    seed: int = Form(-1),
    model_name: str = Form(None)
):
    global TOTAL_REQUESTS_PROCESSED
    try:
        active_model = model_name if (model_name and model_name in MODEL_CONFIGS) else ACTIVE_MODEL_CHOICE
        img_bytes = await image.read()
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_w, orig_h = img_pil.size
        target_w = max(64, min(1024, round(orig_w / 16) * 16))
        target_h = max(64, min(1024, round(orig_h / 16) * 16))
        img_in = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS) if (target_w, target_h) != (orig_w, orig_h) else img_pil

        # Acquire an available GPU worker from pool
        worker_queue = get_gpu_worker_queue()
        assigned_device = await worker_queue.get()
        dev_lock = get_device_lock(assigned_device)
        try:
            async with dev_lock:
                pipe = await ensure_pipeline(active_model, assigned_device)
                embeds = get_cached_embeds(active_model, assigned_device)
                generator = torch.Generator(device="cpu").manual_seed(int(seed)) if (seed is not None and int(seed) >= 0) else None

                pipe_kwargs = {
                    "image": img_in,
                    "height": target_h,
                    "width": target_w,
                    "guidance_scale": float(guidance_scale),
                    "num_inference_steps": max(1, min(12, int(num_inference_steps))),
                    "generator": generator,
                    "prompt_embeds": embeds.to(assigned_device),
                }

                def _run_gpu_inference():
                    dev_idx = int(assigned_device.split(":")[-1]) if ":" in assigned_device else 0
                    if torch.cuda.is_available():
                        torch.cuda.set_device(dev_idx)
                    start_t = time.time()
                    with torch.inference_mode():
                        out = pipe(**pipe_kwargs)
                    return out.images[0], round(time.time() - start_t, 2)

                result_img, elapsed = await asyncio.to_thread(_run_gpu_inference)
                TOTAL_REQUESTS_PROCESSED += 1

                if (target_w, target_h) != (orig_w, orig_h):
                    result_img = result_img.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

                out_buf = io.BytesIO()
                result_img.save(out_buf, format="PNG")
                client_host = request.client.host if (request and request.client) else ""
                headers = request.headers if request else {}
                is_cf = ("cf-ray" in headers or "cf-connecting-ip" in headers or "trycloudflare.com" in headers.get("host", ""))
                is_ts = (client_host.startswith("100.") or "100." in headers.get("host", ""))
                conn_tag = "Tailscale P2P" if is_ts else ("Cloudflare Tunnel" if is_cf else "Direct")
                print(f"[Inpaint | {conn_tag} | {assigned_device}] {orig_w}x{orig_h} in {elapsed}s (Req #{TOTAL_REQUESTS_PROCESSED})", flush=True)
                return Response(content=out_buf.getvalue(), media_type="image/png")
        finally:
            worker_queue.put_nowait(assigned_device)

    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Inpaint Error] {e}", flush=True)
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/reset")
@app.post("/reset")
def reset_endpoint():
    global PIPELINES
    for dev, info in PIPELINES.items():
        if info["pipe"] is not None:
            del info["pipe"]
            info["pipe"] = None
            info["model"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    return {"status": "ok", "message": "All GPU pipelines reset"}

SERVER_PORT = 8000

# Anti-Timeout Heartbeat Worker for Kaggle
async def kaggle_heartbeat_worker():
    """Continuously prints server status every 30 seconds to prevent Kaggle draft session timeout."""
    start_time = time.time()
    while True:
        try:
            await asyncio.sleep(30)
            uptime_mins = round((time.time() - start_time) / 60, 1)
            gpu_info = []
            for i in range(torch.cuda.device_count()):
                v = round(torch.cuda.memory_allocated(i) / (1024**3), 2)
                gpu_info.append(f"GPU {i}: {v}GB")
            gpu_str = " | ".join(gpu_info) if gpu_info else "No GPU"
            avail = get_gpu_worker_queue().qsize()
            print(
                f"[Kaggle Heartbeat | {time.strftime('%H:%M:%S')}] Uptime: {uptime_mins}m | {gpu_str} | "
                f"Idle Workers: {avail}/{len(AVAILABLE_GPUS)} | Req Count: {TOTAL_REQUESTS_PROCESSED}",
                flush=True,
            )
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[Kaggle Heartbeat Warning] {e}", flush=True)

async def run_server():
    global GPU_WORKER_QUEUE, DEVICE_LOCKS
    GPU_WORKER_QUEUE = asyncio.Queue()
    for dev in AVAILABLE_GPUS:
        GPU_WORKER_QUEUE.put_nowait(dev)
    DEVICE_LOCKS = {dev: asyncio.Lock() for dev in AVAILABLE_GPUS}

    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app=app, host="0.0.0.0", port=SERVER_PORT, log_level="warning"))
    server_task = asyncio.create_task(server.serve())
    heartbeat_task = asyncio.create_task(kaggle_heartbeat_worker())
    await asyncio.sleep(1.5)

    def _sync_url_to_gist(url_to_publish: str):
        clean_gist_id = (GIST_ID or "").strip()
        if "/" in clean_gist_id:
            clean_gist_id = clean_gist_id.rstrip("/").split("/")[-1]
        clean_token = (GITHUB_TOKEN or "").strip()
        if not clean_gist_id or not clean_token:
            return

        print(f"[Auto-Sync] Publishing URL to GitHub Gist ({clean_gist_id[:6]}...)...", flush=True)
        try:
            import json
            auth_prefix = "Bearer " if clean_token.startswith("ghp_") or clean_token.startswith("github_pat_") else "token "
            headers = {
                "User-Agent": "MangaTranslator-Kaggle/1.0",
                "Accept": "application/vnd.github+json",
                "Authorization": f"{auth_prefix}{clean_token}",
                "Content-Type": "application/json",
            }
            body = {
                "description": "MangaTranslator Remote Server URL Relay",
                "files": {
                    "cloudflare_url.txt": {
                        "content": url_to_publish.strip()
                    }
                }
            }
            req = urllib.request.Request(
                f"https://api.github.com/gists/{clean_gist_id}",
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="PATCH"
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status in (200, 201):
                    print("✅ [Auto-Sync] Remote server URL successfully updated in GitHub Gist!", flush=True)
                else:
                    print(f"⚠️ [Auto-Sync] GitHub API returned HTTP status {resp.status}", flush=True)
        except Exception as exc:
            print(f"⚠️ [Auto-Sync] Could not update GitHub Gist: {exc}", flush=True)

    active_tunnel_url = None

    # Step 1: Cloudflare Tunnel (Primary)
    print("[Network] Starting Cloudflare Tunnel (Primary)...", flush=True)
    if not os.path.exists("/usr/local/bin/cloudflared"):
        os.system("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

    cf_log = "/tmp/cloudflared.log"
    os.system(f"rm -f {cf_log}")
    proc_cf = subprocess.Popen([
        "cloudflared", "tunnel", "--url", f"http://127.0.0.1:{SERVER_PORT}", "--protocol", "http2", "--logfile", cf_log
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cf_url = None
    try:
        for _ in range(40):
            await asyncio.sleep(0.5)
            if os.path.exists(cf_log):
                with open(cf_log, "r") as f:
                    match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
                    if match:
                        cf_url = match.group(0)
                        break
            if proc_cf.poll() is not None:
                break
    except (asyncio.CancelledError, KeyboardInterrupt):
        proc_cf.terminate()
        os.system("pkill -9 cloudflared 2>/dev/null || true")
        raise

    if cf_url:
        print(f"[Network] Checking Cloudflare health ({cf_url}/health)...", flush=True)
        health_ok = False
        def _check_cf_health():
            try:
                req = urllib.request.Request(f"{cf_url}/health", headers={"User-Agent": "MangaTranslator-Check/1.0"})
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    return resp.status == 200
            except Exception:
                return False

        for _ in range(25):
            if await asyncio.to_thread(_check_cf_health):
                health_ok = True
                break
            await asyncio.sleep(1.0)

        active_tunnel_url = cf_url
        print("\n" + "=" * 60, flush=True)
        print("🎉 CLOUDFLARE SERVER READY (DUAL T4)!", flush=True)
        print(f"🔗 URL: {active_tunnel_url}", flush=True)
        if not health_ok:
            print("⚠️ Note: Cloudflare edge is still propagating.", flush=True)
        print("=" * 60 + "\n", flush=True)
        _sync_url_to_gist(active_tunnel_url)
    else:
        print("[Network] Cloudflare tunnel failed or timed out. Falling back to zrok...", flush=True)
        proc_cf.terminate()
        os.system("pkill -9 cloudflared 2>/dev/null || true")

        # Step 2: zrok Tunnel (Fallback)
        zrok_url = None
        if ZROK_ENABLE_TOKEN and ZROK_ENABLE_TOKEN.strip():
            token = ZROK_ENABLE_TOKEN.strip()
            raw_name = (ZROK_UNIQUE_NAME or "").strip().lower()
            unique_name = re.sub(r'[^a-z0-9]', '', raw_name)[:32]
            if len(unique_name) < 4:
                unique_name = "mangahungflux"
            print(f"[Network] Connecting to zrok Zero-Trust fallback tunnel (name: {unique_name})...", flush=True)

            zrok_bin = "zrok2" if os.system("which zrok2 > /dev/null 2>&1") == 0 else "zrok"
            if os.system(f"which {zrok_bin} > /dev/null 2>&1") != 0:
                print("[Network] Installing zrok binary on Kaggle...", flush=True)
                os.system("curl -sSf https://get.openziti.io/install.bash | bash -s zrok > /dev/null 2>&1 || true")
                zrok_bin = "zrok2" if os.system("which zrok2 > /dev/null 2>&1") == 0 else "zrok"
                if os.system(f"which {zrok_bin} > /dev/null 2>&1") != 0:
                    os.system(
                        "curl -fsSL https://github.com/openziti/zrok/releases/download/v2.0.9/zrok_2.0.9_linux_amd64.tar.gz "
                        "-o /tmp/zrok.tar.gz && tar -xzf /tmp/zrok.tar.gz -C /usr/local/bin zrok zrok2 2>/dev/null "
                        "|| tar -xzf /tmp/zrok.tar.gz -C /usr/local/bin && chmod +x /usr/local/bin/zrok* 2>/dev/null || true"
                    )
                    zrok_bin = "zrok2" if os.path.exists("/usr/local/bin/zrok2") else "zrok"

            os.system(f"{zrok_bin} enable {token} > /dev/null 2>&1 || true")
            time.sleep(0.5)
            os.system("pkill -9 zrok 2>/dev/null || true")
            os.system("pkill -9 zrok2 2>/dev/null || true")
            time.sleep(0.5)

            zrok_log = "/tmp/zrok.log"
            zrok_res_log = "/tmp/zrok_reserve.log"
            os.system(f"rm -f {zrok_log} {zrok_res_log}")
            os.system(f"{zrok_bin} release {unique_name} > /dev/null 2>&1 || true")
            time.sleep(0.5)

            os.system(f"{zrok_bin} reserve public http://127.0.0.1:{SERVER_PORT} --unique-name {unique_name} > {zrok_res_log} 2>&1 || true")

            reserve_ok = True
            if os.path.exists(zrok_res_log):
                with open(zrok_res_log, "r", errors="ignore") as f_res:
                    res_txt = f_res.read()
                    if "ERROR" in res_txt or "409" in res_txt:
                        reserve_ok = False

            if reserve_ok:
                share_cmd = f"{zrok_bin} share reserved {unique_name} --headless"
                expected_url = f"https://{unique_name}.share.zrok.io"
            else:
                print(f"[Network] Reserved name '{unique_name}' is locked. Using direct public zrok share...", flush=True)
                share_cmd = f"{zrok_bin} share public http://127.0.0.1:{SERVER_PORT} --headless"
                expected_url = None

            proc_zrok = subprocess.Popen(
                f"{share_cmd} > {zrok_log} 2>&1",
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            for _ in range(40):
                await asyncio.sleep(0.5)
                if os.path.exists(zrok_log):
                    with open(zrok_log, "r", errors="ignore") as f_zk:
                        content = f_zk.read()
                        m = re.search(r"https?://[a-zA-Z0-9-]+\.share\.zrok\.io", content)
                        if m:
                            zrok_url = m.group(0).replace("http://", "https://")
                            break
                        if expected_url and "sharing target:" in content and proc_zrok.poll() is None:
                            zrok_url = expected_url
                            break
                if proc_zrok.poll() is not None and not zrok_url:
                    break

            if zrok_url:
                def _check_zk_health():
                    try:
                        req = urllib.request.Request(f"{zrok_url}/health", headers={"User-Agent": "MangaTranslator-Check/1.0"})
                        with urllib.request.urlopen(req, timeout=3.5) as resp:
                            return resp.status == 200
                    except Exception:
                        return False

                for _ in range(15):
                    if await asyncio.to_thread(_check_zk_health):
                        break
                    await asyncio.sleep(1.0)

                active_tunnel_url = zrok_url
                print("\n" + "=" * 60, flush=True)
                print("🎉 ZROK PERSISTENT URL READY (DUAL T4 - FALLBACK)!", flush=True)
                print(f"🔗 STATIC URL: {active_tunnel_url}", flush=True)
                print("=" * 60 + "\n", flush=True)
                _sync_url_to_gist(active_tunnel_url)

        if not active_tunnel_url:
            raise RuntimeError("[Network] Failed to establish tunnel via Cloudflare (primary) or zrok (fallback).")

    try:
        await server_task
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        pass
    finally:
        heartbeat_task.cancel()
        server.should_exit = True
        os.system("pkill -9 cloudflared 2>/dev/null || true")
        os.system("pkill -9 zrok 2>/dev/null || true")
        os.system("pkill -9 zrok2 2>/dev/null || true")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    try:
        active_loop = asyncio.get_running_loop()
    except RuntimeError:
        active_loop = None

    if active_loop is not None and active_loop.is_running():
        try:
            import nest_asyncio
            nest_asyncio.apply()
            active_loop.run_until_complete(run_server())
        except Exception:
            active_loop.create_task(run_server())
    else:
        asyncio.run(run_server())
