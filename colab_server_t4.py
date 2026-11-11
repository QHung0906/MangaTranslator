# ==============================================================================
# FLUX.2 Klein Remote Inpainting Server (Tesla T4 GPU & Kaggle Compatible)
# Dedicated High-Performance Inpainting Backend for MangaTranslator
# ==============================================================================

# @title Server Configuration & Startup
MODEL_CHOICE = "flux_klein_4b"  # @param ["flux_klein_4b", "flux_klein_9b"]
HF_TOKEN = ""  # @param {type:"string"}
TAILSCALE_AUTHKEY = ""  # @param {type:"string"}
TAILSCALE_HOSTNAME = "colab-flux-1"  # @param {type:"string"}
TAILSCALE_STATE = ""  # @param {type:"string"}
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
from typing import Optional
from PIL import Image

# Block torchao import to prevent Colab FqnToConfig conflict
sys.modules['torchao'] = None
sys.modules['torchao.quantization'] = None

# Configure PyTorch & Diffusers runtime
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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

# Uninstall pre-installed incompatible torchao
subprocess.run(
    [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

# Install required dependencies if missing
try:
    import sdnq
    import fastapi
    import uvicorn
    import diffusers
except ImportError:
    print("[Setup] Installing required dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "fastapi", "uvicorn", "python-multipart", "gdown",
        "diffusers>=0.33.0", "transformers", "accelerate", "sdnq>=0.2.2", "sentencepiece", "protobuf"
    ], check=True)
    import sdnq
    import fastapi
    import uvicorn
    import diffusers

import torch
if not torch.cuda.is_available():
    raise RuntimeError("[CUDA] No CUDA GPU detected! Please go to Runtime -> Change runtime type -> Select T4 GPU.")

gc.collect()
torch.cuda.empty_cache()
cur_vram = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
if cur_vram > 2.0:
    print(f"[CUDA] Warning: High initial VRAM ({cur_vram} GB). Restart runtime if OOM occurs.")

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Disable torchao & xformers checks in diffusers
import diffusers.utils.import_utils as diff_import_utils
diff_import_utils._xformers_available = False
diff_import_utils.is_xformers_available = lambda: False
diff_import_utils._torchao_available = False
diff_import_utils.is_torchao_available = lambda: False

# Configure SDNQ quantizer mapping
import sdnq.quantizer
importlib.reload(sdnq.quantizer)
importlib.reload(sdnq)
import diffusers.quantizers.auto as diff_auto_q
diff_auto_q.AUTO_QUANTIZER_MAPPING["sdnq"] = sdnq.quantizer.SDNQQuantizer
diff_auto_q.AUTO_QUANTIZATION_CONFIG_MAPPING["sdnq"] = sdnq.quantizer.SDNQConfig
diff_auto_q.AUTO_QUANTIZER_MAPPING["sdnq_training"] = sdnq.quantizer.SDNQQuantizer
diff_auto_q.AUTO_QUANTIZATION_CONFIG_MAPPING["sdnq_training"] = sdnq.quantizer.SDNQConfig

import diffusers.models.attention_dispatch as attn_dispatch
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import Response, JSONResponse
from diffusers import Flux2KleinPipeline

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

# Primary source: Hugging Face Direct CDN (~0.2s, no quota limits)
PRIMARY_HF_URLS = {
    "flux4b_manga_embeds.pt": "https://huggingface.co/HungAI966/manga-flux-embeds/resolve/main/flux4b_manga_embeds.pt",
    "flux9b_manga_embeds.pt": "https://huggingface.co/HungAI966/manga-flux-embeds/resolve/main/flux9b_manga_embeds.pt",
}

# Secondary fallback: Google Drive Public
FALLBACK_DRIVE_IDS = {
    "flux4b_manga_embeds.pt": "14LTQz8OtJBZiKP1MWIPmMjj5CAsb3Xxp",
    "flux9b_manga_embeds.pt": "1XdiNH4daPo0B5ECux32-OpnKWzUBN0v8",
}

def locate_embeds_file(filename: str) -> str:
    dest_path = os.path.join("/content", filename)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
        return dest_path

    # Tier 1: Download from Hugging Face Direct CDN
    if filename in PRIMARY_HF_URLS and PRIMARY_HF_URLS[filename]:
        hf_url = PRIMARY_HF_URLS[filename]
        print(f"[Embeddings] Downloading '{filename}' from Hugging Face CDN...")
        try:
            req = urllib.request.Request(hf_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f_out:
                f_out.write(resp.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                file_mb = round(os.path.getsize(dest_path) / (1024 * 1024), 2)
                print(f"[Embeddings] Downloaded '{filename}' ({file_mb} MB)")
                return dest_path
        except Exception as e_hf:
            print(f"[Embeddings] Hugging Face download failed ({e_hf}). Trying Google Drive fallback...")

    # Tier 2: Google Drive Public fallback
    if filename in FALLBACK_DRIVE_IDS and FALLBACK_DRIVE_IDS[filename]:
        fid = FALLBACK_DRIVE_IDS[filename]
        print(f"[Embeddings] Downloading '{filename}' from Google Drive (ID: {fid})...")
        download_url = f"https://drive.google.com/uc?id={fid}&export=download"
        try:
            req = urllib.request.Request(download_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f_out:
                f_out.write(resp.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                file_mb = round(os.path.getsize(dest_path) / (1024 * 1024), 2)
                print(f"[Embeddings] Downloaded '{filename}' from Google Drive ({file_mb} MB)")
                return dest_path
        except Exception as e:
            try:
                import gdown
                gdown.download(f"https://drive.google.com/uc?id={fid}", dest_path, quiet=False)
                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
                    return dest_path
            except Exception:
                pass

    # Tier 3: Manual upload fallback
    try:
        from google.colab import files
        print(f"[Embeddings] Network download unavailable. Please upload '{filename}':")
        uploaded = files.upload()
        if filename in uploaded:
            with open(dest_path, "wb") as f:
                f.write(uploaded[filename])
            return dest_path
    except Exception:
        pass

    raise FileNotFoundError(f"[Embeddings] Could not locate or download '{filename}'.")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
EMBEDS_CACHE = {}

def get_cached_embeds(model_key: str, device: str):
    if model_key not in EMBEDS_CACHE:
        fpath = locate_embeds_file(MODEL_CONFIGS[model_key]["embeds_file"])
        raw = torch.load(fpath, map_location=device)
        if isinstance(raw, dict):
            raw = raw.get("prompt_embeds", raw)
        if isinstance(raw, torch.Tensor):
            raw = raw.to(dtype=dtype, device=device)
        EMBEDS_CACHE[model_key] = raw
    return EMBEDS_CACHE[model_key]

app = FastAPI(title="MangaTranslator Remote Inpainting Server")
ACTIVE_PIPELINE = None
ACTIVE_MODEL_NAME = None
PIPELINE_LOCK = asyncio.Lock()
INFERENCE_LOCK = asyncio.Lock()

def build_single_pipeline(target_model: str):
    cfg = MODEL_CONFIGS[target_model]
    setup_attention_dispatcher(target_model)
    pipe = Flux2KleinPipeline.from_pretrained(
        cfg["repo_id"],
        text_encoder=None,
        tokenizer=None,
        torch_dtype=dtype,
        device_map="cuda",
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
    return pipe

async def ensure_pipeline(target_model: str):
    global ACTIVE_PIPELINE, ACTIVE_MODEL_NAME
    if ACTIVE_PIPELINE is not None and ACTIVE_MODEL_NAME == target_model:
        return ACTIVE_PIPELINE

    async with PIPELINE_LOCK:
        if ACTIVE_PIPELINE is not None and ACTIVE_MODEL_NAME == target_model:
            return ACTIVE_PIPELINE

        if ACTIVE_PIPELINE is not None:
            print(f"[Model] Offloading previous model '{ACTIVE_MODEL_NAME}' from GPU VRAM...")
            del ACTIVE_PIPELINE
            ACTIVE_PIPELINE = None
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

        cfg = MODEL_CONFIGS[target_model]
        print(f"[Model] Loading {cfg['name']} onto GPU...")
        pipe = await asyncio.to_thread(build_single_pipeline, target_model)
        ACTIVE_PIPELINE = pipe
        ACTIVE_MODEL_NAME = target_model
        get_cached_embeds(target_model, device)
        vram_used = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
        print(f"[Model] Ready: {cfg['name']} (VRAM allocated: {vram_used} GB)")
        return ACTIVE_PIPELINE

if PRELOAD_ON_BOOT and MODEL_CHOICE in MODEL_CONFIGS:
    print(f"[Startup] Preloading {MODEL_CONFIGS[MODEL_CHOICE]['name']}...")
    ACTIVE_PIPELINE = build_single_pipeline(MODEL_CHOICE)
    ACTIVE_MODEL_NAME = MODEL_CHOICE
    get_cached_embeds(MODEL_CHOICE, device)
    vram_used = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
    print(f"[Startup] Preload complete: {MODEL_CONFIGS[MODEL_CHOICE]['name']} (VRAM: {vram_used} GB)")
else:
    print("[Startup] Server running in Standby mode. Model will be loaded dynamically on request.")

@app.get("/")
@app.get("/health")
def health_check():
    vram_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2) if torch.cuda.is_available() else 0
    model_name = MODEL_CONFIGS[ACTIVE_MODEL_NAME]["name"] if ACTIVE_MODEL_NAME else "None (Standby)"
    return {
        "status": "ok",
        "model": model_name,
        "loaded_model": model_name,
        "active_model_key": ACTIVE_MODEL_NAME or "",
        "vram_gb": vram_gb,
        "gpu": f"Tesla T4 ({vram_gb} GB used)"
    }

@app.post("/switch_model")
@app.get("/switch_model")
async def switch_model_endpoint(model_name: Optional[str] = Form(None)):
    target = (model_name or "").strip()
    if not target or target not in MODEL_CONFIGS:
        target = MODEL_CHOICE

    await ensure_pipeline(target)
    vram_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2) if torch.cuda.is_available() else 0
    model_display = MODEL_CONFIGS[target]["name"]
    return {
        "status": "ok",
        "message": f"Active model set to {model_display}",
        "model": model_display,
        "loaded_model": model_display,
        "active_model_key": target,
        "vram_gb": vram_gb,
        "gpu": f"Tesla T4 ({vram_gb} GB used)"
    }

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
    try:
        active_model = model_name if (model_name and model_name in MODEL_CONFIGS) else (ACTIVE_MODEL_NAME or MODEL_CHOICE)
        img_bytes = await image.read()
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_w, orig_h = img_pil.size
        target_w = max(64, min(1024, round(orig_w / 16) * 16))
        target_h = max(64, min(1024, round(orig_h / 16) * 16))
        img_in = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS) if (target_w, target_h) != (orig_w, orig_h) else img_pil

        pipe = await ensure_pipeline(active_model)

        async with INFERENCE_LOCK:
            embeds = get_cached_embeds(active_model, device)
            generator = torch.Generator(device="cpu").manual_seed(int(seed)) if (seed is not None and int(seed) >= 0) else None

            pipe_kwargs = {
                "image": img_in,
                "height": target_h,
                "width": target_w,
                "guidance_scale": float(guidance_scale),
                "num_inference_steps": max(1, min(12, int(num_inference_steps))),
                "generator": generator,
                "prompt_embeds": embeds.to(device),
            }

            def _run_gpu_inference():
                start_t = time.time()
                with torch.inference_mode():
                    out = pipe(**pipe_kwargs)
                return out.images[0], round(time.time() - start_t, 2)

            result_img, elapsed = await asyncio.to_thread(_run_gpu_inference)
            if (target_w, target_h) != (orig_w, orig_h):
                result_img = result_img.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

            out_buf = io.BytesIO()
            result_img.save(out_buf, format="PNG")
            client_host = request.client.host if (request and request.client) else ""
            headers = request.headers if request else {}
            is_cf = ("cf-ray" in headers or "cf-connecting-ip" in headers or "trycloudflare.com" in headers.get("host", ""))
            is_ts = (client_host.startswith("100.") or "100." in headers.get("host", ""))
            conn_tag = "Tailscale P2P" if is_ts else ("Cloudflare Tunnel" if is_cf else "Direct")
            print(f"[Inpaint | {conn_tag}] {orig_w}x{orig_h} in {elapsed}s")
            return Response(content=out_buf.getvalue(), media_type="image/png")
    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/reset")
@app.post("/reset")
def reset_endpoint():
    global ACTIVE_PIPELINE, ACTIVE_MODEL_NAME
    ACTIVE_PIPELINE = None
    ACTIVE_MODEL_NAME = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return {"status": "ok"}

SERVER_PORT = 8000

async def run_server():
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app=app, host="0.0.0.0", port=SERVER_PORT, log_level="warning"))
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(1.5)

    tailscale_ip = None
    if TAILSCALE_AUTHKEY and TAILSCALE_AUTHKEY.strip():
        print("[Network] Connecting to Tailscale VPN P2P mesh...")
        os.system("curl -fsSL https://tailscale.com/install.sh | sh > /dev/null 2>&1")
        hostname = TAILSCALE_HOSTNAME.strip() if (TAILSCALE_HOSTNAME and TAILSCALE_HOSTNAME.strip()) else "colab-flux-1"
        ts_state_dir = "/content/.tailscale"
        os.makedirs(ts_state_dir, exist_ok=True)
        ts_state_file = os.path.join(ts_state_dir, f"{hostname}.state")

        # Restore machine identity from TAILSCALE_STATE if provided
        if TAILSCALE_STATE and TAILSCALE_STATE.strip():
            try:
                state_bytes = base64.b64decode(TAILSCALE_STATE.strip())
                with open(ts_state_file, "wb") as f_st:
                    f_st.write(state_bytes)
                print("[Network] Restored persistent node key from TAILSCALE_STATE.")
            except Exception as e_st:
                print(f"[Network] Warning: Failed to decode TAILSCALE_STATE: {e_st}")

        os.system("pkill -9 tailscaled 2>/dev/null || true")
        time.sleep(0.5)
        os.system(f"nohup tailscaled --tun=userspace-networking --state='{ts_state_file}' > /dev/null 2>&1 &")
        time.sleep(1.5)
        os.system(f'tailscale up --authkey="{TAILSCALE_AUTHKEY.strip()}" --hostname="{hostname}" --accept-routes --reset > /dev/null 2>&1')
        time.sleep(2)
        ip_res = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True)
        if ip_res.stdout.strip():
            tailscale_ip = ip_res.stdout.strip().splitlines()[0]
            print("\n" + "=" * 55)
            print(f"🎉 TAILSCALE READY!")
            print(f"🔗 STATIC IP: http://{tailscale_ip}:{SERVER_PORT}")
            print("=" * 55)

            # Auto-export base64 state if TAILSCALE_STATE was not provided
            if (not TAILSCALE_STATE or not TAILSCALE_STATE.strip()) and os.path.exists(ts_state_file):
                with open(ts_state_file, "rb") as f_st:
                    st_b64 = base64.b64encode(f_st.read()).decode("utf-8")
                print("\n💡 [TIP: KEEP THIS IP PERMANENTLY]:")
                print("To ensure this Colab notebook always retains this exact IP,")
                print("copy the string below into 'TAILSCALE_STATE' at the top of the notebook:")
                print(f"TAILSCALE_STATE = \"{st_b64}\"\n")

    # If Tailscale is connected, skip Cloudflare tunnel completely for 4x faster startup!
    if tailscale_ip:
        print("[Network] Tailscale P2P active. Cloudflare tunnel skipped for faster startup.")
    else:
        # Fallback to Cloudflare Tunnel only if Tailscale is not configured or failed
        print("[Network] Starting Cloudflare Tunnel fallback...")
        if not os.path.exists("/usr/local/bin/cloudflared"):
            os.system("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

        cf_log = "/tmp/cloudflared.log"
        os.system(f"rm -f {cf_log}")
        proc = subprocess.Popen([
            "cloudflared", "tunnel", "--url", f"http://127.0.0.1:{SERVER_PORT}", "--protocol", "http2", "--logfile", cf_log
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        tunnel_url = None
        try:
            for _ in range(40):
                await asyncio.sleep(0.5)
                if os.path.exists(cf_log):
                    with open(cf_log, "r") as f:
                        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
                        if match:
                            tunnel_url = match.group(0)
                            break
                if proc.poll() is not None:
                    break
        except (asyncio.CancelledError, KeyboardInterrupt):
            proc.terminate()
            os.system("pkill -9 cloudflared 2>/dev/null || true")
            raise

        if not tunnel_url:
            proc.terminate()
            os.system("pkill -9 cloudflared 2>/dev/null || true")
            raise RuntimeError("[Network] Failed to obtain Cloudflare tunnel URL.")

        print(f"[Network] Checking connection ({tunnel_url}/health)...")
        health_ok = False
        def _check_health():
            try:
                req = urllib.request.Request(f"{tunnel_url}/health", headers={"User-Agent": "MangaTranslator-Check/1.0"})
                with urllib.request.urlopen(req, timeout=3) as resp:
                    return resp.status == 200
            except Exception:
                return False

        for _ in range(30):
            if await asyncio.to_thread(_check_health):
                health_ok = True
                break
            await asyncio.sleep(1.0)

        print("\n" + "=" * 55)
        print("🎉 CLOUDFLARE SERVER READY!")
        print(f"🔗 URL: {tunnel_url}")
        if not health_ok:
            print("⚠️ Note: Cloudflare edge is still propagating.")
        print("=" * 55 + "\n")

    try:
        await server_task
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        pass
    finally:
        server.should_exit = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

await run_server()
