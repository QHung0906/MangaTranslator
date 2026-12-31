import re
from typing import Dict, List, Optional, Tuple

FLUX_SDCPP_INT8_CONVROT = "INT8-ConvRot"

_QWEN3_VL_4B_GGUF = {
    "repo_id": "unsloth/Qwen3-VL-4B-Instruct-GGUF",
    "default": "Q4_K_XL",
    "filenames": {
        "Q8_0": "Qwen3-VL-4B-Instruct-Q8_0.gguf",
        "Q6_K_XL": "Qwen3-VL-4B-Instruct-UD-Q6_K_XL.gguf",
        "Q5_K_XL": "Qwen3-VL-4B-Instruct-UD-Q5_K_XL.gguf",
        "Q4_K_XL": "Qwen3-VL-4B-Instruct-UD-Q4_K_XL.gguf",
        "Q3_K_XL": "Qwen3-VL-4B-Instruct-UD-Q3_K_XL.gguf",
    },
}

FLUX_SDCPP_QUANT_FILES = {
    "flux_klein_4b": {
        "diffusion_model": {
            "repo_id": "unsloth/FLUX.2-klein-4B-GGUF",
            "default": "Q4_K_M",
            "filenames": {
                "Q8_0": "flux-2-klein-4b-Q8_0.gguf",
                "Q6_K": "flux-2-klein-4b-Q6_K.gguf",
                "Q5_K_M": "flux-2-klein-4b-Q5_K_M.gguf",
                "Q4_K_M": "flux-2-klein-4b-Q4_K_M.gguf",
                "Q3_K_M": "flux-2-klein-4b-Q3_K_M.gguf",
            },
        },
        "llm": {
            "repo_id": "unsloth/Qwen3-4B-GGUF",
            "default": "Q4_K_XL",
            "filenames": {
                "Q8_0": "Qwen3-4B-Q8_0.gguf",
                "Q6_K_XL": "Qwen3-4B-UD-Q6_K_XL.gguf",
                "Q5_K_XL": "Qwen3-4B-UD-Q5_K_XL.gguf",
                "Q4_K_XL": "Qwen3-4B-UD-Q4_K_XL.gguf",
                "Q3_K_XL": "Qwen3-4B-UD-Q3_K_XL.gguf",
            },
        },
    },
    "flux_klein_9b": {
        "diffusion_model": {
            "repo_id": "unsloth/FLUX.2-klein-9B-GGUF",
            "default": "Q4_K_M",
            "filenames": {
                "Q8_0": "flux-2-klein-9b-Q8_0.gguf",
                "Q6_K": "flux-2-klein-9b-Q6_K.gguf",
                "Q5_K_M": "flux-2-klein-9b-Q5_K_M.gguf",
                "Q4_K_M": "flux-2-klein-9b-Q4_K_M.gguf",
                "Q3_K_M": "flux-2-klein-9b-Q3_K_M.gguf",
            },
        },
        "llm": {
            "repo_id": "unsloth/Qwen3-8B-GGUF",
            "default": "Q4_K_XL",
            "filenames": {
                "Q8_0": "Qwen3-8B-Q8_0.gguf",
                "Q6_K_XL": "Qwen3-8B-UD-Q6_K_XL.gguf",
                "Q5_K_XL": "Qwen3-8B-UD-Q5_K_XL.gguf",
                "Q4_K_XL": "Qwen3-8B-UD-Q4_K_XL.gguf",
                "Q3_K_XL": "Qwen3-8B-UD-Q3_K_XL.gguf",
            },
        },
    },
    "flux_kontext": {
        "diffusion_model": {
            "repo_id": "unsloth/FLUX.1-Kontext-dev-GGUF",
            "default": "Q4_K_M",
            "subdir": "kontext",
            "filenames": {
                "Q8_0": "flux1-kontext-dev-Q8_0.gguf",
                "Q6_K": "flux1-kontext-dev-Q6_K.gguf",
                "Q5_K_M": "flux1-kontext-dev-Q5_K_M.gguf",
                "Q4_K_M": "flux1-kontext-dev-Q4_K_M.gguf",
                "Q3_K_M": "flux1-kontext-dev-Q3_K_M.gguf",
            },
        },
        "t5xxl": {
            "repo_id": "city96/t5-v1_1-xxl-encoder-gguf",
            "default": "Q4_K_M",
            "subdir": "kontext",
            "filenames": {
                "Q8_0": "t5-v1_1-xxl-encoder-Q8_0.gguf",
                "Q6_K": "t5-v1_1-xxl-encoder-Q6_K.gguf",
                "Q5_K_M": "t5-v1_1-xxl-encoder-Q5_K_M.gguf",
                "Q4_K_M": "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
                "Q3_K_M": "t5-v1_1-xxl-encoder-Q3_K_M.gguf",
            },
        },
    },
    "flux3_klein": {
        "diffusion_model": {
            "repo_id": "unsloth/flux-3-image-klein-GGUF",
            "default": "Q4_K_M",
            "quant_repos": {
                FLUX_SDCPP_INT8_CONVROT: "ml-resources/flux-3-image-klein-comfy"
            },
            "filenames": {
                FLUX_SDCPP_INT8_CONVROT: (
                    "diffusion_models/flux3-image-klein-int8-convrot.safetensors"
                ),
                "Q8_0": "flux-3-image-klein-Q8_0.gguf",
                "Q6_K": "flux-3-image-klein-Q6_K.gguf",
                "Q5_K_M": "flux-3-image-klein-Q5_K_M.gguf",
                "Q4_K_M": "flux-3-image-klein-Q4_K_M.gguf",
                "Q3_K_M": "flux-3-image-klein-Q3_K_M.gguf",
            },
        },
        "llm": {
            **_QWEN3_VL_4B_GGUF,
            "quant_repos": {FLUX_SDCPP_INT8_CONVROT: "unsloth/flux-3-image-klein-FP8"},
            "filenames": {
                FLUX_SDCPP_INT8_CONVROT: (
                    "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors"
                ),
                **_QWEN3_VL_4B_GGUF["filenames"],
            },
        },
    },
    "fibo2_edit_turbo": {
        "diffusion_model": {
            "repo_id": "Comfy-Org/Fibo-2.0",
            "default": FLUX_SDCPP_INT8_CONVROT,
            "filenames": {
                FLUX_SDCPP_INT8_CONVROT: (
                    "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors"
                ),
            },
        },
        "llm": {
            **_QWEN3_VL_4B_GGUF,
            "vision": {
                "repo_id": "unsloth/Qwen3-VL-4B-Instruct-GGUF",
                "filename": "mmproj-F16.gguf",
                "local_name": "Qwen3-VL-4B-Instruct-mmproj-F16.gguf",
            },
        },
    },
    "qwen_image_2_1_turbo": {
        "diffusion_model": {
            "repo_id": "unsloth/Qwen-Image-2.1-Turbo-GGUF",
            "default": "Q4_K_M",
            "quant_repos": {FLUX_SDCPP_INT8_CONVROT: "Comfy-Org/Qwen-Image-2.1"},
            "filenames": {
                FLUX_SDCPP_INT8_CONVROT: (
                    "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"
                ),
                "Q8_0": "qwen-image-2.1-turbo-Q8_0.gguf",
                "Q6_K": "qwen-image-2.1-turbo-Q6_K.gguf",
                "Q5_K_M": "qwen-image-2.1-turbo-Q5_K_M.gguf",
                "Q4_K_M": "qwen-image-2.1-turbo-Q4_K_M.gguf",
                "Q3_K_M": "qwen-image-2.1-turbo-Q3_K_M.gguf",
            },
        },
        "llm": {
            "repo_id": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
            "default": "Q4_K_XL",
            "quant_repos": {FLUX_SDCPP_INT8_CONVROT: "unsloth/Qwen-Image-2.1-FP8"},
            "filenames": {
                FLUX_SDCPP_INT8_CONVROT: (
                    "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"
                ),
                "Q8_0": "Qwen3-VL-8B-Instruct-Q8_0.gguf",
                "Q6_K_XL": "Qwen3-VL-8B-Instruct-UD-Q6_K_XL.gguf",
                "Q5_K_XL": "Qwen3-VL-8B-Instruct-UD-Q5_K_XL.gguf",
                "Q4_K_XL": "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
                "Q3_K_XL": "Qwen3-VL-8B-Instruct-UD-Q3_K_XL.gguf",
            },
            "vision": {
                "repo_id": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
                "filename": "mmproj-F16.gguf",
                "local_name": "Qwen3-VL-8B-Instruct-mmproj-F16.gguf",
            },
        },
    },
}

def _sdcpp_quant_union(*asset_keys: str) -> tuple[str, ...]:
    quants = dict.fromkeys(
        quant
        for asset_key in asset_keys
        for assets in FLUX_SDCPP_QUANT_FILES.values()
        for quant in assets.get(asset_key, {}).get("filenames", ())
    )
    return tuple(sorted(quants, key=lambda quant: quant != FLUX_SDCPP_INT8_CONVROT))


FLUX_SDCPP_DIFFUSION_QUANTS = _sdcpp_quant_union("diffusion_model")
FLUX_SDCPP_TEXT_ENCODER_QUANTS = _sdcpp_quant_union("llm", "t5xxl")
FLUX_BACKENDS = ("sdcpp", "sdnq", "nunchaku", "cloudflare", "remote_colab")

# Backends each diffusion inpainting method supports
FLUX_METHOD_BACKENDS = {
    "flux_klein_9b": ("sdcpp", "sdnq", "cloudflare", "remote_colab"),
    "flux_klein_4b": ("sdcpp", "sdnq", "cloudflare", "remote_colab"),
    "flux_kontext": ("sdcpp", "sdnq", "nunchaku"),
    "flux3_klein": ("sdcpp", "sdnq"),
    "fibo2_edit_turbo": ("sdcpp",),
    "qwen_image_2_1_turbo": ("sdcpp", "sdnq"),
    "lama_manga": (),
}

# (default, maximum) denoising steps per diffusion inpainting method
FLUX_METHOD_STEPS = {
    "flux_klein_9b": (4, 12),
    "flux_klein_4b": (4, 12),
    "flux_kontext": (8, 30),
    "flux3_klein": (16, 16),
    "fibo2_edit_turbo": (4, 12),
    "qwen_image_2_1_turbo": (8, 8),
}

# Sampled on the checkpoint's fixed sigma schedule, so the step count can't change
FLUX_FIXED_STEP_METHODS = ("qwen_image_2_1_turbo",)

# Inpainted through CropInpainter pipeline (~1MP scaling, luminance correction)
KLEIN_PIPELINE_METHODS = (
    "flux_klein_9b",
    "flux_klein_4b",
    "flux3_klein",
    "fibo2_edit_turbo",
    "qwen_image_2_1_turbo",
)

# API image-editing providers supported for OSB inpainting
API_INPAINTING_PROVIDERS = ("Google", "OpenAI", "OpenRouter")


def flux_method_backends(model_key: str) -> tuple[str, ...]:
    """Backends of a diffusion inpainting method; empty for LaMa, OpenCV, and none."""
    return FLUX_METHOD_BACKENDS.get(model_key, ())


def flux_steps_range(model_key: str) -> tuple[int, int]:
    """(default, maximum) denoising steps; Klein's range for non-diffusion methods."""
    return FLUX_METHOD_STEPS.get(model_key, FLUX_METHOD_STEPS["flux_klein_4b"])


def flux_steps_fixed(model_key: str) -> bool:
    return model_key in FLUX_FIXED_STEP_METHODS


def flux_sdcpp_text_encoder_asset_key(model_key: str) -> Optional[str]:
    """Map a Flux model key to its sd.cpp text-encoder asset key."""
    if model_key == "flux_kontext":
        return "t5xxl"
    if model_key in FLUX_SDCPP_QUANT_FILES:
        return "llm"
    return None


def flux_sdcpp_quant_default(model_key: str, asset_key: str) -> str:
    """Default quant for a model/asset, sourced from FLUX_SDCPP_QUANT_FILES."""
    spec = FLUX_SDCPP_QUANT_FILES.get(model_key, {}).get(asset_key)
    return spec["default"] if spec else ""


def flux_sdcpp_text_encoder_quants(model_key: str) -> tuple[str, ...]:
    asset_key = flux_sdcpp_text_encoder_asset_key(model_key)
    if asset_key is None:
        return ()
    return tuple(FLUX_SDCPP_QUANT_FILES[model_key][asset_key]["filenames"])


def flux_sdcpp_text_encoder_default(model_key: str) -> str:
    asset_key = flux_sdcpp_text_encoder_asset_key(model_key)
    if asset_key is None:
        return flux_sdcpp_quant_default("flux_klein_4b", "llm")
    return flux_sdcpp_quant_default(model_key, asset_key)


def flux_sdcpp_valid_text_encoder_quant(model_key: str, quant: str) -> str:
    """Return a text-encoder quant that is valid for the selected Flux model."""
    quants = flux_sdcpp_text_encoder_quants(model_key) or FLUX_SDCPP_TEXT_ENCODER_QUANTS
    default = flux_sdcpp_text_encoder_default(model_key)
    if quant in quants:
        return quant
    if default in quants:
        return default
    return quants[0] if quants else ""


def flux_valid_backend(model_key: str, backend: str) -> str:
    backends = flux_method_backends(model_key) or FLUX_BACKENDS
    if backend in backends:
        return backend
    return "sdnq" if "sdnq" in backends else backends[0]


def get_max_tokens_cap(provider: str, model_name: Optional[str]) -> Optional[int]:
    """
    Get the maximum allowed max_tokens value for a specific provider/model combination.

    Returns:
        - 32768 for OpenAI GPT 4.1 models
        - 16384 for OpenAI GPT 4o models and models with "chat" in the name
        - None for all other models (no cap, use existing 63488 max)
    """
    if not model_name:
        return None

    model_lower = model_name.lower()

    if provider == "OpenAI":
        if "gpt-4.1" in model_lower:
            return 32768
        if "gpt-4o" in model_lower:
            return 16384
        if "chat" in model_lower:
            return 16384
    elif provider == "OpenRouter":
        is_openai_model = "openai/" in model_lower or model_lower.startswith("gpt-")

        if is_openai_model:
            if "gpt-4.1" in model_lower:
                return 32768
            if "gpt-4o" in model_lower:
                return 16384
            if "chat" in model_lower:
                return 16384
    elif provider == "Moonshot AI":
        if "kimi-k2." in model_lower:
            return 32768

    return None


def is_gpt5_series(model_name: Optional[str]) -> bool:
    """Check if a model is any GPT-5 variant (5, 5.1, 5.2, etc.)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return lm.startswith("gpt-5") or "/gpt-5" in lm


def is_gpt5_chat_variant(model_name: Optional[str]) -> bool:
    """Check if a GPT-5 model is a chat variant (non-reasoning)."""
    return is_gpt5_series(model_name) and "chat" in (model_name or "").lower()


def is_gpt5_pro(model_name: Optional[str]) -> bool:
    """Check if a GPT-5 model is a pro variant (real slug or virtual GPT-5.6 pro)."""
    return is_gpt5_series(model_name) and "-pro" in (model_name or "").lower()


def is_openai_model_family(model_name: Optional[str]) -> bool:
    """Check if a model name is OpenAI-family, including OpenRouter-prefixed IDs."""
    if not model_name:
        return False
    lm = model_name.lower()
    return (
        "openai/" in lm
        or lm.startswith(("gpt-", "o3"))
        or "/gpt-" in lm
        or "/o3" in lm
    )


def is_google_model_family(model_name: Optional[str]) -> bool:
    """Check if a model name is Google/Gemini-family, including OpenRouter-prefixed IDs."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "google/" in lm or "gemini" in lm or "gemma" in lm


def is_anthropic_model_family(model_name: Optional[str]) -> bool:
    """Check if a model name is Anthropic/Claude-family, including OpenRouter-prefixed IDs."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "anthropic/" in lm or lm.startswith("claude-")


_GPT5_GEN_RE = re.compile(r"gpt-(5(?:\.\d+)?)", re.IGNORECASE)


def get_gpt5_generation(model_name: Optional[str]) -> Optional[str]:
    """Extract the GPT-5 generation string.

    Returns '5', '5.1', '5.2', '5.3', '5.4', '5.5', '5.6', etc. or None if not a GPT-5 model.
    """
    if not model_name:
        return None
    m = _GPT5_GEN_RE.search(model_name)
    return m.group(1) if m else None


def _parse_gpt5_gen_parts(gen: Optional[str]) -> Optional[Tuple[int, int]]:
    if not gen:
        return None
    try:
        if "." in gen:
            major, minor = (int(part) for part in gen.split(".", 1))
            return major, minor
        return int(gen), 0
    except ValueError:
        return None


def supports_gpt5_xhigh_effort(model_name: Optional[str]) -> bool:
    """Whether a GPT-5 model accepts reasoning.effort='xhigh'."""
    parts = _parse_gpt5_gen_parts(get_gpt5_generation(model_name))
    if parts is None:
        return False
    return parts >= (5, 2)


def supports_gpt5_max_effort(model_name: Optional[str]) -> bool:
    """Whether a GPT-5 model accepts reasoning.effort='max' (GPT-5.6+)."""
    parts = _parse_gpt5_gen_parts(get_gpt5_generation(model_name))
    if parts is None:
        return False
    return parts >= (5, 6)


def is_gpt56_virtual_pro(model_name: Optional[str]) -> bool:
    """GPT-5.6 pro is not a separate API slug; UI uses *-pro entries mapped to reasoning.mode."""
    return get_gpt5_generation(model_name) == "5.6" and is_gpt5_pro(model_name)


def is_gpt6_series(model_name: Optional[str]) -> bool:
    """Check if a model is any GPT-6 variant (Astra, Sol, Terra, Luna)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gpt-6" in lm or "/gpt-6" in lm


def is_gpt6_astra(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6-astra" in model_name.lower()


def is_gpt6_sol(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6-sol" in model_name.lower()


def is_gpt61_sol(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6.1-sol" in model_name.lower()


def is_gpt62_sol(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6.2-sol" in model_name.lower()


def is_gpt62_astra(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6.2-astra" in model_name.lower()


def is_gpt63_astra(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6.3-astra" in model_name.lower()


def is_gpt6_luna(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gpt-6-luna" in model_name.lower()


def is_gpt6_pro(model_name: Optional[str]) -> bool:
    """GPT-6 pro entries map *-pro UI slugs to reasoning.mode=pro."""
    if not model_name or is_gpt63_astra(model_name):
        return False
    return is_gpt6_series(model_name) and model_name.lower().endswith("-pro")


def is_openai_virtual_pro(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return is_gpt56_virtual_pro(model_name) or is_gpt6_pro(model_name)


def resolve_openai_api_model_name(model_name: Optional[str]) -> Optional[str]:
    """Map UI model names to the slug sent to the OpenAI API.

    Virtual GPT-5.6 pro and GPT-6 pro entries strip the trailing -pro suffix.
    Historical pro slugs (gpt-5.5-pro-..., o3-pro-...) are left unchanged.
    """
    if not model_name or not is_openai_virtual_pro(model_name):
        return model_name
    if model_name.lower().endswith("-pro"):
        return model_name[: -len("-pro")]
    return model_name


def supports_openai_original_image_detail(model_name: Optional[str]) -> bool:
    """Whether an OpenAI model supports image detail='original'."""
    if is_gpt6_series(model_name):
        return True

    if not is_gpt5_series(model_name):
        return False

    lm = (model_name or "").lower()
    if any(token in lm for token in ("mini", "nano", "chat")):
        return False

    parts = _parse_gpt5_gen_parts(get_gpt5_generation(model_name))
    if parts is None or parts == (5, 0):
        return False

    return parts >= (5, 4)


def supports_openai_verbosity(model_name: Optional[str]) -> bool:
    if not model_name or is_gpt5_chat_variant(model_name):
        return False
    return is_gpt5_series(model_name) or is_gpt6_series(model_name)


def is_openai_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if an OpenAI model is reasoning-capable (GPT-5, GPT-6, o3)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return (
        lm.startswith(("gpt-5", "gpt-6", "o3"))
        or "/gpt-5" in lm
        or "/gpt-6" in lm
        or "/o3" in lm
        or is_gpt6_series(model_name)
    )


def supports_gpt6_none_effort(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return not (
        is_gpt6_astra(model_name)
        or is_gpt61_sol(model_name)
        or is_gpt62_sol(model_name)
        or is_gpt62_astra(model_name)
        or is_gpt63_astra(model_name)
    )


def clamp_gpt6_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    if effort == "minimal" or (
        effort == "none" and not supports_gpt6_none_effort(model_name)
    ):
        return "low"
    return effort


def is_azure_url(url: Optional[str]) -> bool:
    """Check if a URL is an Azure OpenAI or Azure AI Services endpoint."""
    if not url:
        return False
    url_lower = url.lower()
    azure_domains = (
        ".azure.com",
        ".azure-api.net",
        ".azure.us",
        ".azure.cn",
        ".microsoftazure.de",
    )
    return any(domain in url_lower for domain in azure_domains)


def is_openai_compatible_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if an OpenAI-Compatible model is reasoning-capable."""
    if not model_name:
        return False
    lm = model_name.lower()
    return (
        "thinking" in lm
        or "reasoning" in lm
        or is_openai_reasoning_model(model_name)
        or is_anthropic_reasoning_model(model_name)
    )


_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _nearest_effort(effort: str, accepted: tuple[str, ...]) -> str:
    if not accepted or effort in accepted:
        return effort
    if effort != "auto" and effort not in _EFFORT_ORDER:
        raise ValueError(f"Unsupported reasoning effort: '{effort}'")
    rank = _EFFORT_ORDER.index
    target = rank(effort if effort in _EFFORT_ORDER else "high")
    return max(accepted, key=lambda e: (-abs(rank(e) - target), rank(e)))


def is_deepseek_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a DeepSeek model is reasoning-capable."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "deepseek-v4" in lm or "deepseek-flash" in lm


def is_deepseek_vision_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return ("deepseek" in lm and "vision" in lm) or "deepseek-flash" in lm


def _zai_base_name(model_name: Optional[str]) -> str:
    if not model_name:
        return ""
    return model_name.strip().lower().split("/")[-1]


def is_zai_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a Z.ai model is reasoning-capable."""
    base = _zai_base_name(model_name)
    return base.startswith(("glm-4.", "glm-5"))


def is_zai_forced_thinking_model(model_name: Optional[str]) -> bool:
    base = _zai_base_name(model_name)
    return base in ("glm-5.3", "glm-5.4") or base.startswith(("glm-5.3-", "glm-5.4-"))


def supports_zai_reasoning_effort(model_name: Optional[str]) -> bool:
    """Check if a Z.ai model supports the reasoning_effort API parameter."""
    base = _zai_base_name(model_name)
    return base in ("glm-5.2", "glm-5.3", "glm-5.4") or base.startswith(
        ("glm-5.2-", "glm-5.3-", "glm-5.4-")
    )


def clamp_zai_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    if is_zai_forced_thinking_model(model_name):
        return _nearest_effort(effort, ("low", "high", "max"))
    return effort


def is_zai_vision_model(model_name: Optional[str]) -> bool:
    base = _zai_base_name(model_name)
    if not base:
        return False
    return (
        base == "glm-5.4"
        or base.startswith("glm-5.4-")
        or "glm-5.3-flash" in base
        or base.endswith("v")
        or "v-" in base
    )


def is_xai_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a SpaceXAI model is reasoning-capable."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "non-reasoning" in lm:
        return False
    return (
        lm.startswith(("grok-4.3", "grok-4.5", "grok-4.6", "grok-4.7"))
        or "grok-4.20" in lm
        or "reasoning" in lm
        or "multi-agent" in lm
    )


def xai_reasoning_efforts(model_name: Optional[str]) -> tuple[str, ...]:
    lm = (model_name or "").lower()
    if "non-reasoning" in lm:
        return ()
    if "multi-agent" in lm or lm.startswith(("grok-4.6", "grok-4.7")):
        return ("low", "medium", "high", "xhigh")
    if lm.startswith(("grok-4.3", "grok-4.5")):
        return ("none", "low", "medium", "high")
    return ()


def clamp_xai_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    return _nearest_effort(effort, xai_reasoning_efforts(model_name))


def supports_xai_reasoning_parameter(model_name: Optional[str]) -> bool:
    """Whether SpaceXAI accepts the Responses API `reasoning` parameter."""
    return bool(xai_reasoning_efforts(model_name))


def is_anthropic_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if an Anthropic model is reasoning-capable.

    Uses `in` (not `startswith`) so OpenRouter-prefixed names also match.
    Checks both hyphen and dot variants for haiku (4-5 vs 4.5).
    """
    if not model_name:
        return False
    lm = model_name.lower()
    return (
        "claude-opus-4" in lm
        or "claude-sonnet-4" in lm
        or "claude-haiku-4-5" in lm
        or "claude-haiku-4.5" in lm
        or is_sonnet_5_model(model_name)
        or is_sonnet_55_model(model_name)
        or is_sonnet_56_model(model_name)
        or is_opus_5_model(model_name)
        or is_opus_55_model(model_name)
        or is_opus_56_model(model_name)
        or is_fable_5_model(model_name)
        or is_haiku_55_model(model_name)
    )


def is_moonshot_k3_model(model_name: Optional[str]) -> bool:
    """Check if a model is Kimi K3 (kimi-k3, kimi-k3.1-pro, kimi-k3.2-flash, etc.)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return lm == "kimi-k3" or lm.startswith(("kimi-k3-", "kimi-k3."))


def is_moonshot_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a Moonshot model is reasoning-capable."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "kimi-k2." in lm or is_moonshot_k3_model(model_name)


def supports_moonshot_reasoning_effort(model_name: Optional[str]) -> bool:
    """Check if a Moonshot model supports the reasoning_effort API parameter."""
    return is_moonshot_k3_model(model_name)


def moonshot_reasoning_efforts(model_name: Optional[str]) -> tuple[str, ...]:
    if not supports_moonshot_reasoning_effort(model_name):
        return ()
    lm = (model_name or "").lower()
    if lm == "kimi-k3.2" or lm.startswith(("kimi-k3.2-", "kimi-k3.2.")):
        return ("low", "medium", "high", "xhigh", "max")
    return ("low", "high", "max")


def clamp_moonshot_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    return _nearest_effort(effort, moonshot_reasoning_efforts(model_name))


def is_mimo_multimodal_model(model_name: Optional[str]) -> bool:
    """Check if a MiMo model supports multimodal (image) input."""
    if not model_name:
        return False
    lm = model_name.lower()
    return lm == "mimo-v2.5" or "mimo-v2.6" in lm


def is_opencode_multimodal_model(model_name: Optional[str]) -> bool:
    """Check if an OpenCode model is multimodal/vision-capable for LLM OCR mode."""
    if not model_name:
        return False
    lm = model_name.lower()
    base_name = lm.split("/")[-1]

    if (
        "-code" in base_name
        or "code-" in base_name
        or "coder" in base_name
        or "starcoder" in base_name
        or "codegeex" in base_name
        or "embed" in base_name
        or is_deepseek_reasoning_model(model_name)
    ):
        return False

    return (
        is_openai_model_family(model_name)
        or is_google_model_family(model_name)
        or is_anthropic_model_family(model_name)
        or is_mimo_multimodal_model(model_name)
        or is_moonshot_k3_model(model_name)
        or is_meta_reasoning_model(model_name)
        or "grok" in lm
        or "vl" in lm
        or "-v" in lm
        or "vision" in lm
        or "multimodal" in lm
        or "omni" in lm
    )


def is_mimo_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a MiMo model is reasoning-capable (hybrid thinking)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return lm in ("mimo-v2.5-pro", "mimo-v2.5") or "mimo-v2.6" in lm


def is_qwen4_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "qwen4" in model_name.lower()


def is_qwencloud_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a QwenCloud model is reasoning-capable (toggleable thinking mode)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "qwen" in lm


def supports_qwencloud_reasoning_effort(model_name: Optional[str]) -> bool:
    """Check if a QwenCloud model supports the reasoning_effort API parameter (Qwen 3.8+)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "qwen3.8" in lm or is_qwen4_model(lm)


def qwencloud_reasoning_efforts(model_name: Optional[str]) -> tuple[str, ...]:
    if not model_name:
        return ()
    lm = model_name.lower()
    if is_qwen4_model(lm):
        return ("none", "low", "high", "xhigh")
    if "qwen3.8" in lm:
        return ("none", "low", "medium", "xhigh")
    return ()


def clamp_qwencloud_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    return _nearest_effort(effort, qwencloud_reasoning_efforts(model_name))


def is_meta_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a Meta Model API model is reasoning-capable (muse series)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "muse-spark" in lm or "muse-wonder" in lm or "muse-ember" in lm


def supports_meta_reasoning_effort(model_name: Optional[str]) -> bool:
    """Check if a Meta Model API model supports reasoning effort configuration."""
    return is_meta_reasoning_model(model_name)


def supports_meta_max_effort(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return (
        "muse-wonder" in lm
        or "muse-ember" in lm
        or ("muse-spark-1.3" in lm and "contributor" not in lm)
    )


def meta_reasoning_efforts(model_name: Optional[str]) -> tuple[str, ...]:
    if not supports_meta_reasoning_effort(model_name):
        return ()
    if supports_meta_max_effort(model_name):
        return ("minimal", "low", "medium", "high", "xhigh", "max")
    return ("minimal", "low", "medium", "high", "xhigh")


def clamp_meta_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    return _nearest_effort(effort, meta_reasoning_efforts(model_name))


def is_opus_45_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Opus 4.5 (supports effort parameter)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("4.5" in lm) or ("4-5" in lm)


def is_opus_46_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Opus 4.6 (adaptive thinking, max effort)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("4.6" in lm) or ("4-6" in lm)


def is_opus_47_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Opus 4.7 (adaptive thinking, xhigh effort, no sampling params)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("4.7" in lm) or ("4-7" in lm)


def is_opus_48_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Opus 4.8 (same API constraints as Opus 4.7)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("4.8" in lm) or ("4-8" in lm)


def is_opus_5_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Opus 5 (adaptive thinking on by default, max effort support, no sampling params)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    if is_opus_55_model(model_name) or is_opus_56_model(model_name):
        return False
    return "claude-opus-5" in lm


def is_opus_55_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("5.5" in lm) or ("5-5" in lm)


def is_opus_56_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "opus" not in lm:
        return False
    return ("5.6" in lm) or ("5-6" in lm)


def is_fable_5_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Fable 5+ (always-on adaptive thinking, no sampling params)."""
    if not model_name:
        return False
    return "claude-fable-5" in model_name.lower()


def is_sonnet_5_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Sonnet 5 (adaptive thinking on by default, no sampling params)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "sonnet" not in lm:
        return False
    if is_sonnet_55_model(model_name) or is_sonnet_56_model(model_name):
        return False
    return "claude-sonnet-5" in lm


def is_sonnet_55_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "sonnet" not in lm:
        return False
    return ("5.5" in lm) or ("5-5" in lm)


def is_sonnet_56_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "sonnet" not in lm:
        return False
    return ("5.6" in lm) or ("5-6" in lm)


def is_haiku_55_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return "claude-haiku-5-5" in lm or "claude-haiku-5.5" in lm


def anthropic_model_flags(model_name: Optional[str]) -> Dict[str, bool]:
    """Cumulative Claude API capability flags for generation_config / OpenRouter metadata."""
    if not model_name:
        return {}
    if (
        is_fable_5_model(model_name)
        or is_opus_55_model(model_name)
        or is_opus_56_model(model_name)
        or is_sonnet_56_model(model_name)
    ):
        return {
            "is_claude_effort": True,
            "is_claude_effort_max": True,
            "is_claude_effort_xhigh": True,
            "is_claude_omit_thinking": True,
        }
    if is_sonnet_55_model(model_name):
        return {
            "is_claude_effort": True,
            "is_claude_effort_max": True,
            "is_claude_effort_xhigh": True,
            "is_claude_adaptive_default": True,
            "is_claude_between_tools": True,
        }
    if (
        is_sonnet_5_model(model_name)
        or is_opus_5_model(model_name)
        or is_haiku_55_model(model_name)
    ):
        return {
            "is_claude_effort": True,
            "is_claude_effort_max": True,
            "is_claude_effort_xhigh": True,
            "is_claude_adaptive_default": True,
        }
    if is_opus_47_model(model_name) or is_opus_48_model(model_name):
        return {
            "is_claude_effort": True,
            "is_claude_effort_max": True,
            "is_claude_effort_xhigh": True,
        }
    if is_46_model(model_name):
        return {
            "is_claude_effort": True,
            "is_claude_effort_max": True,
        }
    if is_opus_45_model(model_name):
        return {"is_claude_effort": True}
    return {}


def is_anthropic_no_sampling_model(model_name: Optional[str]) -> bool:
    """Anthropic models that reject temperature/top_k at the API."""
    flags = anthropic_model_flags(model_name)
    return flags.get("is_claude_effort_xhigh", False) or flags.get(
        "is_claude_no_sampling", False
    )


def anthropic_omits_thinking_config(model_name: Optional[str]) -> bool:
    """Models with always-on thinking that omit reasoning-effort API config (e.g. Fable 5)."""
    return anthropic_model_flags(model_name).get("is_claude_omit_thinking", False)


def anthropic_uses_adaptive_thinking_info(model_name: Optional[str]) -> bool:
    """Whether reasoning-effort UI should offer/describe adaptive (auto/none) thinking."""
    flags = anthropic_model_flags(model_name)
    return bool(
        flags.get("is_claude_effort_max") and not flags.get("is_claude_omit_thinking")
    )


def anthropic_reasoning_effort_config(
    model_name: Optional[str],
) -> Tuple[bool, List[str], Optional[str]]:
    """Reasoning-effort dropdown config for Anthropic and OpenRouter Claude models."""
    if anthropic_omits_thinking_config(model_name):
        return False, [], None
    if not is_anthropic_reasoning_model(model_name):
        return False, [], None
    flags = anthropic_model_flags(model_name)
    if flags.get("is_claude_effort_max"):
        return True, ["auto", "none"], "auto"
    return True, ["high", "medium", "low", "none"], "low"


def anthropic_effort_config(
    model_name: Optional[str],
) -> Tuple[bool, List[str], Optional[str]]:
    """Effort dropdown config for Anthropic and OpenRouter Claude models."""
    flags = anthropic_model_flags(model_name)
    if not flags.get("is_claude_effort"):
        return False, [], None
    if flags.get("is_claude_effort_xhigh"):
        return True, ["max", "xhigh", "high", "medium", "low"], "high"
    if flags.get("is_claude_effort_max"):
        return True, ["max", "high", "medium", "low"], "high"
    return True, ["high", "medium", "low"], "high"


def is_sonnet_46_model(model_name: Optional[str]) -> bool:
    """Check if a model is Claude Sonnet 4.6 (adaptive thinking, max effort)."""
    if not model_name:
        return False
    lm = model_name.lower()
    if "claude" not in lm or "sonnet" not in lm:
        return False
    return ("4.6" in lm) or ("4-6" in lm)


def is_46_model(model_name: Optional[str]) -> bool:
    """Check if a model is any Claude 4.6 variant (Opus or Sonnet)."""
    return is_opus_46_model(model_name) or is_sonnet_46_model(model_name)


def is_gemma_model(model_name: Optional[str]) -> bool:
    """Check if a model is a Gemma model (e.g., gemma-4-31b-it)."""
    if not model_name:
        return False
    return "gemma-" in model_name.lower()


def is_gemini_4_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gemini-4" in model_name.lower()


def is_gemini_4_hydrogen_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gemini-4-hydrogen" in model_name.lower()


def is_gemini_4_neon_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gemini-4-neon" in model_name.lower()


def is_gemini_helium_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "gemini-helium" in model_name.lower()


def is_gemini_3_plus_model(model_name: Optional[str]) -> bool:
    """Gemini 3, 4, and Helium share the same thinkingLevel / mediaResolution surface."""
    if not model_name:
        return False
    return (
        "gemini-3" in model_name.lower()
        or is_gemini_4_model(model_name)
        or is_gemini_helium_model(model_name)
    )


def is_gemini_3_model(model_name: Optional[str]) -> bool:
    """Kept under the legacy name so existing UI/endpoint callers handle Gemini 3, 4, and Helium."""
    return is_gemini_3_plus_model(model_name)


def is_gemini_3_flash_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 3 Flash (not Flash Lite)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-3" in lm and "flash" in lm and "lite" not in lm


def is_gemini_38_flash_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-3.8" in lm and "flash" in lm


def is_gemini_37_flash_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 3.7 Flash."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-3.7" in lm and "flash" in lm


def is_gemini_36_flash_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 3.6 Flash."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-3.6" in lm and "flash" in lm


def is_gemini_35_flash_lite_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 3.5 Flash Lite."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-3.5" in lm and "flash" in lm and "lite" in lm


def is_gemini_no_minimal_thinking_model(model_name: Optional[str]) -> bool:
    return is_gemini_38_flash_model(model_name) or is_gemini_4_model(model_name)


def is_gemini_no_sampling_model(model_name: Optional[str]) -> bool:
    """Check if a Gemini model does not support custom sampling parameters."""
    return (
        is_gemini_38_flash_model(model_name)
        or is_gemini_37_flash_model(model_name)
        or is_gemini_36_flash_model(model_name)
        or is_gemini_35_flash_lite_model(model_name)
        or is_gemini_4_model(model_name)
        or is_gemini_helium_model(model_name)
    )


def gemini_thinking_levels(model_name: Optional[str]) -> tuple[str, ...]:
    if is_gemma_model(model_name):
        return ("minimal", "high")
    if not is_gemini_3_plus_model(model_name):
        return ()
    if is_gemini_helium_model(model_name):
        return ("minimal", "low", "medium", "high", "xhigh")
    if "flash" in model_name.lower() and not is_gemini_no_minimal_thinking_model(
        model_name
    ):
        return ("minimal", "low", "medium", "high")
    if is_gemini_4_hydrogen_model(model_name) or is_gemini_4_neon_model(model_name):
        return ("low", "medium", "high", "xhigh")
    return ("low", "medium", "high")


def clamp_gemini_reasoning_effort(model_name: Optional[str], effort: str) -> str:
    return _nearest_effort(effort, gemini_thinking_levels(model_name))


def is_gemini_25_flash_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 2.5 Flash."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-2.5" in lm and "flash" in lm


def is_gemini_25_pro_model(model_name: Optional[str]) -> bool:
    """Check if a model is Gemini 2.5 Pro."""
    if not model_name:
        return False
    return "gemini-2.5-pro" in model_name.lower()


def is_google_reasoning_model(model_name: Optional[str]) -> bool:
    """Check if a Google model is reasoning-capable (Gemini 2.5, 3/4/Helium, or Gemma)."""
    if not model_name:
        return False
    lm = model_name.lower()
    return "gemini-2.5" in lm or is_gemini_3_plus_model(lm) or "gemma-" in lm


def is_rosetta_model(model_name: Optional[str]) -> bool:
    """Check if a model is a YanoljaNEXT Rosetta translation model.

    Requires both 'rosetta' and 'yanoljanext' in the name to avoid false positives.
    Matches e.g. 'yanoljanext-rosetta-4b-2511'.
    """
    if not model_name:
        return False
    lm = model_name.lower().replace("-", "").replace("_", "").replace(" ", "")
    return "rosetta" in lm and "yanoljanext" in lm


def is_hy_mt2_model(model_name: Optional[str]) -> bool:
    """Check if a model is a Tencent Hy-MT2 translation model."""
    if not model_name:
        return False
    return "hy-mt2" in model_name.lower()


def get_hy_mt2_sampling_defaults(
    model_name: Optional[str],
) -> Dict[str, float | int | None]:
    """Model-card sampling defaults for Hy-MT2 (1.8B/7B vs 30B-A3B)."""
    lm = (model_name or "").lower()
    if "30b" in lm or "a3b" in lm:
        return {
            "temperature": 0.7,
            "top_p": 1.0,
            "top_k": None,
            "max_tokens": 4096,
        }
    return {
        "temperature": 0.7,
        "top_p": 0.6,
        "top_k": 20,
        "max_tokens": 4096,
    }
