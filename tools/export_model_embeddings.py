"""Generic static prompt embeddings exporter for Colab / local edit models.

Run once per model (e.g. on Colab T4) to precompute prompt embeddings into a compact
.pt file so inference servers can skip loading the multi-GB text encoder.
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

import torch

DEFAULT_MANGA_CLEAN_PROMPT = (
    "Remove all text, symbols, heart icons, and emojis, including hand-drawn Japanese "
    "sound effects and onomatopoeia. Preserve character line art, screentones, panel "
    "borders, and background details exactly as they appear. Maintain the original "
    "contrast and shading, leaving every area where text, sound effects, or symbols "
    "were completely blank."
)

PRESET_REPOS = {
    "flux2_klein_4b": ("Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic", "Flux2KleinPipeline", False),
    "flux2_klein_9b": (
        "Disty0/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32",
        "Flux2KleinPipeline",
        False,
    ),
    "flux3_klein": ("Disty0/flux-3-image-klein-SDNQ-uint4-svd-r32", "ModularPipeline", True),
}

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _resolve_dtype(name: str) -> torch.dtype:
    key = (name or "bf16").strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{name}'. Choose one of: {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def _maybe_disable_pre_ampere_triton(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available() and not torch.version.hip:
        if torch.cuda.get_device_capability(device)[0] < 8:
            os.environ.setdefault("SDNQ_USE_TRITON_MM", "0")
            os.environ.setdefault("SDNQ_USE_TORCH_COMPILE", "0")


def _extract_embedding_tensor(encoded):
    if isinstance(encoded, dict):
        for key in ("prompt_embeds", "embeds"):
            if key in encoded and isinstance(encoded[key], torch.Tensor):
                return encoded[key]
        raise RuntimeError(f"Could not find embedding tensor in keys: {sorted(encoded)}")
    if isinstance(encoded, (tuple, list)):
        return encoded[0]
    return encoded


def _load_pipeline_for_encoding(
    repo_id: str,
    pipeline_class_name: str,
    dtype: torch.dtype,
    drop_vision_tower: bool,
    cache_dir: str | None,
    hf_token: str | None,
):
    diffusers_mod = importlib.import_module("diffusers")
    kwargs = {"torch_dtype": dtype}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if hf_token:
        kwargs["token"] = hf_token

    if pipeline_class_name == "ModularPipeline":
        modular_cls = diffusers_mod.ModularPipeline
        source = modular_cls.from_pretrained(repo_id, cache_dir=cache_dir, token=hf_token)
        blocks = source.blocks
        if "prompt_upsampler" in blocks.sub_blocks:
            blocks.sub_blocks.pop("prompt_upsampler")
        te_block = blocks.sub_blocks.pop("text_encoder")
        te_pipe = type(source)(
            blocks=te_block,
            pretrained_model_name_or_path=repo_id,
            cache_dir=cache_dir,
        )
        te_pipe.load_components(dtype=dtype, cache_dir=cache_dir, token=hf_token)
        if drop_vision_tower:
            te_model = getattr(getattr(te_pipe, "text_encoder", None), "model", None)
            if te_model is not None and hasattr(te_model, "visual"):
                del te_model.visual
        return te_pipe

    pipe_cls = (
        diffusers_mod.AutoPipelineForText2Image
        if pipeline_class_name == "auto"
        else getattr(diffusers_mod, pipeline_class_name)
    )
    load_kwargs = {**kwargs, "transformer": None, "vae": None}
    try:
        pipe = pipe_cls.from_pretrained(repo_id, **load_kwargs)
    except TypeError:
        pipe = pipe_cls.from_pretrained(repo_id, **kwargs)

    if drop_vision_tower:
        te_model = getattr(getattr(pipe, "text_encoder", None), "model", None)
        if te_model is not None and hasattr(te_model, "visual"):
            del te_model.visual
    return pipe


def export_model_embeddings(
    *,
    repo_id: str,
    pipeline_class: str = "Flux2KleinPipeline",
    prompt: str = "",
    output_path: str | Path,
    dtype_name: str = "bf16",
    drop_vision_tower: bool = False,
    cache_dir: str | None = None,
    hf_token: str | None = None,
) -> Path:
    effective_prompt = prompt.strip() or DEFAULT_MANGA_CLEAN_PROMPT
    dtype = _resolve_dtype(dtype_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _maybe_disable_pre_ampere_triton(device)

    os.environ.setdefault("DIFFUSERS_SDNQ_TRANSFORMERS", "1")
    try:
        import sdnq  # noqa: F401
    except ImportError:
        pass

    pipe = _load_pipeline_for_encoding(
        repo_id=repo_id,
        pipeline_class_name=pipeline_class,
        dtype=dtype,
        drop_vision_tower=drop_vision_tower,
        cache_dir=cache_dir,
        hf_token=hf_token or os.environ.get("HF_TOKEN"),
    )
    pipe = pipe.to(device)

    with torch.inference_mode():
        try:
            encoded = pipe.encode_prompt(prompt=effective_prompt, prompt_2=None, device=device)
        except TypeError:
            encoded = pipe.encode_prompt(prompt=effective_prompt, device=device)

    embeds = _extract_embedding_tensor(encoded).detach().to("cpu")
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeds, out_file)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export static prompt embeddings (.pt) for any diffusers edit model (Colab/local)"
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_REPOS),
        default="",
        help="Optional preset model key; overridden by --repo-id / --pipeline-class",
    )
    parser.add_argument("--repo-id", type=str, default="", help="Hugging Face repo ID")
    parser.add_argument(
        "--pipeline-class",
        type=str,
        default="",
        help="Diffusers pipeline class (e.g. Flux2KleinPipeline, ModularPipeline, auto)",
    )
    parser.add_argument("--prompt", type=str, default="", help="Custom prompt text")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output .pt file path (default: models/flux/embeddings/<repo_slug>_embeds.pt)",
    )
    parser.add_argument("--dtype", type=str, default="bf16", help="bf16 | fp16 | fp32")
    parser.add_argument(
        "--drop-vision-tower",
        action="store_true",
        help="Delete text_encoder.model.visual before encoding (saves VRAM on Qwen3-VL text-only setups)",
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional HF cache dir")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional HF access token")
    args = parser.parse_args()

    repo_id = args.repo_id.strip()
    pipe_cls = args.pipeline_class.strip()
    drop_vt = bool(args.drop_vision_tower)

    if args.preset:
        p_repo, p_cls, p_drop = PRESET_REPOS[args.preset]
        repo_id = repo_id or p_repo
        pipe_cls = pipe_cls or p_cls
        drop_vt = drop_vt or p_drop

    if not repo_id:
        parser.error("Provide --repo-id or --preset.")
    pipe_cls = pipe_cls or "Flux2KleinPipeline"

    slug = args.preset or repo_id.replace("/", "_").replace("-", "_").lower()
    output_path = args.output.strip() or f"models/flux/embeddings/{slug}_embeds.pt"
    saved = export_model_embeddings(
        repo_id=repo_id,
        pipeline_class=pipe_cls,
        prompt=args.prompt,
        output_path=output_path,
        dtype_name=args.dtype,
        drop_vision_tower=drop_vt,
        cache_dir=args.cache_dir,
        hf_token=args.hf_token,
    )
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved prompt embeddings to {saved.resolve()} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
