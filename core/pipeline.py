import asyncio
import base64
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.batch_coordinator import BatchRequestCoordinator
from core.caching import get_cache
from core.config import (
    MangaTranslatorConfig,
    PreprocessingConfig,
    RenderingConfig,
    get_provider_api_key,
)
from core.scaling import scale_font_size, scale_length, scale_scalar
from core.terminology import default_glossary_path, load_terms
from core.validation import validate_config
from utils.exceptions import (
    CancellationError,
    CleaningError,
    FontError,
    ImageProcessingError,
    RenderingError,
    TranslationError,
    ValidationError,
)
from utils.logging import log_message
from utils.path_list import resolve_source_path, write_failed_paths

from .image.cleaning import clean_speech_bubbles, retry_cleaning_with_otsu
from .image.detection import detect_panels, detect_speech_bubbles
from .image.image_utils import (
    convert_image_to_target_mode,
    cv2_to_pil,
    estimate_glyph_size,
    pil_to_cv2,
    resize_to_max_side,
    save_image_with_compression,
    upscale_image,
    upscale_image_to_dimension,
)
from .image.page_glyph_map import PageGlyphMap
from .image.sorting import sort_bubbles_by_reading_order, sort_panels_by_reading_order
from .image.tilt_detection import compute_effective_tilt_angle, detect_crop_tilt_angle
from .ml.model_manager import get_model_manager
from .outside_text_processor import (
    finish_outside_text_work,
    paint_pending_osb_fill,
    paint_pending_osb_fills,
    prepare_outside_text_work,
    process_outside_text,
)
from .services.translation import (
    call_translation_api_batch,
    prepare_bubble_images_for_translation,
)
from .text.font_manager import find_font_variants, get_cap_height_ratio
from .text.placeholders import generate_test_placeholders
from .text.text_processing import supports_long_word_breaking
from .text.text_renderer import render_text_skia


def _select_and_paint_osb_fill(
    pil_image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bbox: Tuple[int, int, int, int],
    font_dir: str,
    cleaned_mask: Optional[np.ndarray],
    bubble_color_bgr: Optional[Tuple[int, int, int]],
    render_config: RenderingConfig,
    verbose: bool,
    bubble_id: str,
    rotation_deg: float,
    vertical_stack: bool,
    text_color_rgb: Optional[Tuple[int, int, int]],
    text_bg_rgb: Optional[Tuple[int, int, int]],
    osb_padding_pixels: float,
) -> tuple[Image.Image, list[tuple[float, bool]]]:
    """Probe OSB layout angles, paint pending solid fill at the fitting angle, and return attempts."""
    candidates: list[tuple[float, bool]] = [(rotation_deg, vertical_stack)]
    if abs(rotation_deg) > 0.01:
        candidates.append((rotation_deg, True))
        candidates.append((0.0, False))
    candidates.append((0.0, True))
    seen: set[tuple[float, bool]] = set()
    attempts: list[tuple[float, bool]] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            attempts.append(cand)

    fitting: list[tuple[float, bool]] = []
    for k, (attempt_rot, attempt_vert) in enumerate(attempts):
        try:
            render_text_skia(
                pil_image=pil_image,
                text=text,
                bbox=bbox,
                font_dir=font_dir,
                cleaned_mask=cleaned_mask,
                bubble_color_bgr=bubble_color_bgr,
                config=render_config,
                verbose=verbose,
                bubble_id=bubble_id,
                rotation_deg=attempt_rot,
                vertical_stack=attempt_vert,
                text_color_rgb=text_color_rgb,
                raise_on_safe_error=False,
                text_background_color=text_bg_rgb,
                fallback_padding_pixels=osb_padding_pixels,
                is_transparent=True,
                layout_only=True,
            )
            fitting = attempts[k:]
            break
        except Exception as e:
            log_message(
                f"OSB layout failed at {attempt_rot:.1f} deg "
                f"(vertical_stack={attempt_vert}): {e}",
                verbose=verbose,
            )

    if fitting:
        pil_image = paint_pending_osb_fill(pil_image, bubble, fitting[0][0])
    else:
        # Emergency fallback draws upright at 0.0 deg.
        pil_image = paint_pending_osb_fill(pil_image, bubble, 0.0)
    return pil_image, fitting


def _bbox_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _align_manual_translations(
    sorted_bubble_data: list[dict[str, Any]],
    manual_txt_map: dict[int, str],
    manual_txt_tags: dict[int, str],
    meta_map: dict[int, dict[str, Any]],
) -> tuple[list[str], set[tuple[int, int, int, int]], int]:
    """Align Manual TXT entries to detected items by bbox and [Bubble]/[OSB] type.

    Prevents index shifting when OSB detections differ between template extraction
    and apply time. Returns (translated_texts, unmatched_bboxes, matched_count).
    """
    n_items = len(sorted_bubble_data)
    translated_texts = [""] * n_items
    used_indices: set[int] = set()
    matched_slots: set[int] = set()

    def _entry_kind(idx: int) -> str:
        tag = (manual_txt_tags.get(idx) or "").lower()
        if tag in ("osb", "bubble"):
            return tag
        meta = meta_map.get(idx) or {}
        if "is_outside_text" in meta:
            return "osb" if meta["is_outside_text"] else "bubble"
        return ""

    # Pass 1: match by bbox against metadata saved during template extraction
    for slot, bubble in enumerate(sorted_bubble_data):
        bbox = bubble.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        item_kind = "osb" if bubble.get("is_outside_text", False) else "bubble"
        best_idx = None
        best_score = 0.0
        for idx in sorted(manual_txt_map.keys()):
            if idx in used_indices:
                continue
            meta_bbox = (meta_map.get(idx) or {}).get("bbox")
            if not meta_bbox or len(meta_bbox) != 4:
                continue
            kind = _entry_kind(idx)
            if kind and kind != item_kind:
                continue
            close_match = all(abs(float(a) - float(b)) <= 4.0 for a, b in zip(bbox, meta_bbox))
            iou = _bbox_iou(bbox, meta_bbox)
            if close_match or iou >= 0.70:
                score = (2.0 if close_match else 0.0) + iou
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx is not None:
            translated_texts[slot] = manual_txt_map[best_idx]
            used_indices.add(best_idx)
            matched_slots.add(slot)

    # Pass 2: match remaining items strictly within the same [Bubble]/[OSB] type
    remaining_by_kind: dict[str, list[int]] = {"bubble": [], "osb": []}
    for idx in sorted(manual_txt_map.keys()):
        if idx in used_indices:
            continue
        kind = _entry_kind(idx)
        if kind == "osb":
            remaining_by_kind["osb"].append(idx)
        elif kind == "bubble":
            remaining_by_kind["bubble"].append(idx)
        else:
            remaining_by_kind["bubble"].append(idx)

    for slot, bubble in enumerate(sorted_bubble_data):
        if slot in matched_slots:
            continue
        item_kind = "osb" if bubble.get("is_outside_text", False) else "bubble"
        queue = remaining_by_kind[item_kind]
        if queue:
            idx = queue.pop(0)
            translated_texts[slot] = manual_txt_map[idx]
            used_indices.add(idx)
            matched_slots.add(slot)

    unmatched_bboxes: set[tuple[int, int, int, int]] = set()
    for slot, bubble in enumerate(sorted_bubble_data):
        if slot not in matched_slots:
            bbox = bubble.get("bbox")
            if bbox and len(bbox) == 4:
                unmatched_bboxes.add(tuple(int(round(v)) for v in bbox))

    return translated_texts, unmatched_bboxes, len(matched_slots)


def resolve_contrasting_text_color(
    bubble_color_bgr: Optional[Union[Tuple[int, int, int], List[int]]],
    text_color_bgr: Optional[Union[Tuple[int, int, int], List[int]]],
) -> Optional[Tuple[int, int, int]]:
    """Convert BGR text color to RGB and enforce contrast against dark or light bubbles."""
    text_color_rgb: Optional[Tuple[int, int, int]] = (
        (int(text_color_bgr[2]), int(text_color_bgr[1]), int(text_color_bgr[0]))
        if text_color_bgr
        else None
    )
    if bubble_color_bgr is None:
        return text_color_rgb
    bg_lum = (
        0.299 * bubble_color_bgr[2]
        + 0.587 * bubble_color_bgr[1]
        + 0.114 * bubble_color_bgr[0]
    )
    if text_color_rgb is None:
        return (255, 255, 255) if bg_lum < 165 else None
    text_lum = (
        0.299 * text_color_rgb[0]
        + 0.587 * text_color_rgb[1]
        + 0.114 * text_color_rgb[2]
    )
    if bg_lum < 165 and text_lum < 100:
        return (255, 255, 255)
    if bg_lum >= 165 and text_lum > 180:
        return (0, 0, 0)
    return text_color_rgb

if TYPE_CHECKING:
    from ui.cancellation import CancellationManager


ENABLE_COMPONENT_ORDER_DEBUG = False
PREVIOUS_CONTEXT_CACHE_MAX_SIZE = 32
NATURAL_SORT_TOKEN_RE = re.compile(r"(\d+)")

# Translated cap height relative to the measured original lettering. CJK glyphs fill the em
# box and their translations run longer, so professional lettering sits near 0.75 of it.
# Other scripts are measured at about cap height already, so they are matched as is.
AUTO_FONT_CJK_GLYPH_RATIO = 0.75
AUTO_FONT_CJK_LANGUAGE_PREFIXES = ("japanese", "korean", "chinese")
# Typical translated cap height on a 1 MP page, assumed when a page has no measurable text
AUTO_FONT_TYPICAL_CAP_HEIGHT = 13.0
# Ink parts at which one bubble's measurement is fully trusted. Bubbles with fewer count for
# less, and a page that cannot reach it in total (e.g. a lone "..." bubble) is unmeasurable.
AUTO_FONT_TRUSTED_INK_PARTS = 10


def _page_glyph_size(
    page_image: np.ndarray, bubbles_info: list[dict[str, Any]], full_width: bool
) -> float | None:
    """Typical original lettering size across the page's speech bubbles, None if unmeasurable."""
    gray = (
        page_image
        if page_image.ndim == 2
        else cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    )
    measured = []
    for info in bubbles_info:
        mask = info.get("mask")
        if mask is None:
            continue
        size_and_parts = estimate_glyph_size(gray, info["bbox"], mask, full_width)
        if size_and_parts:
            size, parts = size_and_parts
            measured.append((size, min(parts, AUTO_FONT_TRUSTED_INK_PARTS)))
    total_weight = sum(weight for _, weight in measured)
    if total_weight < AUTO_FONT_TRUSTED_INK_PARTS:
        return None

    # Weighted median, so ellipses and shouts in a few giant strokes are outvoted
    measured.sort()
    weight_so_far = 0
    for i, (size, weight) in enumerate(measured):
        weight_so_far += weight
        if weight_so_far * 2 > total_weight:
            return size
        if weight_so_far * 2 == total_weight:
            return (size + measured[i + 1][0]) / 2


def _resolve_main_max_font(
    config: MangaTranslatorConfig,
    page_image: np.ndarray,
    bubbles_info: list[dict[str, Any]],
    min_font: int,
    max_font: int,
    processing_scale: float,
    strip_glyph_size: list[float] | None,
    verbose: bool,
) -> int:
    """Speech bubble max font size, lowered to the auto size when that is enabled."""
    if not getattr(config.rendering, "auto_font_size", True):
        return max_font

    cjk_source = config.translation.input_language.lower().startswith(
        AUTO_FONT_CJK_LANGUAGE_PREFIXES
    )
    if strip_glyph_size:
        glyph_size = strip_glyph_size[0]
    else:
        glyph_size = _page_glyph_size(page_image, bubbles_info, cjk_source)
        if glyph_size is not None and strip_glyph_size is not None:
            strip_glyph_size.append(glyph_size)

    if glyph_size is None:
        cap_height = AUTO_FONT_TYPICAL_CAP_HEIGHT * processing_scale
    else:
        cap_height = glyph_size * (AUTO_FONT_CJK_GLYPH_RATIO if cjk_source else 1.0)
    regular_font_path = find_font_variants(config.rendering.font_dir, verbose=verbose)[
        "regular"
    ]
    auto_max = round(cap_height / get_cap_height_ratio(str(regular_font_path)))
    auto_max = max(min_font, min(max_font, auto_max))
    log_message(f"Auto font size: {auto_max}", verbose=verbose)
    return auto_max


def _should_overlap_llm_with_inpaint(config: MangaTranslatorConfig) -> bool:
    return (
        bool(getattr(config, "overlap_llm_with_inpaint", False))
        and not config.cleaning_only
        and not getattr(config, "test_mode", False)
    )


def _inpaints_colored_bubbles(config: MangaTranslatorConfig) -> bool:
    """Colored bubbles are inpainted with the OSB inpainting model, so only while OSB
    text removal is enabled."""
    return config.cleaning.inpaint_colored_bubbles and config.outside_text.enabled


def _clean_speech_bubbles_for_page(
    pil_image_processed: Image.Image,
    bubble_data: List[Dict[str, Any]],
    config: MangaTranslatorConfig,
    device,
    processing_scale: float,
    verbose: bool,
    fallback_cv_image: np.ndarray,
    glyph_map: PageGlyphMap | None = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Clean bubbles (including optional colored-bubble Flux). Returns (cv_image, info)."""
    try:
        use_otsu = config.cleaning.use_otsu_threshold
        if _inpaints_colored_bubbles(config):
            log_message(
                "Flux inpainting enabled for colored bubbles",
                verbose=verbose,
            )

        cleaned_image_cv, processed_bubbles_info = clean_speech_bubbles(
            pil_image_processed,
            config.yolo_model_path,
            config.detection.confidence,
            pre_computed_detections=bubble_data,
            device=device,
            thresholding_value=config.cleaning.thresholding_value,
            use_otsu_threshold=use_otsu,
            auto_threshold=getattr(config.cleaning, "auto_threshold", False),
            roi_shrink_px=config.cleaning.roi_shrink_px,
            verbose=verbose,
            processing_scale=processing_scale,
            conjoined_confidence=config.detection.conjoined_confidence,
            inpaint_colored_bubbles=_inpaints_colored_bubbles(config),
            flux_hf_token=config.outside_text.huggingface_token,
            flux_num_inference_steps=config.outside_text.flux_num_inference_steps,
            flux_residual_diff_threshold=config.outside_text.flux_residual_diff_threshold,
            flux_seed=config.outside_text.seed,
            osb_text_verification=config.detection.use_osb_text_verification,
            osb_text_hf_token=config.outside_text.huggingface_token,
            inpaint_method=config.outside_text.inpainting_method,
            flux_backend=config.outside_text.flux_backend,
            flux_low_vram=config.outside_text.flux_low_vram,
            flux_sdcpp_cache_mode=config.outside_text.flux_sdcpp_cache_mode,
            flux_sdcpp_diffusion_quant=config.outside_text.flux_sdcpp_diffusion_quant,
            flux_sdcpp_text_encoder_quant=config.outside_text.flux_sdcpp_text_encoder_quant,
            flux_luminance_correction=config.outside_text.flux_luminance_correction,
            flux_upscale_small_crops=config.outside_text.flux_upscale_small_crops,
            bubble_detector_model=config.detection.bubble_detector_model,
            request_coordinator=getattr(config, "request_coordinator", None),
            glyph_map=glyph_map,
            api_provider=config.outside_text.api_provider,
            api_model=(config.outside_text.api_model or "").strip(),
            api_key=get_provider_api_key(
                config.translation, config.outside_text.api_provider
            ),
        )

        if getattr(config.rendering, "auto_rotate_text", True) and processed_bubbles_info:
            prob_map = glyph_map.get() if glyph_map is not None else None
            conf_thresh = getattr(config.rendering, "auto_rotate_confidence_threshold", 0.5)
            for b_info in processed_bubbles_info:
                bbox = b_info.get("bbox")
                if bbox is not None and len(bbox) == 4:
                    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                    crop_cv = fallback_cv_image[y1:y2, x1:x2]
                    if crop_cv.size > 0 and crop_cv.shape[0] >= 16 and crop_cv.shape[1] >= 16:
                        crop_ink = (prob_map[y1:y2, x1:x2] > 0.35) if prob_map is not None else None
                        try:
                            angle, conf, _, _ = detect_crop_tilt_angle(
                                crop_cv,
                                is_dark_text=True,
                                ink_mask=crop_ink,
                            )
                            if conf >= conf_thresh and abs(angle) >= 3.0:
                                b_info["rotation_deg"] = float(angle)
                                log_message(
                                    f"Bubble {bbox}: Auto tilt angle {angle:+.1f}° (conf: {conf:.2f})",
                                    verbose=verbose,
                                )
                            else:
                                b_info["rotation_deg"] = 0.0
                        except Exception as e:
                            log_message(f"Tilt detection failed for bubble {bbox}: {e}", verbose=verbose)
                            b_info["rotation_deg"] = 0.0
                else:
                    b_info["rotation_deg"] = 0.0

        return cleaned_image_cv, processed_bubbles_info
    except CleaningError as e:
        log_message(f"Cleaning failed: {e}", always_print=True)
        return fallback_cv_image.copy(), []
    except Exception as e:
        log_message(f"Error during cleaning: {e}", always_print=True)
        return fallback_cv_image.copy(), []


def _natural_text_sort_key(text: str) -> Tuple[Tuple[int, Union[int, str], str], ...]:
    return tuple(
        (0, int(part), part) if part.isdigit() else (1, part.lower(), part)
        for part in NATURAL_SORT_TOKEN_RE.split(text)
        if part
    )


def _natural_path_sort_key(path: Path):
    return tuple(_natural_text_sort_key(part) for part in path.parts)


def _debug_mask_bbox(mask):
    """Return full-image bbox for a debug mask, or None when empty/invalid."""
    normalized = (
        _normalize_debug_mask(mask, (mask.shape[1], mask.shape[0]))
        if isinstance(mask, np.ndarray) and mask.ndim >= 2
        else None
    )
    if normalized is None:
        try:
            mask_array = np.asarray(mask)
            if mask_array.ndim == 3:
                mask_array = mask_array[..., 0]
            if mask_array.ndim != 2:
                return None
            normalized = mask_array > 0
        except Exception:
            return None
    coords = np.where(normalized)
    if coords[0].size == 0 or coords[1].size == 0:
        return None
    return [
        int(coords[1].min()),
        int(coords[0].min()),
        int(coords[1].max()) + 1,
        int(coords[0].max()) + 1,
    ]


def get_image_encoding_params(pil_image_format: Optional[str]) -> Tuple[str, str]:
    """Returns (mime_type, cv2_ext) for a given PIL image format."""
    if pil_image_format and pil_image_format.upper() == "PNG":
        return "image/png", ".png"
    return "image/jpeg", ".jpg"


def _normalize_context_image_mode(
    image: Image.Image,
    mime_type: str,
    verbose: bool = False,
) -> Image.Image:
    if mime_type == "image/jpeg":
        if image.mode in ("RGBA", "LA"):
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            return background
        if image.mode != "RGB":
            log_message(
                f"Converting {image.mode} previous context image to RGB",
                verbose=verbose,
            )
            return image.convert("RGB")
        return image

    if image.mode not in ("RGB", "RGBA", "L"):
        log_message(
            f"Converting {image.mode} previous context image to RGBA",
            verbose=verbose,
        )
        return image.convert("RGBA")
    return image


def _encode_previous_context_source_page(
    image_path: Path,
    config: MangaTranslatorConfig,
    verbose: bool = False,
) -> Optional[Dict[str, str]]:
    try:
        with Image.open(image_path) as source_image:
            image_format = source_image.format
            mime_type, cv2_ext = get_image_encoding_params(image_format)
            context_image_pil = _normalize_context_image_mode(
                source_image.copy(),
                mime_type,
                verbose,
            )

        effective_context_max_side = scale_length(
            config.translation.context_image_max_side_pixels,
            None,
            minimum=512,
            maximum=4096,
        )
        context_upscale_method = (
            "none" if config.test_mode else config.translation.upscale_method
        )

        if context_upscale_method in ("model", "model_lite"):
            model_manager = get_model_manager()
            if context_upscale_method == "model":
                upscale_model = model_manager.load_upscale(verbose=verbose)
            else:
                upscale_model = model_manager.load_upscale_lite(verbose=verbose)
            context_image_pil = upscale_image_to_dimension(
                upscale_model,
                context_image_pil,
                effective_context_max_side,
                config.device,
                "max",
                context_upscale_method,
                verbose,
            )
            context_image_pil = resize_to_max_side(
                context_image_pil,
                effective_context_max_side,
                verbose=verbose,
            )
            model_manager.clear_cache()
        elif context_upscale_method == "lanczos":
            context_image_pil = resize_to_max_side(
                context_image_pil,
                effective_context_max_side,
                verbose=verbose,
            )

        context_image_cv = pil_to_cv2(context_image_pil)
        is_success, buffer = cv2.imencode(cv2_ext, context_image_cv)
        if not is_success:
            raise ImageProcessingError(
                f"Previous context image encoding to {cv2_ext} failed"
            )
        return {
            "mime_type": mime_type,
            "data": base64.b64encode(buffer).decode("utf-8"),
        }
    except Exception as e:
        log_message(
            f"Warning: Failed to encode previous context image {image_path}: {e}",
            always_print=True,
        )
        return None


def _previous_context_cache_key(
    image_path: Path,
    config: MangaTranslatorConfig,
) -> Tuple[Any, ...]:
    stat = image_path.stat()
    context_upscale_method = (
        "none" if config.test_mode else config.translation.upscale_method
    )
    return (
        str(image_path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        config.translation.context_image_max_side_pixels,
        context_upscale_method,
    )


def _get_cached_previous_context_image(
    image_path: Path,
    config: MangaTranslatorConfig,
    context_cache: Optional[OrderedDict],
    context_cache_lock: Optional[threading.Lock],
) -> Optional[Dict[str, str]]:
    verbose = config.verbose
    if context_cache is None:
        return _encode_previous_context_source_page(image_path, config, verbose)

    try:
        cache_key = _previous_context_cache_key(image_path, config)
    except Exception:
        return _encode_previous_context_source_page(image_path, config, verbose)

    if context_cache_lock:
        with context_cache_lock:
            cached = context_cache.get(cache_key)
            if cached is not None:
                context_cache.move_to_end(cache_key)
                return cached

    encoded = _encode_previous_context_source_page(image_path, config, verbose)
    if encoded is None:
        return None

    if context_cache_lock:
        with context_cache_lock:
            context_cache[cache_key] = encoded
            context_cache.move_to_end(cache_key)
            while len(context_cache) > PREVIOUS_CONTEXT_CACHE_MAX_SIZE:
                context_cache.popitem(last=False)
    return encoded


def _build_previous_context_images(
    image_files: List[Path],
    image_index: int,
    config: MangaTranslatorConfig,
    context_cache: Optional[OrderedDict] = None,
    context_cache_lock: Optional[threading.Lock] = None,
) -> List[Dict[str, str]]:
    if not getattr(config.translation, "send_full_page_context", False):
        return []
    if getattr(config.translation, "ocr_method", "LLM") != "LLM":
        return []

    requested_count = int(
        getattr(config.translation, "previous_context_image_count", 0) or 0
    )
    if requested_count <= 0:
        return []

    start_index = max(0, image_index - requested_count)
    previous_paths = image_files[start_index:image_index]
    previous_images = []
    for previous_path in previous_paths:
        encoded = _get_cached_previous_context_image(
            previous_path,
            config,
            context_cache,
            context_cache_lock,
        )
        if encoded is not None:
            previous_images.append(encoded)
    return previous_images


def _build_previous_context_texts(
    image_files: List[Path],
    image_index: int,
    config: MangaTranslatorConfig,
    ocr_text_history: Optional[Dict[Path, List[str]]] = None,
    ocr_text_history_lock: Optional[threading.Lock] = None,
) -> List[List[str]]:
    """Collect OCR transcripts from up to N already-processed prior pages.

    Parallel callers that require deterministic prior-page text context should
    wait for the required previous pages before calling this helper.
    """
    requested_count = int(
        getattr(config.translation, "previous_context_text_count", 0) or 0
    )
    if requested_count <= 0 or ocr_text_history is None:
        return []

    start_index = max(0, image_index - requested_count)
    previous_paths = image_files[start_index:image_index]
    if not previous_paths:
        return []

    previous_texts: List[List[str]] = []
    if ocr_text_history_lock is not None:
        with ocr_text_history_lock:
            for previous_path in previous_paths:
                texts = ocr_text_history.get(previous_path)
                if texts:
                    previous_texts.append(list(texts))
    else:
        for previous_path in previous_paths:
            texts = ocr_text_history.get(previous_path)
            if texts:
                previous_texts.append(list(texts))
    return previous_texts


def _load_debug_font(size: int):
    """Load a bold-ish font for the debug overlay, falling back safely."""
    font_candidates = [
        "arialbd.ttf",
        "arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in font_candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_dashed_rectangle(draw, bbox, color, width=2, dash=12, gap=7):
    """Draw a dashed rectangle matching the requested debug style."""
    x0, y0, x1, y1 = [int(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return

    def _draw_dashed_line(start, end, horizontal=True):
        if horizontal:
            fixed = start[1]
            pos = start[0]
            limit = end[0]
            while pos < limit:
                seg_end = min(pos + dash, limit)
                draw.line((pos, fixed, seg_end, fixed), fill=color, width=width)
                pos += dash + gap
        else:
            fixed = start[0]
            pos = start[1]
            limit = end[1]
            while pos < limit:
                seg_end = min(pos + dash, limit)
                draw.line((fixed, pos, fixed, seg_end), fill=color, width=width)
                pos += dash + gap

    _draw_dashed_line((x0, y0), (x1, y0), horizontal=True)
    _draw_dashed_line((x0, y1), (x1, y1), horizontal=True)
    _draw_dashed_line((x0, y0), (x0, y1), horizontal=False)
    _draw_dashed_line((x1, y0), (x1, y1), horizontal=False)


def _draw_centered_index(draw, bbox, value, font, color):
    """Draw the index at the visual center of the box."""
    x0, y0, x1, y1 = bbox
    cx = int(round((x0 + x1) / 2))
    cy = int(round((y0 + y1) / 2))
    label = str(value)
    try:
        draw.text((cx, cy), label, fill=color, font=font, anchor="mm")
    except TypeError:
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        draw.text(
            (cx - (right - left) / 2, cy - (bottom - top) / 2),
            label,
            fill=color,
            font=font,
        )


def _normalize_debug_mask(mask, image_size):
    """Normalize a debug mask into a full-image boolean array."""
    if mask is None:
        return None

    try:
        mask_array = np.asarray(mask)
    except Exception:
        return None

    if mask_array.ndim == 3:
        mask_array = mask_array[..., 0]

    if mask_array.ndim != 2:
        return None

    width, height = image_size
    if mask_array.shape != (height, width):
        return None

    return mask_array > 0


def _apply_mask_debug_overlay(canvas, mask, color=(255, 0, 0, 84)):
    """Alpha-composite a semi-transparent mask overlay onto the debug canvas."""
    normalized_mask = _normalize_debug_mask(mask, canvas.size)
    if normalized_mask is None or not np.any(normalized_mask):
        return

    overlay = np.zeros((canvas.size[1], canvas.size[0], 4), dtype=np.uint8)
    overlay[normalized_mask] = color
    canvas.alpha_composite(Image.fromarray(overlay, mode="RGBA"))


def _write_component_order_debug_image(
    image_size,
    sorted_items,
    panels,
    bubble_masks,
    reading_direction,
    image_path,
    output_path,
    verbose=False,
):
    """Write a debug PNG showing panel order and merged text-element order."""
    width, height = image_size
    if width <= 0 or height <= 0:
        return

    canvas = Image.new("RGBA", (width, height), (238, 238, 238, 255))
    draw = ImageDraw.Draw(canvas)

    panel_color = (32, 63, 255)
    osb_color = (255, 0, 255)
    bubble_color = (34, 160, 34)
    index_color = (255, 0, 0)

    font_size = max(14, min(width, height) // 28)
    font = _load_debug_font(font_size)

    panel_order = (
        sort_panels_by_reading_order(panels, reading_direction) if panels else []
    )

    for item in sorted_items:
        if item.get("is_outside_text", False):
            continue
        bbox = tuple(int(round(v)) for v in item.get("bbox", (0, 0, 0, 0)))
        _apply_mask_debug_overlay(
            canvas, bubble_masks.get(bbox) if bubble_masks else None
        )

    for panel_index, panel_id in enumerate(panel_order, start=1):
        panel_bbox = tuple(int(round(v)) for v in panels[panel_id])
        draw.rectangle(panel_bbox, outline=panel_color, width=3)
        _draw_centered_index(draw, panel_bbox, panel_index, font, index_color)

    for item_index, item in enumerate(sorted_items, start=1):
        bbox = tuple(int(round(v)) for v in item.get("bbox", (0, 0, 0, 0)))
        if item.get("is_outside_text", False):
            draw.rectangle(bbox, outline=osb_color, width=2)
            draw_bbox = bbox
        else:
            mask_bbox = (
                _debug_mask_bbox(bubble_masks.get(bbox)) if bubble_masks else None
            )
            draw_bbox = tuple(mask_bbox) if mask_bbox is not None else bbox
            _draw_dashed_rectangle(draw, draw_bbox, bubble_color, width=2)
        _draw_centered_index(draw, draw_bbox, item_index, font, index_color)

    base_path = Path(output_path) if output_path else Path(image_path)
    debug_path = base_path.parent / f"{base_path.stem}.component-order-debug.png"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(debug_path, format="PNG")
    log_message(
        f"Wrote component-order debug image: {debug_path}",
        verbose=verbose,
        always_print=True,
    )


def _write_llm_crop_debug_images(
    sorted_items,
    image_path,
    output_path,
    verbose=False,
):
    """Save the exact image crops the LLM sees to a debug subfolder."""
    base_path = Path(output_path) if output_path else Path(image_path)
    crop_dir = base_path.parent / f"{base_path.stem}.llm-crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for i, item in enumerate(sorted_items, start=1):
        img_b64 = item.get("image_b64")
        if not img_b64:
            continue
        try:
            img_bytes = base64.b64decode(img_b64)
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img_cv = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if img_cv is None:
                continue
            label = "osb" if item.get("is_outside_text", False) else "bubble"
            crop_path = crop_dir / f"{i:03d}_{label}.png"
            cv2.imwrite(str(crop_path), img_cv)
            count += 1
        except Exception:
            pass

    log_message(
        f"Wrote {count} LLM crop debug images to: {crop_dir}",
        verbose=verbose,
        always_print=True,
    )


def _resolve_pre_upscale_factor(
    pre_cfg: Optional[PreprocessingConfig],
    verbose: bool = False,
) -> float:
    if pre_cfg is None or not pre_cfg.enabled:
        return 1.0

    factor = max(1.0, min(float(pre_cfg.factor or 1.0), 8.0))
    if factor <= 1.01:
        return 1.0

    log_message(f"Initial upscaling enabled: {factor:.2f}x", verbose=verbose)
    return factor


def _apply_pre_upscale_if_needed(
    image: Image.Image,
    config: MangaTranslatorConfig,
    verbose: bool = False,
) -> Tuple[Image.Image, float]:
    factor = _resolve_pre_upscale_factor(
        getattr(config, "preprocessing", None), verbose
    )
    if factor == 1.0:
        return image, 1.0

    # Use the output upscale model setting for initial upscaling as well
    model_type = (
        getattr(config.output, "image_upscale_model", "model_lite")
        if hasattr(config, "output")
        else "model_lite"
    )
    upscaled = upscale_image(image, factor, model_type=model_type, verbose=verbose)
    return upscaled, factor


def translate_and_render(
    image_path: Union[str, Path],
    config: MangaTranslatorConfig,
    output_path: Optional[Union[str, Path]] = None,
    cancellation_manager: Optional["CancellationManager"] = None,
    previous_context_images: Optional[List[Dict[str, str]]] = None,
    previous_context_texts: Optional[List[List[str]]] = None,
    previous_context_texts_provider: Optional[Callable[[], List[List[str]]]] = None,
    ocr_texts_out: Optional[List[str]] = None,
    strip_glyph_size: Optional[List[float]] = None,
):
    """
    Main function to translate manga speech bubbles and render translations using a config object.

    Args:
        image_path (str or Path): Path to input image
        config (MangaTranslatorConfig): Configuration object containing all settings.
        output_path (str or Path, optional): Path to save the final image. If None, image is not saved.
        previous_context_images: Batch-only previous source page images for LLM reference.
        previous_context_texts: Batch-only previous source page OCR transcripts for LLM reference
            (oldest-to-newest, one inner list per page).
        previous_context_texts_provider: Optional callback used to fetch previous-page
            OCR transcripts immediately before the translation API call.
        ocr_texts_out: Optional mutable list. When provided, the current page's OCR transcripts
            (in reading order) are appended so the orchestrator can chain them as previous-page
            text context for subsequent pages.

    Returns:
        PIL.Image: Final translated image
    """
    start_time = time.time()
    validate_config(config)
    image_path = Path(image_path)
    verbose = config.verbose
    device = config.device
    previous_context_images = previous_context_images or []
    previous_context_texts = previous_context_texts or []

    if getattr(config, "request_coordinator", None) is None:
        colab_raw = getattr(config.outside_text, "colab_server_url", "") or ""
        cleaned_colab = colab_raw.replace(",", "\n").replace(";", "\n")
        colab_urls = [
            line.strip()
            for line in cleaned_colab.splitlines()
            if line.strip().startswith("http")
        ]
        if getattr(config.outside_text, "flux_backend", None) == "remote_colab":
            from core.image.remote_client import _SESSION_DEAD_SERVERS, _GLOBAL_SERVER_CAPACITY
            alive_colab = [u for u in colab_urls if u not in _SESSION_DEAD_SERVERS]
            target_colab = alive_colab if alive_colab else colab_urls
            # Probe any unknown colab URLs quickly to populate capacity cache if missing
            for u in target_colab:
                if u not in _GLOBAL_SERVER_CAPACITY:
                    try:
                        import requests
                        r = requests.get(f"{u}/health", timeout=1.2)
                        if r.status_code == 200:
                            d = r.json()
                            num_g = d.get("server_capacity") or len(d.get("gpus", {}))
                            if num_g < 1:
                                num_g = 2 if ("2x" in d.get("server", "").lower() or "x2" in str(d.get("gpu", "")).lower()) else 1
                            _GLOBAL_SERVER_CAPACITY[u] = max(1, num_g)
                    except Exception:
                        pass
            effective_colab = sum(_GLOBAL_SERVER_CAPACITY.get(u, 1) for u in target_colab)
        else:
            effective_colab = len(colab_urls)

        cf_accounts = getattr(config.outside_text, "cloudflare_accounts", None) or []
        num_remote_servers = max(effective_colab, len(cf_accounts))

        if getattr(config, "batch_parallel_within_pages", False) or num_remote_servers >= 2:
            workers = max(num_remote_servers, 1)
            config.request_coordinator = BatchRequestCoordinator(
                max_requests=workers,
                cancellation_manager=cancellation_manager,
            )

    config.translation.request_coordinator = getattr(
        config, "request_coordinator", None
    )

    log_message(f"Using device: {device}", verbose=verbose)

    # Set global HF token for model downloads
    hf_token = config.outside_text.huggingface_token
    get_model_manager().set_hf_token(hf_token)

    # Trigger non-blocking background check for remote Colab inpainting servers during Detect/OCR
    if (
        (config.outside_text.enabled or _inpaints_colored_bubbles(config))
        and getattr(config.outside_text, "flux_backend", None) == "remote_colab"
        and getattr(config.outside_text, "colab_server_url", None)
    ):
        try:
            from core.image.remote_client import RemoteClientManager
            RemoteClientManager.trigger_background_preflight(
                config.outside_text.colab_server_url,
                coordinator=getattr(config, "request_coordinator", None),
                config=config,
            )
        except Exception:
            pass

    try:
        pil_original = Image.open(image_path)
        image_format = pil_original.format
        mime_type, cv2_ext = get_image_encoding_params(image_format)
        log_message(
            f"Original image format: {image_format} -> MIME: {mime_type}",
            verbose=verbose,
        )
    except FileNotFoundError:
        log_message(f"Error: Input image not found at {image_path}", always_print=True)
        raise
    except Exception as e:
        log_message(f"Error opening image {image_path}: {e}", always_print=True)
        raise

    if cancellation_manager and cancellation_manager.is_cancelled():
        raise TranslationError("Process cancelled by user.")

    desired_format = config.output.output_format
    output_ext_for_mode = (
        Path(output_path).suffix.lower() if output_path else image_path.suffix.lower()
    )

    if desired_format == "jpeg" or (
        desired_format == "auto" and output_ext_for_mode in [".jpg", ".jpeg"]
    ):
        target_mode = "RGB"
    else:  # Default to RGBA for PNG, WEBP, or other formats in auto mode
        target_mode = "RGBA"
    log_message(f"Target mode: {target_mode}", verbose=verbose)

    pil_image_processed = convert_image_to_target_mode(
        pil_original, target_mode, verbose
    )
    pil_image_processed, _ = _apply_pre_upscale_if_needed(
        pil_image_processed, config, verbose
    )

    # Check for Upscaling Only Mode (skip detection, cleaning, and translation)
    if config.upscaling_only:
        log_message(
            "Upscaling only mode - skipping detection and translation",
            always_print=True,
        )
        final_image_to_save = pil_image_processed

        if config.output.upscale_final_image:
            log_message("Upscaling final image...", verbose=verbose, always_print=True)
            final_image_to_save = upscale_image(
                final_image_to_save,
                config.output.image_upscale_factor,
                model_type=config.output.image_upscale_model,
                verbose=verbose,
            )

        if output_path:
            if final_image_to_save.mode != target_mode:
                log_message(f"Converting final image to {target_mode}", verbose=verbose)
                final_image_to_save = final_image_to_save.convert(target_mode)

            try:
                save_image_with_compression(
                    final_image_to_save,
                    output_path,
                    jpeg_quality=config.output.jpeg_quality,
                    png_compression=config.output.png_compression,
                    verbose=verbose,
                )
            except ImageProcessingError as e:
                log_message(f"Failed to save image: {e}", always_print=True)
                raise

        end_time = time.time()
        processing_time = end_time - start_time
        log_message(
            f"Processing completed in {processing_time:.2f}s", always_print=True
        )

        return final_image_to_save

    # Calculate dynamic processing scale based on image area relative to 1MP (if enabled)
    if config.preprocessing.auto_scale:
        width, height = pil_image_processed.size
        processing_scale = math.sqrt((width * height) / 1_000_000)
        log_message(
            f"Dynamic processing scale: {processing_scale:.2f}x", verbose=verbose
        )
    else:
        processing_scale = 1.0

    get_cache().set_current_image(pil_image_processed, verbose)

    original_cv_image = pil_to_cv2(pil_image_processed)
    full_page_context_source = pil_image_processed.copy()

    # Detect speech bubbles first so OSB processing can respect bubble regions
    log_message("Detecting speech bubbles...", verbose=verbose)
    try:
        bubble_data, text_free_boxes = detect_speech_bubbles(
            image_path,
            config.yolo_model_path,
            config.detection.confidence,
            verbose=verbose,
            device=device,
            seg_model=config.detection.seg_model,
            conjoined_detection=config.detection.conjoined_detection,
            conjoined_confidence=config.detection.conjoined_confidence,
            image_override=pil_image_processed,
            osb_enabled=config.outside_text.enabled,
            osb_text_verification=config.detection.use_osb_text_verification,
            osb_text_hf_token=config.outside_text.huggingface_token,
            bubble_detector_model=config.detection.bubble_detector_model,
        )
    except Exception as e:
        log_message(f"Error during detection: {e}", always_print=True)
        bubble_data = []
        text_free_boxes = []

    panels = None
    debug_panels = None
    if config.detection.use_panel_sorting or ENABLE_COMPONENT_ORDER_DEBUG:
        try:
            log_message(
                "Detecting panels...",
                verbose=verbose,
            )
            debug_panels = detect_panels(
                image_path,
                confidence=config.detection.panel_confidence,
                device=device,
                verbose=verbose,
                seg_model=config.detection.seg_model,
                osb_text_hf_token=config.outside_text.huggingface_token,
            )
            if debug_panels:
                log_message(
                    f"Detected {len(debug_panels)} panels",
                    always_print=True,
                )
            else:
                log_message(
                    "No panels detected",
                    verbose=verbose,
                )
        except Exception as e:
            log_message(
                f"Panel detection failed: {e}. Using global sorting.",
                always_print=True,
            )
            debug_panels = None

        if config.detection.use_panel_sorting:
            panels = debug_panels

    # Process outside text (detect always; optionally defer inpainting for LLM overlap)
    use_llm_inpaint_overlap = _should_overlap_llm_with_inpaint(config)
    outside_work = None
    if use_llm_inpaint_overlap:
        outside_work = prepare_outside_text_work(
            pil_image_processed,
            config,
            image_path,
            image_format,
            verbose,
            bubble_data=bubble_data,
            text_free_boxes=text_free_boxes,
            panels=panels,
        )
        outside_text_data = (
            outside_work.outside_text_data if outside_work is not None else []
        )
        # Bubble/OSB LLM crops use the pre-inpaint page image
        original_cv_image = pil_to_cv2(pil_image_processed)
    else:
        pil_image_processed, outside_text_data = process_outside_text(
            pil_image_processed,
            config,
            image_path,
            image_format,
            verbose,
            bubble_data=bubble_data,
            text_free_boxes=text_free_boxes,
            panels=panels,
        )
        original_cv_image = pil_to_cv2(pil_image_processed)

    full_image_b64 = None
    full_image_mime_type = None
    if config.translation.send_full_page_context:
        try:
            # processing_scale is intentionally not used for context_image_max_side_pixels
            context_image_pil = full_page_context_source.copy()
            effective_context_max_side = scale_length(
                config.translation.context_image_max_side_pixels,
                None,
                minimum=512,
                maximum=4096,
            )

            # Disable upscaling in test_mode
            context_upscale_method = (
                "none" if config.test_mode else config.translation.upscale_method
            )

            if context_upscale_method in ("model", "model_lite"):
                model_manager = get_model_manager()
                if context_upscale_method == "model":
                    upscale_model = model_manager.load_upscale(verbose=verbose)
                else:
                    upscale_model = model_manager.load_upscale_lite(verbose=verbose)
                context_image_pil = upscale_image_to_dimension(
                    upscale_model,
                    context_image_pil,
                    effective_context_max_side,
                    config.device,
                    "max",
                    context_upscale_method,
                    verbose,
                )
                context_image_pil = resize_to_max_side(
                    context_image_pil,
                    effective_context_max_side,
                    verbose=verbose,
                )
                model_manager.clear_cache()
                log_message(
                    f"Upscaled full image for context with {context_upscale_method}",
                    verbose=verbose,
                )
            elif context_upscale_method == "lanczos":
                # Use LANCZOS resampling
                context_image_pil = resize_to_max_side(
                    context_image_pil,
                    effective_context_max_side,
                    verbose=verbose,
                )
                log_message(
                    "Resized full image for context with LANCZOS", verbose=verbose
                )
            else:  # upscale_method == "none"
                # No resizing/upscaling
                log_message(
                    "Using full image for context without resizing", verbose=verbose
                )

            context_image_cv = pil_to_cv2(context_image_pil)
            is_success, buffer = cv2.imencode(cv2_ext, context_image_cv)
            if not is_success:
                raise ImageProcessingError(f"Full image encoding to {cv2_ext} failed")
            full_image_b64 = base64.b64encode(buffer).decode("utf-8")
            full_image_mime_type = mime_type
            log_message("Encoded full image for context", verbose=verbose)
        except Exception as e:
            log_message(
                f"Warning: Failed to encode full image context: {e}", always_print=True
            )

    if cancellation_manager and cancellation_manager.is_cancelled():
        raise CancellationError("Process cancelled by user.")

    final_image_to_save = pil_image_processed
    glyph_map = PageGlyphMap.for_page(pil_image_processed, config, verbose=verbose)

    _manual_txt_done = False
    _manual_txt_map = {}
    _manual_txt_tags = {}
    _skipped_bboxes = set()

    if not bubble_data and not outside_text_data:
        log_message("No speech bubbles or outside text detected", always_print=True)
    else:
        if bubble_data:
            log_message(f"Detected {len(bubble_data)} bubbles", verbose=verbose)
        if outside_text_data:
            log_message(
                f"Detected {len(outside_text_data)} outside text regions",
                verbose=verbose,
            )

        if cancellation_manager and cancellation_manager.is_cancelled():
            raise CancellationError("Process cancelled by user.")

        _skipped_bboxes = set()
        _manual_txt_map = {}
        _manual_txt_tags = {}
        _manual_txt_done = False
        _do_like_osb_bboxes = set()
        
        if config.translation.manual_json_translation:
            _path_hash = hashlib.md5(Path(image_path).name.encode('utf-8')).hexdigest()
            _meta_path = Path(tempfile.gettempdir()) / f"manga_tr_meta_{_path_hash}.json"
            
            _manual_in_memory = getattr(config.translation, "manual_translation_text", None)
            if _manual_in_memory and _manual_in_memory.strip():
                if not _meta_path.exists():
                    raise TranslationError(f"[Manual TXT] File metadata không tồn tại. Vui lòng nhấn Translate lại để tạo mới.")
                
                try:
                    with open(_meta_path, encoding="utf-8") as _mf:
                        _meta_data = json.load(_mf)
                    _meta_map = {int(_e["index"]): _e for _e in _meta_data}
                    from core.services.batch_translation_parser import parse_line_index_and_content

                    _current_idx = None
                    _do_like_osb_bboxes = set()
                    _do_like_osb_indices = set()
                    for _line in _manual_in_memory.splitlines():
                        _line = _line.strip()
                        if not _line:
                            continue
                        res = parse_line_index_and_content(_line)
                        _tag, _idx, _clean = res
                        _do_like_osb = getattr(res, "do_like_osb", False) and getattr(
                            config.translation, "enable_do_like_osb", False
                        )
                        if _idx is not None:
                            _current_idx = _idx
                            if _do_like_osb:
                                _do_like_osb_indices.add(_idx)
                                _mb = _meta_map.get(_idx, {}).get("bbox")
                                if _mb and len(_mb) == 4:
                                    _do_like_osb_bboxes.add(tuple(int(round(v)) for v in _mb))

                            if "||" in _clean:
                                _parts = _clean.split("||", 1)
                                _content = re.sub(r"^(?:[iI]\s*:\s*|\d+\s*:\s*)+", "", _parts[0].strip()).strip()
                                _trans = _parts[1].strip()
                            else:
                                _content = _clean.strip()
                                _original_meta = _meta_map.get(_idx, {}).get("original", "").strip()
                                if _content == _original_meta:
                                    _trans = ""
                                else:
                                    _trans = _content

                            _clean_trans = re.sub(r"\[\s*do_like_osb\s*\]\s*", "", _trans, flags=re.IGNORECASE).strip()
                            _manual_txt_map[_idx] = _clean_trans
                            _manual_txt_tags[_idx] = (_tag or "").lower()

                            _is_skip_text = (
                                not _clean_trans
                                or _clean_trans.strip() in (
                                    "[OCR FAILED]",
                                    "[TRANSLATION FAILED]",
                                    "[NO TRANSLATION]",
                                    "[NO TEXT]",
                                    "[Empty response / no content]",
                                )
                                or _content.strip() in ("[OCR FAILED]", "[NO TEXT]")
                            )
                            if _is_skip_text:
                                _bbox = _meta_map.get(_idx, {}).get("bbox")
                                if _bbox and len(_bbox) == 4:
                                    _skipped_bboxes.add(tuple(_bbox))
                        elif _current_idx is not None:
                            if "||" in _line:
                                _extra = _line.split("||", 1)[1].strip()
                            else:
                                _extra = _line.strip()
                            if _extra:
                                _clean_extra = re.sub(r"\[\s*do_like_osb\s*\]\s*", "", _extra, flags=re.IGNORECASE).strip()
                                if _manual_txt_map.get(_current_idx):
                                    _manual_txt_map[_current_idx] += "\n" + _clean_extra
                                else:
                                    _manual_txt_map[_current_idx] = _clean_extra

                    log_message(f"[Manual TXT] Đã tải {len(_manual_txt_map)} bản dịch từ bộ nhớ. Bỏ qua redraw cho {len(_skipped_bboxes)} bong bóng. Cờ Do_like_OSB: {len(_do_like_osb_bboxes)} bbox.", always_print=True)
                    _manual_txt_done = True
                except Exception as _je:
                    raise TranslationError(f"[Manual TXT] Lỗi xử lý bản dịch từ bộ nhớ: {_je}")

        def _match_bbox(b_box, target_bboxes):
            bx1, by1, bx2, by2 = b_box
            for tx1, ty1, tx2, ty2 in target_bboxes:
                if abs(bx1 - tx1) <= 3 and abs(by1 - ty1) <= 3 and abs(bx2 - tx2) <= 3 and abs(by2 - ty2) <= 3:
                    return True
                # IoU check
                inter_x1 = max(bx1, tx1)
                inter_y1 = max(by1, ty1)
                inter_x2 = min(bx2, tx2)
                inter_y2 = min(by2, ty2)
                if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    area_b = (bx2 - bx1) * (by2 - by1)
                    area_t = (tx2 - tx1) * (ty2 - ty1)
                    union = area_b + area_t - inter_area
                    if union > 0 and (inter_area / union) >= 0.7:
                        return True
            return False

        if _do_like_osb_bboxes and getattr(config.translation, "enable_do_like_osb", False):
            for b in bubble_data:
                _b_bbox = tuple(int(round(v)) for v in b.get("bbox", []))
                if len(_b_bbox) == 4 and _match_bbox(_b_bbox, _do_like_osb_bboxes):
                    b["do_like_osb"] = True
                    log_message(
                        f"[Do_like_OSB] Gán cờ do_like_osb=True cho bubble {_b_bbox}",
                        always_print=True,
                    )

        def _is_skipped(b):
            _b_bbox = [int(round(v)) for v in b.get("bbox", [])]
            return len(_b_bbox) == 4 and tuple(_b_bbox) in _skipped_bboxes

        processed_bubbles_info: List[Dict[str, Any]] = []
        pil_cleaned_image = pil_image_processed
        if not use_llm_inpaint_overlap:
            if bubble_data:
                log_message("Cleaning speech bubbles...", verbose=verbose)
                _clean_bubbles = [b for b in bubble_data if not _is_skipped(b)]
                cleaned_image_cv, processed_bubbles_info = (
                    _clean_speech_bubbles_for_page(
                        pil_image_processed,
                        _clean_bubbles,
                        config,
                        device,
                        processing_scale,
                        verbose,
                        original_cv_image,
                        glyph_map=glyph_map,
                    )
                )
                pil_cleaned_image = cv2_to_pil(cleaned_image_cv)
                if pil_cleaned_image.mode != target_mode:
                    log_message(
                        f"Converting cleaned image to {target_mode}", verbose=verbose
                    )
                    pil_cleaned_image = pil_cleaned_image.convert(target_mode)
                final_image_to_save = pil_cleaned_image
            else:
                processed_bubbles_info = []
                pil_cleaned_image = pil_image_processed
                if pil_cleaned_image.mode != target_mode:
                    log_message(f"Converting image to {target_mode}", verbose=verbose)
                    pil_cleaned_image = pil_cleaned_image.convert(target_mode)
                final_image_to_save = pil_cleaned_image
        else:
            # Cleaning deferred until it can run concurrently with the LLM
            if pil_cleaned_image.mode != target_mode:
                pil_cleaned_image = pil_cleaned_image.convert(target_mode)
            final_image_to_save = pil_cleaned_image

        # Check for Cleaning Only Mode
        if config.cleaning_only:
            log_message("Cleaning only mode - skipping translation", always_print=True)
            pil_cleaned_image = paint_pending_osb_fills(
                pil_cleaned_image, outside_text_data
            )
            final_image_to_save = pil_cleaned_image
        else:
            main_min_font = scale_font_size(
                config.rendering.min_font_size, processing_scale, minimum=4, maximum=256
            )
            main_max_font = scale_font_size(
                config.rendering.max_font_size,
                processing_scale,
                minimum=main_min_font,
                maximum=384,
            )
            padding_pixels = scale_scalar(
                config.rendering.padding_pixels,
                processing_scale,
                minimum=1.0,
                maximum=80.0,
            )
            osb_padding_pixels = scale_scalar(
                config.outside_text.osb_padding_pixels,
                processing_scale,
                minimum=1.0,
                maximum=80.0,
            )
            osb_min_font = scale_font_size(
                config.outside_text.osb_min_font_size,
                processing_scale,
                minimum=4,
                maximum=512,
            )
            osb_max_font = scale_font_size(
                config.outside_text.osb_max_font_size,
                processing_scale,
                minimum=osb_min_font,
                maximum=640,
            )
            osb_outline_width = scale_scalar(
                config.outside_text.osb_outline_width,
                processing_scale,
                minimum=0.0,
                maximum=24.0,
            )
            # Prepare images for Translation
            log_message("Preparing bubble images...", verbose=verbose)

            # Enrich bubble_data with refined cleaning masks
            if processed_bubbles_info:
                _mask_lut: Dict[tuple, Any] = {}
                for _info in processed_bubbles_info:
                    _bk = tuple(int(round(v)) for v in _info.get("bbox", ()))
                    if len(_bk) != 4:
                        continue
                    _m = _info.get("mask")
                    if _m is None:
                        _m = _info.get("base_mask")
                    if _m is not None:
                        _mask_lut[_bk] = _m
                for _b in bubble_data:
                    _bk = tuple(int(round(v)) for v in _b.get("bbox", ()))
                    if _bk in _mask_lut:
                        _b["sam_mask"] = _mask_lut[_bk]

            # Disable upscaling in test_mode
            bubble_upscale_method = (
                "none" if config.test_mode else config.translation.upscale_method
            )

            model_manager = get_model_manager()
            upscale_model = None
            if bubble_upscale_method == "model":
                upscale_model = model_manager.load_upscale(verbose=verbose)
            elif bubble_upscale_method == "model_lite":
                upscale_model = model_manager.load_upscale_lite(verbose=verbose)

            bubble_data = prepare_bubble_images_for_translation(
                bubble_data,
                original_cv_image,
                upscale_model,
                config.device,
                mime_type,
                config.translation.bubble_min_side_pixels,
                bubble_upscale_method,
                config.translation.whiteout_conjoined_bubbles,
                verbose,
            )
            if upscale_model is not None:
                model_manager.clear_cache()

            if bubble_upscale_method != "none":
                log_message(
                    f"Upscaled {len(bubble_data)} bubble images for translation",
                    verbose=verbose,
                )
            else:
                log_message(
                    f"Prepared {len(bubble_data)} bubble images for translation",
                    verbose=verbose,
                )
            valid_bubble_data = [b for b in bubble_data if b.get("image_b64")]
            if not valid_bubble_data and not outside_text_data:
                log_message(
                    "No valid bubble images or outside text for translation",
                    always_print=True,
                )
                if use_llm_inpaint_overlap and (
                    outside_work is not None or bubble_data
                ):
                    page_image = pil_image_processed
                    osb_data = outside_text_data
                    if outside_work is not None:
                        page_image, osb_data = finish_outside_text_work(outside_work, _skipped_bboxes)
                    fallback_cv = pil_to_cv2(page_image)
                    if bubble_data:
                        log_message("Cleaning speech bubbles...", verbose=verbose)
                        cleaned_image_cv, processed_bubbles_info = (
                            _clean_speech_bubbles_for_page(
                                page_image,
                                bubble_data,
                                config,
                                device,
                                processing_scale,
                                verbose,
                                fallback_cv,
                                glyph_map=glyph_map,
                            )
                        )
                    else:
                        cleaned_image_cv = fallback_cv
                        processed_bubbles_info = []
                    pil_image_processed = page_image
                    outside_text_data = osb_data
                    pil_cleaned_image = cv2_to_pil(cleaned_image_cv)
                    if pil_cleaned_image.mode != target_mode:
                        pil_cleaned_image = pil_cleaned_image.convert(target_mode)
                    final_image_to_save = pil_cleaned_image
            else:  # Proceed if we have valid bubble data or outside text
                if cancellation_manager and cancellation_manager.is_cancelled():
                    raise CancellationError("Process cancelled by user.")

                # Sort and Translate
                reading_direction = config.translation.reading_direction
                # Merge outside text data with speech bubbles for reading order calculation
                if outside_text_data:
                    log_message(
                        f"Including {len(outside_text_data)} outside text regions in reading order calculation",
                        verbose=verbose,
                    )
                    # Combine speech bubbles and OSB text for unified reading order sorting
                    all_text_data = valid_bubble_data + outside_text_data
                else:
                    all_text_data = valid_bubble_data

                log_message(
                    f"Sorting all text elements ({reading_direction.upper()})",
                    verbose=verbose,
                )

                panels = None
                debug_panels = None
                if ENABLE_COMPONENT_ORDER_DEBUG:
                    try:
                        log_message(
                            "Detecting panels for ordering debug...",
                            verbose=verbose,
                        )
                        debug_panels = detect_panels(
                            image_path,
                            confidence=config.detection.panel_confidence,
                            device=config.device,
                            verbose=verbose,
                            seg_model=config.detection.seg_model,
                            osb_text_hf_token=config.outside_text.huggingface_token,
                        )
                        if debug_panels:
                            log_message(
                                f"Detected {len(debug_panels)} panels",
                                verbose=verbose,
                            )
                        else:
                            log_message(
                                "No panels detected",
                                verbose=verbose,
                            )
                    except Exception as e:
                        log_message(
                            f"Panel detection failed: {e}. Using global sorting.",
                            always_print=True,
                        )
                        debug_panels = None

                    if config.detection.use_panel_sorting:
                        panels = debug_panels
                elif config.detection.use_panel_sorting:
                    try:
                        log_message(
                            "Detecting panels for panel-aware sorting...",
                            verbose=verbose,
                        )
                        panels = detect_panels(
                            image_path,
                            confidence=config.detection.panel_confidence,
                            device=config.device,
                            verbose=verbose,
                            seg_model=config.detection.seg_model,
                            osb_text_hf_token=config.outside_text.huggingface_token,
                        )
                        if (
                            config.detection.seg_model == "rfdetr"
                            and not config.outside_text.enabled
                        ):
                            get_model_manager().unload_rfdetr_comic_layout(verbose=verbose)
                        if panels:
                            log_message(
                                f"Detected {len(panels)} panels for sorting",
                                verbose=verbose,
                            )
                        else:
                            log_message(
                                "No panels detected, using global sorting",
                                verbose=verbose,
                            )
                    except Exception as e:
                        log_message(
                            f"Panel detection failed: {e}. Using global sorting.",
                            always_print=True,
                        )
                        panels = None

                # Sort all text elements (speech bubbles + OSB text) by reading order
                sorted_bubble_data = sort_bubbles_by_reading_order(
                    all_text_data, reading_direction, panels=panels
                )
                if ENABLE_COMPONENT_ORDER_DEBUG:
                    bubble_debug_masks = {}
                    for bubble in sorted_bubble_data:
                        if bubble.get("is_outside_text", False):
                            continue
                        bbox = tuple(int(round(v)) for v in bubble.get("bbox", ()))
                        if len(bbox) != 4:
                            continue
                        mask = bubble.get("sam_mask")
                        if mask is not None:
                            bubble_debug_masks[bbox] = mask

                    for info in processed_bubbles_info:
                        bbox = tuple(int(round(v)) for v in info.get("bbox", ()))
                        if len(bbox) != 4:
                            continue
                        mask = info.get("mask")
                        if mask is None:
                            mask = info.get("base_mask")
                        if mask is not None:
                            bubble_debug_masks[bbox] = mask

                    try:
                        _write_component_order_debug_image(
                            pil_image_processed.size,
                            sorted_bubble_data,
                            debug_panels,
                            bubble_debug_masks,
                            reading_direction,
                            image_path,
                            output_path,
                            verbose=verbose,
                        )
                    except Exception as e:
                        log_message(
                            f"Failed to write component-order debug image: {e}",
                            always_print=True,
                        )

                    try:
                        _write_llm_crop_debug_images(
                            sorted_bubble_data,
                            image_path,
                            output_path,
                            verbose=verbose,
                        )
                    except Exception as e:
                        log_message(
                            f"Failed to write LLM crop debug images: {e}",
                            always_print=True,
                        )

                bubble_images_b64 = [
                    bubble["image_b64"]
                    for bubble in sorted_bubble_data
                    if "image_b64" in bubble
                ]
                bubble_mime_types = [
                    bubble["mime_type"]
                    for bubble in sorted_bubble_data
                    if "image_b64" in bubble and "mime_type" in bubble
                ]
                translated_texts = []
                current_ocr_texts: List[str] = []
                _provider_tag = f"[{config.translation.provider}:"

                def _run_deferred_inpaint_and_clean():
                    page_image = pil_image_processed
                    osb_data = outside_text_data
                    if outside_work is not None:
                        page_image, osb_data = finish_outside_text_work(outside_work, _skipped_bboxes)
                    fallback_cv = pil_to_cv2(page_image)
                    clean_info: List[Dict[str, Any]] = []
                    _clean_bubbles = [b for b in bubble_data if not _is_skipped(b)]
                    if _clean_bubbles:
                        log_message("Cleaning speech bubbles...", verbose=verbose)
                        cleaned_cv, clean_info = _clean_speech_bubbles_for_page(
                            page_image,
                            _clean_bubbles,
                            config,
                            device,
                            processing_scale,
                            verbose,
                            fallback_cv,
                            glyph_map=glyph_map,
                        )
                    else:
                        cleaned_cv = fallback_cv
                    return page_image, osb_data, cleaned_cv, clean_info

                # Shared mutable list: OCR texts are appended here by call_translation_api_batch
                # even if the translation step later raises an exception (e.g. PROHIBITED_CONTENT).
                _shared_ocr_texts: List[str] = []

                def _run_llm_translation() -> Tuple[List[str], List[str]]:
                    if previous_context_texts_provider is not None:
                        resolved_previous_texts = (
                            previous_context_texts_provider() or []
                        )
                    else:
                        resolved_previous_texts = previous_context_texts
                    context_parts = []
                    if previous_context_images:
                        image_page_count = len(previous_context_images)
                        context_parts.append(
                            f"Previous Context Images: {image_page_count} page(s)"
                        )
                    if resolved_previous_texts:
                        usable_context_text_pages = sum(
                            1
                            for page_texts in resolved_previous_texts
                            if any(
                                (text or "").strip()
                                and (text or "").strip() != "[OCR FAILED]"
                                for text in (page_texts or [])
                            )
                        )
                        if usable_context_text_pages:
                            context_parts.append(
                                "Previous Context OCR Text: "
                                f"{usable_context_text_pages} page(s)"
                            )
                    context_suffix = (
                        f" ({', '.join(context_parts)})" if context_parts else ""
                    )
                    _img_name = Path(image_path).name
                    log_message(
                        f"[{_img_name}] Translating {len(bubble_images_b64)} bubbles: "
                        f"{config.translation.input_language} → {config.translation.output_language}"
                        f"{context_suffix}",
                        always_print=True,
                    )
                    texts = call_translation_api_batch(
                        config=config.translation,
                        images_b64=bubble_images_b64,
                        full_image_b64=full_image_b64 or "",
                        mime_types=bubble_mime_types,
                        full_image_mime_type=full_image_mime_type or "image/jpeg",
                        bubble_metadata=sorted_bubble_data,
                        previous_context_images=previous_context_images,
                        previous_context_texts=resolved_previous_texts,
                        ocr_texts_output=_shared_ocr_texts,
                        debug=verbose,
                    )
                    return texts, _shared_ocr_texts

                # ── Manual TXT Translation Logic ──────────────────────────────
                if config.translation.manual_json_translation:
                    if _manual_txt_done:
                        _meta_path = Path(tempfile.gettempdir()) / f"manga_tr_meta_{hashlib.md5(Path(image_path).name.encode('utf-8')).hexdigest()}.json"
                        _meta_data = []
                        try:
                            with open(_meta_path, encoding="utf-8") as _mf:
                                _meta_data = json.load(_mf)
                            current_ocr_texts = [
                                (_entry.get("original") or "")
                                for _entry in sorted(_meta_data, key=lambda e: e.get("index", 0))
                            ]
                            if current_ocr_texts and ocr_texts_out is not None:
                                ocr_texts_out.extend(current_ocr_texts)
                        except Exception as e:
                            log_message(f"[Manual TXT] Failed to load metadata for OCR texts: {e}")

                        _meta_map_align = {
                            int(_entry["index"]): _entry
                            for _entry in _meta_data
                            if "index" in _entry
                        }
                        translated_texts, _unmatched_bboxes, _matched_count = _align_manual_translations(
                            sorted_bubble_data,
                            _manual_txt_map,
                            _manual_txt_tags,
                            _meta_map_align,
                        )
                        if len(sorted_bubble_data) != len(_manual_txt_map) or _unmatched_bboxes:
                            log_message(
                                f"[Manual TXT] Cảnh báo: số vùng detect ({len(sorted_bubble_data)}) "
                                f"khác số bản dịch ({len(_manual_txt_map)}). "
                                f"Đã khớp {_matched_count} vùng theo bbox & loại [Bubble]/[OSB]; "
                                f"bỏ qua clean/render cho {len(_unmatched_bboxes)} vùng không khớp.",
                                always_print=True,
                            )
                        _skipped_bboxes.update(_unmatched_bboxes)

                        if not translated_texts or not any(t.strip() for t in translated_texts):
                            raise TranslationError(
                                f"[Manual TXT] File không có bản dịch nào. "
                                "Hãy điền ít nhất một bản dịch rồi bấm Translate lại."
                            )
                        
                        if use_llm_inpaint_overlap:
                            (
                                pil_image_processed,
                                outside_text_data,
                                cleaned_image_cv,
                                processed_bubbles_info,
                            ) = _run_deferred_inpaint_and_clean()
                            pil_cleaned_image = cv2_to_pil(cleaned_image_cv)
                            if pil_cleaned_image.mode != target_mode:
                                pil_cleaned_image = pil_cleaned_image.convert(target_mode)
                            final_image_to_save = pil_cleaned_image
                    else:
                        # ── Lần 1: Gọi Google API, lưu file TXT và Meta JSON rồi dừng ──
                        log_message(
                            f"[Manual TXT] No TXT file found. Running Google API for reference translations...",
                            verbose=verbose,
                        )
                        _api_ocr_texts: List[str] = []
                        _api_translations: List[str] = []
                        try:
                            _api_translations, _api_ocr_texts = _run_llm_translation()
                        except Exception as _api_err:
                            log_message(
                                f"[Manual TXT] Google API failed ({_api_err}), creating template with OCR texts...",
                                always_print=True,
                            )
                            _api_translations = ["" for _ in sorted_bubble_data]
                            # Reuse OCR texts already collected before translation failed (e.g. PROHIBITED_CONTENT)
                            _api_ocr_texts = list(_shared_ocr_texts) if _shared_ocr_texts else ["" for _ in sorted_bubble_data]

                        # Pad lists if needed
                        _n = len(sorted_bubble_data)
                        while len(_api_translations) < _n:
                            _api_translations.append("")
                        while len(_api_ocr_texts) < _n:
                            _api_ocr_texts.append("")

                        # Build TXT and Meta entries
                        _txt_lines = []
                        _meta_entries = []
                        for _i, _bubble in enumerate(sorted_bubble_data):
                            _bbox = [int(round(v)) for v in _bubble.get("bbox", [0, 0, 0, 0])]
                            _clean_ocr = re.sub(r"^(?:[iI]\s*:\s*|\d+\s*:\s*)+", "", " ".join(_api_ocr_texts[_i].splitlines()).strip()).strip()
                            _is_osb = _bubble.get("is_outside_text", False)
                            _tag = "[OSB]" if _is_osb else "[Bubble]"
                            _trans_i = _api_translations[_i]
                            _clean_trans_i = re.sub(r"\[\s*do_like_osb\s*\]\s*", "", _trans_i, flags=re.IGNORECASE).strip()
                            _has_dosb = bool(re.search(r"\[\s*do_like_osb\s*\]", _trans_i, re.IGNORECASE)) and getattr(config.translation, "enable_do_like_osb", False)
                            if _has_dosb:
                                _line_str = f"[Do_like_OSB]{_tag} {_i + 1}: {_clean_ocr} || {_clean_trans_i}"
                            else:
                                _line_str = f"{_tag} {_i + 1}: {_clean_ocr} || {_clean_trans_i}"
                            _txt_lines.append(_line_str)
                            _meta_entries.append({
                                "index": _i + 1,
                                "bbox": _bbox,
                                "original": _clean_ocr,
                                "is_outside_text": bool(_is_osb),
                            })

                        # Save Meta
                        _meta_path = Path(tempfile.gettempdir()) / f"manga_tr_meta_{hashlib.md5(Path(image_path).name.encode('utf-8')).hexdigest()}.json"

                        try:
                            with open(_meta_path, "w", encoding="utf-8") as _mf:
                                json.dump(_meta_entries, _mf, ensure_ascii=False, indent=2)
                        except OSError as _oe:
                            log_message(
                                f"[Manual TXT] Could not save Meta file: {_oe}",
                                verbose=verbose,
                            )

                        _txt_content_str = "\n".join(_txt_lines)
                        _img_display_name = Path(image_path).name
                        log_message(
                            f"\n[{_img_display_name}] [Manual TXT] Bản dịch mẫu ({len(_txt_lines)} bubbles):\n"
                            f"{_txt_content_str}\n",
                            always_print=True,
                        )
                        raise TranslationError(
                            f"[Manual TXT] Đã tạo bản dịch mẫu.\n"
                            f"--- CONTENT START ---\n"
                            f"{_txt_content_str}\n"
                            f"--- CONTENT END ---"
                        )
                # ──────────────────────────────────────────────────────────────

                if not bubble_images_b64:
                    log_message("No valid bubbles after sorting", always_print=True)
                    if use_llm_inpaint_overlap:
                        (
                            pil_image_processed,
                            outside_text_data,
                            cleaned_image_cv,
                            processed_bubbles_info,
                        ) = _run_deferred_inpaint_and_clean()
                        pil_cleaned_image = cv2_to_pil(cleaned_image_cv)
                        if pil_cleaned_image.mode != target_mode:
                            pil_cleaned_image = pil_cleaned_image.convert(target_mode)
                        final_image_to_save = pil_cleaned_image
                elif not getattr(config.translation, "manual_json_translation", False) or not _manual_txt_done:
                    if getattr(config, "test_mode", False):
                        main_max_font = _resolve_main_max_font(
                            config,
                            original_cv_image,
                            processed_bubbles_info,
                            main_min_font,
                            main_max_font,
                            processing_scale,
                            strip_glyph_size,
                            verbose,
                        )
                        translated_texts = generate_test_placeholders(
                            sorted_bubble_data=sorted_bubble_data,
                            processed_bubbles_info=processed_bubbles_info,
                            config=config,
                            main_min_font=main_min_font,
                            main_max_font=main_max_font,
                            osb_min_font=osb_min_font,
                            osb_max_font=osb_max_font,
                            padding_pixels=padding_pixels,
                            osb_padding_pixels=osb_padding_pixels,
                            osb_outline_width=osb_outline_width,
                            verbose=verbose,
                        )
                    elif use_llm_inpaint_overlap:
                        log_message(
                            "Running LLM translation concurrently with inpainting",
                            always_print=True,
                        )
                        with ThreadPoolExecutor(max_workers=2) as overlap_executor:
                            inpaint_future = overlap_executor.submit(
                                _run_deferred_inpaint_and_clean
                            )
                            translate_future = overlap_executor.submit(
                                _run_llm_translation
                            )
                            try:
                                (
                                    pil_image_processed,
                                    outside_text_data,
                                    cleaned_image_cv,
                                    processed_bubbles_info,
                                ) = inpaint_future.result()
                            except Exception:
                                translate_future.cancel()
                                raise

                            pil_cleaned_image = cv2_to_pil(cleaned_image_cv)
                            if pil_cleaned_image.mode != target_mode:
                                pil_cleaned_image = pil_cleaned_image.convert(
                                    target_mode
                                )
                            final_image_to_save = pil_cleaned_image

                            try:
                                translated_texts, current_ocr_texts = (
                                    translate_future.result()
                                )
                                if current_ocr_texts and ocr_texts_out is not None:
                                    ocr_texts_out.extend(current_ocr_texts)
                            except TranslationError as e:
                                error_str = str(e).lower()
                                critical_tokens = (
                                    "429",
                                    "rate limit",
                                    "rate-limit",
                                    "auth",
                                    "unauthorized",
                                    "forbidden",
                                    "payment",
                                    "quota",
                                    "empty response",
                                    "api failed",
                                    # Content-safety blocks — rotating keys will not help
                                    "prohibited_content",
                                    "safety",
                                    "prompt blocked",
                                    "no candidates",
                                    "key rotation skipped",
                                )
                                if any(token in error_str for token in critical_tokens):
                                    raise

                                log_message(
                                    f"Translation failed: {e}", always_print=True
                                )
                                translated_texts = [f"[Translation Error: {e}]"] * len(
                                    bubble_images_b64
                                )
                            except Exception as e:
                                log_message(
                                    f"Translation API error: {e}", always_print=True
                                )
                                translated_texts = [
                                    "[Translation Error: API call raised exception]"
                                    for _ in sorted_bubble_data
                                ]

                        valid_translations = [
                            t
                            for t in translated_texts
                            if t
                            and not t.startswith("[Translation Error")
                            and not t.startswith("API Error")
                            and not t.startswith(_provider_tag)
                            and t.strip()
                            not in {
                                "[OCR FAILED]",
                                "[Empty response / no content]",
                            }
                        ]

                        if bubble_images_b64 and not valid_translations:
                            raise TranslationError("All bubbles failed.")
                    else:
                        try:
                            translated_texts, current_ocr_texts = _run_llm_translation()
                            if current_ocr_texts and ocr_texts_out is not None:
                                ocr_texts_out.extend(current_ocr_texts)
                        except TranslationError as e:
                            error_str = str(e).lower()
                            critical_tokens = (
                                "429",
                                "rate limit",
                                "rate-limit",
                                "auth",
                                "unauthorized",
                                "forbidden",
                                "payment",
                                "quota",
                                "empty response",
                                "api failed",
                                # Content-safety blocks — rotating keys will not help
                                "prohibited_content",
                                "safety",
                                "prompt blocked",
                                "no candidates",
                                "key rotation skipped",
                            )
                            if any(token in error_str for token in critical_tokens):
                                raise

                            log_message(f"Translation failed: {e}", always_print=True)
                            translated_texts = [f"[Translation Error: {e}]"] * len(
                                bubble_images_b64
                            )
                        except Exception as e:
                            log_message(
                                f"Translation API error: {e}", always_print=True
                            )
                            translated_texts = [
                                "[Translation Error: API call raised exception]"
                                for _ in sorted_bubble_data
                            ]

                        valid_translations = [
                            t
                            for t in translated_texts
                            if t
                            and not t.startswith("[Translation Error")
                            and not t.startswith("API Error")
                            and not t.startswith(_provider_tag)
                            and t.strip()
                            not in {
                                "[OCR FAILED]",
                                "[Empty response / no content]",
                            }
                        ]

                        if bubble_images_b64 and not valid_translations:
                            raise TranslationError("All bubbles failed.")

                if translated_texts:
                    _img_display_name = Path(image_path).name
                    _trans_lines = []
                    for _idx, _t in enumerate(translated_texts):
                        _ocr = current_ocr_texts[_idx] if _idx < len(current_ocr_texts) else ""
                        _is_osb = sorted_bubble_data[_idx].get("is_outside_text", False) if _idx < len(sorted_bubble_data) else False
                        _tag = "[OSB]" if _is_osb else "[Bubble]"
                        _clean_ocr = " ".join(_ocr.splitlines()) if _ocr else ""
                        _t_display = _t.strip() if (_t and _t.strip()) else "[Không có bản dịch]"
                        _trans_lines.append(f"{_tag} {_idx + 1}: {_clean_ocr} || {_t_display}" if _clean_ocr else f"{_tag} {_idx + 1}: {_t_display}")
                    _header = (
                        f"[{_img_display_name}] [Manual TXT] Bản dịch ({len(_trans_lines)} bubbles):"
                        if getattr(config.translation, "manual_json_translation", False)
                        else f"[{_img_display_name}] Bản dịch ({len(_trans_lines)} bubbles):"
                    )
                    log_message(
                        f"\n{_header}\n"
                        + "\n".join(_trans_lines)
                        + "\n",
                        always_print=True,
                    )

                if current_ocr_texts:
                    if len(current_ocr_texts) == len(sorted_bubble_data):
                        for bubble, ocr_text in zip(
                            sorted_bubble_data, current_ocr_texts
                        ):
                            bubble["ocr_text"] = ocr_text
                    else:
                        log_message(
                            "OCR/translation count mismatch; OSB unchanged-text restore disabled",
                            verbose=verbose,
                        )

                # Render Translations
                main_max_font = _resolve_main_max_font(
                    config,
                    original_cv_image,
                    processed_bubbles_info,
                    main_min_font,
                    main_max_font,
                    processing_scale,
                    strip_glyph_size,
                    verbose,
                )
                bubble_render_info_map = {
                    tuple(int(round(v)) for v in info["bbox"]): {
                        "color": info["color"],
                        "mask": info.get("mask"),
                        "base_mask": info.get("base_mask"),
                        "is_sam": info.get("is_sam", False),
                        "is_colored": info.get("is_colored", False),
                        "text_bbox": info.get("text_bbox"),
                        "text_color_bgr": info.get("text_color_bgr"),
                        "rotation_deg": info.get("rotation_deg", 0.0),
                        "inpainted": bool(info.get("inpainted", False)),
                        "do_like_osb": bool(info.get("do_like_osb", False)),
                    }
                    for info in processed_bubbles_info
                    if "bbox" in info and "color" in info and "mask" in info
                }

                def _get_render_info(b_box):
                    t_box = tuple(int(round(v)) for v in b_box)
                    if t_box in bubble_render_info_map:
                        return bubble_render_info_map[t_box]
                    for map_box, info in bubble_render_info_map.items():
                        if len(map_box) == 4 and all(abs(c1 - c2) <= 3 for c1, c2 in zip(t_box, map_box)):
                            return info
                    return None
                log_message("Rendering translations...", verbose=verbose)
                if len(translated_texts) == len(sorted_bubble_data):
                    invalid_translation_values = {
                        "[OCR FAILED]",
                        "[Empty response / no content]",
                        "[NO TEXT]",
                        "[NO TRANSLATION]",
                    }
                    rendered_bubble_bboxes: list[tuple[int, int, int, int]] = []
                    for i, bubble in enumerate(sorted_bubble_data):
                        bubble["translation"] = translated_texts[i]
                        bbox = bubble["bbox"]
                        text = bubble.get("translation", "")

                        # Render Dedup Guard: Prevent rendering duplicate/overlapping text into the same bubble
                        is_render_duplicate = False
                        b_x1, b_y1, b_x2, b_y2 = bbox
                        b_w, b_h = max(1, b_x2 - b_x1), max(1, b_y2 - b_y1)
                        b_cx, b_cy = (b_x1 + b_x2) / 2.0, (b_y1 + b_y2) / 2.0
                        b_area = b_w * b_h

                        for r_x1, r_y1, r_x2, r_y2 in rendered_bubble_bboxes:
                            r_w, r_h = max(1, r_x2 - r_x1), max(1, r_y2 - r_y1)
                            r_cx, r_cy = (r_x1 + r_x2) / 2.0, (r_y1 + r_y2) / 2.0
                            r_area = r_w * r_h

                            ix1, iy1 = max(b_x1, r_x1), max(b_y1, r_y1)
                            ix2, iy2 = min(b_x2, r_x2), min(b_y2, r_y2)
                            if ix2 > ix1 and iy2 > iy1:
                                inter_area = (ix2 - ix1) * (iy2 - iy1)
                                ioa_b = inter_area / b_area
                                ioa_r = inter_area / r_area
                                union_area = b_area + r_area - inter_area
                                iou = inter_area / union_area if union_area > 0 else 0.0

                                # Centroid distance
                                dist = ((b_cx - r_cx) ** 2 + (b_cy - r_cy) ** 2) ** 0.5
                                min_dim = min(b_w, b_h, r_w, r_h)

                                # Dedup Guard: Only skip if this bubble is genuinely redundant with an already rendered bubble.
                                # b is redundant if:
                                # 1. High IoU (>= 0.60): both boxes cover virtually the same area.
                                # 2. Both IoA >= 0.75: boxes are mutually inclusive and similar size.
                                # 3. b is nearly completely inside r (ioa_b >= 0.85) AND b is not significantly larger than r.
                                # (NEVER use ioa_r alone: a tiny bubble r overlapping a giant bubble b must NEVER cause b to be skipped!)
                                if iou > 0.60 or (ioa_b > 0.75 and ioa_r > 0.75) or (ioa_b > 0.85 and b_area <= 1.25 * r_area):
                                    is_render_duplicate = True
                                    log_message(
                                        f"Skipping duplicate render for bubble {bbox} ('{text[:25]}...'): overlaps rendered {r_x1, r_y1, r_x2, r_y2} (IoU={iou:.2f}, IoA_b={ioa_b:.2f}, IoA_r={ioa_r:.2f})",
                                        always_print=True,
                                    )
                                    break

                        if is_render_duplicate:
                            continue
                        is_outside_text = bubble.get("is_outside_text", False)
                        is_inpainted_or_dosb = False

                        if (
                            not text
                            or text.startswith("API Error")
                            or text.startswith("[Translation Error]")
                            or text.startswith("[Translation Error:")
                            or text.startswith(_provider_tag)
                            or text.strip() in invalid_translation_values
                        ):
                            entry_type = "outside text" if is_outside_text else "bubble"
                            log_message(
                                f"Skipping {entry_type} {bbox} - invalid translation",
                                verbose=verbose,
                            )
                            continue

                        if is_outside_text:
                            ocr_text = (bubble.get("ocr_text") or "").strip()
                            if (
                                ocr_text
                                and ocr_text not in invalid_translation_values
                                and ocr_text == text.strip()
                                and "original_crop_pil" in bubble
                            ):
                                log_message(
                                    "Restoring original OSB patch because OCR matches translation "
                                    f"for {bbox}",
                                    verbose=verbose,
                                )
                                bubble.pop("pending_fill", None)
                                rendered_image = pil_cleaned_image.copy()
                                original_patch = bubble["original_crop_pil"]
                                rendered_image.paste(original_patch, (bbox[0], bbox[1]))
                                pil_cleaned_image = rendered_image
                                final_image_to_save = pil_cleaned_image
                                continue

                            text = text.upper()
                            bubble["translation"] = text

                        # Use OSB-specific settings for outside text, regular settings for speech bubbles
                        if is_outside_text:
                            log_message(
                                f"Rendering outside text {bbox}: '{text[:30]}...'",
                                verbose=verbose,
                            )
                            font_dir = (
                                config.outside_text.osb_font_dir
                                if config.outside_text.osb_font_dir
                                else config.rendering.font_dir
                            )
                            min_font = osb_min_font
                            max_font = osb_max_font

                            # Dynamically anchor max_font to original text font size
                            raw_bbox = bubble.get("original_bbox") or bubble.get("bbox")
                            if raw_bbox and len(raw_bbox) == 4:
                                rx1, ry1, rx2, ry2 = [int(c) for c in raw_bbox]
                                raw_w = max(1, rx2 - rx1)
                                raw_h = max(1, ry2 - ry1)

                                obb_dims = bubble.get("oriented_dimensions")
                                if obb_dims and len(obb_dims) == 2 and obb_dims[1] > 0:
                                    text_h = float(obb_dims[1])
                                else:
                                    text_h = float(raw_h)

                                raw_ocr = bubble.get("ocr_text", "")
                                ocr_lines = [l for l in raw_ocr.splitlines() if l.strip()]
                                if ocr_lines:
                                    n_orig_lines = len(ocr_lines)
                                else:
                                    n_orig_lines = 1 if (float(raw_w) / float(raw_h) >= 2.0) else 2

                                orig_line_h = text_h / float(max(1, n_orig_lines))
                                # Standard Latin Cap-Height is ~0.70 of font_size.
                                # To match visual height of original Kanji/CJK characters,
                                # the target font size for Latin capitals is orig_line_h / 0.70.
                                target_font_size = orig_line_h / 0.70
                                max_font = max(min_font, min(osb_max_font, int(round(target_font_size))))
                            line_spacing = config.outside_text.osb_line_spacing
                            use_ligs = config.outside_text.osb_use_ligatures
                            # Outside text was inpainted, no mask needed
                            cleaned_mask = None
                            is_dark_text = bubble.get("is_dark_text", True)
                            text_color_rgb = bubble.get("text_color_rgb", None)
                            bubble_color_bgr = (
                                (50, 50, 50) if is_dark_text else (255, 255, 255)
                            )
                            # OSB renders default to horizontal; apply tilt if follow_tilt is enabled
                            rotation_deg = 0.0
                            vertical_stack = False

                            if getattr(config.outside_text, "osb_follow_tilt", False):
                                rotation_deg = compute_effective_tilt_angle(
                                    tilt_deg=float(bubble.get("tilt_deg", 0.0) or 0.0),
                                    tilt_conf=float(
                                        bubble.get("tilt_conf", 0.0) or 0.0
                                    ),
                                    follow_tilt=config.outside_text.osb_follow_tilt,
                                    confidence_threshold=getattr(
                                        config.outside_text,
                                        "osb_tilt_confidence_threshold",
                                        0.5,
                                    ),
                                    min_tilt_deg=getattr(
                                        config.outside_text, "osb_min_tilt_deg", 3.0
                                    ),
                                    max_tilt_deg=getattr(
                                        config.outside_text, "osb_max_tilt_deg", 20.0
                                    ),
                                )
                                if abs(rotation_deg) > 0.01:
                                    conf = float(bubble.get("tilt_conf", 0.0) or 0.0)
                                    log_message(
                                        f"OSB tilt applied: {rotation_deg:.1f} deg (conf: {conf:.2f}, axis: {bubble.get('tilt_axis', 'none')})",
                                        verbose=verbose,
                                    )

                            text_bg_rgb = None
                            if bubble.get("needs_text_background"):
                                if text_color_rgb:
                                    lum = (
                                        0.299 * text_color_rgb[0]
                                        + 0.587 * text_color_rgb[1]
                                        + 0.114 * text_color_rgb[2]
                                    )
                                    text_bg_rgb = (
                                        (255, 255, 255) if lum < 128 else (0, 0, 0)
                                    )
                                else:
                                    text_bg_rgb = (
                                        (0, 0, 0) if is_dark_text else (255, 255, 255)
                                    )
                        else:
                            log_message(
                                f"Rendering bubble {bbox}: '{text[:30]}...'",
                                verbose=verbose,
                            )
                            font_dir = config.rendering.font_dir
                            min_font = main_min_font
                            max_font = main_max_font
                            line_spacing = config.rendering.line_spacing_mult
                            use_ligs = config.rendering.use_ligatures
                            render_info = _get_render_info(bbox)
                            bubble_color_bgr = (255, 255, 255)
                            cleaned_mask = None
                            base_mask = None
                            is_sam_mask = False
                            text_color_rgb = None
                            is_dosb_active = getattr(config.translation, "enable_do_like_osb", False)
                            is_inpainted_or_dosb = bool(
                                (render_info and render_info.get("inpainted"))
                                or (
                                    is_dosb_active
                                    and (
                                        bubble.get("do_like_osb")
                                        or _match_bbox(tuple(int(round(v)) for v in bbox), _do_like_osb_bboxes)
                                        or (render_info and render_info.get("do_like_osb"))
                                    )
                                )
                            )
                            if render_info:
                                bubble_color_bgr = render_info["color"]
                                if is_inpainted_or_dosb:
                                    cleaned_mask = None
                                    log_message(
                                        f"Bubble {bbox}: Using Bbox Fallback (cleaned_mask=None) for inpainted/do_like_osb",
                                        verbose=verbose,
                                    )
                                else:
                                    cleaned_mask = render_info.get("mask")
                                base_mask = render_info.get("base_mask")
                                is_sam_mask = render_info.get("is_sam", False)
                                text_color_rgb = resolve_contrasting_text_color(
                                    bubble_color_bgr,
                                    render_info.get("text_color_bgr"),
                                )
                            # Regular bubbles: default to horizontal, support auto-rotation if enabled
                            vertical_stack = False
                            rotation_deg = 0.0
                            if config.rendering.auto_rotate_text and render_info:
                                raw_rot = float(render_info.get("rotation_deg", 0.0) or 0.0)
                                if abs(raw_rot) > 25.0:
                                    log_message(
                                        f"Bubble tilt {raw_rot:.1f}° exceeds max threshold (25.0°); treating as false spike/speedline tilt -> 0.0°",
                                        always_print=True,
                                    )
                                    rotation_deg = 0.0
                                else:
                                    rotation_deg = raw_rot

                            # Auto tilt for stylized / do_like_osb tall bubbles
                            bw = bbox[2] - bbox[0]
                            bh = bbox[3] - bbox[1]
                            aspect = bh / max(1.0, float(bw))
                            if is_inpainted_or_dosb and aspect >= 1.4:
                                if abs(rotation_deg) < 0.01 or rotation_deg < 0:
                                    rotation_deg = 12.0
                                log_message(f"Bubble {bbox}: Applied default positive leaf tilt {rotation_deg:.1f}°", verbose=verbose)

                            # For elongated bubbles without spaces, insert breaks after punctuation so DP can wrap
                            if "\n" not in text and aspect >= 1.3 and " " not in text and len(text) >= 7:
                                for sep in ("~", "♡", "♥", "..."):
                                    if sep in text and not text.startswith(sep) and not text.endswith(sep):
                                        idx = text.index(sep) + len(sep)
                                        text = text[:idx] + "\n" + text[idx:]
                                        break

                        # Latin languages use hyphenation; Korean/Thai use
                        # no-hyphen emergency breaks under the same user setting.
                        should_hyphenate = config.rendering.hyphenate_before_scaling
                        if not supports_long_word_breaking(
                            config.translation.output_language
                        ):
                            should_hyphenate = False

                        render_config = RenderingConfig(
                            min_font_size=min_font,
                            max_font_size=max_font,
                            line_spacing_mult=line_spacing,
                            use_subpixel_rendering=(
                                config.outside_text.osb_use_subpixel_rendering
                                if is_outside_text
                                else config.rendering.use_subpixel_rendering
                            ),
                            font_hinting=(
                                config.outside_text.osb_font_hinting
                                if is_outside_text
                                else config.rendering.font_hinting
                            ),
                            use_ligatures=use_ligs,
                            hyphenate_before_scaling=should_hyphenate,
                            hyphen_penalty=config.rendering.hyphen_penalty,
                            hyphenation_min_word_length=config.rendering.hyphenation_min_word_length,
                            hyphenation_language=config.translation.output_language,
                            badness_exponent=config.rendering.badness_exponent,
                            padding_pixels=(
                                osb_padding_pixels
                                if is_outside_text
                                else padding_pixels
                            ),
                            outline_width=(
                                osb_outline_width if is_outside_text else 0.0
                            ),
                            outline_ratio=(
                                config.outside_text.osb_outline_ratio
                                if is_outside_text
                                else config.rendering.outline_ratio
                            ),
                            supersampling_factor=config.rendering.supersampling_factor,
                            detach_trailing_punctuation=(
                                config.rendering.detach_trailing_punctuation
                            ),
                            auto_vertical_text=(
                                False
                                if is_inpainted_or_dosb
                                else (
                                    config.outside_text.osb_auto_vertical_text
                                    if is_outside_text
                                    else config.rendering.auto_vertical_text
                                )
                            ),
                            vertical_line_spacing_mult=(
                                config.outside_text.osb_vertical_line_spacing_mult
                                if is_outside_text
                                else config.rendering.vertical_line_spacing_mult
                            ),
                            vertical_font_size_mult=(
                                config.outside_text.osb_vertical_font_size_mult
                                if is_outside_text
                                else config.rendering.vertical_font_size_mult
                            ),
                        )
                        success = False
                        if is_outside_text:
                            pil_cleaned_image, osb_attempts = _select_and_paint_osb_fill(
                                pil_image=pil_cleaned_image,
                                bubble=bubble,
                                text=text,
                                bbox=bbox,
                                font_dir=font_dir,
                                cleaned_mask=cleaned_mask,
                                bubble_color_bgr=bubble_color_bgr,
                                render_config=render_config,
                                verbose=verbose,
                                bubble_id=str(i + 1),
                                rotation_deg=rotation_deg,
                                vertical_stack=vertical_stack,
                                text_color_rgb=text_color_rgb,
                                text_bg_rgb=text_bg_rgb,
                                osb_padding_pixels=osb_padding_pixels,
                            )
                            rendered_image = pil_cleaned_image
                            for attempt_rot, attempt_vert in osb_attempts:
                                try:
                                    rendered_image = render_text_skia(
                                        pil_image=pil_cleaned_image,
                                        text=text,
                                        bbox=bbox,
                                        font_dir=font_dir,
                                        cleaned_mask=cleaned_mask,
                                        bubble_color_bgr=bubble_color_bgr,
                                        config=render_config,
                                        verbose=verbose,
                                        bubble_id=str(i + 1),
                                        rotation_deg=attempt_rot,
                                        vertical_stack=attempt_vert,
                                        text_color_rgb=text_color_rgb,
                                        raise_on_safe_error=False,
                                        text_background_color=text_bg_rgb,
                                        fallback_padding_pixels=osb_padding_pixels,
                                        is_transparent=True,
                                    )
                                    success = True
                                    break
                                except Exception as e:
                                    log_message(
                                        f"OSB render failed at {attempt_rot:.1f} deg "
                                        f"(vertical_stack={attempt_vert}): {e}",
                                        verbose=verbose,
                                    )
                                    rendered_image = pil_cleaned_image
                                    success = False

                            if not success:
                                try:
                                    emergency_config = RenderingConfig(
                                        min_font_size=6,
                                        max_font_size=max(8, min_font),
                                        line_spacing_mult=0.9,
                                        use_ligatures=False,
                                        hyphenate_before_scaling=True,
                                        supersampling_factor=1,
                                    )
                                    rendered_image = render_text_skia(
                                        pil_image=pil_cleaned_image,
                                        text=text,
                                        bbox=bbox,
                                        font_dir=font_dir,
                                        cleaned_mask=cleaned_mask,
                                        bubble_color_bgr=bubble_color_bgr,
                                        config=emergency_config,
                                        verbose=verbose,
                                        bubble_id=str(i + 1),
                                        rotation_deg=0.0,
                                        vertical_stack=False,
                                        text_color_rgb=text_color_rgb,
                                        raise_on_safe_error=False,
                                        text_background_color=text_bg_rgb,
                                        fallback_padding_pixels=0.0,
                                    )
                                    success = True
                                except Exception as e3:
                                    log_message(
                                        f"Emergency render fallback failed: {e3}; drawing text with PIL",
                                        verbose=verbose,
                                    )
                                    rendered_image = pil_cleaned_image.copy()
                                    draw = ImageDraw.Draw(rendered_image)
                                    draw_col = text_color_rgb if text_color_rgb else ((0, 0, 0) if is_dark_text else (255, 255, 255))
                                    draw.text((bbox[0], bbox[1]), text, fill=draw_col)
                                    success = True
                        else:
                            try:
                                rendered_image = render_text_skia(
                                    pil_image=pil_cleaned_image,
                                    text=text,
                                    bbox=bbox,
                                    font_dir=font_dir,
                                    cleaned_mask=cleaned_mask,
                                    bubble_color_bgr=bubble_color_bgr,
                                    config=render_config,
                                    verbose=verbose,
                                    bubble_id=str(i + 1),
                                    rotation_deg=rotation_deg,
                                    vertical_stack=vertical_stack,
                                    text_color_rgb=text_color_rgb,
                                    raise_on_safe_error=True,
                                    is_transparent=bool(bubble.get("is_transparent", False) if isinstance(bubble, dict) else False),
                                    conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                )
                                success = True
                            except ImageProcessingError as e:
                                safe_area_failed = (
                                    "Safe area calculation failed" in str(e)
                                )
                                retry_result = None
                                if safe_area_failed and base_mask is not None:
                                    log_message(
                                        f"Safe area failed for bubble {bbox}, retrying mask with Otsu",
                                        verbose=verbose,
                                        always_print=True,
                                    )
                                    retry_result = retry_cleaning_with_otsu(
                                        original_cv_image,
                                        {
                                            "base_mask": base_mask,
                                            "bbox": bbox,
                                            "is_sam": is_sam_mask,
                                            "is_colored": (
                                                render_info.get("is_colored", False)
                                                if render_info
                                                else False
                                            ),
                                            "text_bbox": (
                                                render_info.get("text_bbox")
                                                if render_info
                                                else None
                                            ),
                                            "text_color_bgr": (
                                                render_info.get("text_color_bgr")
                                                if render_info
                                                else None
                                            ),
                                        },
                                        config.cleaning.thresholding_value,
                                        config.cleaning.roi_shrink_px,
                                        processing_scale,
                                        verbose=verbose,
                                        classify_colored=_inpaints_colored_bubbles(
                                            config
                                        ),
                                    )

                                if (
                                    retry_result
                                    and retry_result.get("mask") is not None
                                ):
                                    cleaned_mask = retry_result["mask"]
                                    bubble_color_bgr = retry_result.get(
                                        "color", bubble_color_bgr
                                    )
                                    base_mask = retry_result.get("base_mask", base_mask)
                                    if render_info is not None:
                                        render_info.update(
                                            {
                                                "mask": cleaned_mask,
                                                "color": bubble_color_bgr,
                                                "base_mask": base_mask,
                                                "is_colored": retry_result.get(
                                                    "is_colored",
                                                    render_info.get(
                                                        "is_colored", False
                                                    ),
                                                ),
                                                "text_bbox": retry_result.get(
                                                    "text_bbox",
                                                    render_info.get("text_bbox"),
                                                ),
                                            }
                                        )
                                        if config.rendering.auto_rotate_text:
                                            rotation_deg = float(
                                                retry_result.get("rotation_deg", rotation_deg) or 0.0
                                            )

                                    try:
                                        rendered_image = render_text_skia(
                                            pil_image=pil_cleaned_image,
                                            text=text,
                                            bbox=bbox,
                                            font_dir=font_dir,
                                            cleaned_mask=cleaned_mask,
                                            bubble_color_bgr=bubble_color_bgr,
                                            config=render_config,
                                            verbose=verbose,
                                            bubble_id=str(i + 1),
                                            rotation_deg=rotation_deg,
                                            vertical_stack=vertical_stack,
                                            raise_on_safe_error=False,
                                            conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                        )
                                        success = True
                                    except (
                                        RenderingError,
                                        FontError,
                                        ImageProcessingError,
                                    ) as e2:
                                        log_message(
                                            f"Text rendering failed after Otsu retry: {e2}",
                                            verbose=verbose,
                                        )
                                        rendered_image = pil_cleaned_image
                                        success = False
                                if not success:
                                    # Final fallback to padded bbox path
                                    fallback_msg = (
                                        f"Safe area calculation failed for {bbox}, using padded bbox fallback"
                                        if safe_area_failed
                                        else f"Rendering retry fallback for {bbox}, using padded bbox method"
                                    )
                                    log_message(
                                        fallback_msg,
                                        verbose=verbose,
                                    )
                                    try:
                                        rendered_image = render_text_skia(
                                            pil_image=pil_cleaned_image,
                                            text=text,
                                            bbox=bbox,
                                            font_dir=font_dir,
                                            cleaned_mask=cleaned_mask,
                                            bubble_color_bgr=bubble_color_bgr,
                                            config=render_config,
                                            verbose=verbose,
                                            bubble_id=str(i + 1),
                                            rotation_deg=rotation_deg,
                                            vertical_stack=vertical_stack,
                                            text_color_rgb=text_color_rgb,
                                            raise_on_safe_error=False,
                                            conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                        )
                                        success = True
                                    except (RenderingError, FontError) as e2:
                                        log_message(
                                            f"Text rendering failed: {e2}",
                                            verbose=verbose,
                                        )
                                        rendered_image = pil_cleaned_image
                                        success = False
                            except (RenderingError, FontError) as e:
                                log_message(
                                    f"Text rendering failed: {e}", verbose=verbose
                                )
                                rendered_image = pil_cleaned_image
                                success = False

                        if not success and cleaned_mask is not None:
                            try:
                                log_message(
                                    f"Bubble render failed with cleaned_mask for {bbox}, retrying with Bbox Fallback (cleaned_mask=None)",
                                    verbose=verbose,
                                    always_print=True,
                                )
                                fallback_config = render_config
                                if render_config.min_font_size > 8:
                                    fallback_config = RenderingConfig(
                                        font_dir=render_config.font_dir,
                                        max_font_size=render_config.max_font_size,
                                        min_font_size=8,
                                        line_spacing_mult=render_config.line_spacing_mult,
                                        use_subpixel_rendering=render_config.use_subpixel_rendering,
                                        font_hinting=render_config.font_hinting,
                                        use_ligatures=render_config.use_ligatures,
                                        hyphenate_before_scaling=True,
                                        hyphen_penalty=render_config.hyphen_penalty,
                                        hyphenation_min_word_length=min(render_config.hyphenation_min_word_length, 4),
                                        badness_exponent=render_config.badness_exponent,
                                        padding_pixels=render_config.padding_pixels,
                                        outline_width=render_config.outline_width,
                                        outline_ratio=render_config.outline_ratio,
                                        supersampling_factor=render_config.supersampling_factor,
                                        detach_trailing_punctuation=render_config.detach_trailing_punctuation,
                                        auto_vertical_text=False,
                                        vertical_line_spacing_mult=render_config.vertical_line_spacing_mult,
                                        auto_rotate_text=render_config.auto_rotate_text,
                                        auto_rotate_confidence_threshold=render_config.auto_rotate_confidence_threshold,
                                        vertical_font_size_mult=render_config.vertical_font_size_mult,
                                    )
                                rendered_image = render_text_skia(
                                    pil_image=pil_cleaned_image,
                                    text=text,
                                    bbox=bbox,
                                    font_dir=font_dir,
                                    cleaned_mask=None,
                                    bubble_color_bgr=bubble_color_bgr,
                                    config=fallback_config,
                                    verbose=verbose,
                                    bubble_id=str(i + 1),
                                    rotation_deg=rotation_deg,
                                    vertical_stack=vertical_stack,
                                    text_color_rgb=text_color_rgb,
                                    raise_on_safe_error=False,
                                    conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                )
                                success = True
                                log_message(
                                    f"Bbox Fallback succeeded for bubble {bbox}",
                                    verbose=verbose,
                                    always_print=True,
                                )
                            except Exception as e_bbox:
                                log_message(
                                    f"Bbox Fallback failed for {bbox}: {e_bbox}",
                                    verbose=verbose,
                                )
                                success = False

                        # Auto Smart Bbox Fallback: If safe area with cleaned_mask resulted in an overly constricted font size
                        if success and cleaned_mask is not None:
                            fs_mask = int(rendered_image.info.get("font_size", 0) or 0)
                            bw = int(round(bbox[2] - bbox[0]))
                            bh = int(round(bbox[3] - bbox[1]))
                            if bw >= 40 and bh >= 40 and fs_mask > 0:
                                should_try_candidate = (
                                    (fs_mask < 36 or fs_mask < (render_config.max_font_size * 0.70))
                                    and len(text.strip()) < 80
                                )
                                if should_try_candidate:
                                    try:
                                        candidate_img = render_text_skia(
                                            pil_image=pil_cleaned_image,
                                            text=text,
                                            bbox=bbox,
                                            font_dir=font_dir,
                                            cleaned_mask=None,
                                            bubble_color_bgr=bubble_color_bgr,
                                            config=render_config,
                                            verbose=verbose,
                                            bubble_id=str(i + 1),
                                            rotation_deg=rotation_deg,
                                            vertical_stack=vertical_stack,
                                            text_color_rgb=text_color_rgb,
                                            raise_on_safe_error=False,
                                            conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                        )
                                        fs_bbox = int(candidate_img.info.get("font_size", 0) or 0)
                                        if fs_bbox >= fs_mask + 2 or (fs_mask > 0 and (fs_bbox / fs_mask) >= 1.15):
                                            log_message(
                                                f"Auto Bbox Fallback: safe area constricted font size ({fs_mask}px -> {fs_bbox}px) for {bbox}",
                                                verbose=verbose,
                                                always_print=True,
                                            )
                                            rendered_image = candidate_img
                                    except Exception as e_c:
                                        log_message(
                                            f"Candidate Bbox render failed for {bbox}: {e_c}",
                                            verbose=verbose,
                                        )

                        if not success:
                            # Emergency render fallback for speech bubbles:
                            # 1. Try with emergency_config (min_font_size=6, line_spacing_mult=0.9, hyphenate=True)
                            try:
                                log_message(
                                    f"Bubble render failed for {bbox}, retrying with emergency minimum font size",
                                    verbose=verbose,
                                )
                                emergency_config = RenderingConfig(
                                    min_font_size=6,
                                    max_font_size=max(8, min_font),
                                    line_spacing_mult=0.9,
                                    use_ligatures=False,
                                    hyphenate_before_scaling=config.rendering.hyphenate_before_scaling,
                                    hyphenation_language=config.translation.output_language,
                                    supersampling_factor=1,
                                    padding_pixels=max(1.0, padding_pixels * 0.5),
                                )
                                rendered_image = render_text_skia(
                                    pil_image=pil_cleaned_image,
                                    text=text,
                                    bbox=bbox,
                                    font_dir=font_dir,
                                    cleaned_mask=None,
                                    bubble_color_bgr=bubble_color_bgr,
                                    config=emergency_config,
                                    verbose=verbose,
                                    bubble_id=str(i + 1),
                                    rotation_deg=0.0,
                                    vertical_stack=False,
                                    text_color_rgb=text_color_rgb,
                                    raise_on_safe_error=False,
                                    fallback_padding_pixels=0.0,
                                    conjoined_neighbor_bboxes=bubble.get("conjoined_neighbor_bboxes") if isinstance(bubble, dict) else None,
                                )
                                success = True
                            except Exception as e_em:
                                log_message(
                                    f"Emergency render fallback failed: {e_em}; drawing text with PIL",
                                    verbose=verbose,
                                )
                                # 2. Last-resort fallback: PIL direct text draw so text is never dropped
                                try:
                                    rendered_image = pil_cleaned_image.copy()
                                    draw = ImageDraw.Draw(rendered_image)
                                    is_dark_bubble = (
                                        (0.299 * bubble_color_bgr[2] + 0.587 * bubble_color_bgr[1] + 0.114 * bubble_color_bgr[0]) < 128
                                        if bubble_color_bgr else False
                                    )
                                    draw_col = text_color_rgb if text_color_rgb else ((255, 255, 255) if is_dark_bubble else (0, 0, 0))
                                    draw.text((bbox[0], bbox[1]), text, fill=draw_col)
                                    success = True
                                except Exception as e_pil:
                                    log_message(f"PIL fallback failed for {bbox}: {e_pil}", always_print=True)

                        if success:
                            pil_cleaned_image = rendered_image
                            final_image_to_save = pil_cleaned_image
                            rendered_bubble_bboxes.append(tuple(bbox))
                        else:
                            log_message(
                                f"Failed to render bubble {bbox}", verbose=verbose
                            )
                else:
                    log_message(
                        f"Warning: Bubble/translation count mismatch "
                        f"({len(sorted_bubble_data)}/{len(translated_texts)})",
                        always_print=True,
                    )
                pil_cleaned_image = paint_pending_osb_fills(
                    pil_cleaned_image, outside_text_data
                )
                pil_cleaned_image = paint_pending_osb_fills(
                    pil_cleaned_image, sorted_bubble_data
                )
                final_image_to_save = pil_cleaned_image

    # Final Image Upscaling (optional)
    if config.output.upscale_final_image:
        log_message("Upscaling final image...", verbose=verbose, always_print=True)
        final_image_to_save = upscale_image(
            final_image_to_save,
            config.output.image_upscale_factor,
            model_type=config.output.image_upscale_model,
            verbose=verbose,
        )

    # Save Output
    if output_path:
        is_manual_template_phase = (
            getattr(config.translation, "manual_json_translation", False)
            and not getattr(config.translation, "manual_translation_text", None)
            and not _manual_txt_done
        )
        if is_manual_template_phase:
            log_message(
                f"[Manual TXT] Bỏ qua lưu ảnh {image_path.name} trong giai đoạn trích xuất bản dịch mẫu.",
                verbose=verbose,
            )
            return final_image_to_save

        if final_image_to_save.mode != target_mode:
            log_message(f"Converting final image to {target_mode}", verbose=verbose)
            final_image_to_save = final_image_to_save.convert(target_mode)

        try:
            save_image_with_compression(
                final_image_to_save,
                output_path,
                jpeg_quality=config.output.jpeg_quality,
                png_compression=config.output.png_compression,
                verbose=verbose,
            )
        except ImageProcessingError as e:
            log_message(f"Failed to save image: {e}", always_print=True)
            raise

    end_time = time.time()
    processing_time = end_time - start_time
    log_message(f"Processing completed in {processing_time:.2f}s", always_print=True)

    return final_image_to_save


def _resolve_output_path(
    img_path: Path,
    input_dir: Path,
    output_dir: Path,
    config: MangaTranslatorConfig,
    preserve_structure: bool,
) -> Tuple[Path, str, str]:
    """Compute output path, display name, and error key for a single image."""
    if preserve_structure:
        relative_path = img_path.relative_to(input_dir)
        output_subdir = output_dir / relative_path.parent
        os.makedirs(output_subdir, exist_ok=True)
        output_filename = f"{relative_path.stem}_translated"
        display_path = str(relative_path)
        error_key = str(relative_path)
    else:
        output_subdir = output_dir
        output_filename = f"{img_path.stem}_translated"
        display_path = img_path.name
        error_key = img_path.name

    original_ext = img_path.suffix.lower()
    desired_format = config.output.output_format
    if desired_format == "jpeg":
        output_ext = ".jpg"
    elif desired_format == "png":
        output_ext = ".png"
    elif desired_format == "auto":
        output_ext = original_ext
    else:
        output_ext = original_ext
        log_message(
            f"Warning: Invalid output_format '{desired_format}' in config. "
            f"Using original extension '{original_ext}'.",
            always_print=True,
        )

    return output_subdir / f"{output_filename}{output_ext}", display_path, error_key


def _should_run_failed_retry(
    config: MangaTranslatorConfig,
    failed_jobs: List[Dict[str, Any]],
    cancellation_manager: Optional["CancellationManager"] = None,
    results: Optional[Dict[str, Any]] = None,
) -> bool:
    if not getattr(config, "retry_failed_once", False):
        return False
    errors_map = results.get("errors", {}) if results else {}
    actual_failures = []
    for j in failed_jobs:
        err_msg = j.get("error_msg") or errors_map.get(j.get("error_key"), "")
        if "[Manual TXT]" not in str(err_msg):
            actual_failures.append(j)
    if not actual_failures:
        return False
    if cancellation_manager is not None and cancellation_manager.is_cancelled():
        return False
    return True


def _retry_failed_batch_images(
    failed_jobs: List[Dict[str, Any]],
    results: Dict[str, Any],
    config: MangaTranslatorConfig,
    input_dir: Path,
    output_dir: Path,
    preserve_structure: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancellation_manager: Optional["CancellationManager"] = None,
    source_path_map: Optional[Dict[str, str]] = None,
) -> None:
    """Retry failed batch images once. Mutates *results* in place."""
    errors_map = results.get("errors", {}) if results else {}
    actual_failures = []
    for j in failed_jobs:
        err_msg = j.get("error_msg") or errors_map.get(j.get("error_key"), "")
        if "[Manual TXT]" not in str(err_msg):
            actual_failures.append(j)
    failed_jobs = actual_failures
    if not failed_jobs:
        results.setdefault("retry_attempted_count", 0)
        results.setdefault("retry_success_count", 0)
        results.setdefault("retry_failed_count", 0)
        return

    if cancellation_manager is not None and cancellation_manager.is_cancelled():
        results.setdefault("retry_attempted_count", 0)
        results.setdefault("retry_success_count", 0)
        results.setdefault("retry_failed_count", 0)
        return

    total = len(failed_jobs)
    attempted = 0
    retry_success = 0
    retry_failed = 0

    log_message(
        f"Retrying {total} failed image(s) once...",
        always_print=True,
    )

    for i, job in enumerate(failed_jobs):
        if cancellation_manager is not None and cancellation_manager.is_cancelled():
            log_message(
                "Batch retry cancelled by user; remaining retries skipped.",
                always_print=True,
            )
            break

        error_key = job["error_key"]
        img_path = Path(job["img_path"])
        source_path = job.get("source_path")
        if source_path is None:
            source_path = resolve_source_path(img_path, source_path_map)

        output_path, display_path, _ = _resolve_output_path(
            img_path, input_dir, output_dir, config, preserve_structure
        )

        attempted += 1
        try:
            if progress_callback:
                # Keep retries in the high progress band so UI still looks near-complete.
                frac = 0.95 + 0.05 * (i / max(total, 1))
                progress_callback(
                    frac,
                    f"Retrying failed image {i + 1}/{total}: {display_path}",
                )

            log_message(
                f"Retrying {i + 1}/{total}: {display_path}",
                always_print=True,
            )

            if cancellation_manager is not None and cancellation_manager.is_cancelled():
                attempted -= 1
                break
            translate_and_render(
                img_path,
                config,
                output_path,
                cancellation_manager=cancellation_manager,
            )
            results["success_count"] = int(results.get("success_count", 0)) + 1
            results["error_count"] = max(0, int(results.get("error_count", 0)) - 1)
            errors = results.setdefault("errors", {})
            errors.pop(error_key, None)
            failed_paths = list(results.get("failed_image_paths") or [])
            before_len = len(failed_paths)
            failed_paths = [p for p in failed_paths if p != source_path]
            if len(failed_paths) == before_len:
                log_message(
                    f"Retry success path cleanup: source_path not in "
                    f"failed_image_paths ({source_path!r})",
                    always_print=True,
                )
            results["failed_image_paths"] = failed_paths
            retry_success += 1
            log_message(
                f"Retry succeeded: {display_path}",
                always_print=True,
            )
        except CancellationError:
            attempted -= 1
            log_message(
                f"Batch retry cancelled during {display_path}; "
                "remaining retries skipped.",
                always_print=True,
            )
            break
        except Exception as e:
            results.setdefault("errors", {})[error_key] = str(e)
            retry_failed += 1
            log_message(
                f"Retry failed for {display_path}: {e}",
                always_print=True,
            )

    results["retry_attempted_count"] = attempted
    results["retry_success_count"] = retry_success
    results["retry_failed_count"] = retry_failed

    if progress_callback and attempted > 0:
        try:
            progress_callback(
                0.99,
                f"Retry complete: {retry_success} recovered, {retry_failed} still failed",
            )
        except CancellationError:
            log_message(
                "Batch retry progress callback cancelled after stats flush.",
                always_print=True,
            )


async def _batch_translate_parallel(
    image_files: List[Path],
    input_dir: Path,
    config: MangaTranslatorConfig,
    output_dir: Path,
    preserve_structure: bool,
    progress_callback: Optional[Callable[[float, str], None]],
    cancellation_manager: Optional["CancellationManager"],
    source_path_map: Optional[Dict[str, str]] = None,
    batch_manual_translations: Optional[Dict[str, str]] = None,
    on_template_ready: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """Process images in parallel using a semaphore to maintain target concurrency.

    The first image is processed sequentially to warm up all ML models (triggering
    lazy loading and YOLO layer fusing on the main thread). Remaining images are
    then processed in parallel with models already initialized.
    """
    total_images = len(image_files)
    n_workers = config.parallel_requests
    results = {
        "success_count": 0,
        "error_count": 0,
        "errors": {},
        "failed_image_paths": [],
        "_failed_jobs": [],
    }
    previous_context_cache = OrderedDict()
    previous_context_cache_lock = threading.Lock()
    ocr_text_history: Dict[Path, List[str]] = {}
    ocr_text_history_lock = threading.Lock()
    ocr_text_ready_events = [threading.Event() for _ in image_files]
    requested_text_context_count = int(
        getattr(config.translation, "previous_context_text_count", 0) or 0
    )

    log_message(
        f"Starting parallel batch processing: {total_images} images, "
        f"{n_workers} parallel workers",
        always_print=True,
    )

    if getattr(config, "batch_parallel_within_pages", False):
        request_coordinator = BatchRequestCoordinator(
            n_workers, cancellation_manager=cancellation_manager
        )
        config.request_coordinator = request_coordinator
        config.translation.request_coordinator = request_coordinator
        log_message(
            "Intra-page parallel requests enabled",
            always_print=True,
        )
    else:
        config.request_coordinator = None
        config.translation.request_coordinator = None

    # -- Phase 1: process the first image sequentially to warm up models --
    first_img = image_files[0]
    first_output, first_display, first_key = _resolve_output_path(
        first_img, input_dir, output_dir, config, preserve_structure
    )
    log_message(
        f"Processing 1/{total_images}: {first_display} (warming up models)",
        always_print=True,
    )
    try:
        if cancellation_manager and cancellation_manager.is_cancelled():
            raise CancellationError("Batch process cancelled by user.")
        first_previous_context_images = _build_previous_context_images(
            image_files,
            0,
            config,
            previous_context_cache,
            previous_context_cache_lock,
        )
        first_previous_context_texts = _build_previous_context_texts(
            image_files,
            0,
            config,
            ocr_text_history,
            ocr_text_history_lock,
        )
        first_ocr_texts: List[str] = []
        first_img_config = config
        if batch_manual_translations and first_img.name in batch_manual_translations:
            import copy
            first_img_config = copy.copy(config)
            first_img_config.translation = copy.copy(config.translation)
            first_img_config.translation.manual_translation_text = batch_manual_translations[first_img.name]

        translate_and_render(
            first_img,
            first_img_config,
            first_output,
            cancellation_manager=cancellation_manager,
            previous_context_images=first_previous_context_images,
            previous_context_texts=first_previous_context_texts,
            ocr_texts_out=first_ocr_texts,
        )
        if first_ocr_texts:
            with ocr_text_history_lock:
                ocr_text_history[first_img] = first_ocr_texts
        results["success_count"] += 1
    except CancellationError:
        raise
    except Exception as e:
        if "--- CONTENT START ---" in str(e):
            if on_template_ready:
                m_str = re.search(r"--- CONTENT START ---\n(.*?)\n--- CONTENT END ---", str(e), re.DOTALL)
                if m_str:
                    on_template_ready(first_img.name, m_str.group(1).strip())
        else:
            log_message(f"Error processing {first_display}: {str(e)}", always_print=True)
        source_path = resolve_source_path(first_img, source_path_map)
        results["error_count"] += 1
        results["errors"][first_key] = str(e)
        results["failed_image_paths"].append(source_path)
        results["_failed_jobs"].append(
            {
                "error_key": first_key,
                "img_path": first_img,
                "source_path": source_path,
                "error_msg": str(e),
            }
        )
    finally:
        ocr_text_ready_events[0].set()

    completed_count = 1
    if progress_callback:
        has_errors = results["error_count"] > 0
        suffix = " (with errors)" if has_errors else ""
        progress_callback(
            1 / total_images, f"Completed 1/{total_images} images{suffix}"
        )

    # -- Phase 2: process remaining images in parallel --
    remaining = image_files[1:]
    if not remaining:
        return results

    if cancellation_manager and cancellation_manager.is_cancelled():
        raise CancellationError("Batch process cancelled by user.")

    sem = asyncio.Semaphore(n_workers)
    results_lock = threading.Lock()
    cancelled = False

    def _wait_for_required_previous_ocr(index: int) -> None:
        if requested_text_context_count <= 0:
            return
        start_index = max(0, index - requested_text_context_count)
        for previous_index in range(start_index, index):
            if cancellation_manager and cancellation_manager.is_cancelled():
                raise CancellationError("Batch process cancelled by user.")
            while not ocr_text_ready_events[previous_index].wait(timeout=0.2):
                if cancellation_manager and cancellation_manager.is_cancelled():
                    raise CancellationError("Batch process cancelled by user.")
            if cancellation_manager and cancellation_manager.is_cancelled():
                raise CancellationError("Batch process cancelled by user.")

    def _process_single(img_path: Path, index: int) -> Tuple[str, str]:
        """Run translate_and_render for a single image. Returns (display_path, error_key)."""
        output_path, display_path, error_key = _resolve_output_path(
            img_path, input_dir, output_dir, config, preserve_structure
        )
        log_message(
            f"Processing {index + 1}/{total_images}: {display_path}",
            always_print=True,
        )
        previous_context_images = _build_previous_context_images(
            image_files,
            index,
            config,
            previous_context_cache,
            previous_context_cache_lock,
        )

        def previous_context_texts_provider() -> List[List[str]]:
            _wait_for_required_previous_ocr(index)
            return _build_previous_context_texts(
                image_files,
                index,
                config,
                ocr_text_history,
                ocr_text_history_lock,
            )

        captured_ocr_texts: List[str] = []
        single_img_config = config
        if batch_manual_translations and img_path.name in batch_manual_translations:
            import copy
            single_img_config = copy.copy(config)
            single_img_config.translation = copy.copy(config.translation)
            single_img_config.translation.manual_translation_text = batch_manual_translations[img_path.name]

        translate_and_render(
            img_path,
            single_img_config,
            output_path,
            cancellation_manager=cancellation_manager,
            previous_context_images=previous_context_images,
            previous_context_texts_provider=previous_context_texts_provider,
            ocr_texts_out=captured_ocr_texts,
        )
        if captured_ocr_texts:
            with ocr_text_history_lock:
                ocr_text_history[img_path] = captured_ocr_texts
        return display_path, error_key

    async def _worker(img_path: Path, index: int, executor: ThreadPoolExecutor):
        nonlocal completed_count, cancelled
        try:
            if cancelled or (
                cancellation_manager and cancellation_manager.is_cancelled()
            ):
                cancelled = True
                return

            async with sem:
                if cancelled or (
                    cancellation_manager and cancellation_manager.is_cancelled()
                ):
                    cancelled = True
                    return

                loop = asyncio.get_event_loop()
                try:
                    await loop.run_in_executor(
                        executor, _process_single, img_path, index
                    )
                    with results_lock:
                        results["success_count"] += 1
                        completed_count += 1
                        count = completed_count
                except CancellationError:
                    cancelled = True
                    raise
                except Exception as e:
                    if "--- CONTENT START ---" in str(e):
                        if on_template_ready:
                            m_str = re.search(r"--- CONTENT START ---\n(.*?)\n--- CONTENT END ---", str(e), re.DOTALL)
                            if m_str:
                                on_template_ready(img_path.name, m_str.group(1).strip())
                    else:
                        _, display_path, error_key = _resolve_output_path(
                            img_path, input_dir, output_dir, config, preserve_structure
                        )
                        log_message(
                            f"Error processing {display_path}: {str(e)}",
                            always_print=True,
                        )
                    source_path = resolve_source_path(img_path, source_path_map)
                    with results_lock:
                        results["error_count"] += 1
                        results["errors"][error_key] = str(e)
                        results["failed_image_paths"].append(source_path)
                        results["_failed_jobs"].append(
                            {
                                "error_key": error_key,
                                "img_path": img_path,
                                "source_path": source_path,
                                "error_msg": str(e),
                            }
                        )
                        completed_count += 1
                        count = completed_count

                if progress_callback:
                    progress = count / total_images
                    has_errors = results["error_count"] > 0
                    suffix = " (with errors)" if has_errors else ""
                    progress_callback(
                        progress, f"Completed {count}/{total_images} images{suffix}"
                    )
        except CancellationError:
            cancelled = True
            raise
        finally:
            ocr_text_ready_events[index].set()

            if cancelled:
                for event in ocr_text_ready_events:
                    event.set()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        tasks = [_worker(img, i, executor) for i, img in enumerate(remaining, start=1)]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)

    for exc in gathered:
        if isinstance(exc, CancellationError):
            raise exc

    return results


def _check_glossary_path(path: Path) -> None:
    """Fail the batch once up front instead of on every page."""
    if path.is_dir():
        raise ValidationError(f"Glossary file '{path}' is a folder, not a file.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
        load_terms(path)
    except (OSError, UnicodeDecodeError) as e:
        raise ValidationError(f"Cannot use glossary file '{path}': {e}") from e


def batch_translate_images(
    input_dir: Union[str, Path],
    config: MangaTranslatorConfig,
    output_dir: Optional[Union[str, Path]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    preserve_structure: bool = False,
    cancellation_manager: Optional["CancellationManager"] = None,
    source_path_map: Optional[Dict[str, str]] = None,
    batch_manual_translations: Optional[Dict[str, str]] = None,
    on_template_ready: Optional[Callable[[str, str], None]] = None,
    glossary_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process all images in a directory using a configuration object.

    Args:
        input_dir (str or Path): Directory containing images to process
        config (MangaTranslatorConfig): Configuration object containing all settings.
        output_dir (str or Path, optional): Directory to save translated images.
                                            If None, uses input_dir / "output_translated".
        progress_callback (callable, optional): Function to call with progress updates (0.0-1.0, message).
        preserve_structure (bool): If True, recursively process subdirectories and preserve folder structure
                                   in the output. If False, only processes files in the root directory.
        source_path_map: Optional mapping from processing paths to original source paths
            (used when UI/CLI copies inputs into a temp directory).

    Returns:
        dict: Processing results with keys:
            - "success_count": Number of successfully processed images
            - "error_count": Number of images that failed to process
            - "errors": Dictionary mapping filenames to error messages
            - "failed_image_paths": Absolute source paths of failed images
            - "failed_paths_file": Path to failed_paths.txt when written
    """
    empty_results = {
        "success_count": 0,
        "error_count": 0,
        "errors": {},
        "failed_image_paths": [],
    }

    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        log_message(f"Input path '{input_dir}' is not a directory", always_print=True)
        return empty_results

    if output_dir:
        output_dir = Path(output_dir)
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = Path("./output") / timestamp

    os.makedirs(output_dir, exist_ok=True)

    # Trigger non-blocking background check for remote Colab inpainting servers during initial batch steps
    if (
        config.outside_text.enabled
        and getattr(config.outside_text, "flux_backend", None) == "remote_colab"
        and getattr(config.outside_text, "colab_server_url", None)
    ):
        try:
            from core.image.remote_client import RemoteClientManager
            RemoteClientManager.trigger_background_preflight(
                config.outside_text.colab_server_url,
                coordinator=getattr(config, "request_coordinator", None),
                config=config,
            )
        except Exception:
            pass

    image_extensions = [".jpg", ".jpeg", ".png", ".webp"]

    if preserve_structure:
        image_files = []
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in image_extensions:
                    image_files.append(file_path)
    else:
        image_files = [
            f
            for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

    def _batch_sort_key(path: Path):
        try:
            sort_path = (
                path.relative_to(input_dir) if preserve_structure else Path(path.name)
            )
        except ValueError:
            sort_path = path
        return _natural_path_sort_key(sort_path)

    image_files.sort(key=_batch_sort_key)
    if batch_manual_translations:
        order_map = {name: idx for idx, name in enumerate(batch_manual_translations.keys())}
        image_files.sort(key=lambda p: (0 if p.name in order_map else 1, order_map.get(p.name, 999999), _batch_sort_key(p)))

    if not image_files:
        log_message(f"No image files found in '{input_dir}'", always_print=True)
        return empty_results

    glossary_path = None
    translation_cfg = config.translation
    if translation_cfg.terminology_memory:
        from dataclasses import replace as _dc_replace

        glossary_path = translation_cfg.terminology_memory_path
        if not glossary_path:
            glossary_path = str(
                default_glossary_path(glossary_name or image_files[0].stem)
            )
            config = _dc_replace(
                config,
                translation=_dc_replace(
                    translation_cfg, terminology_memory_path=glossary_path
                ),
            )
        _check_glossary_path(Path(glossary_path))
        log_message(f"Terminology memory: {glossary_path}", always_print=True)

    total_images = len(image_files)
    start_batch_time = time.time()

    if progress_callback:
        progress_callback(0.0, f"Starting batch processing of {total_images} images...")

    if config.parallel_requests > 1:
        results = asyncio.run(
            _batch_translate_parallel(
                image_files=image_files,
                input_dir=input_dir,
                config=config,
                output_dir=output_dir,
                preserve_structure=preserve_structure,
                progress_callback=progress_callback,
                cancellation_manager=cancellation_manager,
                source_path_map=source_path_map,
                batch_manual_translations=batch_manual_translations,
                on_template_ready=on_template_ready,
            )
        )
        failed_jobs = results.pop("_failed_jobs", [])
    else:
        results = {
            "success_count": 0,
            "error_count": 0,
            "errors": {},
            "failed_image_paths": [],
        }
        failed_jobs: List[Dict[str, Any]] = []
        previous_context_cache = OrderedDict()
        previous_context_cache_lock = threading.Lock()
        ocr_text_history: Dict[Path, List[str]] = {}
        ocr_text_history_lock = threading.Lock()
        log_message(
            f"Starting batch processing: {total_images} images", always_print=True
        )

        for i, img_path in enumerate(image_files):
            try:
                output_path, display_path, error_key = _resolve_output_path(
                    img_path, input_dir, output_dir, config, preserve_structure
                )

                if cancellation_manager and cancellation_manager.is_cancelled():
                    raise CancellationError("Batch process cancelled by user.")

                if progress_callback:
                    current_progress = i / total_images
                    progress_callback(
                        current_progress,
                        f"Processing image {i + 1}/{total_images}: {display_path}",
                    )

                log_message(
                    f"Processing {i + 1}/{total_images}: {display_path}",
                    always_print=True,
                )

                previous_context_images = _build_previous_context_images(
                    image_files,
                    i,
                    config,
                    previous_context_cache,
                    previous_context_cache_lock,
                )
                previous_context_texts = _build_previous_context_texts(
                    image_files,
                    i,
                    config,
                    ocr_text_history,
                    ocr_text_history_lock,
                )
                captured_ocr_texts: List[str] = []
                seq_img_config = config
                if batch_manual_translations and img_path.name in batch_manual_translations:
                    import copy
                    seq_img_config = copy.copy(config)
                    seq_img_config.translation = copy.copy(config.translation)
                    seq_img_config.translation.manual_translation_text = batch_manual_translations[img_path.name]

                translate_and_render(
                    img_path,
                    seq_img_config,
                    output_path,
                    cancellation_manager=cancellation_manager,
                    previous_context_images=previous_context_images,
                    previous_context_texts=previous_context_texts,
                    ocr_texts_out=captured_ocr_texts,
                )
                if captured_ocr_texts:
                    with ocr_text_history_lock:
                        ocr_text_history[img_path] = captured_ocr_texts

                results["success_count"] += 1

                if progress_callback:
                    completed_progress = (i + 1) / total_images
                    progress_callback(
                        completed_progress,
                        f"Completed {i + 1}/{total_images} images",
                    )

            except CancellationError:
                log_message(
                    f"Batch cancelled during processing of {display_path}",
                    verbose=config.verbose,
                )
                raise
            except Exception as e:
                if "--- CONTENT START ---" in str(e):
                    if on_template_ready:
                        m_str = re.search(r"--- CONTENT START ---\n(.*?)\n--- CONTENT END ---", str(e), re.DOTALL)
                        if m_str:
                            on_template_ready(img_path.name, m_str.group(1).strip())
                else:
                    log_message(
                        f"Error processing {display_path}: {str(e)}", always_print=True
                    )
                source_path = resolve_source_path(img_path, source_path_map)
                results["error_count"] += 1
                results["errors"][error_key] = str(e)
                results["failed_image_paths"].append(source_path)
                failed_jobs.append(
                    {
                        "error_key": error_key,
                        "img_path": img_path,
                        "source_path": source_path,
                        "error_msg": str(e),
                    }
                )

                if progress_callback:
                    completed_progress = (i + 1) / total_images
                    progress_callback(
                        completed_progress,
                        f"Completed {i + 1}/{total_images} images (with errors)",
                    )

    if _should_run_failed_retry(config, failed_jobs, cancellation_manager, results=results):
        _retry_failed_batch_images(
            failed_jobs=failed_jobs,
            results=results,
            config=config,
            input_dir=input_dir,
            output_dir=output_dir,
            preserve_structure=preserve_structure,
            progress_callback=progress_callback,
            cancellation_manager=cancellation_manager,
            source_path_map=source_path_map,
        )

    if progress_callback:
        progress_callback(1.0, "Processing complete")

    end_batch_time = time.time()
    total_batch_time = end_batch_time - start_batch_time
    seconds_per_image = total_batch_time / total_images if total_images > 0 else 0

    manual_mode_l1 = (
        getattr(config.translation, "manual_json_translation", False)
        and not getattr(config.translation, "manual_translation_text", "").strip()
    )
    if manual_mode_l1:
        log_message(
            f"[Manual TXT] Đã sinh thành công bản dịch mẫu cho {total_images} ảnh vào TextBox trong {total_batch_time:.2f}s.",
            always_print=True,
        )
    else:
        log_message(
            f"Batch complete: {results['success_count']}/{total_images} images in "
            f"{total_batch_time:.2f}s ({seconds_per_image:.2f}s/image)",
            always_print=True,
        )
    if results.get("retry_attempted_count"):
        log_message(
            f"Retry pass: {results.get('retry_success_count', 0)} recovered, "
            f"{results.get('retry_failed_count', 0)} still failed "
            f"(of {results['retry_attempted_count']} attempted)",
            always_print=True,
        )
    if results["error_count"] > 0:
        log_message(f"Failed: {results['error_count']} images", always_print=True)
        for filename, error_msg in results["errors"].items():
            log_message(f"  - {filename}: {error_msg}", always_print=True)

    if glossary_path:
        results["glossary_path"] = glossary_path

    # failed_paths = results.get("failed_image_paths") or []
    # if failed_paths:
    #     failed_file = write_failed_paths(output_dir, failed_paths)
    #     if failed_file:
    #         results["failed_paths_file"] = str(failed_file)
    #         log_message(
    #             f"Failed image paths saved to: {failed_file}",
    #             always_print=True,
    #         )

    return results
