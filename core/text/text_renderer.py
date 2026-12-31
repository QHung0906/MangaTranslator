import math
import unicodedata
from typing import Optional, Tuple

import cv2
import numpy as np
import skia
from PIL import Image

from core.config import RenderingConfig
from core.image.image_utils import (
    calculate_centroid_expansion_box,
    padded_safe_area_mask,
    unrotate_mask,
)
from core.text.drawing_engine import (
    draw_layout,
    load_font_resources,
    pil_to_skia_surface,
    resolve_outline_width,
    skia_surface_to_pil,
)
from core.text.font_manager import (
    find_font_variants,
    get_font_features,
    sanitize_text_for_font,
)
from core.text.layout_engine import find_optimal_layout
from core.text.text_processing import (
    is_cjk_character,
    is_rtl_script,
    parse_styled_segments,
)
from utils.exceptions import FontError, ImageProcessingError, RenderingError
from utils.logging import log_message

GRAYSCALE_MIDPOINT = 128  # Threshold for determining text color
FALLBACK_PADDING_RATIO = 0.08  # 8% padding ratio when safe area calculation fails
AUTO_VERTICAL_MIN_ASPECT_RATIO = 1.6
AUTO_VERTICAL_MAX_CHARS = 12
AUTO_VERTICAL_MAX_WORDS = 1
AUTO_VERTICAL_MAX_HORIZONTAL_FILL = 0.45
AUTO_VERTICAL_MIN_FILL_GAIN = 0.20
OSB_TILT_SUPERSAMPLE_MARGIN = 8


ELLIPSIS_DOT_COUNTS = {".": 1, "…": 3, "‥": 2}


def _plain_text_for_layout_policy(text: str) -> str:
    return "".join(segment_text for segment_text, _ in parse_styled_segments(text))


def _is_pure_ellipsis_text(plain_text: str) -> bool:
    stripped = "".join(ch for ch in plain_text if not ch.isspace())
    if not stripped:
        return False
    total_dots = 0
    for ch in stripped:
        dots = ELLIPSIS_DOT_COUNTS.get(ch)
        if dots is None:
            return False
        total_dots += dots
    return total_dots >= 2


def _is_cjk_vertical_text(plain_text: str) -> bool:
    cjk_letters = 0
    total_letters = 0
    for ch in plain_text:
        if unicodedata.category(ch).startswith("L"):
            total_letters += 1
            if is_cjk_character(ch):
                cjk_letters += 1
    return total_letters > 0 and cjk_letters * 2 > total_letters


def _should_try_auto_vertical_text(
    text: str,
    max_render_width: float,
    max_render_height: float,
    *,
    is_outside_text: bool = False,
    is_fallback: bool = False,
) -> bool:
    if max_render_width <= 0 or max_render_height <= 0:
        return False
    if max_render_height / max_render_width < AUTO_VERTICAL_MIN_ASPECT_RATIO:
        return False

    plain_text = _plain_text_for_layout_policy(text).strip()
    if not plain_text or is_rtl_script(plain_text):
        return False

    if "-" in plain_text:
        return False

    non_space_chars = sum(1 for ch in plain_text if not ch.isspace())
    word_count = len(plain_text.split())
    if (
        non_space_chars > AUTO_VERTICAL_MAX_CHARS
        or word_count > AUTO_VERTICAL_MAX_WORDS
    ):
        return False

    if is_outside_text or is_fallback:
        return True

    return _is_cjk_vertical_text(plain_text) or _is_pure_ellipsis_text(plain_text)


def _auto_vertical_layout_is_better(
    horizontal_layout: dict,
    vertical_layout: dict,
    max_render_height: float,
    *,
    prefer_vertical_at_equal_size: bool = False,
) -> bool:
    if max_render_height <= 0:
        return False

    horizontal_block_height = horizontal_layout.get("block_height") or 0.0
    vertical_block_height = vertical_layout.get("block_height") or 0.0
    if horizontal_block_height <= 0 or vertical_block_height <= 0:
        return False

    if vertical_layout["font_size"] < horizontal_layout["font_size"]:
        return False

    if prefer_vertical_at_equal_size:
        return len(vertical_layout.get("lines") or []) >= 2

    horizontal_fill = horizontal_block_height / max_render_height
    vertical_fill = vertical_block_height / max_render_height
    return (
        horizontal_fill <= AUTO_VERTICAL_MAX_HORIZONTAL_FILL
        and vertical_fill >= horizontal_fill + AUTO_VERTICAL_MIN_FILL_GAIN
    )
def _is_complex_or_occluded_mask(mask: Optional[np.ndarray], bbox: Tuple[int, int, int, int]) -> bool:
    """Check if the mask has internal holes, hair occlusions, or is non-convex."""
    if mask is None:
        return False
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = mask.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False

    submask = mask[y1:y2, x1:x2]
    if submask.ndim == 3:
        submask = submask[:, :, 0]

    bin_sub = (submask > 0).astype(np.uint8) * 255
    total_px = bin_sub.size
    white_px = int(np.count_nonzero(bin_sub))
    if white_px == 0:
        return False

    # If it's a solid rectangle (e.g. RT-DETR default mask) -> simple!
    if white_px / total_px > 0.95:
        return False

    # Check for internal holes using contour hierarchy
    cnts, hier = cv2.findContours(bin_sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False

    if hier is not None and len(hier) > 0:
        for entry in hier[0]:
            if entry[2] != -1:  # has internal hole
                return True

    # Check solidity of the largest contour
    largest_cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(largest_cnt)
    hull = cv2.convexHull(largest_cnt)
    hull_area = cv2.contourArea(hull)
    if hull_area > 0:
        solidity = area / hull_area
        if solidity < 0.82:
            return True

    # Check if shape is tapered/diamond (fill ratio of bbox is significantly low)
    # A pure rhombus has theoretical area = 0.50 * bbox_area; realistic manga diamonds
    # with rounded corners or borders have fill ratio between 0.50 and 0.68.
    bbox_area = float((x2 - x1) * (y2 - y1))
    if bbox_area > 0 and (white_px / bbox_area) < 0.68:
        return True

    return False


def render_text_skia(
    pil_image: Image.Image,
    text: str,
    bbox: Tuple[int, int, int, int],
    font_dir: str,
    cleaned_mask: Optional[np.ndarray] = None,
    bubble_color_bgr: Optional[Tuple[int, int, int]] = (255, 255, 255),
    config: Optional[RenderingConfig] = None,
    raise_on_safe_error: bool = False,
    verbose: bool = False,
    bubble_id: Optional[str] = None,
    rotation_deg: float = 0.0,
    vertical_stack: bool = False,
    text_color_rgb: Optional[Tuple[int, int, int]] = None,
    text_background_color: Optional[Tuple[int, int, int]] = None,
    layout_only: bool = False,
    fallback_padding_pixels: Optional[float] = None,
    is_transparent: bool = False,
    conjoined_neighbor_bboxes: Optional[list] = None,
) -> Image.Image:
    """
    Fits and renders text within a bounding box using Skia and HarfBuzz.

    This is the high-level orchestrator that coordinates:
    1. Font loading (font_manager)
    2. Safe area calculation (image_utils)
    3. Layout optimization (layout_engine)
    4. Text rendering (drawing_engine)

    Uses the 5-step Distance Transform Insetting Method for safe area calculation:
    1. Establish Safe Zone: Create safe_area_mask using cv2.distanceTransform()
    2. Find Unbiased Anchor: Calculate centroid of the safe_area_mask
    3. Measure Available Space: Ray cast from centroid to find distances to edges
    4. Calculate Symmetrical Dimensions: Use min distances for width/height
    5. Construct Final Box: Create centered rectangle within safe zone

    This ensures text is perfectly centered and never touches bubble boundaries.

    Args:
        pil_image: PIL Image object to draw onto.
        text: Text to render.
        bbox: Bounding box coordinates (x1, y1, x2, y2).
        font_dir: Directory containing font files.
        cleaned_mask: Binary mask of the cleaned bubble (0/255). Used for safe area calculation.
        bubble_color_bgr: Background color of the bubble (BGR tuple). Used to determine text color.
        config: RenderingConfig object containing all rendering parameters. If None, uses defaults.
        fallback_padding_pixels: Pixel inset for the no-mask padded-bbox fallback; None keeps the ratio-based fallback.
        verbose: Whether to print detailed logs.

    Returns:
        Modified PIL Image object with rendered text.

    Raises:
        RenderingError: If rendering fails due to invalid inputs, font issues, or layout problems
        FontError: If font loading fails
    """
    x1, y1, x2, y2 = bbox
    bubble_width = x2 - x1
    bubble_height = y2 - y1

    if bubble_width <= 0 or bubble_height <= 0:
        log_message(f"Invalid bbox dimensions: {bbox}", always_print=True)
        raise RenderingError(f"Invalid bounding box dimensions: {bbox}")

    clean_text = " ".join(text.split())
    if not clean_text:
        return pil_image

    layout_text = clean_text

    # Initialize config with defaults if not provided
    if config is None:
        config = RenderingConfig()

    layout_box_top_left = None
    safe_area_mask = None
    safe_area_result = None
    safe_area_fallback_logged = False
    mask_for_layout = cleaned_mask

    # Adaptive Layout Strategy:
    # 1. Complex/occluded bubbles (hair/collars/irregular) or transparent text use centroid expansion + hole healing.
    # 2. Simple solid convex bubbles use standard symmetric padded bbox to guarantee natural, centered, full text.
    should_run_centroid_expansion = (
        cleaned_mask is not None
        and (is_transparent or _is_complex_or_occluded_mask(cleaned_mask, bbox))
    )

    if should_run_centroid_expansion:
        try:
            if rotation_deg and abs(rotation_deg) > 0.01:
                mask_for_layout = unrotate_mask(cleaned_mask, rotation_deg)
            # Crop mask to bbox so morphology kernels and distance transform operate at bubble scale
            m_h, m_w = mask_for_layout.shape[:2]
            cx1 = max(0, min(m_w - 1, x1))
            cy1 = max(0, min(m_h - 1, y1))
            cx2 = max(cx1 + 1, min(m_w, x2))
            cy2 = max(cy1 + 1, min(m_h, y2))
            crop_mask = mask_for_layout[cy1:cy2, cx1:cx2]

            crop_safe_result = calculate_centroid_expansion_box(
                crop_mask,
                padding_pixels=config.padding_pixels,
                verbose=verbose,
                heal_holes=True,
            )
            if crop_safe_result is not None:
                (c_bx, c_by, c_bw, c_bh), (c_cx, c_cy) = crop_safe_result
                safe_area_result = (
                    (c_bx + cx1, c_by + cy1, c_bw, c_bh),
                    (c_cx + cx1, c_cy + cy1),
                )
        except ImageProcessingError:
            safe_area_result = None
            if raise_on_safe_error:
                raise
            log_message(
                "Safe area calculation failed, falling back to padded bbox method",
                verbose=verbose,
            )
            safe_area_fallback_logged = True

    if safe_area_result is not None:
        guaranteed_box, _ = safe_area_result
        box_x, box_y, box_w, box_h = guaranteed_box
        layout_box_top_left = (box_x, box_y)
        # Check rasterized glyph ink against the full padded mask to catch inward spikes
        safe_area_mask = padded_safe_area_mask(mask_for_layout, config.padding_pixels)
        max_render_width = float(box_w)
        max_render_height = float(box_h)
        target_center_x = box_x + box_w / 2.0
        target_center_y = box_y + box_h / 2.0
        log_message("Using centroid-based safe area calculation", verbose=verbose)
    else:
        # Standard padded bbox method for simple non-occluded bubbles
        if should_run_centroid_expansion and not safe_area_fallback_logged:
            log_message(
                "Safe area calculation failed, falling back to padded bbox method",
                verbose=verbose,
            )

        eff_width = float(bubble_width)
        eff_height = float(bubble_height)

        base_pad = (
            float(config.padding_pixels)
            if config.padding_pixels is not None and config.padding_pixels > 0
            else (eff_width * FALLBACK_PADDING_RATIO)
        )
        pad_x = max(base_pad, eff_width * 0.08)
        aspect_ratio = eff_height / max(1.0, eff_width)
        if aspect_ratio >= 1.3:
            pad_y = max(base_pad, eff_height * 0.11)
        elif aspect_ratio <= 0.77:
            pad_y = max(base_pad, eff_height * 0.08)
            pad_x = max(pad_x, eff_width * 0.11)
        else:
            pad_y = max(base_pad, eff_height * 0.08)

        if fallback_padding_pixels is not None:
            max_render_width = eff_width - 2 * fallback_padding_pixels
            max_render_height = eff_height - 2 * fallback_padding_pixels
        else:
            max_render_width = eff_width - 2 * pad_x
            max_render_height = eff_height - 2 * pad_y

        target_center_x = x1 + bubble_width / 2.0
        target_center_y = y1 + bubble_height / 2.0

    try:
        font_variants = find_font_variants(font_dir, verbose=verbose)
        regular_font_path = font_variants.get("regular")
    except FontError as e:
        raise RenderingError(f"Font loading failed: {e}") from e

    layout_text = sanitize_text_for_font(
        layout_text, str(regular_font_path), verbose=verbose
    )
    if not layout_text.strip():
        log_message(
            "All text characters unsupported by font, skipping render",
            always_print=True,
        )
        return pil_image

    try:
        _, regular_typeface, regular_hb_face = load_font_resources(
            str(regular_font_path)
        )
    except FontError as e:
        raise RenderingError(f"Font resource loading failed: {e}") from e

    available_features = get_font_features(str(regular_font_path))
    features_to_enable = {
        "kern": "kern" in available_features["GPOS"],
        "liga": config.use_ligatures and "liga" in available_features["GSUB"],
        "calt": "calt" in available_features["GSUB"],
    }
    log_message(
        f"Font features: {[k for k, v in features_to_enable.items() if v]}",
        verbose=verbose,
    )

    # Pre-load all required font variants for layout engine
    preload_hb_faces = {"regular": regular_hb_face}
    for style_key in ["italic", "bold", "bold_italic"]:
        style_path = font_variants.get(style_key)
        if style_path:
            _, _typeface, _hb_face = load_font_resources(
                str(style_path), style=style_key
            )
            if _hb_face:
                preload_hb_faces[style_key] = _hb_face

    def _find_layout(use_vertical_stack: bool) -> dict:
        line_spacing = (
            config.vertical_line_spacing_mult
            if use_vertical_stack
            else config.line_spacing_mult
        )
        min_font = config.min_font_size
        max_font = config.max_font_size
        if use_vertical_stack and config.vertical_font_size_mult != 1.0:
            min_font = max(1, int(round(min_font * config.vertical_font_size_mult)))
            max_font = max(1, int(round(max_font * config.vertical_font_size_mult)))

        return find_optimal_layout(
            layout_text,
            max_render_width,
            max_render_height,
            regular_hb_face,
            regular_typeface,
            preload_hb_faces,
            features_to_enable,
            min_font,
            max_font,
            line_spacing,
            False if use_vertical_stack else config.hyphenate_before_scaling,
            getattr(config, "hyphen_penalty", 0.0),
            config.hyphenation_min_word_length,
            config.badness_exponent,
            verbose,
            bubble_id,
            safe_area_mask,
            layout_box_top_left,
            config.detach_trailing_punctuation,
            use_vertical_stack,
            getattr(config, "hyphenation_language", ""),
        )

    try:
        layout_data = _find_layout(vertical_stack)
    except RenderingError as e:
        if not (
            config.auto_vertical_text
            and not vertical_stack
            and _should_try_auto_vertical_text(
                layout_text,
                max_render_width,
                max_render_height,
                is_outside_text=getattr(config, "is_outside_text", False),
                is_fallback=True,
            )
        ):
            raise RenderingError(f"Layout optimization failed: {e}") from e

        try:
            layout_data = _find_layout(True)
            log_message(
                "Using auto vertical text layout after horizontal layout failed",
                verbose=verbose,
            )
        except RenderingError:
            raise RenderingError(f"Layout optimization failed: {e}") from e
    else:
        if (
            config.auto_vertical_text
            and not vertical_stack
            and _should_try_auto_vertical_text(
                layout_text,
                max_render_width,
                max_render_height,
                is_outside_text=getattr(config, "is_outside_text", False),
                is_fallback=False,
            )
        ):
            try:
                vertical_layout_data = _find_layout(True)
                plain_layout_text = _plain_text_for_layout_policy(layout_text)
                prefer_vertical = _is_cjk_vertical_text(
                    plain_layout_text
                ) or _is_pure_ellipsis_text(plain_layout_text)
                if _auto_vertical_layout_is_better(
                    layout_data,
                    vertical_layout_data,
                    max_render_height,
                    prefer_vertical_at_equal_size=prefer_vertical,
                ):
                    layout_data = vertical_layout_data
                    log_message("Using auto vertical text layout", verbose=verbose)
            except RenderingError:
                pass

    if layout_only:
        log_message(f"Rendered at size {layout_data['font_size']}", verbose=verbose)
        result = Image.new("RGBA", (1, 1))
        result.info["font_size"] = layout_data["font_size"]
        return result

    required_styles = {"regular"} | {
        style for _, style in parse_styled_segments(clean_text)
    }
    log_message(f"Required styles: {sorted(required_styles)}", verbose=verbose)

    loaded_typefaces = {"regular": regular_typeface}
    loaded_hb_faces = {"regular": regular_hb_face}

    for style in ["italic", "bold", "bold_italic"]:
        if style in required_styles:
            font_path = font_variants.get(style)
            if font_path:
                log_message(f"Loading {style}: {font_path.name}", verbose=verbose)
                _, typeface, hb_face = load_font_resources(str(font_path), style=style)
                if typeface and hb_face:
                    loaded_typefaces[style] = typeface
                    loaded_hb_faces[style] = hb_face
                else:
                    log_message(
                        f"Failed to load {style} variant, using regular",
                        verbose=verbose,
                    )
            else:
                log_message(
                    f"Style '{style}' not found, using regular",
                    verbose=verbose,
                )

    # Determine text color contrast based on sampled background brightness
    text_color = skia.ColorBLACK
    if text_color_rgb is not None:
        text_color = skia.Color(text_color_rgb[0], text_color_rgb[1], text_color_rgb[2])
    elif bubble_color_bgr is not None:
        try:
            # Luminance-weighted background brightness
            bg_brightness = (
                0.114 * bubble_color_bgr[0]
                + 0.587 * bubble_color_bgr[1]
                + 0.299 * bubble_color_bgr[2]
            )
            # If background is dark or medium gray (lum < 165), use white text; if light, use black
            text_color = (
                skia.ColorWHITE
                if bg_brightness < 165
                else skia.ColorBLACK
            )
        except Exception:
            text_color = skia.ColorBLACK

    skia_bg_color = None
    if text_background_color is not None:
        skia_bg_color = skia.Color(
            text_background_color[0],
            text_background_color[1],
            text_background_color[2],
        )

    # Sub-linear outline width calculation
    outline_ratio = getattr(config, "outline_ratio", 0.0)
    # Auto contrast outline for white text on dark/gray backgrounds when not explicitly set
    if outline_ratio <= 0 and getattr(config, "outline_width", 0.0) <= 0:
        if text_color == skia.ColorWHITE:
            outline_ratio = 0.12

    if outline_ratio > 0:
        outline_px = resolve_outline_width(layout_data["font_size"], outline_ratio)
    else:
        outline_px = getattr(config, "outline_width", 0.0)

    # Apply supersampling if enabled
    if config.supersampling_factor > 1:
        log_message(
            f"Using supersampling factor {config.supersampling_factor}", verbose=verbose
        )

        # Crop the bbox region from the original image
        # Ensure bbox coordinates are within image bounds
        img_width, img_height = pil_image.size
        tilt_margin = 0
        if rotation_deg and abs(rotation_deg) > 0.01:
            tilt_margin = (
                math.ceil(
                    max(bubble_width, bubble_height)
                    * math.sin(math.radians(abs(rotation_deg)))
                    / 2
                )
                + OSB_TILT_SUPERSAMPLE_MARGIN
            )
        crop_x1 = max(0, x1 - tilt_margin)
        crop_y1 = max(0, y1 - tilt_margin)
        crop_x2 = min(img_width, x2 + tilt_margin)
        crop_y2 = min(img_height, y2 + tilt_margin)

        cropped_region = pil_image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        crop_width = crop_x2 - crop_x1
        crop_height = crop_y2 - crop_y1

        # Upscale the cropped region
        factor = config.supersampling_factor
        scaled_width = int(crop_width * factor)
        scaled_height = int(crop_height * factor)
        upscaled_region = cropped_region.resize(
            (scaled_width, scaled_height), Image.Resampling.LANCZOS
        )

        # Scale coordinates relative to bbox origin
        scaled_target_center_x = (target_center_x - crop_x1) * factor
        scaled_target_center_y = (target_center_y - crop_y1) * factor

        # Scale font size in layout_data for rendering
        scaled_layout_data = layout_data.copy()
        scaled_layout_data["lines"] = [
            line_data.copy() for line_data in layout_data["lines"]
        ]
        scaled_layout_data["font_size"] = layout_data["font_size"] * factor
        scaled_layout_data["line_height"] = layout_data["line_height"] * factor
        scaled_layout_data["max_line_width"] = layout_data["max_line_width"] * factor
        if layout_data.get("block_height") is not None:
            scaled_layout_data["block_height"] = layout_data["block_height"] * factor

        # Scale per-line and per-glyph measurements
        for line_data in scaled_layout_data["lines"]:
            for key in (
                "width",
                "height",
                "advance_height",
                "baseline_offset_y",
                "left",
                "right",
                "top",
                "bottom",
                "origin_y",
            ):
                if key in line_data:
                    line_data[key] = line_data[key] * factor

        # Scale metrics - create a simple object with scaled attributes
        original_metrics = layout_data["metrics"]

        class ScaledMetrics:
            def __init__(self, original, scale_factor):
                self.fAscent = original.fAscent * scale_factor
                self.fDescent = original.fDescent * scale_factor
                # Preserve other attributes if they exist
                if hasattr(original, "fLeading"):
                    self.fLeading = original.fLeading * scale_factor
                if hasattr(original, "fXMin"):
                    self.fXMin = original.fXMin * scale_factor
                if hasattr(original, "fXMax"):
                    self.fXMax = original.fXMax * scale_factor
                if hasattr(original, "fYMin"):
                    self.fYMin = original.fYMin * scale_factor
                if hasattr(original, "fYMax"):
                    self.fYMax = original.fYMax * scale_factor

        scaled_metrics = ScaledMetrics(original_metrics, factor)
        scaled_layout_data["metrics"] = scaled_metrics

        # Create Skia surface from upscaled region
        try:
            scaled_surface = pil_to_skia_surface(upscaled_region)
        except RenderingError as e:
            raise RenderingError(f"Scaled surface preparation failed: {e}") from e

        # Render text at high resolution
        success = draw_layout(
            scaled_surface,
            scaled_layout_data,
            (
                0.0
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else scaled_target_center_x
            ),
            (
                0.0
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else scaled_target_center_y
            ),
            loaded_typefaces,
            loaded_hb_faces,
            regular_typeface,
            regular_hb_face,
            features_to_enable,
            text_color,
            config.use_subpixel_rendering,
            config.font_hinting,
            outline_px * factor,  # Scale outline width too
            verbose,
            pre_translate_x=(
                float(scaled_target_center_x)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            pre_translate_y=(
                float(scaled_target_center_y)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            pre_rotate_deg=(
                float(rotation_deg)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            text_background_color=skia_bg_color,
        )

        if not success:
            log_message("Drawing failed", always_print=True)
            raise RenderingError("Text drawing failed")

        # Convert back to PIL and downscale
        try:
            scaled_pil_result = skia_surface_to_pil(scaled_surface)
        except RenderingError as e:
            raise RenderingError(f"Scaled conversion failed: {e}") from e

        # Downscale using LANCZOS for high quality
        downscaled_result = scaled_pil_result.resize(
            (crop_width, crop_height), Image.Resampling.LANCZOS
        )

        # Paste the result back onto the original image
        final_pil_image = pil_image.copy()
        final_pil_image.paste(downscaled_result, (crop_x1, crop_y1))

        log_message(
            f"Rendered at size {layout_data['font_size']} with {factor}x supersampling",
            verbose=verbose,
        )
        final_pil_image.info["font_size"] = layout_data["font_size"]
        return final_pil_image
    else:
        # Normal rendering path (no supersampling)
        try:
            surface = pil_to_skia_surface(pil_image)
        except RenderingError as e:
            raise RenderingError(f"Surface preparation failed: {e}") from e

        # Delegate rotation/translate to drawing_engine so Skia state is consistent
        success = draw_layout(
            surface,
            layout_data,
            0.0 if (rotation_deg and abs(rotation_deg) > 0.01) else target_center_x,
            0.0 if (rotation_deg and abs(rotation_deg) > 0.01) else target_center_y,
            loaded_typefaces,
            loaded_hb_faces,
            regular_typeface,
            regular_hb_face,
            features_to_enable,
            text_color,
            config.use_subpixel_rendering,
            config.font_hinting,
            outline_px,
            verbose,
            pre_translate_x=(
                float(target_center_x)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            pre_translate_y=(
                float(target_center_y)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            pre_rotate_deg=(
                float(rotation_deg)
                if (rotation_deg and abs(rotation_deg) > 0.01)
                else 0.0
            ),
            text_background_color=skia_bg_color,
        )

        if not success:
            log_message("Drawing failed", always_print=True)
            raise RenderingError("Text drawing failed")

        try:
            final_pil_image = skia_surface_to_pil(surface)
        except RenderingError as e:
            raise RenderingError(f"Final conversion failed: {e}") from e

        log_message(f"Rendered at size {layout_data['font_size']}", verbose=verbose)
        final_pil_image.info["font_size"] = layout_data["font_size"]
        return final_pil_image
