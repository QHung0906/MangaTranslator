import gc
import io
import os
import tempfile
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import oxipng
import torch
from PIL import Image

from core.caching import get_cache
from core.ml.model_manager import get_model_manager
from utils.exceptions import ImageProcessingError
from utils.logging import log_message


def pil_to_cv2(pil_image):
    """
    Convert PIL Image to OpenCV format (numpy array)

    Args:
        pil_image (PIL.Image): PIL Image object

    Returns:
        numpy.ndarray: OpenCV image in BGR format
    """
    rgb_image = np.array(pil_image)
    if len(rgb_image.shape) == 3:
        if rgb_image.shape[2] == 3:  # RGB
            return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        elif rgb_image.shape[2] == 4:  # RGBA
            return cv2.cvtColor(rgb_image, cv2.COLOR_RGBA2BGRA)
    return rgb_image


def cv2_to_pil(cv2_image):
    """
    Convert OpenCV image to PIL Image

    Args:
        cv2_image (numpy.ndarray): OpenCV image in BGR or BGRA format

    Returns:
        PIL.Image: PIL Image object
    """
    if len(cv2_image.shape) == 3:
        if cv2_image.shape[2] == 3:  # BGR
            rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb_image)
        elif cv2_image.shape[2] == 4:  # BGRA
            rgba_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGRA2RGBA)
            return Image.fromarray(rgba_image)
    return Image.fromarray(cv2_image)


def save_image_with_compression(
    image, output_path, jpeg_quality=95, png_compression=2, verbose=False
):
    """
    Save an image with specified compression settings.

    Args:
        image (PIL.Image): Image to save
        output_path (str or Path): Path to save the image
        jpeg_quality (int): JPEG quality (1-100, higher is better quality)
        png_compression (int): PNG compression level (0-6, higher is more compression)
        verbose (bool): Whether to print verbose logging

    Raises:
        ImageProcessingError: If image saving fails
    """
    output_path = (
        Path(output_path) if not isinstance(output_path, Path) else output_path
    )

    extension = output_path.suffix.lower()
    output_format = None
    save_options = {}

    if extension in [".jpg", ".jpeg"]:
        output_format = "JPEG"
        # JPEG doesn't support transparency - composite on white background
        if image.mode in ["RGBA", "LA"]:
            log_message(
                f"Converting {image.mode} to RGB for JPEG output", verbose=verbose
            )
            background = Image.new("RGB", image.size, (255, 255, 255))
            alpha_channel = image.split()[-1] if image.mode in ["RGBA", "LA"] else None
            background.paste(image, mask=alpha_channel)
            image = background
        elif image.mode == "P":  # Handle Palette mode
            log_message("Converting P mode to RGB for JPEG output", verbose=verbose)
            image = image.convert("RGB")
        elif image.mode != "RGB":
            log_message(
                f"Converting {image.mode} mode to RGB for JPEG output", verbose=verbose
            )
            image = image.convert("RGB")
        save_options["quality"] = max(1, min(jpeg_quality, 100))
        log_message(
            f"Saving JPEG image with quality {save_options['quality']} to {output_path}",
            verbose=verbose,
        )

    elif extension == ".png":
        output_format = "PNG"
        oxipng_level = min(6, max(0, int(png_compression)))
        log_message(
            f"Saving PNG image with compression level {oxipng_level} to {output_path}",
            verbose=verbose,
        )

    elif extension == ".webp":
        output_format = "WEBP"
        save_options["lossless"] = True
        log_message(
            f"Saving WEBP image with lossless quality to {output_path}", verbose=verbose
        )

    else:
        log_message(
            f"Warning: Unknown output extension '{extension}'. Saving as PNG.",
            verbose=verbose,
            always_print=True,
        )
        output_format = "PNG"
        output_path = output_path.with_suffix(".png")
        oxipng_level = min(6, max(0, int(png_compression)))
        log_message(
            f"Saving PNG image with compression level {oxipng_level} to {output_path}",
            verbose=verbose,
        )

    try:
        os.makedirs(output_path.parent, exist_ok=True)

        if output_format == "PNG":
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            png_data = buffer.getvalue()

            try:
                optimized_data = oxipng.optimize_from_memory(
                    png_data, level=oxipng_level, optimize_alpha=True
                )
                with open(output_path, "wb") as f:
                    f.write(optimized_data)
            except oxipng.PngError as e:
                log_message(
                    f"oxipng optimization failed: {e}. Falling back to Pillow save.",
                    verbose=verbose,
                    always_print=True,
                )
                # Fallback to Pillow if oxipng fails
                image.save(
                    str(output_path),
                    format="PNG",
                    compress_level=max(0, min(png_compression, 6)),
                    optimize=True,
                )
        else:
            # Use Pillow for non-PNG formats
            image.save(str(output_path), format=output_format, **save_options)
        return True
    except Exception as e:
        log_message(f"Error saving image to {output_path}: {e}", always_print=True)
        raise ImageProcessingError(f"Failed to save image to {output_path}") from e


# How far from the paper level a pixel must be to count as ink. Full-width glyphs use a
# fainter level so light gray thin strokes (e.g. Mincho on small JPEGs) don't split them;
# letters don't split, so for them it would only add anti-aliased fringe.
GLYPH_INK_CONTRAST = 0.55
GLYPH_INK_CONTRAST_FULL_WIDTH = 0.25
GLYPH_MIN_PART_AREA = 6  # Smaller ink specks are noise


def estimate_glyph_size(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int] | tuple[float, float, float, float],
    mask: np.ndarray,
    full_width: bool,
) -> tuple[float, int] | None:
    """
    Estimates the size in pixels of the original lettering inside a speech bubble.

    Args:
        gray: Grayscale page image with the original text still present
        bbox: Bubble bounding box (x1, y1, x2, y2)
        mask: Binary mask (0/255) of the bubble interior, same size as gray
        full_width: Whether the script uses square full-width glyphs (CJK), which may
                   also be set vertically

    Returns:
        Approximate glyph size (full glyph if full_width, otherwise letter height) and the
        number of ink parts it was read from, or None if the bubble holds no text
    """
    x1, y1, x2, y2 = (max(0, round(v)) for v in bbox)
    # Erode so the bubble outline is not read as ink
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8))[y1:y2, x1:x2] > 0
    if not interior.any():
        return None

    crop = gray[y1:y2, x1:x2]
    paper = float(np.median(crop[interior]))
    contrast = GLYPH_INK_CONTRAST_FULL_WIDTH if full_width else GLYPH_INK_CONTRAST
    if paper < 128:
        ink = crop > paper + contrast * (255 - paper)
    else:
        ink = crop < paper * (1 - contrast)

    _, _, stats, _ = cv2.connectedComponentsWithStats(
        (ink & interior).astype(np.uint8), 8
    )
    parts = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= GLYPH_MIN_PART_AREA]
    if len(parts) == 0:
        return None

    # Ruby text and detached strokes are smaller than a whole glyph, so read the upper tail
    sizes = parts[:, cv2.CC_STAT_HEIGHT]
    if full_width:
        sizes = np.maximum(sizes, parts[:, cv2.CC_STAT_WIDTH])
    return float(np.percentile(sizes, 90)), len(parts)


def _edge_distance_map(cleaned_mask: np.ndarray) -> np.ndarray:
    """Distance from each mask pixel to the nearest non-mask pixel or image edge."""
    if cleaned_mask.ndim == 3:
        cleaned_mask = cleaned_mask[:, :, 0]
    mask_u8 = (cleaned_mask > 0).astype(np.uint8) * 255
    distance_map = np.zeros(mask_u8.shape, dtype=np.float32)
    x, y, w, h = cv2.boundingRect(mask_u8)
    if w == 0 or h == 0:
        return distance_map
    # Transform only the bounding box inside a zero ring so image edges stay hard boundaries
    padded_crop = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded_crop[1:-1, 1:-1] = mask_u8[y : y + h, x : x + w]
    distance_map[y : y + h, x : x + w] = cv2.distanceTransform(
        padded_crop, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]
    return distance_map


def padded_safe_area_mask(
    cleaned_mask: np.ndarray, padding_pixels: float
) -> np.ndarray:
    """Mask (0/255) of the bubble pixels at least padding_pixels from its outline."""
    return (_edge_distance_map(cleaned_mask) >= padding_pixels).astype(np.uint8) * 255


def calculate_centroid_expansion_box(
    cleaned_mask: np.ndarray,
    padding_pixels: float = 4.0,
    verbose: bool = False,
    heal_holes: bool = False,
) -> Tuple[Tuple[int, int, int, int], Tuple[float, float]]:
    """
    Calculates a guaranteed safe rendering box within a speech bubble to ensure text
    never touches the boundaries. It uses distance transforms to establish a safe zone
    and ray-casts from the center of mass to determine the maximum symmetrical bounds.

    Args:
        cleaned_mask: Binary mask (0/255) of the cleaned speech bubble where 255 represents
                     the bubble interior and 0 represents the background
        padding_pixels: Minimum distance in pixels that text must maintain from bubble edges.
                       Higher values create more padding but smaller text areas.
        verbose: Whether to print detailed processing information for debugging
        heal_holes: Whether to bridge holes/hair cutouts using morphological closing and
                    outer envelope (typically only for SAM/transparent bubbles with occlusions).

    Returns:
        Tuple containing:
        - Tuple[int, int, int, int]: Safe box coordinates as [x, y, width, height] where
          (x, y) is the top-left corner.
        - Tuple[float, float]: True geometric center (centroid) of the safe area as (cx, cy).

    Raises:
        ImageProcessingError: If mask is invalid or calculation fails
    """
    if cleaned_mask is None or not np.any(cleaned_mask):
        raise ImageProcessingError("Invalid or empty mask provided")

    try:
        if cleaned_mask.ndim == 3:
            cleaned_mask = cleaned_mask[:, :, 0]
        mask_2d = (cleaned_mask > 0).astype(np.uint8) * 255
        if heal_holes:
            cnts, _ = cv2.findContours(mask_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                filled_envelope = np.zeros_like(mask_2d)
                cv2.drawContours(filled_envelope, cnts, -1, 255, thickness=cv2.FILLED)

                bh, bw = mask_2d.shape[:2]
                k_size = max(7, int(min(bw, bh) * 0.08))
                close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
                closed_mask = cv2.morphologyEx(filled_envelope, cv2.MORPH_CLOSE, close_kernel)

                cnts_closed, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_closed:
                    main_c = max(cnts_closed, key=cv2.contourArea)
                    hull = cv2.convexHull(main_c)
                    hull_area = cv2.contourArea(hull)
                    main_area = cv2.contourArea(main_c)
                    if hull_area > 0 and (main_area / hull_area) > 0.60:
                        healed_mask = np.zeros_like(mask_2d)
                        cv2.drawContours(healed_mask, [hull], -1, 255, thickness=cv2.FILLED)
                    else:
                        healed_mask = np.zeros_like(mask_2d)
                        cv2.drawContours(healed_mask, [main_c], -1, 255, thickness=cv2.FILLED)
                else:
                    healed_mask = filled_envelope
            else:
                healed_mask = mask_2d
        else:
            healed_mask = mask_2d

        distance_map = _edge_distance_map(healed_mask)
        safe_area_mask = (distance_map >= padding_pixels).astype(np.uint8) * 255

        if not np.any(safe_area_mask):
            log_message(
                f"Safe area calculation failed: padding {padding_pixels:.0f}px too large",
                verbose=verbose,
                always_print=True,
            )
            raise ImageProcessingError("Failed to create safe area mask")

        moments = cv2.moments(safe_area_mask)

        if moments["m00"] == 0:
            raise ImageProcessingError("Safe area mask has no area")

        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]

        # Check if centroid is in a constricted region (dual/conjoined bubbles)
        _, max_val, _, max_loc = cv2.minMaxLoc(distance_map)

        cx_int, cy_int = int(round(centroid_x)), int(round(centroid_y))
        mask_h, mask_w = safe_area_mask.shape

        cx_int = max(0, min(cx_int, mask_w - 1))
        cy_int = max(0, min(cy_int, mask_h - 1))

        dist_at_centroid = distance_map[cy_int, cx_int]

        if dist_at_centroid < max_val * 0.70:
            log_message(
                f"Centroid in constricted region (dist={dist_at_centroid:.1f} vs max={max_val:.1f}). "
                "Moving anchor to pole of inaccessibility.",
                verbose=verbose,
            )
            centroid_x, centroid_y = float(max_loc[0]), float(max_loc[1])

        centroid = (centroid_x, centroid_y)

        # Ray-cast from centroid to find maximum safe dimensions
        cx, cy = int(round(centroid_x)), int(round(centroid_y))
        mask_h, mask_w = safe_area_mask.shape

        # Verify centroid is within safe area, adjust if needed
        if (
            cy < 0
            or cy >= mask_h
            or cx < 0
            or cx >= mask_w
            or safe_area_mask[cy, cx] != 255
        ):
            safe_pixels = np.argwhere(safe_area_mask == 255)
            if safe_pixels.size == 0:
                raise ImageProcessingError("No safe pixels found in safe_area_mask")
            distances = np.sqrt(
                (safe_pixels[:, 0] - centroid_y) ** 2
                + (safe_pixels[:, 1] - centroid_x) ** 2
            )
            nearest_idx = np.argmin(distances)
            cy, cx = safe_pixels[nearest_idx]
            centroid_x, centroid_y = float(cx), float(cy)
            centroid = (centroid_x, centroid_y)

        left_zeros = np.where(safe_area_mask[cy, 0:cx] == 0)[0]
        dist_to_left_edge = cx - (left_zeros.max() if left_zeros.size > 0 else 0)

        right_zeros = np.where(safe_area_mask[cy, cx:] == 0)[0]
        dist_to_right_edge = right_zeros.min() if right_zeros.size > 0 else mask_w - cx

        up_zeros = np.where(safe_area_mask[0:cy, cx] == 0)[0]
        dist_to_top_edge = cy - (up_zeros.max() if up_zeros.size > 0 else 0)

        down_zeros = np.where(safe_area_mask[cy:, cx] == 0)[0]
        dist_to_bottom_edge = down_zeros.min() if down_zeros.size > 0 else mask_h - cy

        # Only subtract 1 if distance > 1, otherwise use the distance directly
        # This prevents collapsing 1-pixel safe areas to 0x0
        min_width_dist = min(dist_to_left_edge, dist_to_right_edge)
        min_height_dist = min(dist_to_top_edge, dist_to_bottom_edge)
        safe_width_base = min_width_dist - 1 if min_width_dist > 1 else min_width_dist
        safe_height_base = (
            min_height_dist - 1 if min_height_dist > 1 else min_height_dist
        )
        max_safe_width = 2 * max(0, safe_width_base)
        max_safe_height = 2 * max(0, safe_height_base)

        if max_safe_width <= 0 or max_safe_height <= 0:
            log_message(
                f"Invalid safe area dimensions: {max_safe_width:.0f}x{max_safe_height:.0f}",
                verbose=verbose,
                always_print=True,
            )
            raise ImageProcessingError("Failed to create safe area mask")

        # Ensure all 4 corners of the guaranteed box are strictly inside safe_area_mask.
        # Instead of shrinking width and height uniformly (which heavily penalizes tapered /
        # diamond-shaped bubbles where corners hit diagonal boundaries near the sharp tips),
        # prioritize retaining horizontal width (vital for Latin text line wrapping) while
        # trimming excess height from the tips.
        half_w = max_safe_width / 2.0
        half_h = max_safe_height / 2.0

        # Fast path: check if initial box at 1.0 fits directly (rectangular / boxy bubbles)
        x_left = max(0, min(int(np.floor(centroid_x - half_w)), mask_w - 1))
        x_right = max(0, min(int(np.ceil(centroid_x + half_w)), mask_w - 1))
        y_top = max(0, min(int(np.floor(centroid_y - half_h)), mask_h - 1))
        y_bottom = max(0, min(int(np.ceil(centroid_y + half_h)), mask_h - 1))

        if not (
            safe_area_mask[y_top, x_left] == 255
            and safe_area_mask[y_top, x_right] == 255
            and safe_area_mask[y_bottom, x_left] == 255
            and safe_area_mask[y_bottom, x_right] == 255
        ):
            best_w, best_h = 0, 0
            best_score = -1.0

            # Scan width ratio from 0.95 down to 0.40, finding the tallest valid height
            for w_ratio in np.linspace(0.95, 0.40, 23):
                cur_hw = half_w * w_ratio
                for h_ratio in np.linspace(1.0, 0.30, 29):
                    cur_hh = half_h * h_ratio
                    x_l = max(0, min(int(np.floor(centroid_x - cur_hw)), mask_w - 1))
                    x_r = max(0, min(int(np.ceil(centroid_x + cur_hw)), mask_w - 1))
                    y_t = max(0, min(int(np.floor(centroid_y - cur_hh)), mask_h - 1))
                    y_b = max(0, min(int(np.ceil(centroid_y + cur_hh)), mask_h - 1))

                    if (
                        safe_area_mask[y_t, x_l] == 255
                        and safe_area_mask[y_t, x_r] == 255
                        and safe_area_mask[y_b, x_l] == 255
                        and safe_area_mask[y_b, x_r] == 255
                    ):
                        cur_w = cur_hw * 2.0
                        cur_h = cur_hh * 2.0
                        # Strongly reward width (essential for word fitting) while rewarding height
                        score = (cur_w ** 1.2) * (cur_h ** 0.8)
                        if score > best_score:
                            best_score = score
                            best_w = int(round(cur_w))
                            best_h = int(round(cur_h))
                        break

            if best_w > 0 and best_h > 0:
                max_safe_width = best_w
                max_safe_height = best_h
            else:
                # Fallback to uniform shrinking if no suitable rectangle was found
                scale = 0.95
                for _ in range(30):
                    cur_hw = half_w * scale
                    cur_hh = half_h * scale
                    x_l = max(0, min(int(np.floor(centroid_x - cur_hw)), mask_w - 1))
                    x_r = max(0, min(int(np.ceil(centroid_x + cur_hw)), mask_w - 1))
                    y_t = max(0, min(int(np.floor(centroid_y - cur_hh)), mask_h - 1))
                    y_b = max(0, min(int(np.ceil(centroid_y + cur_hh)), mask_h - 1))

                    if (
                        safe_area_mask[y_t, x_l] == 255
                        and safe_area_mask[y_t, x_r] == 255
                        and safe_area_mask[y_b, x_l] == 255
                        and safe_area_mask[y_b, x_r] == 255
                    ):
                        max_safe_width = int(round(cur_hw * 2.0))
                        max_safe_height = int(round(cur_hh * 2.0))
                        break
                    scale *= 0.95

        box_x_float = centroid_x - max_safe_width / 2.0
        box_y_float = centroid_y - max_safe_height / 2.0

        box_x = int(round(box_x_float))
        box_y = int(round(box_y_float))

        guaranteed_box = (box_x, box_y, max_safe_width, max_safe_height)

        if (
            box_x >= 0
            and box_y >= 0
            and box_x + max_safe_width <= mask_w
            and box_y + max_safe_height <= mask_h
        ):
            log_message(
                f"Safe area: {max_safe_width:.0f}x{max_safe_height:.0f} at ({centroid_x:.0f}, {centroid_y:.0f})",
                verbose=verbose,
            )
            return guaranteed_box, centroid
        else:
            log_message(
                f"Safe area validation failed: exceeds bounds {mask_w}x{mask_h}",
                verbose=verbose,
                always_print=True,
            )
            raise ImageProcessingError("Failed to create safe area mask")

    except (cv2.error, ValueError, IndexError, ZeroDivisionError, OverflowError) as e:
        log_message(
            f"Safe area calculation error: {e}", verbose=verbose, always_print=True
        )
    except Exception as e:
        log_message(
            f"Safe area calculation failed: {e}", verbose=verbose, always_print=True
        )

    raise ImageProcessingError("Safe area calculation failed")


def estimate_mask_rotation_angle(
    mask: np.ndarray,
    min_angle_deg: float = 3.0,
    max_angle_deg: float = 45.0,
    verbose: bool = False,
) -> float:
    """Estimate the dominant rotation angle of a binary mask using minAreaRect.

    Finds the largest contour in the mask, fits a minimum-area rotated rectangle,
    and returns the angle of that rectangle.  Only returns a non-zero value when
    the angle exceeds *min_angle_deg* (to avoid false positives from jagged mask
    edges on axis-aligned bubbles) and is within *max_angle_deg* (typical SFX
    text tilt range).

    Args:
        mask: Binary mask (0/255 uint8) of the speech bubble interior.
        min_angle_deg: Minimum absolute angle (degrees) to report as rotated.
            Below this threshold the function returns 0.0.
        max_angle_deg: Maximum absolute angle (degrees) considered valid.
            Beyond this the function returns 0.0 (likely a detection artifact).
        verbose: Whether to log intermediate values.

    Returns:
        Rotation angle in degrees (counter-clockwise positive, matching
        ``cv2.getRotationMatrix2D`` convention).  Returns 0.0 when the mask
        is effectively axis-aligned or when no valid contour is found.
    """
    if mask is None or not np.any(mask):
        return 0.0

    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    # Use the largest contour (the bubble boundary)
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 100:
        return 0.0

    rect = cv2.minAreaRect(largest)  # ((cx, cy), (w, h), angle)
    _, (rect_w, rect_h), _ = rect

    if rect_w <= 0 or rect_h <= 0:
        return 0.0

    # Determine major axis orientation via boxPoints for robust angle calculation
    # across OpenCV versions and rotation conventions.
    box = cv2.boxPoints(rect)
    edge1 = box[1] - box[0]
    edge2 = box[2] - box[1]
    len1 = float(np.linalg.norm(edge1))
    len2 = float(np.linalg.norm(edge2))

    major_edge = edge1 if len1 >= len2 else edge2
    dx, dy = float(major_edge[0]), float(major_edge[1])
    ang_deg = float(np.degrees(np.arctan2(dy, dx)))

    # Normalize to [-45, +45] range relative to horizontal axis
    while ang_deg > 45.0:
        ang_deg -= 90.0
    while ang_deg < -45.0:
        ang_deg += 90.0

    angle = ang_deg
    abs_angle = abs(angle)

    # Suppress near-square masks where the angle is unreliable
    aspect = min(rect_w, rect_h) / max(rect_w, rect_h)
    if aspect > 0.92 and abs_angle < 10.0:
        log_message(
            f"Rotation suppressed: near-square mask (aspect={aspect:.2f}, angle={angle:.1f}°)",
            verbose=verbose,
        )
        return 0.0

    if abs_angle < min_angle_deg:
        log_message(
            f"Rotation below threshold: {angle:.1f}° < {min_angle_deg}°",
            verbose=verbose,
        )
        return 0.0

    if abs_angle > max_angle_deg:
        log_message(
            f"Rotation exceeds max: {angle:.1f}° > {max_angle_deg}°",
            verbose=verbose,
        )
        return 0.0

    log_message(
        f"Estimated mask rotation: {angle:.1f}° (aspect={aspect:.2f})",
        verbose=verbose,
    )
    return angle


def unrotate_mask(
    mask: np.ndarray, angle_deg: float
) -> np.ndarray:
    """Rotate a binary mask so that its tilted content becomes axis-aligned (0°).

    This is used before safe-area calculation so that the Distance Transform
    and ray-casting work on an upright version of the bubble, producing correct
    width/height estimates for the layout engine.

    Args:
        mask: Binary mask (0/255 uint8).
        angle_deg: The rotation angle previously estimated by
            :func:`estimate_mask_rotation_angle` (clockwise positive).

    Returns:
        A new binary mask (0/255 uint8) of the same dimensions, rotated back
        to 0° around its centroid.
    """
    if abs(angle_deg) < 1e-3:
        return mask.copy()

    h, w = mask.shape[:2]
    # Find the centroid of the mask to rotate around its center of mass
    moments = cv2.moments(mask)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx, cy = w / 2.0, h / 2.0

    # cv2.getRotationMatrix2D uses counter-clockwise positive convention.
    # Passing +angle_deg rotates counter-clockwise by angle_deg, undoing the
    # clockwise tilt angle of the speech bubble.
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        mask, rot_mat, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (rotated > 0).astype(np.uint8) * 255


def image_to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    """Converts a PIL Image to a PyTorch tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    img_np = np.array(image).astype(np.float32) / 255.0
    if img_np.ndim == 2:  # Grayscale to RGB
        img_np = np.stack((img_np,) * 3, axis=-1)
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Converts a PyTorch tensor to a PIL Image."""
    img_np = (
        tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255
    ).astype(np.uint8)
    return Image.fromarray(img_np)


def _upscale_image(model, image: Image.Image, device: torch.device) -> Image.Image:
    """Upscales a PIL image using the provided model."""
    tensor_in = image_to_tensor(image, device)
    with torch.no_grad():
        tensor_out = model(tensor_in)
    return tensor_to_image(tensor_out)


def upscale_image_to_dimension(
    model,
    image: Image.Image,
    target: int,
    device: torch.device,
    mode: str,
    model_type: str = "model",
    verbose: bool = False,
) -> Image.Image:
    """
    Upscale until a dimensional target is reached.

    Args:
        mode: 'max' ensures max(width, height) >= target, 'min' ensures min(width, height) >= target
        model_type: Model type identifier ("model" or "model_lite")
    """
    if mode not in {"max", "min"}:
        raise ImageProcessingError("mode must be 'max' or 'min'")

    # Validate input image dimensions
    if image.width <= 0 or image.height <= 0:
        log_message(
            f"Invalid image dimensions: {image.width}x{image.height}. Cannot upscale 0x0 images.",
            always_print=True,
        )
        raise ImageProcessingError(
            f"Invalid image dimensions: {image.width}x{image.height}. Cannot upscale 0x0 images."
        )

    cache = get_cache()
    cache_key = cache.get_upscale_dimension_cache_key(image, target, mode, model_type)
    cached_result = cache.get_upscaled_image(cache_key)
    if cached_result is not None:
        log_message("  - Using cached upscaled image", verbose=verbose)
        return cached_result

    current_image = image

    def met(w: int, h: int) -> bool:
        return (max(w, h) >= target) if mode == "max" else (min(w, h) >= target)

    if met(current_image.width, current_image.height):
        cache.set_upscaled_image(cache_key, current_image, verbose)
        return current_image

    log_message(
        f"Upscaling from {current_image.width}x{current_image.height}...",
        verbose=verbose,
    )
    current_image = _upscale_image(model, current_image, device)
    log_message(f"...to {current_image.width}x{current_image.height}", verbose=verbose)

    # Save intermediate image to disk if more passes will be needed
    if not met(current_image.width, current_image.height):
        temp_file = None
        try:
            temp_fd, temp_file = tempfile.mkstemp(suffix=".png")
            os.close(temp_fd)
            current_image.save(temp_file, format="PNG")

            with Image.open(temp_file) as img_tmp:
                img_tmp.load()
                new_image = img_tmp.copy()

            del current_image
            gc.collect()
            current_image = new_image
            log_message(
                "Saved and reloaded intermediate image before additional passes",
                verbose=verbose,
            )
        except Exception as e:
            log_message(
                f"Warning: Failed to save intermediate image to disk: {e}. Continuing with in-memory processing.",
                verbose=verbose,
            )
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass

    while not met(current_image.width, current_image.height):
        log_message(
            f"Upscaling from {current_image.width}x{current_image.height} (additional pass)...",
            verbose=verbose,
        )
        current_image = _upscale_image(model, current_image, device)
        log_message(
            f"...to {current_image.width}x{current_image.height}", verbose=verbose
        )

        # Save intermediate image to disk to free memory
        temp_file = None
        try:
            temp_fd, temp_file = tempfile.mkstemp(suffix=".png")
            os.close(temp_fd)
            current_image.save(temp_file, format="PNG")
            del current_image
            gc.collect()

            with Image.open(temp_file) as img_tmp:
                img_tmp.load()
                current_image = img_tmp.copy()

            log_message(
                "Saved and reloaded intermediate image to free memory",
                verbose=verbose,
            )
        except Exception as e:
            log_message(
                f"Warning: Failed to save intermediate image to disk: {e}. Continuing with in-memory processing.",
                verbose=verbose,
            )
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass  # Ignore errors during cleanup

    cache.set_upscaled_image(cache_key, current_image, verbose)
    return current_image


def upscale_image(
    image: Image.Image, factor: float, model_type: str = "model", verbose: bool = False
) -> Image.Image:
    """Upscales an image by a given factor.

    Args:
        image: Image to upscale
        factor: Upscaling factor
        model_type: Model type to use - "model" or "model_lite"
        verbose: Whether to print verbose logging
    """
    if factor == 1.0:
        return image

    cache = get_cache()
    cache_key = cache.get_upscale_cache_key(image, factor, model_type)
    cached_upscale = cache.get_upscaled_image(cache_key)
    if cached_upscale is not None:
        log_message("  - Using cached upscaled image", verbose=verbose)
        return cached_upscale

    model_manager = get_model_manager()
    if model_type == "model_lite":
        upscale_model = model_manager.load_upscale_lite()
        log_message(f"Upscaling image by {factor}x with lite model...", verbose=verbose)
    else:
        upscale_model = model_manager.load_upscale()
        log_message(f"Upscaling image by {factor}x...", verbose=verbose)
    device = model_manager.device

    target_width = int(image.width * factor)
    target_height = int(image.height * factor)

    upscaled_image = upscale_image_to_dimension(
        upscale_model,
        image,
        max(target_width, target_height),
        device,
        "max",
        model_type,
        verbose,
    )
    result = upscaled_image.resize((target_width, target_height), Image.LANCZOS)

    cache.set_upscaled_image(cache_key, result)
    return result


def resize_to_max_side(
    image: Image.Image, max_side: int, verbose: bool = False
) -> Image.Image:
    """Resize so that the largest side equals max_side (aspect ratio preserved)."""
    width, height = image.size
    current_max = max(width, height)
    if current_max == max_side:
        return image
    scale = max_side / current_max
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    log_message(
        f"Resizing to max-side {max_side}: {width}x{height} -> {new_width}x{new_height}",
        verbose=verbose,
    )
    return image.resize((new_width, new_height), Image.LANCZOS)


def resize_to_min_side(
    image: Image.Image, min_side: int, verbose: bool = False
) -> Image.Image:
    """Resize so that the smallest side equals min_side (aspect ratio preserved)."""
    width, height = image.size

    # Validate input image dimensions
    if width <= 0 or height <= 0:
        log_message(
            f"Invalid image dimensions: {width}x{height}. Cannot resize 0x0 images.",
            always_print=True,
        )
        raise ImageProcessingError(
            f"Invalid image dimensions: {width}x{height}. Cannot resize 0x0 images."
        )

    current_min = min(width, height)
    if current_min == min_side:
        return image
    scale = min_side / current_min
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    log_message(
        f"Resizing to min-side {min_side}: {width}x{height} -> {new_width}x{new_height}",
        verbose=verbose,
    )
    return image.resize((new_width, new_height), Image.LANCZOS)


def convert_image_to_target_mode(
    pil_image: Image.Image, target_mode: str, verbose: bool = False
) -> Image.Image:
    """
    Convert a PIL image to the target color mode (RGB or RGBA).

    Handles complex transparency flattening and mode conversion with multiple
    fallback strategies to ensure robust image processing.

    Args:
        pil_image: The PIL image to convert
        target_mode: Target mode ("RGB" or "RGBA")
        verbose: Whether to print detailed logging

    Returns:
        PIL.Image: The converted image in the target mode
    """
    if pil_image.mode == target_mode:
        return pil_image

    if target_mode == "RGB":
        if (
            pil_image.mode == "RGBA"
            or pil_image.mode == "LA"
            or (pil_image.mode == "P" and "transparency" in pil_image.info)
        ):
            log_message(
                f"Converting {pil_image.mode} to RGB (flattening transparency)",
                verbose=verbose,
            )
            background = Image.new("RGB", pil_image.size, (255, 255, 255))
            try:
                mask = None
                if pil_image.mode == "RGBA":
                    mask = pil_image.split()[3]
                elif pil_image.mode == "LA":
                    mask = pil_image.split()[1]
                elif pil_image.mode == "P" and "transparency" in pil_image.info:
                    temp_rgba = pil_image.convert("RGBA")
                    mask = temp_rgba.split()[3]

                if mask:
                    background.paste(pil_image, mask=mask)
                    pil_image = background
                else:
                    pil_image = pil_image.convert("RGB")
            except Exception as paste_err:
                log_message(
                    f"Warning: Paste failed, trying alpha_composite: {paste_err}",
                    verbose=verbose,
                )
                try:
                    background_comp = Image.new("RGB", pil_image.size, (255, 255, 255))
                    img_rgba_for_composite = (
                        pil_image
                        if pil_image.mode == "RGBA"
                        else pil_image.convert("RGBA")
                    )
                    pil_image = Image.alpha_composite(
                        background_comp.convert("RGBA"), img_rgba_for_composite
                    ).convert("RGB")
                    log_message(
                        "Alpha composite conversion successful", verbose=verbose
                    )
                except Exception as composite_err:
                    log_message(
                        f"Warning: Alpha composite failed, using simple convert: {composite_err}",
                        verbose=verbose,
                    )
                    pil_image = pil_image.convert("RGB")  # Final fallback conversion
        else:  # Non-transparent conversion to RGB
            log_message(f"Converting {pil_image.mode} to RGB", verbose=verbose)
            pil_image = pil_image.convert("RGB")
    elif target_mode == "RGBA":
        log_message(f"Converting {pil_image.mode} to RGBA", verbose=verbose)
        pil_image = pil_image.convert("RGBA")

    return pil_image


def process_bubble_image_cached(
    bubble_image_pil: Image.Image,
    upscale_model,
    device: torch.device,
    target_min_side: int = 200,
    mode: str = "min",
    model_type: str = "model",
    verbose: bool = False,
) -> Image.Image:
    """
    Process a bubble image with upscaling, using cache for the complete pipeline.

    This function handles the complete bubble processing pipeline:
    1. Upscales the bubble to meet minimum size requirements
    2. Resizes to exact minimum side length
    3. Caches the final result

    Args:
        bubble_image_pil: The bubble image to process
        upscale_model: The upscaling model to use
        device: PyTorch device for model inference
        target_min_side: Target minimum side length
        mode: Upscaling mode ('max' or 'min')
        model_type: Model type identifier ("model" or "model_lite")
        verbose: Whether to print detailed logging

    Returns:
        Image.Image: The processed bubble image
    """
    cache = get_cache()
    cache_key = cache.get_bubble_processing_cache_key(
        bubble_image_pil, target_min_side, mode, model_type
    )
    cached_result = cache.get_upscaled_image(cache_key)
    if cached_result is not None:
        log_message("  - Using cached bubble processing result", verbose=verbose)
        return cached_result

    upscaled_bubble = upscale_image_to_dimension(
        upscale_model,
        bubble_image_pil,
        target_min_side,
        device,
        mode,
        model_type,
        verbose,
    )

    resized_bubble = resize_to_min_side(upscaled_bubble, target_min_side, verbose)

    cache.set_upscaled_image(cache_key, resized_bubble, verbose)
    return resized_bubble
