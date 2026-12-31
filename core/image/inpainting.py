import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from core.caching import get_cache
from core.device import empty_cache, get_best_device, get_best_dtype
from core.ml.model_manager import get_model_manager
from core.ml.sdcpp_server import pil_to_base64_png, run_image_job
from utils.cancellation import raise_if_cancelled
from utils.endpoints.image_edit import (
    call_image_edit_endpoint,
    closest_aspect_ratio,
    supported_aspect_ratio_bounds,
    supported_aspect_ratios,
)
from utils.exceptions import ModelError
from utils.logging import log_message
from utils.model_metadata import (
    flux_sdcpp_quant_default,
    flux_sdcpp_text_encoder_default,
    flux_steps_range,
)

# Blur Parameters
BLUR_SCALE_FACTOR = (
    0.1  # Multiplier for bounding box dimensions to calculate blur radius
)
MIN_BLUR_RADIUS = 1  # Minimum blur radius in pixels
MAX_BLUR_RADIUS = 10  # Maximum blur radius in pixels

# Inpainting Parameters
FLUX_GUIDANCE_SCALE = 2.5  # Flux Kontext guidance scale
CONTEXT_PADDING_RATIO = (
    0.5  # Context padding is 50% of detection size
)
MAX_CONTEXT_PADDING = 80  # Context padding capped at 80 pixels


def _prompt_value_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, tuple):
        return tuple(_prompt_value_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_prompt_value_to_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: _prompt_value_to_cpu(item) for key, item in value.items()}
    return value


def _prompt_value_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_prompt_value_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_prompt_value_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {
            key: _prompt_value_to_device(item, device) for key, item in value.items()
        }
    return value


def _pipeline_execution_device(pipeline, fallback: torch.device) -> torch.device:
    execution_device = getattr(pipeline, "_execution_device", None)
    if execution_device is None:
        return fallback
    return torch.device(execution_device)


def _encode_flux_prompt(pipeline, prompt: str, device: torch.device):
    try:
        encoded = pipeline.encode_prompt(prompt=prompt, prompt_2=None, device=device)
    except TypeError:
        encoded = pipeline.encode_prompt(prompt=prompt, device=device)

    if not isinstance(encoded, tuple) or len(encoded) < 2:
        raise RuntimeError("Flux prompt encoder returned an unexpected result.")

    return encoded[0], encoded[1]


def _flux_prompt_kwargs(
    prompt_embeds, pooled_prompt_embeds, include_pooled: bool = True
) -> Dict:
    kwargs = {"prompt_embeds": prompt_embeds}
    if include_pooled and pooled_prompt_embeds is not None:
        kwargs["pooled_prompt_embeds"] = pooled_prompt_embeds
    return kwargs


class FluxKontextInpainter:
    """Inpainter using Flux Kontext models for text removal."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        huggingface_token: str = "",
        num_inference_steps: int = 8,
        residual_diff_threshold: float = 0.15,
        backend: str = "nunchaku",
        low_vram: bool = False,
        sdcpp_cache_mode: str = "none",
        sdcpp_diffusion_quant: str = "",
        sdcpp_text_encoder_quant: str = "",
    ):
        """Initialize the Flux Kontext Inpaint class.

        Args:
            device: PyTorch device to use. Auto-detects if None.
            huggingface_token: HuggingFace token for model downloads (Nunchaku only).
            num_inference_steps: Number of denoising steps for inference.
            residual_diff_threshold: Residual diff threshold for Flux caching (Nunchaku only).
            backend: "nunchaku" (CUDA + Nunchaku + HF token), "sdnq", or "sdcpp".
            low_vram: If True, use sequential CPU offload for SDNQ.
            sdcpp_cache_mode: sd.cpp cache mode to use when backend is "sdcpp".
            sdcpp_diffusion_quant: Flux sd.cpp diffusion model quant.
            sdcpp_text_encoder_quant: Flux sd.cpp T5 text encoder quant.
        """
        self.DEVICE = device if device is not None else get_best_device()
        self.DTYPE = get_best_dtype(self.DEVICE)
        self.huggingface_token = huggingface_token
        self.num_inference_steps = num_inference_steps
        self.residual_diff_threshold = residual_diff_threshold
        self.backend = backend.lower()
        if self.backend not in ("nunchaku", "sdnq", "sdcpp"):
            raise ValueError(
                f"Invalid Kontext backend '{backend}'. "
                "Must be 'nunchaku', 'sdnq', or 'sdcpp'."
            )
        self.low_vram = low_vram
        self.sdcpp_cache_mode = sdcpp_cache_mode
        self.sdcpp_diffusion_quant = sdcpp_diffusion_quant or flux_sdcpp_quant_default(
            "flux_kontext", "diffusion_model"
        )
        self.sdcpp_text_encoder_quant = (
            sdcpp_text_encoder_quant or flux_sdcpp_text_encoder_default("flux_kontext")
        )
        self.manager = get_model_manager()
        self.cache = get_cache()

        # Preferred resolutions for optimal Flux performance
        self.PREFERED_KONTEXT_RESOLUTIONS = [
            (672, 1568),
            (688, 1504),
            (720, 1456),
            (752, 1392),
            (800, 1328),
            (832, 1248),
            (880, 1184),
            (944, 1104),
            (1024, 1024),
            (1104, 944),
            (1184, 880),
            (1248, 832),
            (1328, 800),
            (1392, 752),
            (1456, 720),
            (1504, 688),
            (1568, 672),
        ]

        self.pipeline = None
        self.transformer = None
        self.text_encoder_2 = None
        self.sdcpp_assets = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

        # Fixed parameters optimized for text removal
        self.guidance_scale = FLUX_GUIDANCE_SCALE
        self.prompt = "Remove all text."
        self.context_padding_ratio = CONTEXT_PADDING_RATIO
        self.max_context_padding = MAX_CONTEXT_PADDING

    def load_models(self):
        """Load Flux Kontext models via model manager."""
        if self.pipeline is not None:
            return

        if self.huggingface_token:
            self.manager.set_flux_hf_token(self.huggingface_token)

        if self.backend == "sdnq":
            # SDNQ: cross-platform, no token required
            self.pipeline = self.manager.load_flux_kontext_sdnq(
                low_vram=self.low_vram,
                verbose=True,
            )
            # SDNQ uses CPU offload, no separate transformer/text_encoder management
            self.transformer = None
            self.text_encoder_2 = None
        elif self.backend == "sdcpp":
            self.sdcpp_assets = self.manager.ensure_flux_sdcpp_server(
                "flux_kontext",
                cache_mode=self.sdcpp_cache_mode,
                diffusion_quant=self.sdcpp_diffusion_quant,
                text_encoder_quant=self.sdcpp_text_encoder_quant,
                num_inference_steps=self.num_inference_steps,
                verbose=True,
            )
            self.pipeline = self.sdcpp_assets
            self.transformer = None
            self.text_encoder_2 = None
        else:
            # Nunchaku: CUDA-only, requires token
            self.manager.set_flux_residual_diff_threshold(self.residual_diff_threshold)

            self.transformer, self.text_encoder_2, self.pipeline = (
                self.manager.load_flux_models()
            )

    def unload_models(self):
        """Unload Flux.1 Kontext models via model manager to free up memory."""
        self.pipeline = None
        self.transformer = None
        self.text_encoder_2 = None
        self.sdcpp_assets = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

        if self.backend == "sdnq":
            self.manager.unload_flux_kontext_sdnq_models()
        elif self.backend == "nunchaku":
            self.manager.unload_flux_kontext_models()
        elif self.backend == "sdcpp":
            self.manager.shutdown_sdcpp_server("flux_kontext")

    def _get_prompt_embeddings(self, device: torch.device, verbose: bool = False):
        if self._prompt_embeds_cpu is None:
            log_message("  - Encoding Flux prompt embeddings", verbose=verbose)
            prompt_embeds, pooled_prompt_embeds = _encode_flux_prompt(
                self.pipeline, self.prompt, device
            )
            self._prompt_embeds_cpu = _prompt_value_to_cpu(prompt_embeds)
            self._pooled_prompt_embeds_cpu = _prompt_value_to_cpu(pooled_prompt_embeds)
        else:
            log_message("  - Reusing Flux prompt embeddings", verbose=verbose)

        return (
            _prompt_value_to_device(self._prompt_embeds_cpu, device),
            _prompt_value_to_device(self._pooled_prompt_embeds_cpu, device),
        )

    def _run_sdcpp_inference(
        self,
        image_pil: Image.Image,
        width: int,
        height: int,
        seed: int,
        verbose: bool = False,
    ) -> Image.Image:
        if self.sdcpp_assets is None:
            raise ModelError("Flux.1 Kontext sd.cpp server is not loaded.")

        payload = {
            "prompt": self.prompt,
            "negative_prompt": "",
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "batch_count": 1,
            "ref_images": [pil_to_base64_png(image_pil)],
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": int(self.num_inference_steps),
                "guidance": {
                    "txt_cfg": 1.0,
                    "img_cfg": 1.0,
                    "distilled_guidance": float(self.guidance_scale),
                },
            },
            "output_format": "png",
            "output_compression": 100,
        }
        return run_image_job(
            self.sdcpp_assets, payload, verbose=verbose, timeout_sec=900
        )

    def convert_mask_to_tensor(self, mask_np):
        """Convert a numpy mask to the tensor format expected by the pipeline.

        Args:
            mask_np: Numpy mask array (H, W) with True/False values

        Returns:
            torch.Tensor: Mask tensor in CHW format (1.0 for areas to keep, 0.0 for areas to inpaint)
        """
        # Invert mask: True = inpaint (0.0), False = keep (1.0)
        mask_float = mask_np.astype(np.float32)
        mask_inverted = 1.0 - mask_float
        mask_tensor = torch.from_numpy(mask_inverted).unsqueeze(0)

        return mask_tensor

    def flux_kontext_image_scale(self, image_pil):
        """Find the closest preferred resolution and resize the image.

        Args:
            image_pil (PIL.Image): Input image to scale

        Returns:
            PIL.Image: Scaled image at the closest preferred resolution
        """
        w_in, h_in = image_pil.size
        if w_in == 0 or h_in == 0:
            return image_pil

        ar = w_in / h_in
        # Find resolution with minimum aspect ratio difference
        _, w_opt, h_opt = min(
            (abs(ar - w / h), w, h) for (w, h) in self.PREFERED_KONTEXT_RESOLUTIONS
        )

        log_message(
            f"  - Original image size: {w_in}x{h_in} (AR: {ar:.2f})", always_print=True
        )
        log_message(
            f"  - Scaling to nearest preferred resolution: {w_opt}x{h_opt}",
            always_print=True,
        )

        if (w_in, h_in) == (w_opt, h_opt):
            return image_pil

        # Use LANCZOS for high-quality downscaling
        image_scaled = image_pil.resize((w_opt, h_opt), Image.Resampling.LANCZOS)

        return image_scaled

    def compute_mask_bbox_aspect_ratio(
        self,
        mask_chw,
        padding,
        blur_radius,
        target_ar=None,
        transpose=False,
        preferred_resolutions=None,
        verbose=False,
    ):
        """Compute an optimized bounding box for the mask with aspect ratio adjustment.

        Args:
            mask_chw (torch.Tensor): Input mask tensor in CHW format
            padding (int): Padding around the mask bounding box
            blur_radius (int): Radius for edge blur effect
            target_ar (float, optional): Target aspect ratio
            transpose (bool): Whether to transpose the aspect ratio logic
            preferred_resolutions (list, optional): List of preferred resolutions
            verbose (bool): Whether to print verbose output

        Returns:
            tuple: (mask_for_composite, x, y, width, height)
        """
        if mask_chw.dim() == 4:
            mask = mask_chw[0, 0]
        else:
            mask = mask_chw[0]

        H, W = mask.shape[0], mask.shape[1]
        hard = mask.clone().unsqueeze(0)
        if blur_radius > 0:
            # Create smooth falloff at mask edges for better blending
            m_bool = hard[0].cpu().to(torch.float32).numpy().astype(bool)
            d_out = distance_transform_edt(~m_bool)
            d_in = distance_transform_edt(m_bool)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_blur_full = torch.from_numpy(alpha)[None, ...].to(hard.device)
        else:
            mask_blur_full = hard.clone()

        ys, xs = torch.where(hard[0] > 0)
        if len(ys) == 0:
            return (
                torch.zeros((1, H, W), device=mask_chw.device, dtype=mask_chw.dtype),
                0,
                0,
                W,
                H,
            )

        x1 = max(0, int(xs.min()) - padding)
        x2 = min(W, int(xs.max()) + 1 + padding)
        y1 = max(0, int(ys.min()) - padding)
        y2 = min(H, int(ys.max()) + 1 + padding)
        w0 = x2 - x1
        h0 = y2 - y1

        if preferred_resolutions:
            if h0 == 0:
                initial_ar = W / H
            else:
                initial_ar = w0 / h0
            log_message(
                f"  - Initial mask bounding box AR: {initial_ar:.2f}",
                verbose=verbose,
            )

            # Snap to closest preferred aspect ratio
            _, w_opt, h_opt = min(
                (abs(initial_ar - w / h), w, h) for (w, h) in preferred_resolutions
            )
            ar = w_opt / h_opt
            log_message(
                f"  - Snapping to closest preferred AR: {ar:.2f} ({w_opt}x{h_opt})",
                verbose=verbose,
            )
        else:
            ar = target_ar

        req_w = math.ceil(h0 * ar)
        req_h = math.floor(w0 / ar)

        new_x1, new_x2 = x1, x2
        new_y1, new_y2 = y1, y2

        flush_left = x1 == 0
        flush_right = x2 == W
        flush_top = y1 == 0
        flush_bot = y2 == H

        if not transpose:
            if req_w > w0:
                target_w = min(W, req_w)
                delta = target_w - w0
                if flush_right:
                    new_x1, new_x2 = W - target_w, W
                elif flush_left:
                    new_x1, new_x2 = 0, target_w
                else:
                    off = delta // 2
                    new_x1 = max(0, x1 - off)
                    new_x2 = new_x1 + target_w
                    if new_x2 > W:
                        new_x2 = W
                        new_x1 = W - target_w

            elif req_h > h0:
                target_h = min(H, req_h)
                delta = target_h - h0
                if flush_bot:
                    new_y1, new_y2 = H - target_h, H
                elif flush_top:
                    new_y1, new_y2 = 0, target_h
                else:
                    off = delta // 2
                    new_y1 = max(0, y1 - off)
                    new_y2 = new_y1 + target_h
                    if new_y2 > H:
                        new_y2 = H
                        new_y1 = H - target_h

        else:  # Transpose logic
            if req_h > h0:
                target_h = min(H, req_h)
                delta = target_h - h0
                if flush_bot:
                    new_y1, new_y2 = H - target_h, H
                elif flush_top:
                    new_y1, new_y2 = 0, target_h
                else:
                    off = delta // 2
                    new_y1 = max(0, y1 - off)
                    new_y2 = new_y1 + target_h
                    if new_y2 > H:
                        new_y2 = H
                        new_y1 = H - target_h

            elif req_w > w0:
                target_w = min(W, req_w)
                delta = target_w - w0
                if flush_right:
                    new_x1, new_x2 = W - target_w, W
                elif flush_left:
                    new_x1, new_x2 = 0, target_w
                else:
                    off = delta // 2
                    new_x1 = max(0, x1 - off)
                    new_x2 = new_x1 + target_w
                    if new_x2 > W:
                        new_x2 = W
                        new_x1 = W - target_w

        final_w = new_x2 - new_x1
        final_h = new_y2 - new_y1

        # Return cropped mask for compositing
        mask_for_composite = mask_blur_full[:, new_y1:new_y2, new_x1:new_x2]

        return (
            mask_for_composite.to(mask_chw.device, dtype=mask_chw.dtype),
            int(new_x1),
            int(new_y1),
            int(final_w),
            int(final_h),
        )

    def image_alpha_fix(self, destination, source):
        """Ensure destination and source tensors have compatible channel dimensions.

        Args:
            destination (torch.Tensor): Destination tensor
            source (torch.Tensor): Source tensor

        Returns:
            tuple: (destination, source) with compatible dimensions
        """
        dest_channels = destination.shape[-1]
        source_channels = source.shape[-1]

        if dest_channels == source_channels:
            return destination, source

        if dest_channels > source_channels:
            # Pad source to match destination's channel count
            padding = torch.ones(
                (*source.shape[:-1], dest_channels - source_channels),
                device=source.device,
                dtype=source.dtype,
            )
            source = torch.cat([source, padding], dim=-1)
        else:  # source_channels > dest_channels
            # Truncate source to match destination's channel count
            source = source[..., :dest_channels]

        return destination, source

    def repeat_to_batch_size(self, tensor, batch_size):
        """Adjust tensor batch size by repeating or truncating as needed.

        Args:
            tensor (torch.Tensor): Input tensor
            batch_size (int): Target batch size

        Returns:
            torch.Tensor: Tensor with the specified batch size
        """
        if tensor.shape[0] > batch_size:
            return tensor[:batch_size]
        elif tensor.shape[0] < batch_size:
            return tensor.repeat(batch_size, 1, 1, 1)
        return tensor

    def composite(
        self, destination, source, x, y, mask=None, multiplier=1, resize_source=False
    ):
        """Composite source image onto destination at specified coordinates.

        Args:
            destination (torch.Tensor): Destination image tensor
            source (torch.Tensor): Source image tensor
            x (int): X coordinate for placement
            y (int): Y coordinate for placement
            mask (torch.Tensor, optional): Alpha mask for blending
            multiplier (int): Coordinate multiplier
            resize_source (bool): Whether to resize source to match destination

        Returns:
            torch.Tensor: Composited image tensor
        """
        source = source.to(destination.device)
        if resize_source:
            source = torch.nn.functional.interpolate(
                source,
                size=(destination.shape[2], destination.shape[3]),
                mode="bilinear",
            )

        source = self.repeat_to_batch_size(source, destination.shape[0])

        x = max(
            -source.shape[3] * multiplier, min(x, destination.shape[3] * multiplier)
        )
        y = max(
            -source.shape[2] * multiplier, min(y, destination.shape[2] * multiplier)
        )

        left, top = (x // multiplier, y // multiplier)

        if mask is None:
            mask = torch.ones_like(source)
        else:
            mask = mask.to(destination.device, copy=True)
            mask = torch.nn.functional.interpolate(
                mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])),
                size=(source.shape[2], source.shape[3]),
                mode="bilinear",
            )
            mask = self.repeat_to_batch_size(mask, source.shape[0])

        visible_width = max(0, min(source.shape[3], destination.shape[3] - left))
        visible_height = max(0, min(source.shape[2], destination.shape[2] - top))

        if visible_width == 0 or visible_height == 0:
            return destination

        source_portion = source[:, :, :visible_height, :visible_width]
        mask_portion = mask[:, :, :visible_height, :visible_width]
        inverse_mask_portion = torch.ones_like(mask_portion) - mask_portion

        destination_portion = destination[
            :, :, top : top + visible_height, left : left + visible_width
        ]
        # Alpha blend source and destination using mask
        blended_portion = (source_portion * mask_portion) + (
            destination_portion * inverse_mask_portion
        )
        destination[:, :, top : top + visible_height, left : left + visible_width] = (
            blended_portion
        )

        return destination

    def image_composite_masked(
        self, destination, source, x, y, resize_source, mask=None
    ):
        """Wrapper function that handles channel dimension compatibility.

        Args:
            destination (torch.Tensor): Destination image tensor
            source (torch.Tensor): Source image tensor
            x (int): X coordinate for placement
            y (int): Y coordinate for placement
            resize_source (bool): Whether to resize source to match destination
            mask (torch.Tensor, optional): Alpha mask for blending

        Returns:
            torch.Tensor: Composited image tensor
        """
        destination, source = self.image_alpha_fix(destination, source)
        destination = destination.clone().movedim(-1, 1)
        output = self.composite(
            destination, source.movedim(-1, 1), x, y, mask, 1, resize_source
        ).movedim(1, -1)
        return output

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        ocr_params: Optional[Dict] = None,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Image.Image:
        """Inpaint a specific mask region in the image.

        Args:
            image_pil: PIL Image to inpaint
            mask_np: Numpy mask array (H, W) with True for areas to inpaint
            seed: Random seed for inference
            verbose: Whether to print verbose output
            ocr_params: Optional OCR parameters dict for cache key generation
            strict_mask_clipping: When True, ensure compositing is limited to the
                original mask extent (no bleed from padding/blur)
            composite_clip_bbox: Optional (x1, y1, x2, y2) bbox to clip the final
                composite mask to, in original image coordinates.

        Returns:
            PIL.Image: The inpainted image
        """
        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        log_message(
            "  - Computing optimized mask bounding box with blur and aspect ratio...",
            verbose=verbose,
        )

        ys, xs = np.where(mask_np)
        if len(ys) == 0 or len(xs) == 0:
            return image_pil

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        padding_pixels = int(max(bbox_width, bbox_height) * self.context_padding_ratio)
        padding = min(padding_pixels, self.max_context_padding)
        log_message(
            f"  - Proportional context padding: {padding_pixels}px, capped to: {padding}px",
            verbose=verbose,
        )

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(
            MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS)
        )  # clamp between MIN and MAX
        log_message(f"  - Dynamic blur radius set to: {blur_radius}", verbose=verbose)

        mask_tensor = (
            torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        )

        mask_for_composite, x, y, width, height = self.compute_mask_bbox_aspect_ratio(
            mask_chw=mask_tensor,
            padding=padding,
            blur_radius=blur_radius,
            preferred_resolutions=self.PREFERED_KONTEXT_RESOLUTIONS,
            transpose=False,
            verbose=verbose,
        )

        # Quantize bbox to improve cache stability against minor detection jitter
        quant = 2
        img_h, img_w = mask_np.shape
        qx1 = max(0, min(img_w, int(round(x / quant) * quant)))
        qy1 = max(0, min(img_h, int(round(y / quant) * quant)))
        qx2 = max(qx1 + 1, min(img_w, int(round((x + width) / quant) * quant)))
        qy2 = max(qy1 + 1, min(img_h, int(round((y + height) / quant) * quant)))
        qwidth = max(1, qx2 - qx1)
        qheight = max(1, qy2 - qy1)

        # Adjust mask_for_composite to the quantized bbox via pad/crop
        dx_left = x - qx1
        dy_top = y - qy1
        dx_right = (qx1 + qwidth) - (x + width)
        dy_bottom = (qy1 + qheight) - (y + height)

        if dx_left > 0 or dx_right > 0 or dy_top > 0 or dy_bottom > 0:
            pad_l = max(dx_left, 0)
            pad_r = max(dx_right, 0)
            pad_t = max(dy_top, 0)
            pad_b = max(dy_bottom, 0)
            mask_for_composite = torch.nn.functional.pad(
                mask_for_composite, (pad_l, pad_r, pad_t, pad_b)
            )

        if dx_left < 0:
            mask_for_composite = mask_for_composite[:, :, -dx_left:]
        if dy_top < 0:
            mask_for_composite = mask_for_composite[:, -dy_top:, :]
        if mask_for_composite.shape[-1] > qwidth:
            mask_for_composite = mask_for_composite[:, :, :qwidth]
        if mask_for_composite.shape[-2] > qheight:
            mask_for_composite = mask_for_composite[:, :qheight, :]

        x, y, width, height = qx1, qy1, qwidth, qheight

        if strict_mask_clipping:
            original_mask_crop = mask_tensor[0, 0, y : y + height, x : x + width]
            mask_for_composite = mask_for_composite * original_mask_crop

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox

            img_h, img_w = mask_np.shape
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))

            start_x = max(0, clip_x1 - x)
            end_x = min(width, clip_x2 - x)
            start_y = max(0, clip_y1 - y)
            end_y = min(height, clip_y2 - y)

            if end_x <= start_x or end_y <= start_y:
                mask_for_composite = torch.zeros_like(mask_for_composite)
            else:
                clipped_mask = torch.zeros_like(mask_for_composite)
                clipped_mask[:, start_y:end_y, start_x:end_x] = mask_for_composite[
                    :, start_y:end_y, start_x:end_x
                ]
                mask_for_composite = clipped_mask

        log_message(
            f"  - Optimized bbox found at ({x}, {y}) with size {width}x{height}",
            verbose=verbose,
        )

        image_cropped_pil = image_pil.crop((x, y, x + width, y + height))
        mask_crop_np = mask_np[y : y + height, x : x + width]

        cache_params = {
            "bbox": (x, y, width, height),
            "padding": padding,
            "blur": blur_radius,
            "backend": self.backend,
        }
        if self.backend == "sdcpp":
            cache_params["sdcpp_cache"] = self.sdcpp_cache_mode
            cache_params["sdcpp_diffusion_quant"] = self.sdcpp_diffusion_quant
            cache_params["sdcpp_text_encoder_quant"] = self.sdcpp_text_encoder_quant
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(seed):
            # Downsample mask signature to reduce sensitivity to minor jitter
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np

            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                seed,
                self.num_inference_steps,
                self.residual_diff_threshold,
                self.guidance_scale,
                self.prompt,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached inpainting patch", verbose=verbose)

        patch_pil = cached_patch

        if patch_pil is None:
            image_scaled_for_inference_pil = self.flux_kontext_image_scale(
                image_cropped_pil
            )
            inference_width, inference_height = image_scaled_for_inference_pil.size

            if image_scaled_for_inference_pil.mode == "RGBA":
                image_scaled_for_inference_pil = image_scaled_for_inference_pil.convert(
                    "RGB"
                )

            log_message("  - Running inference...", verbose=verbose)

            required_area = inference_width * inference_height

            # CPU offload moves weights between devices; serialize access across threads
            with self.manager.flux_inference_lock:
                self.load_models()

                if self.pipeline is None:
                    log_message(
                        "Warning: Flux Kontext pipeline not available. Skipping inpainting.",
                        always_print=True,
                    )
                    return image_pil

                if self.backend == "sdcpp":
                    generated_patch_pil = self._run_sdcpp_inference(
                        image_scaled_for_inference_pil,
                        inference_width,
                        inference_height,
                        seed,
                        verbose=verbose,
                    )
                elif self.backend == "sdnq":
                    with torch.inference_mode():
                        gen_device = "cpu" if self.low_vram else self.DEVICE
                        gen = torch.Generator(device=gen_device).manual_seed(seed)
                        prompt_device = _pipeline_execution_device(
                            self.pipeline, self.DEVICE
                        )
                        prompt_embeds, pooled_prompt_embeds = (
                            self._get_prompt_embeddings(prompt_device, verbose=verbose)
                        )
                        out = self.pipeline(
                            **_flux_prompt_kwargs(prompt_embeds, pooled_prompt_embeds),
                            image=image_scaled_for_inference_pil,
                            width=inference_width,
                            height=inference_height,
                            num_inference_steps=self.num_inference_steps,
                            guidance_scale=self.guidance_scale,
                            generator=gen,
                            output_type="pt",
                            max_area=required_area,
                        )
                        img = out.images[0]
                        torch.nan_to_num_(img, nan=0.0, posinf=1.0, neginf=0.0)
                        img.clamp_(0, 1)
                        generated_patch_pil = Image.fromarray(
                            (
                                img.mul(255)
                                .round()
                                .to(torch.uint8)
                                .permute(1, 2, 0)
                                .cpu()
                                .numpy()
                            )
                        )
                else:
                    should_encode_prompt = self._prompt_embeds_cpu is None
                    if should_encode_prompt:
                        self.pipeline.text_encoder_2.to(self.DEVICE)

                    prompt_embeds, pooled_prompt_embeds = self._get_prompt_embeddings(
                        self.DEVICE, verbose=verbose
                    )

                    if should_encode_prompt:
                        self.pipeline.text_encoder_2.to("cpu")
                        empty_cache(self.DEVICE)

                    self.pipeline.transformer.to(self.DEVICE)

                    with torch.inference_mode():
                        gen = torch.Generator(device=self.DEVICE).manual_seed(seed)
                        out = self.pipeline(
                            **_flux_prompt_kwargs(prompt_embeds, pooled_prompt_embeds),
                            image=image_scaled_for_inference_pil,
                            width=inference_width,
                            height=inference_height,
                            num_inference_steps=self.num_inference_steps,
                            guidance_scale=self.guidance_scale,
                            generator=gen,
                            output_type="pt",
                            max_area=required_area,
                        )
                        img = out.images[0]
                        torch.nan_to_num_(img, nan=0.0, posinf=1.0, neginf=0.0)
                        img.clamp_(0, 1)
                        generated_patch_pil = Image.fromarray(
                            (
                                img.mul(255)
                                .round()
                                .to(torch.uint8)
                                .permute(1, 2, 0)
                                .cpu()
                                .numpy()
                            )
                        )

                    self.pipeline.transformer.to("cpu")
                    empty_cache(self.DEVICE)

            patch_pil = generated_patch_pil.resize(
                (width, height), Image.Resampling.LANCZOS
            )

        dest_tensor = torch.from_numpy(
            np.asarray(image_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        src_tensor = torch.from_numpy(
            np.asarray(patch_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)

        composited_tensor = self.image_composite_masked(
            destination=dest_tensor,
            source=src_tensor,
            x=x,
            y=y,
            resize_source=False,
            mask=mask_for_composite,
        )

        composited_pil = Image.fromarray(
            (composited_tensor[0].cpu().numpy() * 255).astype("uint8")
        )

        if (
            self.cache.should_use_inpaint_cache(seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, patch_pil)

        return composited_pil


class _CropInpainter:
    """Inpaints a padded crop around the mask and blends the patch back in."""

    model_key = ""
    label = ""
    PROMPT = (
        "Remove all text, including hand-drawn Japanese sound effects and onomatopoeia. "
        "Preserve character line art, screentones, panel borders, and background details "
        "exactly as they appear. Maintain the original contrast and shading, leaving every "
        "area where text or a sound effect was completely blank."
    )
    GUIDANCE_SCALE = 1.0

    MIN_RESOLUTION = 64
    MAX_RESOLUTION = 2048
    RESOLUTION_MULTIPLE = 16
    MAX_INFERENCE_PIXELS = 4_000_000
    PADDING_MULTIPLIER = 2.0

    def __init__(
        self,
        backend: str = "sdnq",
        device: Optional[torch.device] = None,
        num_inference_steps: int = 4,
        luminance_correction: bool = True,
        upscale_small_crops: bool = True,
        verbose: bool = False,
        cloudflare_accounts: str = "",
        colab_server_url: str = "",
    ):
        self.backend = backend.lower()
        self.num_inference_steps = num_inference_steps
        self.luminance_correction = luminance_correction
        self.upscale_small_crops = upscale_small_crops
        self.verbose = verbose
        self.cloudflare_accounts = cloudflare_accounts
        self.colab_server_url = colab_server_url

        self.cf_client = None
        if self.backend == "cloudflare":
            from core.image.cloudflare_client import CloudflareClientManager
            from core.services.credentials import get_secure_cloudflare_accounts

            accounts_text = cloudflare_accounts
            if not accounts_text or any("•" in line for line in accounts_text.splitlines()):
                sec_accs = get_secure_cloudflare_accounts()
                if sec_accs:
                    accounts_text = "\n".join(sec_accs)
            self.cf_client = CloudflareClientManager(accounts_text=accounts_text, verbose=verbose)

        self.colab_client = None
        if self.backend == "remote_colab":
            from core.image.remote_client import RemoteClientManager
            self.colab_client = RemoteClientManager(server_url=colab_server_url, verbose=verbose)

        self.DEVICE = device if device is not None else get_best_device()
        self.DTYPE = get_best_dtype(self.DEVICE)
        self.manager = get_model_manager()
        self.cache = get_cache()
        self.pipeline = None

    def load_models(self):
        raise NotImplementedError

    def unload_models(self):
        raise NotImplementedError

    def _quantize_dimension(self, dim: int) -> int:
        mult = self.RESOLUTION_MULTIPLE
        dim = max(self.MIN_RESOLUTION, min(dim, self.MAX_RESOLUTION))
        return (dim // mult) * mult

    def _expand_bounds_to_min_size(
        self, x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        min_dim = self.MIN_RESOLUTION
        w, h = x2 - x1, y2 - y1
        if w < min_dim:
            diff = min_dim - w
            left = diff // 2
            right = diff - left
            x1 = max(0, x1 - left)
            x2 = min(img_w, x2 + right)
            if x2 - x1 < min_dim:
                if x1 == 0:
                    x2 = min(img_w, min_dim)
                elif x2 == img_w:
                    x1 = max(0, img_w - min_dim)
        if h < min_dim:
            diff = min_dim - h
            top = diff // 2
            bottom = diff - top
            y1 = max(0, y1 - top)
            y2 = min(img_h, y2 + bottom)
            if y2 - y1 < min_dim:
                if y1 == 0:
                    y2 = min(img_h, min_dim)
                elif y2 == img_h:
                    y1 = max(0, img_h - min_dim)
        return x1, y1, x2, y2

    def _prepare_image_for_inference(
        self, image_pil: Image.Image, verbose: bool = False
    ) -> Tuple[Image.Image, int, int]:
        orig_w, orig_h = image_pil.size
        current_pixels = orig_w * orig_h
        if current_pixels <= 0:
            scale = 1.0
            reason = "model-compatible dimensions"
        elif self.upscale_small_crops and current_pixels < 1_048_576:
            target_pixels = 1_048_576
            scale = math.sqrt(target_pixels / current_pixels)
            reason = f"upscale small crop to ~1MP, multiples of {self.RESOLUTION_MULTIPLE}"
        elif current_pixels > self.MAX_INFERENCE_PIXELS:
            scale = math.sqrt(self.MAX_INFERENCE_PIXELS / current_pixels)
            reason = f"4MP cap, multiples of {self.RESOLUTION_MULTIPLE}"
        else:
            scale = 1.0
            reason = "model-compatible dimensions"

        if current_pixels > 0:
            scale = min(scale, self.MAX_RESOLUTION / orig_w, self.MAX_RESOLUTION / orig_h)

        new_w = self._quantize_dimension(int(orig_w * scale))
        new_h = self._quantize_dimension(int(orig_h * scale))
        while new_w * new_h > self.MAX_INFERENCE_PIXELS:
            if new_w >= new_h and new_w > self.MIN_RESOLUTION:
                new_w -= self.RESOLUTION_MULTIPLE
            elif new_h > self.MIN_RESOLUTION:
                new_h -= self.RESOLUTION_MULTIPLE
            else:
                break

        if (new_w, new_h) != (orig_w, orig_h):
            log_message(f"  - Scaling {orig_w}x{orig_h} -> {new_w}x{new_h} ({reason})", verbose=verbose)
            image_pil = image_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return image_pil, orig_w, orig_h

    def _generate_patch(
        self,
        image: Image.Image,
        mask: np.ndarray,
        width: int,
        height: int,
        seed: int,
        verbose: bool,
    ) -> Image.Image:
        if self.backend == "cloudflare":
            if self.cf_client is None:
                raise ModelError("Cloudflare client is not initialized.")
            mask_pil = Image.fromarray((mask.astype(np.uint8) * 255))
            if mask_pil.size != image.size:
                mask_pil = mask_pil.resize(image.size, Image.Resampling.NEAREST)
            return self.cf_client.run_inference(
                model_name=self.model_key,
                image_pil=image,
                mask_pil=mask_pil,
                prompt="clean background, remove text",
                width=width,
                height=height,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.GUIDANCE_SCALE,
            )
        if self.backend == "remote_colab":
            if self.colab_client is None:
                raise ModelError("Colab client is not initialized.")
            mask_pil = Image.fromarray((mask.astype(np.uint8) * 255))
            if mask_pil.size != image.size:
                mask_pil = mask_pil.resize(image.size, Image.Resampling.NEAREST)
            return self.colab_client.run_inference(
                image_pil=image,
                mask_pil=mask_pil,
                prompt=self.PROMPT,
                width=width,
                height=height,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.GUIDANCE_SCALE,
                seed=seed,
                model_name=self.model_key,
            )
        raise NotImplementedError

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
        ocr_params: Optional[Dict] = None,
    ) -> Image.Image:
        from scipy.ndimage import distance_transform_edt

        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        log_message(f"  - {self.label} inpainting...", verbose=verbose)

        ys, xs = np.where(mask_np)
        if len(ys) == 0 or len(xs) == 0:
            return image_pil

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        padding_pixels = int(max(bbox_width, bbox_height) * CONTEXT_PADDING_RATIO)
        padding = int(min(padding_pixels, MAX_CONTEXT_PADDING) * (self.PADDING_MULTIPLIER / 2.0))

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS))

        img_h, img_w = mask_np.shape
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(img_w, x_max + 1 + padding)
        y2 = min(img_h, y_max + 1 + padding)
        x1, y1, x2, y2 = self._expand_bounds_to_min_size(x1, y1, x2, y2, img_w, img_h)

        width = min(self._quantize_dimension(x2 - x1), img_w)
        height = min(self._quantize_dimension(y2 - y1), img_h)
        if x1 + width > img_w:
            x1 = max(0, img_w - width)
        if y1 + height > img_h:
            y1 = max(0, img_h - height)
        x2 = x1 + width
        y2 = y1 + height
        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            return image_pil

        image_cropped_pil = image_pil.crop((x1, y1, x2, y2))
        mask_crop_np = mask_np[y1:y2, x1:x2]

        cache_params = {
            "bbox": (x1, y1, width, height),
            "padding": padding,
            "blur": blur_radius,
            "model": self.model_key,
            "lum_corr": self.luminance_correction,
            "upscale_small": self.upscale_small_crops,
            "max_pixels": self.MAX_INFERENCE_PIXELS,
            "min_size": (self.MIN_RESOLUTION, self.MIN_RESOLUTION),
            "backend": self.backend,
        }
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(seed):
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np

            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                seed,
                self.num_inference_steps,
                0.0,
                self.GUIDANCE_SCALE,
                self.PROMPT,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached inpainting patch", verbose=verbose)

        mask_float = mask_crop_np.astype(np.float32)
        if blur_radius > 0:
            d_out = distance_transform_edt(~mask_crop_np)
            d_in = distance_transform_edt(mask_crop_np)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_for_composite = torch.from_numpy(alpha)[None, ...]
        else:
            mask_for_composite = torch.from_numpy(mask_float)[None, ...]

        if strict_mask_clipping:
            mask_for_composite = mask_for_composite * torch.from_numpy(mask_crop_np.astype(np.float32))

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))

            start_x = max(0, clip_x1 - x1)
            end_x = min(width, clip_x2 - x1)
            start_y = max(0, clip_y1 - y1)
            end_y = min(height, clip_y2 - y1)

            if end_x <= start_x or end_y <= start_y:
                mask_for_composite = torch.zeros_like(mask_for_composite)
            else:
                clipped_mask = torch.zeros_like(mask_for_composite)
                clipped_mask[:, start_y:end_y, start_x:end_x] = mask_for_composite[
                    :, start_y:end_y, start_x:end_x
                ]
                mask_for_composite = clipped_mask

        patch_pil = cached_patch
        if patch_pil is None:
            inference_image, _, _ = self._prepare_image_for_inference(
                image_cropped_pil, verbose=verbose
            )
            inf_w, inf_h = inference_image.size
            if inference_image.mode == "RGBA":
                inference_image = inference_image.convert("RGB")

            generated_patch_pil = self._generate_patch(
                image=inference_image,
                mask=mask_crop_np,
                width=inf_w,
                height=inf_h,
                seed=seed,
                verbose=verbose,
            )

            if generated_patch_pil.size != (width, height):
                patch_pil = generated_patch_pil.resize((width, height), Image.Resampling.LANCZOS)
            else:
                patch_pil = generated_patch_pil

            if self.luminance_correction:
                patch_pil = apply_boundary_luminance_correction(
                    generated_pil=patch_pil,
                    original_crop_pil=image_cropped_pil,
                    mask_crop_np=mask_crop_np,
                    verbose=verbose,
                )

        dest_tensor = torch.from_numpy(
            np.asarray(image_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        src_tensor = torch.from_numpy(
            np.asarray(patch_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)

        dest_channels = dest_tensor.shape[-1]
        src_channels = src_tensor.shape[-1]
        if dest_channels > src_channels:
            padding = torch.ones(
                (*src_tensor.shape[:-1], dest_channels - src_channels),
                device=src_tensor.device,
                dtype=src_tensor.dtype,
            )
            src_tensor = torch.cat([src_tensor, padding], dim=-1)
        elif src_channels > dest_channels:
            src_tensor = src_tensor[..., :dest_channels]

        dest_tensor = dest_tensor.movedim(-1, 1)
        src_tensor = src_tensor.movedim(-1, 1)

        mask_interp = torch.nn.functional.interpolate(
            mask_for_composite.reshape(
                (-1, 1, mask_for_composite.shape[-2], mask_for_composite.shape[-1])
            ),
            size=(src_tensor.shape[2], src_tensor.shape[3]),
            mode="bilinear",
        )

        composited = dest_tensor.clone()
        visible_h = min(src_tensor.shape[2], dest_tensor.shape[2] - y1)
        visible_w = min(src_tensor.shape[3], dest_tensor.shape[3] - x1)
        if visible_h > 0 and visible_w > 0:
            src_portion = src_tensor[:, :, :visible_h, :visible_w]
            mask_portion = mask_interp[:, :, :visible_h, :visible_w]
            dest_portion = composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w]
            composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w] = (
                src_portion * mask_portion + dest_portion * (1 - mask_portion)
            )

        composited = composited.movedim(1, -1)
        composited_pil = Image.fromarray(
            (composited[0].cpu().numpy() * 255).astype("uint8")
        )

        if (
            self.cache.should_use_inpaint_cache(seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, patch_pil)

        return composited_pil


class LamaInpainter(_CropInpainter):
    """Inpainter using the manga-finetuned Big-LaMa, a fast non-diffusion model."""

    model_key = "lama_manga"
    label = "LaMa Manga"

    def __init__(self, device: Optional[torch.device] = None, verbose: bool = False):
        super().__init__(
            backend="torch",
            device=device,
            num_inference_steps=1,
            luminance_correction=False,
            upscale_small_crops=False,
            verbose=verbose,
        )

    def load_models(self):
        if self.pipeline is None:
            self.pipeline = self.manager.load_lama_manga(verbose=self.verbose)

    def unload_models(self):
        self.pipeline = None
        self.manager.unload_lama_manga(verbose=self.verbose)

    def _generate_patch(
        self,
        image: Image.Image,
        mask: np.ndarray,
        width: int,
        height: int,
        seed: int,
        verbose: bool,
    ) -> Image.Image:
        if self.backend in ("cloudflare", "remote_colab"):
            return super()._generate_patch(image, mask, width, height, seed, verbose)
        with self.manager.flux_inference_lock:
            self.load_models()
            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            device = getattr(self.pipeline, "device", self.DEVICE)
            image_np = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            image_t = torch.from_numpy(image_np).permute(2, 0, 1)[None].to(device)
            mask_t = torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
            with torch.inference_mode():
                output = self.pipeline(image_t, mask_t)
            output_np = output[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            return Image.fromarray((output_np * 255).round().astype(np.uint8))


class _EditModelInpainter(_CropInpainter):
    """A reference-image edit model run through sd.cpp, SDNQ, Cloudflare, or Remote Colab."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        huggingface_token: str = "",
        num_inference_steps: int = 4,
        low_vram: bool = False,
        luminance_correction: bool = True,
        upscale_small_crops: bool = True,
        backend: str = "sdnq",
        sdcpp_cache_mode: str = "none",
        sdcpp_diffusion_quant: str = "",
        sdcpp_text_encoder_quant: str = "",
        verbose: bool = False,
        cloudflare_accounts: str = "",
        colab_server_url: str = "",
    ):
        super().__init__(
            backend=backend,
            device=device,
            num_inference_steps=num_inference_steps,
            luminance_correction=luminance_correction,
            upscale_small_crops=upscale_small_crops,
            verbose=verbose,
            cloudflare_accounts=cloudflare_accounts,
            colab_server_url=colab_server_url,
        )
        self.huggingface_token = huggingface_token
        self.low_vram = low_vram
        self.sdcpp_cache_mode = sdcpp_cache_mode
        self.sdcpp_diffusion_quant = sdcpp_diffusion_quant or flux_sdcpp_quant_default(
            self.model_key, "diffusion_model"
        )
        self.sdcpp_text_encoder_quant = (
            sdcpp_text_encoder_quant or flux_sdcpp_text_encoder_default(self.model_key)
        )
        self.sdcpp_assets = None

    def load_models(self):
        if self.pipeline is not None or self.backend in ("cloudflare", "remote_colab"):
            return
        if self.huggingface_token:
            self.manager.set_flux_hf_token(self.huggingface_token)
        if self.backend == "sdcpp":
            self.sdcpp_assets = self.manager.ensure_flux_sdcpp_server(
                self.model_key,
                cache_mode=self.sdcpp_cache_mode,
                diffusion_quant=self.sdcpp_diffusion_quant,
                text_encoder_quant=self.sdcpp_text_encoder_quant,
                num_inference_steps=self.num_inference_steps,
                verbose=self.verbose,
            )
            self.pipeline = self.sdcpp_assets
            return
        self.pipeline = self._load_sdnq_pipeline()

    def unload_models(self):
        self.pipeline = None
        self.sdcpp_assets = None
        self._unload_backend()

    def _load_sdnq_pipeline(self):
        raise NotImplementedError

    def _unload_backend(self):
        if self.backend == "sdcpp":
            self.manager.shutdown_sdcpp_server(self.model_key)

    def _run_sdcpp_inference(
        self, image_pil: Image.Image, width: int, height: int, seed: int, verbose: bool = False
    ) -> Image.Image:
        if self.sdcpp_assets is None:
            raise ModelError(f"{self.label} sd.cpp server is not loaded.")
        payload = {
            "prompt": self.PROMPT,
            "negative_prompt": "",
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "batch_count": 1,
            "ref_images": [pil_to_base64_png(image_pil)],
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": int(self.num_inference_steps),
                "guidance": {
                    "txt_cfg": 1.0,
                    "img_cfg": 1.0,
                    "distilled_guidance": float(self.GUIDANCE_SCALE),
                },
            },
            "output_format": "png",
            "output_compression": 100,
        }
        return run_image_job(self.sdcpp_assets, payload, verbose=verbose, timeout_sec=900)

    def _run_sdnq_inference(
        self, image: Image.Image, width: int, height: int, seed: int, verbose: bool
    ) -> Image.Image:
        raise NotImplementedError

    def _generate_patch(
        self,
        image: Image.Image,
        mask: np.ndarray,
        width: int,
        height: int,
        seed: int,
        verbose: bool,
    ) -> Image.Image:
        if self.backend in ("cloudflare", "remote_colab"):
            return super()._generate_patch(image, mask, width, height, seed, verbose)
        with self.manager.flux_inference_lock:
            self.load_models()
            if self.backend == "sdcpp":
                return self._run_sdcpp_inference(image, width, height, seed, verbose=verbose)
            return self._run_sdnq_inference(image, width, height, seed, verbose=verbose)


class Flux3KleinInpainter(_EditModelInpainter):
    """Inpainter using Flux.3 Image Klein for text removal."""

    model_key = "flux3_klein"
    label = "Flux.3 Image Klein"

    def _load_sdnq_pipeline(self):
        return self.manager.load_flux3_klein_sdnq(low_vram=self.low_vram, verbose=self.verbose)

    def _unload_backend(self):
        if self.backend == "sdcpp":
            self.manager.shutdown_sdcpp_server(self.model_key)
        else:
            self.manager.unload_flux3_klein_models()

    def _run_sdnq_inference(
        self, image: Image.Image, width: int, height: int, seed: int, verbose: bool
    ) -> Image.Image:
        with torch.inference_mode():
            images = self.pipeline(
                prompt=self.PROMPT,
                image=image,
                height=height,
                width=width,
                num_inference_steps=self.num_inference_steps,
                generator=torch.Generator("cpu").manual_seed(seed),
                output="images",
            )
        return images[0].convert("RGB")


class Fibo2Inpainter(_EditModelInpainter):
    """Inpainter using Fibo 2.0 Edit Turbo (sd.cpp only) for text removal."""

    model_key = "fibo2_edit_turbo"
    label = "Fibo 2.0 Edit Turbo"


class QwenImage21Inpainter(_EditModelInpainter):
    """Inpainter using Qwen-Image 2.1 Turbo for text removal."""

    model_key = "qwen_image_2_1_turbo"
    label = "Qwen-Image 2.1 Turbo"
    RESOLUTION_MULTIPLE = 32

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_inference_steps = flux_steps_range(self.model_key)[0]

    def _load_sdnq_pipeline(self):
        return self.manager.load_qwen_image_21_sdnq(low_vram=self.low_vram, verbose=self.verbose)

    def _unload_backend(self):
        if self.backend == "sdcpp":
            self.manager.shutdown_sdcpp_server(self.model_key)
        else:
            self.manager.unload_qwen_image_21_models()

    def _run_sdnq_inference(
        self, image: Image.Image, width: int, height: int, seed: int, verbose: bool
    ) -> Image.Image:
        with torch.inference_mode():
            out = self.pipeline(
                prompt=self.PROMPT,
                image=image,
                width=width,
                height=height,
                output_resolution=math.sqrt(width * height),
                generator=torch.Generator("cpu").manual_seed(seed),
                callback_on_step_end=_interrupt_on_cancel,
            )
        return out.images[0].convert("RGB")


_EDIT_MODEL_INPAINTERS = {
    cls.model_key: cls
    for cls in (Flux3KleinInpainter, Fibo2Inpainter, QwenImage21Inpainter)
}


def apply_boundary_luminance_correction(
    generated_pil: Image.Image,
    original_crop_pil: Image.Image,
    mask_crop_np: np.ndarray,
    verbose: bool = False,
    boundary_width: int = 12,
) -> Image.Image:
    """Match patch luminance and color to surrounding context.

    Uses a local boundary band around the mask to avoid distant margin/gutter
    contamination, applies an additive luminance shift to preserve internal
    contrast without false scaling artifacts, and forces true neutral chroma
    on monochrome manga to eliminate diffusion color casts.

    Args:
        generated_pil: Generated patch from inpainter (at crop size)
        original_crop_pil: Original cropped region
        mask_crop_np: Boolean mask of inpaint region within crop
        verbose: Whether to print verbose output
        boundary_width: Width in pixels of the local reference boundary ring

    Returns:
        Luminance-corrected generated patch
    """
    mask_bool = np.asarray(mask_crop_np, dtype=bool)
    if not np.any(mask_bool):
        return generated_pil

    # Prefer immediate boundary ring to avoid distant gutters/borders skewing statistics
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (boundary_width * 2 + 1, boundary_width * 2 + 1)
    )
    dilated_mask = cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0
    boundary_band = dilated_mask & (~mask_bool)

    ref_mask = (
        boundary_band if np.count_nonzero(boundary_band) >= 32 else (~mask_bool)
    )
    if not np.any(ref_mask):
        return generated_pil

    if original_crop_pil.mode != "RGB":
        original_crop_pil = original_crop_pil.convert("RGB")
    if generated_pil.mode != "RGB":
        generated_pil = generated_pil.convert("RGB")

    original_np = np.asarray(original_crop_pil)
    generated_np = np.asarray(generated_pil).copy()

    orig_lab = cv2.cvtColor(original_np, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_lab = cv2.cvtColor(generated_np, cv2.COLOR_RGB2LAB).astype(np.float32)

    orig_l_mean = float(np.mean(orig_lab[:, :, 0][ref_mask]))
    gen_l_mean = float(np.mean(gen_lab[:, :, 0][ref_mask]))
    l_shift = orig_l_mean - gen_l_mean

    if abs(l_shift) >= 1.0:
        log_message(
            f"  - Luminance correction: L shift {l_shift:+.1f} "
            f"(orig={orig_l_mean:.1f}, gen={gen_l_mean:.1f})",
            verbose=verbose,
        )
        gen_lab[:, :, 0][mask_bool] = np.clip(
            gen_lab[:, :, 0][mask_bool] + l_shift, 0, 255
        )

    # Force true neutral chroma on monochrome content; neutralize drift on color content
    orig_a = orig_lab[:, :, 1][ref_mask]
    orig_b = orig_lab[:, :, 2][ref_mask]
    is_monochrome = (
        np.all(np.abs(orig_a - 128.0) < 4.0)
        and np.all(np.abs(orig_b - 128.0) < 4.0)
    )
    if is_monochrome:
        gen_lab[:, :, 1][mask_bool] = 128.0
        gen_lab[:, :, 2][mask_bool] = 128.0
    else:
        for ch in (1, 2):
            orig_ch_mean = float(np.mean(orig_lab[:, :, ch][ref_mask]))
            gen_ch_mean = float(np.mean(gen_lab[:, :, ch][ref_mask]))
            ch_shift = orig_ch_mean - gen_ch_mean
            if abs(ch_shift) > 1.0:
                gen_lab[:, :, ch][mask_bool] = np.clip(
                    gen_lab[:, :, ch][mask_bool] + ch_shift, 0, 255
                )

    corrected_np = cv2.cvtColor(
        np.clip(gen_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB
    )
    return Image.fromarray(corrected_np)


class FluxKleinInpainter:
    """Inpainter using Flux.2 Klein models for text removal.

    Unlike FluxKontextInpainter, this works on CPU/ROCm/MPS without Nunchaku.
    Uses FP8 quantized models for reduced memory usage.
    """

    # Parameters for Klein models (distilled, optimized)
    KLEIN_MAX_STEPS = 12  # Max steps for Klein models
    KLEIN_DEFAULT_STEPS = 4  # Recommended default
    KLEIN_GUIDANCE_SCALE = 1.0  # Fixed CFG for Klein
    KLEIN_PROMPT = (
        "Remove all text, including hand-drawn Japanese sound effects and onomatopoeia. "
        "Preserve character line art, screentones, panel borders, and background details "
        "exactly as they appear. Maintain the original contrast and shading, leaving every "
        "area where text or a sound effect was completely blank."
    )

    # Resolution constraints: 64x64 to 2048x2048, multiple of 16
    MIN_RESOLUTION = 64
    MAX_RESOLUTION = 2048
    RESOLUTION_MULTIPLE = 16
    MAX_INFERENCE_PIXELS = 4_000_000
    KLEIN_PADDING_MULTIPLIER = 2.0  # Double padding vs Kontext for more context

    def __init__(
        self,
        variant: str = "4b",
        device: Optional[torch.device] = None,
        huggingface_token: str = "",
        num_inference_steps: int = 4,
        low_vram: bool = False,
        luminance_correction: bool = True,
        upscale_small_crops: bool = True,
        backend: str = "sdnq",
        sdcpp_cache_mode: str = "none",
        sdcpp_diffusion_quant: str = "",
        sdcpp_text_encoder_quant: str = "",
        verbose: bool = False,
        cloudflare_accounts: str = "",
        colab_server_url: str = "",
    ):
        """Initialize the Flux Klein Inpainter.

        Args:
            variant: Model variant - "9b", "4b", "dev", or "sd_inpainting" (default: "4b")
            device: PyTorch device to use. Auto-detects if None.
            huggingface_token: HuggingFace token (required for 9B gated repo).
            num_inference_steps: Number of denoising steps (1-12, default: 4).
            low_vram: If True, use sequential CPU offload for SDNQ.
            luminance_correction: If True, match patch luminance to surrounding context.
            upscale_small_crops: If True, scale small crops to ~1MP before inference.
            backend: "sdnq" for Diffusers/SDNQ, "sdcpp" for stable-diffusion.cpp, "cloudflare", or "remote_colab".
            sdcpp_cache_mode: sd.cpp cache mode to use when backend is "sdcpp".
            sdcpp_diffusion_quant: Flux sd.cpp diffusion model quant.
            sdcpp_text_encoder_quant: Flux sd.cpp Qwen text encoder quant.
            verbose: Whether to print verbose logging.
            cloudflare_accounts: Multi-line string of ACCOUNT_ID:API_TOKEN for Cloudflare.
            colab_server_url: URL to remote Colab server (e.g. https://xxx.trycloudflare.com).
        """
        self.variant = variant.lower()
        if self.variant not in ("9b", "4b", "dev", "sd_inpainting"):
            raise ValueError(
                f"Invalid variant '{variant}'. Must be '9b', '4b', 'dev', or 'sd_inpainting'."
            )
        self.model_key = f"flux_klein_{self.variant}" if self.variant in ("4b", "9b") else self.variant
        self.label = f"Flux.2 Klein {self.variant.upper()}"

        self.backend = backend.lower()
        if self.backend not in ("sdnq", "sdcpp", "cloudflare", "remote_colab"):
            raise ValueError(
                f"Invalid backend '{backend}'. Must be 'sdnq', 'sdcpp', 'cloudflare', or 'remote_colab'."
            )

        self.num_inference_steps = num_inference_steps
        self.low_vram = low_vram
        self.luminance_correction = luminance_correction
        self.upscale_small_crops = upscale_small_crops
        self.sdcpp_cache_mode = sdcpp_cache_mode
        _model_key = f"flux_klein_{self.variant}" if self.variant in ("4b", "9b") else "flux_klein_4b"
        self.sdcpp_diffusion_quant = sdcpp_diffusion_quant or flux_sdcpp_quant_default(
            _model_key, "diffusion_model"
        )
        self.sdcpp_text_encoder_quant = (
            sdcpp_text_encoder_quant or flux_sdcpp_text_encoder_default(_model_key)
        )
        self.verbose = verbose
        self.cloudflare_accounts = cloudflare_accounts
        self.cf_client = None
        if self.backend == "cloudflare":
            from core.image.cloudflare_client import CloudflareClientManager
            from core.services.credentials import get_secure_cloudflare_accounts

            accounts_text = cloudflare_accounts
            if not accounts_text or any("•" in line for line in accounts_text.splitlines()):
                sec_accs = get_secure_cloudflare_accounts()
                if sec_accs:
                    accounts_text = "\n".join(sec_accs)

            self.cf_client = CloudflareClientManager(
                accounts_text=accounts_text, verbose=verbose
            )

        self.colab_server_url = colab_server_url
        self.colab_client = None
        if self.backend == "remote_colab":
            from core.image.remote_client import RemoteClientManager

            self.colab_client = RemoteClientManager(
                server_url=colab_server_url, verbose=verbose
            )

        self.DEVICE = device if device is not None else get_best_device()
        self.DTYPE = get_best_dtype(self.DEVICE)
        self.huggingface_token = huggingface_token
        self.manager = get_model_manager()
        self.cache = get_cache()
        self.pipeline = None
        self.sdcpp_assets = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

    def load_models(self):
        """Load Flux Klein models via model manager."""
        if self.backend in ("cloudflare", "remote_colab"):
            return

        if self.pipeline is not None:
            return

        if self.huggingface_token:
            self.manager.set_flux_hf_token(self.huggingface_token)

        if self.backend == "sdcpp":
            self.sdcpp_assets = self.manager.ensure_flux_sdcpp_server(
                f"flux_klein_{self.variant}",
                cache_mode=self.sdcpp_cache_mode,
                diffusion_quant=self.sdcpp_diffusion_quant,
                text_encoder_quant=self.sdcpp_text_encoder_quant,
                num_inference_steps=self.num_inference_steps,
                verbose=self.verbose,
            )
            self.pipeline = self.sdcpp_assets
            return

        if self.variant == "9b":
            self.pipeline = self.manager.load_flux_klein_9b(
                low_vram=self.low_vram, verbose=self.verbose
            )
        else:
            self.pipeline = self.manager.load_flux_klein_4b(
                low_vram=self.low_vram, verbose=self.verbose
            )

    def unload_models(self):
        """Unload Flux.2 Klein models via model manager to free up memory."""
        if self.backend in ("cloudflare", "remote_colab"):
            return

        self.pipeline = None
        self.sdcpp_assets = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None
        if self.backend == "sdcpp":
            self.manager.shutdown_sdcpp_server(f"flux_klein_{self.variant}")
        else:
            self.manager.unload_flux_klein_models()

    def _get_prompt_embeddings(self, device: torch.device, verbose: bool = False):
        if self._prompt_embeds_cpu is None:
            embed_path = (
                self.manager.flux_cache_dir
                / "embeddings"
                / f"flux{self.variant.lower()}_manga_embeds.pt"
            )
            if embed_path.exists():
                log_message(
                    f"  - Loading precomputed Flux.2 Klein {self.variant.upper()} prompt embeddings from {embed_path.name}",
                    verbose=verbose,
                )
                loaded_embeds = torch.load(embed_path, map_location="cpu")
                if isinstance(loaded_embeds, dict):
                    self._prompt_embeds_cpu = loaded_embeds.get(
                        "prompt_embeds", loaded_embeds.get("embeds")
                    )
                else:
                    self._prompt_embeds_cpu = loaded_embeds
                self._pooled_prompt_embeds_cpu = None
            else:
                log_message("  - Encoding Flux.2 Klein prompt embeddings", verbose=verbose)
                prompt_embeds, pooled_prompt_embeds = _encode_flux_prompt(
                    self.pipeline, self.KLEIN_PROMPT, device
                )
                self._prompt_embeds_cpu = _prompt_value_to_cpu(prompt_embeds)
                self._pooled_prompt_embeds_cpu = _prompt_value_to_cpu(pooled_prompt_embeds)
        else:
            log_message("  - Reusing Flux.2 Klein prompt embeddings", verbose=verbose)

        embed_val = _prompt_value_to_device(self._prompt_embeds_cpu, device)
        if isinstance(embed_val, torch.Tensor) and hasattr(self, "DTYPE") and self.DTYPE is not None:
            embed_val = embed_val.to(dtype=self.DTYPE)

        pooled_val = _prompt_value_to_device(self._pooled_prompt_embeds_cpu, device)
        if isinstance(pooled_val, torch.Tensor) and hasattr(self, "DTYPE") and self.DTYPE is not None:
            pooled_val = pooled_val.to(dtype=self.DTYPE)

        return (embed_val, pooled_val)

    def _quantize_dimension(self, dim: int) -> int:
        """Quantize dimension to be a multiple of RESOLUTION_MULTIPLE within allowed range."""
        dim = max(self.MIN_RESOLUTION, min(self.MAX_RESOLUTION, dim))
        return (dim // self.RESOLUTION_MULTIPLE) * self.RESOLUTION_MULTIPLE

    def _expand_bounds_to_min_size(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        img_w: int,
        img_h: int,
    ) -> Tuple[int, int, int, int]:
        target_w = min(self.MIN_RESOLUTION, img_w)
        target_h = min(self.MIN_RESOLUTION, img_h)

        width = x2 - x1
        if width < target_w:
            extra = target_w - width
            x1 = max(0, x1 - extra // 2)
            x2 = min(img_w, x2 + extra - extra // 2)
            if x2 - x1 < target_w:
                if x1 == 0:
                    x2 = min(img_w, target_w)
                else:
                    x1 = max(0, img_w - target_w)

        height = y2 - y1
        if height < target_h:
            extra = target_h - height
            y1 = max(0, y1 - extra // 2)
            y2 = min(img_h, y2 + extra - extra // 2)
            if y2 - y1 < target_h:
                if y1 == 0:
                    y2 = min(img_h, target_h)
                else:
                    y1 = max(0, img_h - target_h)

        return x1, y1, x2, y2

    def _compute_luminance_stats(
        self, image_np: np.ndarray, mask_np: np.ndarray
    ) -> Tuple[float, float]:
        """Compute mean and std of luminance (LAB L channel) for masked pixels."""
        if not np.any(mask_np):
            return 127.5, 30.0

        lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
        l_values = lab[:, :, 0][mask_np].astype(np.float32)

        return float(np.mean(l_values)), float(np.std(l_values)) + 1e-6

    @staticmethod
    def _apply_luminance_correction(
        generated_pil: Image.Image,
        original_crop_pil: Image.Image,
        mask_crop_np: np.ndarray,
        verbose: bool = False,
        boundary_width: int = 12,
    ) -> Image.Image:
        return apply_boundary_luminance_correction(
            generated_pil=generated_pil,
            original_crop_pil=original_crop_pil,
            mask_crop_np=mask_crop_np,
            verbose=verbose,
            boundary_width=boundary_width,
        )

    def _match_luminance(
        self,
        generated_pil: Image.Image,
        original_crop_pil: Image.Image,
        mask_crop_np: np.ndarray,
        verbose: bool = False,
    ) -> Image.Image:
        """Compatibility wrapper for _apply_luminance_correction."""
        return self._apply_luminance_correction(
            generated_pil=generated_pil,
            original_crop_pil=original_crop_pil,
            mask_crop_np=mask_crop_np,
            verbose=verbose,
        )

    def _prepare_image_for_inference(
        self,
        image_pil: Image.Image,
        verbose: bool = False,
    ) -> Tuple[Image.Image, int, int]:
        """Prepare image for Klein inference.

        Optionally scales the image to approximately 1 megapixel while maintaining
        aspect ratio. When that scaling is disabled, large crops are still capped
        to 4MP. Dimensions are always kept within model constraints.

        Args:
            image_pil: Input PIL image
            verbose: Whether to print verbose output

        Returns:
            Tuple of (prepared image, original width, original height)
        """
        orig_w, orig_h = image_pil.size
        current_pixels = orig_w * orig_h

        if current_pixels <= 0:
            scale = 1.0
            reason = "model-compatible dimensions"
        elif self.upscale_small_crops and current_pixels < 1_048_576:
            target_pixels = 1_048_576  # 2^20 = 1024x1024
            scale = math.sqrt(target_pixels / current_pixels)
            reason = "upscale small crop to ~1MP, multiples of 16"
        elif current_pixels > self.MAX_INFERENCE_PIXELS:
            scale = math.sqrt(self.MAX_INFERENCE_PIXELS / current_pixels)
            reason = "4MP cap, multiples of 16"
        else:
            scale = 1.0
            reason = "model-compatible dimensions"

        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        new_w = self._quantize_dimension(new_w)
        new_h = self._quantize_dimension(new_h)
        while new_w * new_h > self.MAX_INFERENCE_PIXELS:
            if new_w >= new_h and new_w > self.MIN_RESOLUTION:
                new_w -= self.RESOLUTION_MULTIPLE
            elif new_h > self.MIN_RESOLUTION:
                new_h -= self.RESOLUTION_MULTIPLE
            else:
                break

        if (new_w, new_h) != (orig_w, orig_h):
            log_message(
                f"  - Scaling {orig_w}x{orig_h} -> {new_w}x{new_h} ({reason})",
                verbose=verbose,
            )
            image_pil = image_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return image_pil, orig_w, orig_h

    def _run_sdcpp_inference(
        self,
        image_pil: Image.Image,
        width: int,
        height: int,
        seed: int,
        verbose: bool = False,
    ) -> Image.Image:
        if self.sdcpp_assets is None:
            raise ModelError("Flux.2 Klein sd.cpp server is not loaded.")

        payload = {
            "prompt": self.KLEIN_PROMPT,
            "negative_prompt": "",
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "batch_count": 1,
            "ref_images": [pil_to_base64_png(image_pil)],
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": int(self.num_inference_steps),
                "guidance": {
                    "txt_cfg": 1.0,
                    "img_cfg": 1.0,
                    "distilled_guidance": float(self.KLEIN_GUIDANCE_SCALE),
                },
            },
            "output_format": "png",
            "output_compression": 100,
        }
        return run_image_job(
            self.sdcpp_assets, payload, verbose=verbose, timeout_sec=900
        )

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
        ocr_params: Optional[Dict] = None,
    ) -> Image.Image:
        """Inpaint a specific mask region in the image using Flux.2 Klein.

        Args:
            image_pil: PIL Image to inpaint
            mask_np: Numpy mask array (H, W) with True for areas to inpaint
            seed: Random seed for inference
            verbose: Whether to print verbose output
            strict_mask_clipping: When True, ensure compositing is limited to the
                original mask extent
            composite_clip_bbox: Optional (x1, y1, x2, y2) bbox to clip the final
                composite mask to
            ocr_params: Optional OCR parameters dict for cache key generation

        Returns:
            PIL.Image: The inpainted image
        """
        from scipy.ndimage import distance_transform_edt

        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        log_message(
            f"  - Flux.2 Klein {self.variant.upper()} inpainting...", verbose=verbose
        )

        ys, xs = np.where(mask_np)
        if len(ys) == 0 or len(xs) == 0:
            return image_pil

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        # Calculate context padding (+200px cap instead of 80px)
        padding_pixels = int(max(bbox_width, bbox_height) * CONTEXT_PADDING_RATIO)
        padding = int(min(padding_pixels, MAX_CONTEXT_PADDING))

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS))

        img_h, img_w = mask_np.shape
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(img_w, x_max + 1 + padding)
        y2 = min(img_h, y_max + 1 + padding)
        x1, y1, x2, y2 = self._expand_bounds_to_min_size(x1, y1, x2, y2, img_w, img_h)

        width = min(self._quantize_dimension(x2 - x1), img_w)
        height = min(self._quantize_dimension(y2 - y1), img_h)

        if x1 + width > img_w:
            x1 = max(0, img_w - width)
        if y1 + height > img_h:
            y1 = max(0, img_h - height)
        x2 = x1 + width
        y2 = y1 + height
        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            log_message(
                f"  - Region has invalid size ({width}x{height}), skipping",
                verbose=verbose,
            )
            return image_pil

        log_message(
            f"  - Processing region at ({x1}, {y1}) size {width}x{height}",
            verbose=verbose,
        )

        image_cropped_pil = image_pil.crop((x1, y1, x2, y2))
        mask_crop_np = mask_np[y1:y2, x1:x2]

        # Build cache parameters
        cache_params = {
            "bbox": (x1, y1, width, height),
            "padding": padding,
            "blur": blur_radius,
            "variant": self.variant,
            "lum_corr": self.luminance_correction,
            "upscale_small": self.upscale_small_crops,
            "max_pixels": self.MAX_INFERENCE_PIXELS,
            "min_size": (self.MIN_RESOLUTION, self.MIN_RESOLUTION),
            "backend": self.backend,
        }
        if self.backend == "sdcpp":
            cache_params["sdcpp_cache"] = self.sdcpp_cache_mode
            cache_params["sdcpp_diffusion_quant"] = self.sdcpp_diffusion_quant
            cache_params["sdcpp_text_encoder_quant"] = self.sdcpp_text_encoder_quant
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(seed):
            # Downsample mask signature to reduce sensitivity to minor jitter
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np

            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                seed,
                self.num_inference_steps,
                0.0,  # Klein doesn't use residual_diff_threshold
                self.KLEIN_GUIDANCE_SCALE,
                self.KLEIN_PROMPT,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached inpainting patch", verbose=verbose)

        mask_float = mask_crop_np.astype(np.float32)
        if blur_radius > 0:
            d_out = distance_transform_edt(~mask_crop_np)
            d_in = distance_transform_edt(mask_crop_np)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_for_composite = torch.from_numpy(alpha)[None, ...]
        else:
            mask_for_composite = torch.from_numpy(mask_float)[None, ...]

        if strict_mask_clipping:
            original_mask_crop = torch.from_numpy(mask_crop_np.astype(np.float32))
            mask_for_composite = mask_for_composite * original_mask_crop

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))

            start_x = max(0, clip_x1 - x1)
            end_x = min(width, clip_x2 - x1)
            start_y = max(0, clip_y1 - y1)
            end_y = min(height, clip_y2 - y1)

            if end_x <= start_x or end_y <= start_y:
                mask_for_composite = torch.zeros_like(mask_for_composite)
            else:
                clipped_mask = torch.zeros_like(mask_for_composite)
                clipped_mask[:, start_y:end_y, start_x:end_x] = mask_for_composite[
                    :, start_y:end_y, start_x:end_x
                ]
                mask_for_composite = clipped_mask

        patch_pil = cached_patch

        if patch_pil is None:
            inference_image, _, _ = self._prepare_image_for_inference(
                image_cropped_pil,
                verbose=verbose,
            )
            inference_w, inference_h = inference_image.size

            if inference_image.mode == "RGBA":
                inference_image = inference_image.convert("RGB")

            log_message("  - Running inference...", verbose=verbose)

            if self.backend == "cloudflare":
                if self.cf_client is None:
                    raise ModelError("Cloudflare client is not initialized.")
                mask_pil = Image.fromarray((mask_crop_np.astype(np.uint8) * 255))
                if mask_pil.size != inference_image.size:
                    mask_pil = mask_pil.resize(inference_image.size, Image.Resampling.NEAREST)
                model_key = (
                    f"flux_klein_{self.variant}"
                    if self.variant in ("4b", "9b")
                    else ("flux_dev" if self.variant == "dev" else "sd_inpainting")
                )
                generated_patch_pil = self.cf_client.run_inference(
                    model_name=model_key,
                    image_pil=inference_image,
                    mask_pil=mask_pil,
                    prompt="clean background, remove text",
                    width=inference_w,
                    height=inference_h,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.KLEIN_GUIDANCE_SCALE,
                )
            elif self.backend == "remote_colab":
                if self.colab_client is None:
                    raise ModelError("Colab client is not initialized.")
                mask_pil = Image.fromarray((mask_crop_np.astype(np.uint8) * 255))
                if mask_pil.size != inference_image.size:
                    mask_pil = mask_pil.resize(inference_image.size, Image.Resampling.NEAREST)
                model_key = (
                    f"flux_klein_{self.variant}"
                    if self.variant in ("4b", "9b")
                    else ("flux_dev" if self.variant == "dev" else "sd_inpainting")
                )
                generated_patch_pil = self.colab_client.run_inference(
                    image_pil=inference_image,
                    mask_pil=mask_pil,
                    prompt=self.KLEIN_PROMPT,
                    width=inference_w,
                    height=inference_h,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.KLEIN_GUIDANCE_SCALE,
                    seed=seed,
                    model_name=model_key,
                )
            else:
                with self.manager.flux_inference_lock:
                    self.load_models()

                    if self.pipeline is None:
                        log_message(
                            f"Warning: Flux Klein {self.variant.upper()} pipeline unavailable.",
                            always_print=True,
                        )
                        return image_pil

                    if self.backend == "sdcpp":
                        generated_patch_pil = self._run_sdcpp_inference(
                            inference_image,
                            inference_w,
                            inference_h,
                            seed,
                            verbose=verbose or self.verbose,
                        )
                    else:
                        with torch.inference_mode():
                            gen = torch.Generator(device=self.DEVICE).manual_seed(seed)
                        prompt_device = _pipeline_execution_device(
                            self.pipeline, self.DEVICE
                        )
                        prompt_embeds, pooled_prompt_embeds = (
                            self._get_prompt_embeddings(
                                prompt_device, verbose=verbose or self.verbose
                            )
                        )
                        out = self.pipeline(
                            **_flux_prompt_kwargs(
                                prompt_embeds,
                                pooled_prompt_embeds,
                                include_pooled=False,
                            ),
                            image=inference_image,
                            height=inference_h,
                            width=inference_w,
                            guidance_scale=self.KLEIN_GUIDANCE_SCALE,
                            num_inference_steps=self.num_inference_steps,
                            generator=gen,
                        )
                        generated_patch_pil = out.images[0]

            if (inference_w, inference_h) != (width, height):
                patch_pil = generated_patch_pil.resize(
                    (width, height), Image.Resampling.LANCZOS
                )
            else:
                patch_pil = generated_patch_pil

            if self.luminance_correction:
                patch_pil = self._match_luminance(
                    generated_pil=patch_pil,
                    original_crop_pil=image_cropped_pil,
                    mask_crop_np=mask_crop_np,
                    verbose=verbose,
                )

        dest_tensor = torch.from_numpy(
            np.asarray(image_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        src_tensor = torch.from_numpy(
            np.asarray(patch_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)

        # Fix channel mismatch (e.g. RGBA destination vs RGB source)
        dest_channels = dest_tensor.shape[-1]
        src_channels = src_tensor.shape[-1]

        if dest_channels > src_channels:
            padding = torch.ones(
                (*src_tensor.shape[:-1], dest_channels - src_channels),
                device=src_tensor.device,
                dtype=src_tensor.dtype,
            )
            src_tensor = torch.cat([src_tensor, padding], dim=-1)
        elif src_channels > dest_channels:
            src_tensor = src_tensor[..., :dest_channels]

        # Use FluxKontextInpainter's composite method (same logic)
        dest_tensor = dest_tensor.movedim(-1, 1)
        src_tensor = src_tensor.movedim(-1, 1)

        mask_interp = torch.nn.functional.interpolate(
            mask_for_composite.reshape(
                (-1, 1, mask_for_composite.shape[-2], mask_for_composite.shape[-1])
            ),
            size=(src_tensor.shape[2], src_tensor.shape[3]),
            mode="bilinear",
        )

        composited = dest_tensor.clone()
        visible_h = min(src_tensor.shape[2], dest_tensor.shape[2] - y1)
        visible_w = min(src_tensor.shape[3], dest_tensor.shape[3] - x1)

        if visible_h > 0 and visible_w > 0:
            src_portion = src_tensor[:, :, :visible_h, :visible_w]
            mask_portion = mask_interp[:, :, :visible_h, :visible_w]
            dest_portion = composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w]

            blended = src_portion * mask_portion + dest_portion * (1 - mask_portion)
            composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w] = blended

        composited = composited.movedim(1, -1)
        composited_pil = Image.fromarray(
            (composited[0].cpu().numpy() * 255).astype("uint8")
        )

        # Save to cache if generated (not from cache)
        if (
            self.cache.should_use_inpaint_cache(seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, patch_pil)

        return composited_pil


API_ERASE_DEFAULT_PROMPT = (
    "Erase all text, lettering, and sound effect characters in this manga/comic image "
    "and seamlessly reconstruct the underlying artwork, screentones, lines, and background. "
    "Do not add any new text. Keep all other artwork, lines, colors, and details identical."
)


def _expand_crop_to_aspect_ratio(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    target_ar: float,
) -> tuple[int, int, int, int]:
    """Expand (x1, y1, x2, y2) within page bounds toward `target_ar` without shrinking."""
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    cur_ar = w / h
    if cur_ar < target_ar:
        desired_w = min(img_w, round(h * target_ar))
        extra = max(0, desired_w - w)
        x1 = max(0, x1 - extra // 2)
        x2 = min(img_w, x1 + desired_w)
        x1 = max(0, x2 - desired_w)
    elif cur_ar > target_ar:
        desired_h = min(img_h, round(w / target_ar))
        extra = max(0, desired_h - h)
        y1 = max(0, y1 - extra // 2)
        y2 = min(img_h, y1 + desired_h)
        y1 = max(0, y2 - desired_h)
    return x1, y1, x2, y2


def _pad_to_aspect_ratio(
    image: Image.Image, target_ar: float
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Edge-replicate pad `image` to exact `target_ar` when page edges clip expansion."""
    w, h = image.size
    if w <= 0 or h <= 0:
        return image, (0, 0, 0, 0)
    cur_ar = w / h
    if abs(cur_ar / target_ar - 1.0) <= 0.02:
        return image, (0, 0, 0, 0)

    pad_l = pad_r = pad_t = pad_b = 0
    if cur_ar < target_ar:
        desired_w = round(h * target_ar)
        extra = max(0, desired_w - w)
        pad_l = extra // 2
        pad_r = extra - pad_l
    else:
        desired_h = round(w / target_ar)
        extra = max(0, desired_h - h)
        pad_t = extra // 2
        pad_b = extra - pad_t

    rgb = np.asarray(image.convert("RGB"))
    padded = cv2.copyMakeBorder(rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return Image.fromarray(padded), (pad_l, pad_t, pad_r, pad_b)


class ApiInpainter:
    """Inpainter backed by remote multimodal image-editing APIs (Google, OpenAI, OpenRouter)."""

    model_key = "api"
    MIN_CROP_SIDE = 256
    MAX_INPUT_SIDE = 2048
    PADDING_MULTIPLIER = 1.5

    def __init__(
        self,
        *,
        provider: str,
        model_name: str,
        api_key: str,
        luminance_correction: bool = True,
        verbose: bool = False,
    ):
        self.provider = provider
        self.api_model = model_name
        self.api_key = api_key
        self.luminance_correction = luminance_correction
        self.verbose = verbose
        self.backend = "api"
        self.label = f"{provider} ({model_name})"
        self.cache = get_cache()

    def load_models(self):
        return None

    def unload_models(self):
        return None

    def compute_crop_bounds(
        self,
        mask_np: np.ndarray,
    ) -> tuple[int, int, int, int, str | None, int, int]:
        img_h, img_w = mask_np.shape
        ys, xs = np.where(mask_np)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS))

        ratios = supported_aspect_ratios(self.provider, self.api_model)

        padding_pixels = int(max(bbox_width, bbox_height) * CONTEXT_PADDING_RATIO)
        padding = int(
            min(padding_pixels, MAX_CONTEXT_PADDING) * self.PADDING_MULTIPLIER
        )
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(img_w, x_max + 1 + padding)
        y2 = min(img_h, y_max + 1 + padding)

        target_min = min(self.MIN_CROP_SIDE, img_w)
        if x2 - x1 < target_min:
            extra = target_min - (x2 - x1)
            x1 = max(0, x1 - extra // 2)
            x2 = min(img_w, x1 + target_min)
            x1 = max(0, x2 - target_min)

        target_min_h = min(self.MIN_CROP_SIDE, img_h)
        if y2 - y1 < target_min_h:
            extra = target_min_h - (y2 - y1)
            y1 = max(0, y1 - extra // 2)
            y2 = min(img_h, y1 + target_min_h)
            y1 = max(0, y2 - target_min_h)

        aspect_ratio = closest_aspect_ratio(x2 - x1, y2 - y1, ratios)
        if aspect_ratio:
            rw, rh = aspect_ratio.split(":", 1)
            target_ar = float(rw) / float(rh)
            x1, y1, x2, y2 = _expand_crop_to_aspect_ratio(
                x1, y1, x2, y2, img_w, img_h, target_ar
            )
        else:
            ar_bounds = supported_aspect_ratio_bounds(self.provider, self.api_model)
            if ar_bounds is not None:
                min_ar, max_ar = ar_bounds
                cur_ar = (x2 - x1) / max(1, y2 - y1)
                if cur_ar < min_ar:
                    x1, y1, x2, y2 = _expand_crop_to_aspect_ratio(
                        x1, y1, x2, y2, img_w, img_h, min_ar
                    )
                elif cur_ar > max_ar:
                    x1, y1, x2, y2 = _expand_crop_to_aspect_ratio(
                        x1, y1, x2, y2, img_w, img_h, max_ar
                    )

        return x1, y1, x2, y2, aspect_ratio, padding, blur_radius

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: tuple[int, int, int, int] | None = None,
        ocr_params: dict | None = None,
    ) -> Image.Image:
        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        img_h, img_w = mask_np.shape
        x1, y1, x2, y2, aspect_ratio, padding, blur_radius = self.compute_crop_bounds(
            mask_np
        )
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return image_pil

        log_message(
            f"  - {self.label} API inpaint at ({x1}, {y1}) size {width}x{height}"
            + (f" (AR {aspect_ratio})" if aspect_ratio else ""),
            verbose=verbose,
        )

        image_cropped_pil = image_pil.crop((x1, y1, x2, y2))
        mask_crop_np = mask_np[y1:y2, x1:x2]

        cache_params: dict = {
            "bbox": (x1, y1, width, height),
            "padding": padding,
            "blur": blur_radius,
            "model": self.model_key,
            "api_provider": self.provider,
            "api_model": self.api_model,
            "lum_corr": self.luminance_correction,
            "aspect_ratio": aspect_ratio,
        }
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_seed = 1
        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(cache_seed):
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np
            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                cache_seed,
                1,
                0.0,
                1.0,
                API_ERASE_DEFAULT_PROMPT,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached API inpainting patch", verbose=verbose)

        patch_pil = cached_patch
        if patch_pil is None:
            raise_if_cancelled()
            send_image = image_cropped_pil.convert("RGB")
            pad_l = pad_t = pad_r = pad_b = 0
            pad_target_ar: float | None = None
            if aspect_ratio:
                rw, rh = aspect_ratio.split(":", 1)
                pad_target_ar = float(rw) / float(rh)
            else:
                ar_bounds = supported_aspect_ratio_bounds(self.provider, self.api_model)
                if ar_bounds is not None:
                    min_ar, max_ar = ar_bounds
                    cur_ar = send_image.width / max(1, send_image.height)
                    if cur_ar < min_ar:
                        pad_target_ar = min_ar
                    elif cur_ar > max_ar:
                        pad_target_ar = max_ar
            if pad_target_ar is not None:
                send_image, (pad_l, pad_t, pad_r, pad_b) = _pad_to_aspect_ratio(
                    send_image, pad_target_ar
                )
            padded_w, padded_h = send_image.size

            longest = max(padded_w, padded_h)
            if longest > self.MAX_INPUT_SIDE:
                scale = self.MAX_INPUT_SIDE / longest
                send_image = send_image.resize(
                    (max(1, round(padded_w * scale)), max(1, round(padded_h * scale))),
                    Image.Resampling.LANCZOS,
                )

            edited_pil = call_image_edit_endpoint(
                provider=self.provider,
                api_key=self.api_key,
                model_name=self.api_model,
                image=send_image,
                prompt=API_ERASE_DEFAULT_PROMPT,
                aspect_ratio=aspect_ratio,
                debug=verbose,
            )
            raise_if_cancelled()

            if edited_pil.size != (padded_w, padded_h):
                edited_pil = edited_pil.resize(
                    (padded_w, padded_h), Image.Resampling.LANCZOS
                )
            if pad_l or pad_t or pad_r or pad_b:
                edited_pil = edited_pil.crop(
                    (pad_l, pad_t, pad_l + width, pad_t + height)
                )
            patch_pil = edited_pil

            if self.luminance_correction:
                patch_pil = apply_boundary_luminance_correction(
                    generated_pil=patch_pil,
                    original_crop_pil=image_cropped_pil,
                    mask_crop_np=mask_crop_np,
                    verbose=verbose,
                )

        if blur_radius > 0:
            d_out = distance_transform_edt(~mask_crop_np)
            d_in = distance_transform_edt(mask_crop_np)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_for_composite = alpha
        else:
            mask_for_composite = mask_crop_np.astype(np.float32)

        if strict_mask_clipping:
            mask_for_composite = mask_for_composite * mask_crop_np.astype(np.float32)

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))
            sx = max(0, clip_x1 - x1)
            ex = min(width, clip_x2 - x1)
            sy = max(0, clip_y1 - y1)
            ey = min(height, clip_y2 - y1)
            clipped = np.zeros_like(mask_for_composite)
            if ex > sx and ey > sy:
                clipped[sy:ey, sx:ex] = mask_for_composite[sy:ey, sx:ex]
            mask_for_composite = clipped

        dest_np = np.asarray(image_pil.convert("RGB"), dtype=np.float32)
        src_np = np.asarray(patch_pil.convert("RGB"), dtype=np.float32)
        out_np = dest_np.copy()
        a = mask_for_composite[..., None]
        out_np[y1:y2, x1:x2] = src_np * a + dest_np[y1:y2, x1:x2] * (1.0 - a)
        composited_pil = Image.fromarray(np.clip(out_np, 0, 255).round().astype(np.uint8))

        if (
            self.cache.should_use_inpaint_cache(cache_seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, patch_pil)

        return composited_pil


def make_flux_inpainter(
    method: str,
    *,
    device: torch.device | None = None,
    huggingface_token: str = "",
    num_inference_steps: int = 4,
    backend: str = "sdnq",
    low_vram: bool = True,
    residual_diff_threshold: float = 0.15,
    luminance_correction: bool = True,
    upscale_small_crops: bool = True,
    sdcpp_cache_mode: str = "step-skip",
    sdcpp_diffusion_quant: str = "Q4_K_M",
    sdcpp_text_encoder_quant: str = "",
    api_provider: str = "Google",
    api_model: str = "",
    api_key: str = "",
    verbose: bool = False,
    cloudflare_accounts: str = "",
    colab_server_url: str = "",
):
    """Build the inpainter for an inpainting method key; Flux.1 Kontext otherwise."""
    if method == "lama_manga":
        return LamaInpainter(device=device, verbose=verbose)
    if method == "api":
        return ApiInpainter(
            provider=api_provider,
            model_name=api_model,
            api_key=api_key,
            luminance_correction=luminance_correction,
            verbose=verbose,
        )
    edit_model_kwargs = {
        "device": device,
        "huggingface_token": huggingface_token,
        "num_inference_steps": int(num_inference_steps),
        "low_vram": low_vram,
        "luminance_correction": luminance_correction,
        "upscale_small_crops": upscale_small_crops,
        "backend": backend,
        "sdcpp_cache_mode": sdcpp_cache_mode,
        "sdcpp_diffusion_quant": sdcpp_diffusion_quant,
        "sdcpp_text_encoder_quant": sdcpp_text_encoder_quant,
        "verbose": verbose,
        "cloudflare_accounts": cloudflare_accounts,
        "colab_server_url": colab_server_url,
    }
    if method in ("flux_klein_9b", "flux_klein_4b", "flux_dev", "sd_inpainting"):
        variant = method.replace("flux_klein_", "")
        return FluxKleinInpainter(variant=variant, **edit_model_kwargs)
    if method in _EDIT_MODEL_INPAINTERS:
        return _EDIT_MODEL_INPAINTERS[method](**edit_model_kwargs)
    return FluxKontextInpainter(
        device=device,
        huggingface_token=huggingface_token,
        num_inference_steps=int(num_inference_steps),
        residual_diff_threshold=float(residual_diff_threshold),
        backend=backend,
        low_vram=low_vram,
        verbose=verbose,
    )

