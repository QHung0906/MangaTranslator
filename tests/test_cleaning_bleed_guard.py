import numpy as np

from core.image.cleaning import (
    _detect_bbox_edge_bleed,
    _protect_border_connected_ink,
    process_single_bubble,
)


def test_detect_bbox_edge_bleed():
    contained = np.zeros((100, 100), dtype=np.uint8)
    contained[25:75, 25:75] = 255
    assert _detect_bbox_edge_bleed(contained, (10, 10, 90, 90)) is False

    leaked = np.zeros((100, 100), dtype=np.uint8)
    leaked[20:80, 10:60] = 255
    assert _detect_bbox_edge_bleed(leaked, (10, 10, 90, 90)) is True


def test_protect_border_connected_ink_keeps_outline_and_erases_interior_text():
    final_crop = np.zeros((80, 80), dtype=np.uint8)
    final_crop[10:70, 10:70] = 255
    img_gray = np.full((80, 80), 255, dtype=np.uint8)
    # Dark outline touching left fill boundary
    img_gray[10:70, 10:13] = 20
    # Dark letter inside bubble (not touching boundary)
    img_gray[35:50, 35:45] = 10

    gp = np.zeros((80, 80), dtype=np.float32)
    gp[35:50, 35:45] = 0.9

    _protect_border_connected_ink(final_crop, img_gray, glyph_prob_crop=gp)
    # Outline preserved (removed from fill mask)
    assert final_crop[40, 11] == 0
    # Interior text still erased (stays in fill mask)
    assert final_crop[42, 40] == 255


def test_pure_white_bubble_auto_threshold_does_not_bleed_into_light_gray_skin():
    h, w = 140, 140
    # Left side: light-gray skin tone (~215) outside a broken bubble border
    img_gray = np.full((h, w), 215, dtype=np.uint8)
    # White bubble interior on the right
    img_gray[20:120, 50:120] = 255
    # Black border on top/bottom/right and broken left edge
    img_gray[20:23, 50:120] = 15
    img_gray[117:120, 50:120] = 15
    img_gray[20:120, 117:120] = 15
    img_gray[20:55, 50:53] = 15
    img_gray[85:120, 50:53] = 15
    # Text inside bubble
    img_gray[60:80, 75:95] = 10

    # Oversized YOLO mask leaking onto left skin region
    base_mask = np.zeros((h, w), dtype=np.uint8)
    base_mask[18:122, 20:122] = 255

    final_mask, *_ = process_single_bubble(
        base_mask=base_mask,
        img_gray=img_gray,
        img_height=h,
        img_width=w,
        thresholding_value=162,
        use_otsu_threshold=False,
        roi_shrink_px=2,
        verbose=False,
        detection_bbox=(20, 18, 122, 122),
        is_sam=False,
        auto_threshold=True,
    )
    # Interior text pixel inside bubble is covered by fill mask
    assert final_mask[70, 85] == 255
    # Exterior skin pixel (215 < floor 235) is NOT filled white
    assert final_mask[70, 30] == 0
