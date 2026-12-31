from core.pipeline import _align_manual_translations


def _bubble(bbox, is_osb=False):
    return {"bbox": tuple(bbox), "is_outside_text": is_osb}


def test_bubbles_only_manual_txt_does_not_shift_into_osb():
    # Simulates user's 10 bubbles + 4 OSB detected while Manual TXT only has 10 [Bubble] entries.
    b1 = _bubble((1166, 978, 1312, 1298), is_osb=False)
    osb1 = _bubble((1099, 1171, 1161, 1229), is_osb=True)
    osb2 = _bubble((808, 895, 935, 1107), is_osb=True)
    b2 = _bubble((633, 844, 778, 1197), is_osb=False)
    b3 = _bubble((328, 1699, 514, 2008), is_osb=False)
    sorted_items = [b1, osb1, osb2, b2, b3]

    manual_map = {1: "Mot", 2: "Hai", 3: "Ba"}
    manual_tags = {1: "bubble", 2: "bubble", 3: "bubble"}
    meta_map = {
        1: {"index": 1, "bbox": [1166, 978, 1312, 1298], "original": "a"},
        2: {"index": 2, "bbox": [633, 844, 778, 1197], "original": "b"},
        3: {"index": 3, "bbox": [328, 1699, 514, 2008], "original": "c"},
    }

    texts, unmatched, matched = _align_manual_translations(
        sorted_items, manual_map, manual_tags, meta_map
    )
    assert texts == ["Mot", "", "", "Hai", "Ba"]
    assert matched == 3
    assert unmatched == {(1099, 1171, 1161, 1229), (808, 895, 935, 1107)}


def test_bubbles_only_fallback_without_meta_bbox_keeps_types_separate():
    sorted_items = [
        _bubble((100, 100, 200, 200), is_osb=False),
        _bubble((300, 100, 350, 150), is_osb=True),
        _bubble((400, 100, 500, 200), is_osb=False),
    ]
    manual_map = {1: "B1", 2: "B2"}
    manual_tags = {1: "bubble", 2: "bubble"}

    texts, unmatched, matched = _align_manual_translations(
        sorted_items, manual_map, manual_tags, {}
    )
    assert texts == ["B1", "", "B2"]
    assert matched == 2
    assert unmatched == {(300, 100, 350, 150)}


def test_mixed_bubble_and_osb_match_by_bbox_across_reordered_items():
    sorted_items = [
        _bubble((500, 500, 600, 600), is_osb=True),
        _bubble((100, 100, 200, 200), is_osb=False),
    ]
    manual_map = {1: "Bubble text", 2: "OSB text"}
    manual_tags = {1: "bubble", 2: "osb"}
    meta_map = {
        1: {"index": 1, "bbox": [101, 100, 199, 201], "is_outside_text": False},
        2: {"index": 2, "bbox": [500, 500, 600, 600], "is_outside_text": True},
    }

    texts, unmatched, matched = _align_manual_translations(
        sorted_items, manual_map, manual_tags, meta_map
    )
    assert texts == ["OSB text", "Bubble text"]
    assert matched == 2
    assert unmatched == set()
