"""Waste category definitions, bin segregation rules, and COCO fallback mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class WasteCategoryInfo:
    name: str
    bin_name: str
    bin_color: str
    hex_color: str
    recyclable: bool
    disposal_tip: str


WASTE_CATEGORIES: Dict[str, WasteCategoryInfo] = {
    "plastic": WasteCategoryInfo(
        name="Plastic",
        bin_name="Blue Bin (Recyclable Plastics)",
        bin_color="Blue",
        hex_color="#2563EB",
        recyclable=True,
        disposal_tip="Rinse containers, remove caps if required, and flatten bottles before placing in the blue recycling bin.",
    ),
    "paper": WasteCategoryInfo(
        name="Paper",
        bin_name="Yellow Bin (Paper & Print)",
        bin_color="Yellow",
        hex_color="#D97706",
        recyclable=True,
        disposal_tip="Keep dry and clean. Avoid mixing food-stained or waxed paper with clean recyclable paper.",
    ),
    "cardboard": WasteCategoryInfo(
        name="Cardboard",
        bin_name="Amber Bin (Corrugated & Boxes)",
        bin_color="Amber",
        hex_color="#B45309",
        recyclable=True,
        disposal_tip="Flatten boxes completely and remove packing tape or styrofoam inserts.",
    ),
    "metal": WasteCategoryInfo(
        name="Metal",
        bin_name="Cyan Bin (Metal & Cans)",
        bin_color="Cyan",
        hex_color="#0891B2",
        recyclable=True,
        disposal_tip="Empty and lightly rinse aluminum or steel cans; keep sharp lids tucked inside.",
    ),
    "glass": WasteCategoryInfo(
        name="Glass",
        bin_name="Teal Bin (Glass Bottles & Jars)",
        bin_color="Teal",
        hex_color="#0D9488",
        recyclable=True,
        disposal_tip="Rinse jars and bottles; remove metal lids and place glass intact to prevent breakage.",
    ),
    "organic": WasteCategoryInfo(
        name="Organic",
        bin_name="Green Bin (Compost / Biodegradable)",
        bin_color="Green",
        hex_color="#16A34A",
        recyclable=False,
        disposal_tip="Place food scraps, fruit peels, and yard waste in the green compost bin without plastic bags.",
    ),
}

# Mapping for pretrained 12-class waste model (kendrickfff/waste-classification-yolov8-ken)
# and COCO fallback labels when running general-purpose weights.
EXTENDED_WASTE_MAP: Dict[str, str] = {
    "biological": "organic",
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
    "battery": "metal",
    "clothes": "paper",
    "shoes": "plastic",
    "trash": "organic",
}

COCO_TO_WASTE: Dict[str, str] = {
    "bottle": "plastic",
    "cup": "plastic",
    "wine glass": "glass",
    "fork": "metal",
    "knife": "metal",
    "spoon": "metal",
    "bowl": "plastic",
    "banana": "organic",
    "apple": "organic",
    "orange": "organic",
    "broccoli": "organic",
    "carrot": "organic",
    "sandwich": "organic",
    "pizza": "organic",
    "donut": "organic",
    "cake": "organic",
    "book": "paper",
    "cell phone": "metal",
    "laptop": "metal",
    "scissors": "metal",
    "vase": "glass",
    "toothbrush": "plastic",
}


def normalize_waste_label(raw_label: str) -> tuple[str, bool]:
    """Map a model label to one of the 6 waste categories.

    Returns (category_key, is_direct_waste_class).
    """
    key = raw_label.strip().lower()
    if key in WASTE_CATEGORIES:
        return key, True
    if key in EXTENDED_WASTE_MAP:
        return EXTENDED_WASTE_MAP[key], True
    if key in COCO_TO_WASTE:
        return COCO_TO_WASTE[key], False
    return "plastic", False
