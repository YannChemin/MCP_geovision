# SPDX-License-Identifier: Unlicense
"""Object families looked for by default in every detection pass.

Every YOLO pass and every SAM 3 pass looks for all vehicle types (ground,
sea and air) and all roof types, without being asked. YOLO's classes
(DOTA for overhead images, COCO for photographs) cover the vehicles but no
roof; SAM 3 takes text concepts, so it gets the full lists below.
"""

from __future__ import annotations

from collections import Counter

# Detector class -> vehicle domain. DOTA (overhead) and COCO (photographs).
VEHICLE_DOMAIN = {
    # DOTA
    "small vehicle": "ground",
    "large vehicle": "ground",
    "ship": "sea",
    "harbor": None,
    "plane": "air",
    "helicopter": "air",
    # COCO
    "car": "ground",
    "truck": "ground",
    "bus": "ground",
    "motorcycle": "ground",
    "bicycle": "ground",
    "train": "ground",
    "boat": "sea",
    "airplane": "air",
}
COCO_VEHICLES = {k for k in ("car", "truck", "bus", "motorcycle", "bicycle", "train", "boat", "airplane")}

# SAM 3 concept prompts sent by default, by family.
VEHICLE_CONCEPTS = {
    "ground": [
        "car",
        "van",
        "pickup truck",
        "truck",
        "lorry with trailer",
        "bus",
        "motorcycle",
        "bicycle",
        "tractor",
        "agricultural machinery",
        "construction machinery",
        "excavator",
        "trailer",
        "caravan",
        "camper van",
        "quad bike",
        "train",
        "tram",
        "military vehicle",
        "armoured vehicle",
    ],
    "sea": [
        "boat",
        "ship",
        "sailing boat",
        "motor boat",
        "yacht",
        "fishing boat",
        "kayak",
        "canoe",
        "inflatable boat",
        "jet ski",
        "barge",
        "pontoon",
    ],
    "air": [
        "aeroplane",
        "light aircraft",
        "glider",
        "ultralight aircraft",
        "helicopter",
        "drone",
        "hot-air balloon",
        "paraglider",
    ],
}
ROOF_CONCEPTS = {
    "shape": [
        "flat roof",
        "gable roof",
        "hip roof",
        "shed roof",
        "mansard roof",
        "gambrel roof",
        "dome roof",
        "vaulted roof",
        "sawtooth roof",
        "pyramid roof",
        "butterfly roof",
    ],
    "material": [
        "clay tile roof",
        "slate roof",
        "metal sheet roof",
        "corrugated roof",
        "asphalt shingle roof",
        "concrete roof",
        "thatched roof",
        "green roof",
        "glass roof",
        "greenhouse roof",
        "membrane roof",
    ],
    "on_roof": ["solar panels on roof", "skylight", "chimney", "roof terrace", "damaged roof", "tarpaulin on roof"],
}


# Context concepts: common surfaces that SAM 3 otherwise forces into the
# nearest vehicle or roof concept (on the expeSiteAlpha drone scene the pool became "flat roofs" and
# its paved terrace a 175 m2 "concrete roof"). They are prompted with the
# rest and reported under their own family, so a match to one of them takes
# an object away from the vehicle and roof lists.
CONTEXT_CONCEPTS = ["swimming pool", "paved terrace", "sports court", "pond", "garden furniture"]


def sam3_default_concepts() -> list[str]:
    """Every vehicle and roof concept, plus the context absorbers, for a SAM 3 pass without a user prompt list."""
    out = [c for v in VEHICLE_CONCEPTS.values() for c in v] + [c for v in ROOF_CONCEPTS.values() for c in v] + CONTEXT_CONCEPTS
    return list(dict.fromkeys(out))


def concept_family(concept: str) -> str:
    """'vehicle/ground', 'roof/material', ... for a concept of the default lists, else 'other'."""
    for dom, cs in VEHICLE_CONCEPTS.items():
        if concept in cs:
            return f"vehicle/{dom}"
    for kind, cs in ROOF_CONCEPTS.items():
        if concept in cs:
            return f"roof/{kind}"
    if concept in CONTEXT_CONCEPTS:
        return "context"
    return "other"


def vehicle_summary(objects: list[dict]) -> dict:
    """Vehicles found by an image detector, grouped by domain, with what the detector cannot say."""
    by = {"ground": Counter(), "sea": Counter(), "air": Counter()}
    for o in objects:
        dom = VEHICLE_DOMAIN.get(o["cls"].split(" (")[0])
        if dom:
            by[dom][o["cls"]] += 1
    return {
        "ground": dict(by["ground"]),
        "sea": dict(by["sea"]),
        "air": dict(by["air"]),
        "total": sum(sum(c.values()) for c in by.values()),
        "roofs": "YOLO has no roof class: roof types come from the SAM 3 pass (concepts.ROOF_CONCEPTS).",
    }
