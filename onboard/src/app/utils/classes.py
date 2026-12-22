"""The segmentation classes: one definition, shared by the whole app.

The ORDER of SemanticClass is the class id used by the model and the dataset
(0 = background ... 10 = pool). Do not reorder it.
"""

from enum import StrEnum


class SemanticClass(StrEnum):
    """Every class the model can output."""

    BACKGROUND = "background"
    WATER = "water"
    BUILDING_NO_DAMAGE = "building-no-damage"
    BUILDING_MINOR_DAMAGE = "building-minor-damage"
    BUILDING_MAJOR_DAMAGE = "building-major-damage"
    BUILDING_TOTAL_DESTRUCTION = "building-total-destruction"
    ROAD_CLEAR = "road-clear"
    ROAD_BLOCKED = "road-blocked"
    VEHICLE = "vehicle"
    TREE = "tree"
    POOL = "pool"


COLOR_DECODING = {
    SemanticClass.BACKGROUND: (0, 0, 0),
    SemanticClass.WATER: (61, 230, 250),
    SemanticClass.BUILDING_NO_DAMAGE: (180, 120, 120),
    SemanticClass.BUILDING_MINOR_DAMAGE: (235, 255, 7),
    SemanticClass.BUILDING_MAJOR_DAMAGE: (255, 184, 6),
    SemanticClass.BUILDING_TOTAL_DESTRUCTION: (255, 0, 0),
    SemanticClass.ROAD_CLEAR: (255, 0, 245),
    SemanticClass.ROAD_BLOCKED: (140, 140, 140),
    SemanticClass.VEHICLE: (160, 150, 20),
    SemanticClass.TREE: (4, 250, 7),
    SemanticClass.POOL: (0, 101, 140),
}

# Class -> id, taken from the order of SemanticClass.
CLASS_IDS: dict[SemanticClass, int] = {c: i for i, c in enumerate(SemanticClass)}
NUM_CLASSES = len(SemanticClass)


def class_id(cls: SemanticClass) -> int:
    """The id of a class."""
    return CLASS_IDS[cls]
