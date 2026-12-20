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


# Class -> id, taken from the order of SemanticClass.
CLASS_IDS: dict[SemanticClass, int] = {c: i for i, c in enumerate(SemanticClass)}
NUM_CLASSES = len(SemanticClass)


def class_id(cls: SemanticClass) -> int:
    """The id of a class."""
    return CLASS_IDS[cls]
