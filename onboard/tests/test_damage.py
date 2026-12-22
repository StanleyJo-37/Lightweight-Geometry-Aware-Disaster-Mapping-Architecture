import json

import pytest
import torch

from app.packager.damage import class_shares, damage_score, shares_to_meta
from app.utils.classes import NUM_CLASSES, SemanticClass

WEIGHTS = {
    SemanticClass.BUILDING_MINOR_DAMAGE: 1.0,
    SemanticClass.BUILDING_TOTAL_DESTRUCTION: 3.0,
}


def make_seg():
    """4x4 map: 8 pixels of class 0, 4 of class 3, 4 of class 5."""
    return torch.tensor([0] * 8 + [3] * 4 + [5] * 4, dtype=torch.uint8).reshape(4, 4)


def test_shares_for_a_hand_made_map():
    f = class_shares(make_seg())
    assert f[0] == 0.5
    assert f[3] == 0.25
    assert f[5] == 0.25


def test_shares_have_one_entry_per_class_and_sum_to_one():
    f = class_shares(torch.full((5, 5), 7, dtype=torch.uint8))  # only one class
    assert len(f) == NUM_CLASSES
    assert f[7] == 1.0
    assert f.sum().item() == pytest.approx(1.0)


def test_class_id_out_of_range_is_an_error():
    with pytest.raises(ValueError):
        class_shares(torch.full((2, 2), 11, dtype=torch.uint8))


def test_damage_score():
    f = class_shares(make_seg())
    assert damage_score(f, WEIGHTS) == pytest.approx(1 * 0.25 + 3 * 0.25)


def test_no_damage_classes_scores_zero():
    f = class_shares(torch.zeros((4, 4), dtype=torch.uint8))
    assert damage_score(f, WEIGHTS) == 0.0
    assert damage_score(class_shares(make_seg()), {}) == 0.0


def test_meta_has_string_keys_and_no_zero_classes():
    meta = shares_to_meta(class_shares(make_seg()))
    assert meta == {"0": 0.5, "3": 0.25, "5": 0.25}
    json.dumps(meta)  # must be JSON-safe
