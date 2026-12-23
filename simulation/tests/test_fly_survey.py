import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fly_survey as fs


def test_lanes_alternate_and_stay_inside_the_area():
    points = fs.lanes(400, 200, 100)
    assert points == [(-200, 50), (200, 50), (200, -50), (-200, -50)]


def test_lanes_are_never_further_apart_than_the_spacing():
    norths = sorted({n for _, n in fs.lanes(100, 250, 100)})
    assert len(norths) == 3
    assert all(b - a <= 100 for a, b in zip(norths, norths[1:]))


def test_footprint_at_60_m():
    across, along = fs.footprint(60)
    assert across == pytest.approx(142, abs=2)
    assert along == pytest.approx(across * 0.75)


def test_offset_and_distance_agree():
    lat, lon = fs.offset(29.9473, -85.4167, 300, -400)
    assert fs.distance(29.9473, -85.4167, lat, lon) == pytest.approx(500, abs=0.5)
