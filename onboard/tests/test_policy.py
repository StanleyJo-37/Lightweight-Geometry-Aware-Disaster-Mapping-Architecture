import pytest

from app.config import AdaptiveQualityConfig
from app.packager.package import Quality
from app.sender.policy import LevelChange, QualityPolicy


def make(level=Quality.HIGH, **cfg) -> QualityPolicy:
    policy = QualityPolicy(AdaptiveQualityConfig(**cfg))
    policy.level = level
    return policy


def run(policy, *ticks):
    """Feed (time, queue_len) pairs. Returns the new level per tick, None if unchanged."""
    changes = [policy.tick(queue_len, now) for now, queue_len in ticks]
    return [c.new if c else None for c in changes]


def test_steps_down_after_two_seconds_of_backlog():
    assert run(make(), (0.0, 2), (1.9, 2), (2.0, 2)) == [None, None, Quality.MEDIUM]


def test_a_tick_below_the_threshold_restarts_the_backlog_timer():
    ticks = (0.0, 2), (1.5, 1), (1.75, 2), (3.5, 2), (3.75, 2)
    assert run(make(), *ticks) == [None, None, None, None, Quality.MEDIUM]


@pytest.mark.parametrize("level", list(Quality))
def test_one_waiting_frame_never_changes_the_level(level):
    policy = make(level)
    assert run(policy, *[(float(t), 1) for t in range(100)]) == [None] * 100


def test_steps_up_after_five_seconds_empty():
    policy = make(Quality.MEDIUM)
    assert run(policy, (0.0, 0), (4.9, 0), (5.0, 0)) == [None, None, Quality.HIGH]


def test_a_waiting_frame_restarts_the_empty_timer():
    ticks = (0.0, 0), (4.0, 1), (4.25, 0), (9.0, 0), (9.25, 0)
    assert run(make(Quality.MEDIUM), *ticks) == [None, None, None, None, Quality.HIGH]


def test_the_timer_restarts_after_a_change():
    ticks = (0.0, 5), (2.0, 5), (2.25, 5), (4.0, 5), (4.25, 5)
    assert run(make(), *ticks) == [None, Quality.MEDIUM, None, None, Quality.LOW]


def test_never_goes_below_low():
    policy = make(Quality.LOW)
    assert run(policy, (0.0, 9), (2.0, 9), (50.0, 9)) == [None] * 3
    assert policy.level == Quality.LOW


def test_never_goes_above_high():
    policy = make()
    assert run(policy, (0.0, 0), (5.0, 0), (50.0, 0)) == [None] * 3
    assert policy.level == Quality.HIGH


def test_the_change_describes_what_happened():
    policy = make()
    policy.tick(3, 10.0)
    assert policy.tick(4, 12.5) == LevelChange(
        Quality.HIGH, Quality.MEDIUM, "backlog", queue_len=4, held_s=2.5
    )


def test_thresholds_come_from_the_config():
    policy = make(backlog_frames_high=4, step_down_after_s=1.0)
    assert run(policy, (0.0, 3), (1.0, 3)) == [None, None]
    assert run(policy, (2.0, 4), (3.0, 4)) == [None, Quality.MEDIUM]
