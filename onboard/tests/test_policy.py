import pytest

from app.config import AdaptiveQualityConfig
from app.packager.package import Quality
from app.sender.policy import QualityPolicy, harmonic_mean

H, M, L = Quality.HIGH, Quality.MEDIUM, Quality.LOW
SIZES = {H: 1_500_000, M: 153_000, L: 700}


def make(**cfg) -> QualityPolicy:
    policy = QualityPolicy(AdaptiveQualityConfig(enabled=True, **cfg))
    policy.record_sizes(SIZES)
    return policy


def send(policy, quality, bytes_per_s, nbytes=None, n=1):
    for _ in range(n):
        policy.record_send(quality, nbytes or SIZES[quality], (nbytes or SIZES[quality]) / bytes_per_s)


def test_harmonic_mean_estimate_is_dominated_by_slow_sends():
    policy = make()
    send(policy, H, 1_000_000)
    send(policy, H, 3_000_000)
    assert policy.estimate == pytest.approx(harmonic_mean([1e6, 3e6]))  # 1.5 MB/s, not 2
    assert policy.estimate == pytest.approx(1_500_000)


def test_low_packages_and_zero_durations_are_not_measured():
    policy = make()
    send(policy, L, 10)
    policy.record_send(H, 1000, 0)
    assert policy.estimate is None


def test_speed_window_keeps_only_the_last_n():
    policy = make(speed_window=2)
    for speed in (100, 2_000_000, 2_000_000):
        send(policy, H, speed)
    assert policy.estimate == pytest.approx(2_000_000)


def test_fits_with_known_sizes_at_1_mb_per_s():
    policy = make()
    send(policy, H, 1_000_000)
    assert not policy.fits(H)  # 1.5 MB / (0.85 MB/s) = 1.8 s > 0.5 s
    assert policy.fits(M)      # 153 KB -> 0.18 s
    assert policy.fits(L)


def test_fits_is_true_without_a_measurement_or_a_size():
    assert make().fits(H)
    policy = QualityPolicy(AdaptiveQualityConfig(enabled=True))
    send(policy, H, 1)
    assert policy.fits(H)  # no sizes recorded yet


def test_size_window_averages_the_last_n_sizes():
    policy = make(size_window=2)
    policy.record_sizes({H: 3_000_000, M: 1, L: 1})
    policy.record_sizes({H: 3_000_000, M: 1, L: 1})
    assert policy.avg_size(H) == 3_000_000


def test_starts_at_the_configured_level():
    assert make().level is H
    assert make(start_level="low").level is L


def test_step_down_one_level_when_the_current_level_does_not_fit():
    policy = make()
    send(policy, H, 1_000_000)
    change = policy.evaluate(10.0, None)
    assert (change.old, change.new, change.reason) == (H, M, "no_fit")
    assert change.estimate_bps == pytest.approx(8_000_000)
    assert policy.evaluate(10.1, None) is None  # medium fits: stays


def test_no_fit_cascades_one_level_per_evaluation():
    policy = make()
    send(policy, H, 10_000)  # 10 KB/s: even medium does not fit
    assert policy.evaluate(1.0, None).new is M
    assert policy.evaluate(1.1, None).new is L
    assert policy.evaluate(1.2, None) is None  # never below low


def test_step_down_when_the_oldest_frame_waited_2s_with_no_measurements():
    policy = make()
    assert policy.evaluate(1.0, 1.9) is None
    change = policy.evaluate(2.0, 2.0)
    assert (change.new, change.reason, change.estimate_bps) == (M, "wait_2s", None)
    assert change.oldest_wait_s == 2.0


def test_a_long_wait_does_not_step_down_twice_in_a_row():
    policy = make()
    assert policy.evaluate(5.0, 5.0).new is M
    assert policy.evaluate(5.5, 5.5) is None   # needs another full 2 s at medium
    assert policy.evaluate(7.0, 7.0).new is L


def test_step_up_needs_four_frames_and_goes_one_level_at_a_time():
    policy = make(start_level="low")
    send(policy, H, 5_000_000)  # fast link: everything fits
    for _ in range(3):
        policy.note_frame_sent(L)
    assert policy.evaluate(1.0, None) is None
    policy.note_frame_sent(L)
    change = policy.evaluate(2.0, None)
    assert (change.old, change.new, change.reason) == (L, M, "fits_up")
    assert policy.evaluate(2.1, None) is None  # counter was reset
    for _ in range(4):
        policy.note_frame_sent(M)
    assert policy.evaluate(3.0, None).new is H


def test_no_step_up_when_the_next_level_does_not_fit():
    policy = make(start_level="medium")
    send(policy, H, 1_000_000)  # high does not fit at 1 MB/s
    for _ in range(10):
        policy.note_frame_sent(M)
    assert policy.evaluate(1.0, None) is None  # settles at medium


def test_no_step_up_without_a_measurement():
    policy = make(start_level="medium")
    for _ in range(10):
        policy.note_frame_sent(M)
    assert policy.evaluate(1.0, None) is None


def test_frames_sent_at_another_level_do_not_count():
    policy = make(start_level="medium")
    send(policy, H, 5_000_000)
    for _ in range(10):
        policy.note_frame_sent(H)
    assert policy.evaluate(1.0, None) is None


def test_same_inputs_give_the_same_decisions():
    def run():
        policy = make()
        log = []
        for t, wait, speed in [(0, None, None), (1, None, 1e6), (2, 2.5, None), (3, None, 5e6), (9, 9.0, None)]:
            if speed:
                send(policy, H, speed)
            change = policy.evaluate(float(t), wait)
            log.append(change and (change.old, change.new, change.reason))
        return log

    assert run() == run()
