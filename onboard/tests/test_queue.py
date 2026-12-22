import threading
from dataclasses import replace
from datetime import datetime, timezone

import pytest
import torch

from app.camera.types import Frame
from app.inference.fake import FakeInference
from app.packager.package import Quality, build_packages
from app.sender.queue import DiskQueue


def make_packages(seq: int):
    """All three levels of one frame."""
    image = torch.zeros((640, 640, 3), dtype=torch.uint8)
    frame = Frame(seq, datetime(2026, 12, 19, 10, 0, seq, tzinfo=timezone.utc), image)
    return build_packages(frame, FakeInference(seed=0).infer(image), {})


@pytest.fixture(scope="module")
def packages():
    return [make_packages(s) for s in range(3)]


@pytest.fixture
def queue(tmp_path):
    q = DiskQueue(tmp_path / "q")
    yield q
    q.close()


def test_next_is_oldest_first(queue, packages):
    for p in packages:
        queue.put(p, "m1")
    assert queue.next("quick").frame_seq == 0


def test_next_on_empty_queue_is_none(queue):
    assert queue.next("quick") is None


def test_putting_the_same_package_twice_keeps_one_entry(queue, packages):
    queue.put(packages[0], "m1")
    queue.put(packages[0], "m1")
    assert queue.count() == 1


def test_load_returns_what_was_put(queue, packages):
    queue.put(packages[1], "m1")
    for quality in Quality:
        assert queue.load(queue.next("quick"), quality) == packages[1][quality]


def test_inflight_entry_is_not_returned_again(queue, packages):
    for p in packages[:2]:
        queue.put(p, "m1")
    first = queue.next("quick")
    queue.mark_inflight(first)
    assert queue.next("quick").frame_seq == 1


def test_requeue_puts_the_entry_back_in_order(queue, packages):
    for p in packages[:2]:
        queue.put(p, "m1")
    first = queue.next("quick")
    queue.mark_inflight(first)
    queue.requeue(first)
    assert queue.next("quick").frame_seq == 0


def test_ack_removes_the_row_and_the_files(queue, packages, tmp_path):
    queue.put(packages[0], "m1")
    entry = queue.next("quick")
    folder = queue.to_folder("m1", 0)
    assert folder.exists()
    queue.mark_acked(entry)
    assert queue.count() == 0
    assert not folder.exists()


def test_count_includes_inflight(queue, packages):
    queue.put(packages[0], "m1")
    queue.mark_inflight(queue.next("quick"))
    assert queue.count() == 1


def test_inflight_entries_become_pending_after_a_restart(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1")
    q.mark_inflight(q.next("quick"))
    q.close()  # the app "crashed" while sending

    q = DiskQueue(tmp_path / "q")
    entry = q.next("quick")
    assert entry is not None and entry.frame_seq == 0
    q.close()


def test_entries_survive_a_restart_with_their_mission_id(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[2], "old-mission")
    q.close()

    q = DiskQueue(tmp_path / "q")
    entry = q.next("quick")
    assert (entry.mission_id, entry.frame_seq) == ("old-mission", 2)
    assert q.load(entry, Quality.HIGH).files == packages[2][Quality.HIGH].files
    q.close()


def test_leftover_tmp_folder_from_a_crash_does_not_block_put(queue, packages):
    tmp = queue.to_folder("m1", 0).with_name("0.tmp")
    tmp.mkdir(parents=True)
    (tmp / "junk.png").write_bytes(b"x")
    queue.put(packages[0], "m1")
    assert queue.load(queue.next("quick"), Quality.HIGH).files == packages[0][Quality.HIGH].files


def test_close_waits_for_a_query_running_in_another_thread(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1")
    stop = threading.Event()
    errors: list[Exception] = []

    def hammer():
        while not stop.is_set():
            try:
                q.next("quick")
            except Exception as e:  # only a clean "closed" error is allowed
                errors.append(e)
                return

    t = threading.Thread(target=hammer)
    t.start()
    q.close()
    stop.set()
    t.join()
    assert all("closed" in str(e).lower() for e in errors)


def test_stats_counts_frames_and_bytes(queue, packages):
    assert queue.stats() == (0, 0)
    for p in packages:
        queue.put(p, "m1")
    assert queue.stats() == (3, sum(p[Quality.HIGH].size for p in packages))
    queue.mark_acked(queue.next("quick"))
    assert queue.stats() == (2, sum(p[Quality.HIGH].size for p in packages[1:]))


def test_folder_without_a_row_is_removed_at_startup(tmp_path, packages):
    # Crash in mark_acked: the row was deleted, the files were not.
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1")
    q.put(packages[1], "m1")
    folder = q.to_folder("m1", 0)
    q.mark_acked(q.next("quick"))
    folder.mkdir(parents=True)  # bring back the files of the acked package
    (folder / "seg.png").write_bytes(b"x")
    q.close()

    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 1
    assert not folder.exists()
    assert q.next("quick").frame_seq == 1  # the real entry is untouched
    assert q.load(q.next("quick"), Quality.HIGH).files == packages[1][Quality.HIGH].files
    q.close()


def test_tmp_folder_from_a_crash_during_put_is_removed_at_startup(tmp_path):
    (tmp_path / "q" / "m1" / "3.tmp").mkdir(parents=True)
    (tmp_path / "q" / "m1" / "3.tmp" / "seg.png").write_bytes(b"half")
    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 1
    assert not (tmp_path / "q" / "m1").exists()  # nothing left, so the folder goes too
    q.close()


def test_startup_cleanup_keeps_every_queued_package(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    for p in packages:
        q.put(p, "m1")
    q.mark_inflight(q.next("quick"))
    q.close()

    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 0
    assert q.count() == 3
    assert all(q.to_folder("m1", s).exists() for s in range(3))
    q.close()


def test_startup_cleanup_on_a_fresh_directory_removes_nothing(tmp_path):
    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 0
    q.close()


# --- lanes -------------------------------------------------------------

def send_low(queue):
    """What the sender does when the oldest new frame goes out at medium or low."""
    entry = queue.next("quick")
    queue.mark_inflight(entry)
    queue.promote_to_upgrade(entry)


def test_new_frames_wait_in_the_quick_lane(queue, packages):
    queue.put(packages[0], "m1")
    assert queue.next("quick").kind == "quick"
    assert queue.next("upgrade") is None


def test_promote_moves_a_frame_to_the_upgrade_lane(queue, packages):
    queue.put(packages[0], "m1")
    send_low(queue)
    assert queue.next("quick") is None
    entry = queue.next("upgrade")
    assert (entry.frame_seq, entry.kind) == (0, "upgrade")
    assert queue.load(entry, Quality.HIGH) == packages[0][Quality.HIGH]


def test_upgrades_are_oldest_first(queue, packages):
    for p in packages:
        queue.put(p, "m1")
    send_low(queue)
    send_low(queue)
    assert queue.next("upgrade").frame_seq == 0


def test_quick_len_counts_only_new_frames_that_are_waiting(queue, packages):
    assert queue.quick_len() == 0
    for p in packages:
        queue.put(p, "m1")
    assert queue.quick_len() == 3
    send_low(queue)  # frame 0: an upgrade
    queue.mark_inflight(queue.next("quick"))  # frame 1: being sent
    assert queue.quick_len() == 1
    assert queue.count() == 3


def test_a_failed_upgrade_stays_in_the_upgrade_lane(queue, packages):
    queue.put(packages[0], "m1")
    send_low(queue)
    entry = queue.next("upgrade")
    queue.mark_inflight(entry)
    assert queue.next("upgrade") is None
    queue.requeue(entry)
    assert queue.next("upgrade").frame_seq == 0
    assert queue.next("quick") is None


def test_an_upgrade_is_still_an_upgrade_after_a_restart(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1")
    send_low(q)
    q.mark_inflight(q.next("upgrade"))
    q.close()  # the app "crashed" while sending the upgrade

    q = DiskQueue(tmp_path / "q")
    assert q.quick_len() == 0
    assert q.next("upgrade").frame_seq == 0
    q.close()


def test_acking_an_upgrade_removes_the_whole_frame(queue, packages):
    queue.put(packages[0], "m1")
    send_low(queue)
    queue.mark_acked(queue.next("upgrade"))
    assert queue.count() == 0
    assert not queue.to_folder("m1", 0).exists()


# --- damage first -------------------------------------------------------

def with_score(levels, score):
    """The same frame with another damage score."""
    return {
        q: replace(p, meta={**p.meta, "damage": {**p.meta["damage"], "score": score}})
        for q, p in levels.items()
    }


def drain_order(queue, kind, by_damage):
    order = []
    while entry := queue.next(kind, by_damage):
        order.append(entry.frame_seq)
        queue.mark_acked(entry)
    return order


@pytest.mark.parametrize("scores, by_damage, expected", [
    ([0.1, 0.3, 0.2], True, [1, 2, 0]),
    ([0.1, 0.3, 0.2], False, [0, 1, 2]),
    ([0.2, 0.2, 0.2], True, [0, 1, 2]),  # equal: oldest first
])
@pytest.mark.parametrize("kind", ["quick", "upgrade"])
def test_order_within_a_lane(queue, packages, kind, scores, by_damage, expected):
    for levels, score in zip(packages, scores):
        queue.put(with_score(levels, score), "m1")
    if kind == "upgrade":
        for _ in packages:
            send_low(queue)
    assert drain_order(queue, kind, by_damage) == expected
