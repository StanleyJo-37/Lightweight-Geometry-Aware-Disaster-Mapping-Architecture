import threading
from datetime import datetime, timezone

import numpy as np
import pytest

from app.camera.types import Frame
from app.inference.fake import FakeInference
from app.packager.package import Quality, build_packages
from app.sender.queue import DiskQueue


def make_package(seq: int):
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    frame = Frame(seq, datetime(2026, 12, 19, 10, 0, seq, tzinfo=timezone.utc), image)
    return build_packages(frame, FakeInference(seed=0).infer(image), {})[Quality.HIGH]


@pytest.fixture(scope="module")
def packages():
    return [make_package(s) for s in range(3)]


@pytest.fixture
def queue(tmp_path):
    q = DiskQueue(tmp_path / "q")
    yield q
    q.close()


def test_next_is_oldest_first(queue, packages):
    for p in packages:
        queue.put(p, "m1", "quick")
    assert queue.next().frame_seq == 0


def test_next_on_empty_queue_is_none(queue):
    assert queue.next() is None


def test_putting_the_same_package_twice_keeps_one_entry(queue, packages):
    queue.put(packages[0], "m1", "quick")
    queue.put(packages[0], "m1", "quick")
    assert queue.count() == 1


def test_load_returns_what_was_put(queue, packages):
    queue.put(packages[1], "m1", "quick")
    loaded = queue.load(queue.next())
    assert loaded.seq == 1
    assert loaded.quality == Quality.HIGH
    assert loaded.files == packages[1].files
    assert loaded.meta == packages[1].meta


def test_inflight_entry_is_not_returned_again(queue, packages):
    for p in packages[:2]:
        queue.put(p, "m1", "quick")
    first = queue.next()
    queue.mark_inflight(first)
    assert queue.next().frame_seq == 1


def test_requeue_puts_the_entry_back_in_order(queue, packages):
    for p in packages[:2]:
        queue.put(p, "m1", "quick")
    first = queue.next()
    queue.mark_inflight(first)
    queue.requeue(first)
    assert queue.next().frame_seq == 0


def test_ack_removes_the_row_and_the_files(queue, packages, tmp_path):
    queue.put(packages[0], "m1", "quick")
    entry = queue.next()
    folder = queue.to_folder("m1", 0, "high")
    assert folder.exists()
    queue.mark_acked(entry)
    assert queue.count() == 0
    assert not folder.exists()


def test_count_includes_inflight(queue, packages):
    queue.put(packages[0], "m1", "quick")
    queue.mark_inflight(queue.next())
    assert queue.count() == 1


def test_inflight_entries_become_pending_after_a_restart(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1", "quick")
    q.mark_inflight(q.next())
    q.close()  # the app "crashed" while sending

    q = DiskQueue(tmp_path / "q")
    entry = q.next()
    assert entry is not None and entry.frame_seq == 0
    q.close()


def test_entries_survive_a_restart_with_their_mission_id(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[2], "old-mission", "quick")
    q.close()

    q = DiskQueue(tmp_path / "q")
    entry = q.next()
    assert (entry.mission_id, entry.frame_seq) == ("old-mission", 2)
    assert q.load(entry).files == packages[2].files
    q.close()


def test_leftover_tmp_folder_from_a_crash_does_not_block_put(queue, packages):
    tmp = queue.to_folder("m1", 0, "high").with_name("0_high.tmp")
    tmp.mkdir(parents=True)
    (tmp / "junk.png").write_bytes(b"x")
    queue.put(packages[0], "m1", "quick")
    assert queue.load(queue.next()).files == packages[0].files


def test_close_waits_for_a_query_running_in_another_thread(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1", "quick")
    stop = threading.Event()
    errors: list[Exception] = []

    def hammer():
        while not stop.is_set():
            try:
                q.next()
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
        queue.put(p, "m1", "quick")
    assert queue.stats() == (3, sum(p.size for p in packages))
    queue.mark_acked(queue.next())
    assert queue.stats() == (2, sum(p.size for p in packages[1:]))


def test_folder_without_a_row_is_removed_at_startup(tmp_path, packages):
    # Crash in mark_acked: the row was deleted, the files were not.
    q = DiskQueue(tmp_path / "q")
    q.put(packages[0], "m1", "quick")
    q.put(packages[1], "m1", "quick")
    folder = q.to_folder("m1", 0, "high")
    q.mark_acked(q.next())
    folder.mkdir(parents=True)  # bring back the files of the acked package
    (folder / "seg.png").write_bytes(b"x")
    q.close()

    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 1
    assert not folder.exists()
    assert q.next().frame_seq == 1  # the real entry is untouched
    assert q.load(q.next()).files == packages[1].files
    q.close()


def test_tmp_folder_from_a_crash_during_put_is_removed_at_startup(tmp_path):
    (tmp_path / "q" / "m1" / "3_high.tmp").mkdir(parents=True)
    (tmp_path / "q" / "m1" / "3_high.tmp" / "seg.png").write_bytes(b"half")
    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 1
    assert not (tmp_path / "q" / "m1").exists()  # nothing left, so the folder goes too
    q.close()


def test_startup_cleanup_keeps_every_queued_package(tmp_path, packages):
    q = DiskQueue(tmp_path / "q")
    for p in packages:
        q.put(p, "m1", "quick")
    q.mark_inflight(q.next())
    q.close()

    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 0
    assert q.count() == 3
    assert all(q.to_folder("m1", s, "high").exists() for s in range(3))
    q.close()


def test_startup_cleanup_on_a_fresh_directory_removes_nothing(tmp_path):
    q = DiskQueue(tmp_path / "q")
    assert q.orphans_removed == 0
    q.close()
