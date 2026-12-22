import asyncio
from asyncio.queues import Queue

import httpx

from app.config import SenderConfig
from app.packager.package import Quality
from app.sender.base import Sender
from app.sender.meta import build_meta
from app.sender.policy import LEVELS, QualityPolicy
from app.sender.queue import DiskQueue, Entry
from app.sender.uplink import Upload, Uplink
from app.utils.logging import MissionLogger
from app.utils import clock


class StoredSender(Sender):

    def __init__(self, cfg: SenderConfig, uplink: Uplink, mission_id: str, log: MissionLogger) -> None:
        super().__init__(cfg, uplink, mission_id, log)
        self._queue = DiskQueue(cfg.store_and_forward.queue_dir)
        # Without the policy task nothing moves the level, so it stays at the start level.
        self._policy = QualityPolicy(cfg.adaptive_quality)
        # New frames queued but not started: seq -> (monotonic time, ISO time).
        # Their waits drive the policy; a recorded time never changes, so
        # decisions do not depend on when the queue happens to be sampled.
        self._waiting: dict[int, tuple[float, str]] = {}
        # Uploads that made progress and may continue: paused upgrades, a high
        # package interrupted by a step down, or one that failed mid-way.
        self._uploads: dict[tuple[int, Quality], Upload] = {}
        self._deadline: float | None = None

    async def run(self, inp: Queue) -> None:
        intake_done = asyncio.Event()
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._intake(inp, intake_done))
                background = [tg.create_task(self._report_stats())]
                if self._cfg.adaptive_quality.enabled:
                    background.append(tg.create_task(self._run_policy()))
                await self._drain(intake_done)
                for task in background:
                    task.cancel()  # they loop forever, so the group would never end
            await self._log_stats()  # what is left when the drain stopped
        finally:
            self._queue.close()

    async def _intake(
        self, inp: Queue, intake_done: asyncio.Event
    ) -> None:
        try:
            while (item := await inp.get()) is not None:
                frame, packages = item
                package = packages[Quality.HIGH]
                kind = "quick"
                # Registered before the put, so the drain never starts a frame
                # that the wait bookkeeping has not seen.
                self._waiting[frame.seq] = (clock.monotonic(), clock.to_iso(clock.now()))
                self._policy.record_sizes({q: p.size for q, p in packages.items()})
                await asyncio.to_thread(
                    self._queue.put, packages, self._mission_id
                )
                self._log.queued(frame.seq, package.quality.value, kind, package.size)
                self._evaluate()
        finally:
            intake_done.set()

    async def _report_stats(self) -> None:
        """Log queue_stats every `stats_interval_s`, until cancelled. With MPTCP
        also logs the connection whenever its protocol or subflow count changes."""
        last = None
        while True:
            await self._log_stats()
            status = self._uplink.transport_status()
            if status is not None and status != last:
                self._log.transport(status.protocol, status.subflows, status.fallback)
                last = status
            await asyncio.sleep(self._cfg.stats_interval_s)

    async def _log_stats(self) -> None:
        frames, size = await asyncio.to_thread(self._queue.stats)
        self._log.queue_stats(frames, size)

    def _evaluate(self) -> None:
        """Let the policy look at the current state. Cheap and synchronous: it
        runs after every event, and before every chunk of an upload."""
        if not self._cfg.adaptive_quality.enabled:
            return
        now = clock.monotonic()
        oldest = max((now - t for t, _ in self._waiting.values()), default=None)
        change = self._policy.evaluate(now, oldest)
        if change:
            self._log.level_change(
                change.old.value, change.new.value, change.reason,
                change.estimate_bps, change.oldest_wait_s,
            )

    async def _run_policy(self) -> None:
        """Periodic fallback for the event-driven evaluation, until cancelled."""
        while True:
            self._evaluate()
            await asyncio.sleep(self._cfg.adaptive_quality.tick_s)

    async def _next(self) -> Entry | None:
        """New frames always go first; upgrades only when none are waiting.

        Within a lane: capture order, or most damaged first with damage_first."""
        by_damage = self._cfg.damage_first.enabled
        entry = await asyncio.to_thread(self._queue.next, "quick", by_damage)
        # A new frame that is registered but not stored yet also counts as waiting.
        if entry is None and not self._waiting:
            entry = await asyncio.to_thread(self._queue.next, "upgrade", by_damage)
        return entry

    async def _drain(
        self, intake_done: asyncio.Event
    ) -> None:
        """Send queued packages until the queue is empty and intake is done.

        A new frame goes out at the current level. If that is not high, the
        frame stays queued as an upgrade, so its high version follows later.

        Once intake is done, waits at most `drain_timeout_s` for the queue to
        empty. Entries still queued then stay on disk for a later restart.
        """
        while True:
            if self._deadline is None and intake_done.is_set():
                self._deadline = clock.monotonic() + self._cfg.drain_timeout_s
            if self._deadline is not None and clock.monotonic() >= self._deadline:
                remaining = await asyncio.to_thread(self._queue.count)
                if remaining:
                    self.undelivered = remaining
                    self._log.drain_timeout(remaining)
                break
            # Read before looking: a last frame stored during the lookup must not
            # be mistaken for an empty queue.
            no_more_frames = intake_done.is_set()
            entry = await self._next()
            if entry is None:
                if no_more_frames:
                    break
                await asyncio.sleep(0.01 if self._waiting else 0.1)
                continue

            await asyncio.to_thread(self._queue.mark_inflight, entry)
            if entry.kind == "quick":
                # Decided once: the level can change while this send is running
                # (then _send reacts to it).
                self._evaluate()
                quality = self._policy.level
                if queued := self._waiting.pop(entry.frame_seq, None):
                    now = clock.monotonic()
                    self._log.frame_started(
                        entry.frame_seq, queued[1], clock.to_iso(clock.now()),
                        now - queued[0], quality.value,
                    )
            else:
                quality = Quality.HIGH
            await self._send(entry, quality)

    async def _open_upload(self, entry: Entry, quality: Quality) -> Upload:
        """The upload to continue, or a fresh one built from the stored package.
        The blob is built once per package: a rebuilt one has other bytes, and
        the ground station would start the upload over."""
        key = (entry.frame_seq, quality)
        if key not in self._uploads:
            def build() -> Upload:
                package = self._queue.load(entry, quality)
                meta = build_meta(package, entry.mission_id, entry.kind)
                return Uplink.prepare(package, meta)

            self._uploads[key] = await asyncio.to_thread(build)
        return self._uploads[key]

    async def _send(self, entry: Entry, quality: Quality) -> None:
        """Upload one package of `entry`. Afterwards the entry is acked,
        promoted to the upgrade lane, or back in its lane to be retried."""
        seq, kind = entry.frame_seq, entry.kind

        def should_stop() -> bool:
            # Checked before every chunk, so a switch costs at most one chunk.
            self._evaluate()
            if self._deadline is not None and clock.monotonic() >= self._deadline:
                return True
            if kind == "upgrade":
                return bool(self._waiting)  # a new frame goes first
            return LEVELS.index(self._policy.level) > LEVELS.index(quality)  # stepped down

        while True:
            up = await self._open_upload(entry, quality)
            q, size = quality.value, up.size
            if up.offset:
                self._log.upload_resumed(seq, q, kind, size, up.offset)
            else:
                self._log.upload_start(seq, q, kind, size)
            self._log.send_attempt(seq, q, kind, size)
            started = clock.monotonic()

            try:
                ack = await self._uplink.upload(up, should_stop)
            except httpx.HTTPError as e:
                # `up` keeps its offset, so the retry continues where it got to.
                self._log.send_failed(
                    seq, q, kind, size, (clock.monotonic() - started) * 1000,
                    type(e).__name__,
                )
                await asyncio.to_thread(self._queue.requeue, entry)
                await asyncio.sleep(self._cfg.retry_delay_s)
                return

            if ack is not None:
                break

            # Stopped between two chunks.
            if self._deadline is not None and clock.monotonic() >= self._deadline:
                await asyncio.to_thread(self._queue.requeue, entry)
                return
            if kind == "upgrade":
                self._log.upload_paused(seq, q, kind, size, up.offset)
                await asyncio.to_thread(self._queue.requeue, entry)
                return
            # A new frame was stepped down while sending. A high partial is kept:
            # it becomes this frame's upgrade. A medium one is not worth keeping.
            keep = quality is Quality.HIGH
            self._log.upload_interrupted(seq, q, kind, size, up.offset, keep)
            if not keep:
                del self._uploads[(seq, quality)]
            quality = self._policy.level  # resend the frame right away, one level down

        self._uploads.pop((seq, quality), None)
        self._log.ack(seq, q, kind, size, up.active_s * 1000)
        self._log.upload_complete(seq, q, kind, size, up.active_s)
        self._policy.record_send(quality, size, up.active_s)
        if kind == "quick":
            self._policy.note_frame_sent(quality)
        if quality is Quality.HIGH:
            await asyncio.to_thread(self._queue.mark_acked, entry)
            for level in Quality:  # partials of this frame are of no use now
                self._uploads.pop((seq, level), None)
        else:
            await asyncio.to_thread(self._queue.promote_to_upgrade, entry)
        self._evaluate()
