import asyncio
from asyncio.queues import Queue

import httpx

from app.config import SenderConfig
from app.packager.package import Quality
from app.sender.base import Sender
from app.sender.meta import build_meta
from app.sender.policy import QualityPolicy
from app.sender.queue import DiskQueue, Entry
from app.sender.uplink import Uplink
from app.utils.logging import MissionLogger
from app.utils import clock


class StoredSender(Sender):

    def __init__(self, cfg: SenderConfig, uplink: Uplink, mission_id: str, log: MissionLogger) -> None:
        super().__init__(cfg, uplink, mission_id, log)
        self._queue = DiskQueue(cfg.store_and_forward.queue_dir)
        # Without the policy task nothing moves the level, so it stays high.
        self._policy = QualityPolicy(cfg.adaptive_quality)
    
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
                await asyncio.to_thread(
                    self._queue.put, packages, self._mission_id
                )
                self._log.queued(frame.seq, package.quality.value, kind, package.size)
        finally:
            intake_done.set()

    async def _report_stats(self) -> None:
        """Log queue_stats every `stats_interval_s`, until cancelled."""
        while True:
            await self._log_stats()
            await asyncio.sleep(self._cfg.stats_interval_s)

    async def _log_stats(self) -> None:
        frames, size = await asyncio.to_thread(self._queue.stats)
        self._log.queue_stats(frames, size)

    async def _run_policy(self) -> None:
        """Feed the queue length to the quality policy, until cancelled."""
        while True:
            quick_len = await asyncio.to_thread(self._queue.quick_len)
            change = self._policy.tick(quick_len, clock.monotonic())
            if change:
                self._log.level_change(
                    change.old.value, change.new.value, change.reason,
                    change.queue_len, change.held_s,
                )
            await asyncio.sleep(self._cfg.adaptive_quality.tick_s)

    async def _next(self) -> Entry | None:
        """New frames always go first; upgrades only when none are waiting."""
        entry = await asyncio.to_thread(self._queue.next, "quick")
        if entry is None:
            entry = await asyncio.to_thread(self._queue.next, "upgrade")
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
        deadline: float | None = None
        while True:
            if deadline is None and intake_done.is_set():
                deadline = clock.monotonic() + self._cfg.drain_timeout_s
            if deadline is not None and clock.monotonic() >= deadline:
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
                await asyncio.sleep(0.1)
                continue

            await asyncio.to_thread(self._queue.mark_inflight, entry)
            # Decided once: the level can change while this send is running.
            quality = self._policy.level if entry.kind == "quick" else Quality.HIGH
            package = await asyncio.to_thread(self._queue.load, entry, quality)

            meta = build_meta(package, entry.mission_id, entry.kind)
            self._log.send_attempt(
                entry.frame_seq, package.quality.value, entry.kind, package.size
            )
            started = clock.monotonic()

            try:
                await self._uplink.send(package, meta)
            except httpx.HTTPError as e:
                ms = (clock.monotonic() - started) * 1000
                self._log.send_failed(
                    entry.frame_seq,
                    package.quality.value,
                    entry.kind,
                    package.size,
                    ms,
                    type(e).__name__,
                )
                await asyncio.to_thread(self._queue.requeue, entry)
                await asyncio.sleep(self._cfg.retry_delay_s)
            else:
                ms = (clock.monotonic() - started) * 1000
                self._log.ack(
                    entry.frame_seq, package.quality.value, entry.kind, package.size, ms
                )
                if quality is Quality.HIGH:
                    await asyncio.to_thread(self._queue.mark_acked, entry)
                else:
                    await asyncio.to_thread(self._queue.promote_to_upgrade, entry)
