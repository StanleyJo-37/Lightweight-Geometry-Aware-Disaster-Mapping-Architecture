import asyncio
from asyncio.queues import Queue

import httpx

from app.config import SenderConfig
from app.packager.package import Quality
from app.sender.base import Sender
from app.sender.meta import build_meta
from app.sender.queue import DiskQueue
from app.sender.uplink import Uplink
from app.utils.logging import MissionLogger
from app.utils import clock


class StoredSender(Sender):

    def __init__(self, cfg: SenderConfig, uplink: Uplink, mission_id: str, log: MissionLogger) -> None:
        super().__init__(cfg, uplink, mission_id, log)
        self._queue = DiskQueue(cfg.store_and_forward.queue_dir)
    
    async def run(self, inp: Queue) -> None:
        intake_done = asyncio.Event()
        drain_done = asyncio.Event()
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._intake(inp, intake_done))
                tg.create_task(self._drain_then_signal(intake_done, drain_done))
                tg.create_task(self._report_stats(drain_done))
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
                    self._queue.put, package, self._mission_id, kind
                )
                self._log.queued(frame.seq, package.quality.value, kind, package.size)
        finally:
            intake_done.set()
        
    
    async def _drain_then_signal(
        self, intake_done: asyncio.Event, drain_done: asyncio.Event
    ) -> None:
        """Runs the drain, then tells the stats reporter to stop (even on a crash)."""
        try:
            await self._drain(intake_done)
        finally:
            drain_done.set()

    async def _report_stats(self, drain_done: asyncio.Event) -> None:
        """Log queue_stats every `stats_interval_s`, plus one last snapshot at the end."""
        while not drain_done.is_set():
            await self._log_stats()
            try:
                await asyncio.wait_for(drain_done.wait(), self._cfg.stats_interval_s)
            except asyncio.TimeoutError:
                pass
        await self._log_stats()  # what is left when the drain stopped

    async def _log_stats(self) -> None:
        frames, size = await asyncio.to_thread(self._queue.stats)
        self._log.queue_stats(frames, size)

    async def _drain(
        self, intake_done: asyncio.Event
    ) -> None:
        """Send queued packages until the queue is empty and intake is done.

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
            entry = await asyncio.to_thread(self._queue.next)
            if entry is None:
                if intake_done.is_set():
                    break
                await asyncio.sleep(0.1)
                continue

            await asyncio.to_thread(self._queue.mark_inflight, entry)
            package = await asyncio.to_thread(self._queue.load, entry)

            meta = build_meta(package, entry.mission_id, entry.kind)
            self._log.send_attempt(
                entry.frame_seq, entry.quality, entry.kind, entry.bytes
            )
            started = clock.monotonic()

            try:
                await self._uplink.send(package, meta)
            except httpx.HTTPError as e:
                ms = (clock.monotonic() - started) * 1000
                self._log.send_failed(
                    entry.frame_seq,
                    entry.quality,
                    entry.kind,
                    entry.bytes,
                    ms,
                    type(e).__name__,
                )
                await asyncio.to_thread(self._queue.requeue, entry)
                await asyncio.sleep(self._cfg.retry_delay_s)
            else:
                ms = (clock.monotonic() - started) * 1000
                self._log.ack(
                    entry.frame_seq, entry.quality, entry.kind, entry.bytes, ms
                )
                await asyncio.to_thread(self._queue.mark_acked, entry)
