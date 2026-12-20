import asyncio

import httpx

from config import SenderConfig
from sender.meta import build_meta
from sender.queue import DiskQueue
from sender.uplink import Uplink
from utils import clock
from utils.logging import MissionLogger


async def send_loop(
    queue: DiskQueue,
    uplink: Uplink,
    mission_id: str,
    log: MissionLogger,
    cfg: SenderConfig,
    intake_done: asyncio.Event,
) -> None:

    while True:
        entry = await asyncio.to_thread(queue.next)
        if entry is None:
            if intake_done.is_set():
                break
            await asyncio.sleep(0.1)
            continue

        await asyncio.to_thread(queue.mark_inflight, entry)
        package = await asyncio.to_thread(queue.load, entry)

        meta = build_meta(package, mission_id, entry.kind)
        log.send_attempt(entry.frame_seq, entry.quality, entry.kind, entry.bytes)
        started = clock.monotonic()

        try:
            await uplink.send(package, meta)
        except httpx.HTTPError as e:
            # Failed
            ms = (clock.monotonic() - started) * 1000
            log.send_failed(
                entry.frame_seq,
                entry.quality,
                entry.kind,
                entry.bytes,
                ms,
                type(e).__name__,
            )
            await asyncio.to_thread(queue.requeue, entry)
            await asyncio.sleep(cfg.retry_delay_s)
        else:
            # Succeed
            ms = (clock.monotonic() - started) * 1000
            log.ack(entry.frame_seq, entry.quality, entry.kind, entry.bytes, ms)
            await asyncio.to_thread(queue.mark_acked, entry)
