from asyncio.queues import Queue

import httpx

from packager.package import Quality
from sender.base import Sender
from utils import clock


class DirectSender(Sender):
    async def run(self, inp: Queue):
        while (item := await inp.get()) is not None:
            frame, packages = item
            package = packages[Quality.HIGH]
            kind = "quick"
            meta = {
                "mission_id": self._mission_id,
                **package.meta,
                "kind": kind,
                "sent_at": clock.to_iso(clock.now()),
                # TODO position (telemetry) and the sender block (queue state, links)
            }
            q = package.quality.value
            self._log.send_attempt(frame.seq, q, kind, package.size)
            started = clock.monotonic()
            try:
                await self._uplink.send(package, meta)
            except httpx.HTTPError as e:
                ms = (clock.monotonic() - started) * 1000
                reason = type(e).__name__
                self._log.send_failed(frame.seq, q, kind, package.size, ms, reason)
                # No queue and no retry here, so a failed send is a lost frame.
                self._log.frame_lost(frame.seq, q, kind, package.size, reason)
            else:
                ms = (clock.monotonic() - started) * 1000
                self._log.ack(frame.seq, q, kind, package.size, ms)
