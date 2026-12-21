from abc import ABC, abstractmethod
from asyncio.queues import Queue

from app.sender.uplink import Uplink
from app.config import SenderConfig
from app.utils.logging import MissionLogger


class Sender(ABC):
    def __init__(self, cfg: SenderConfig, uplink: Uplink, mission_id: str, log: MissionLogger) -> None:
        self._cfg = cfg
        self._uplink = uplink
        self._mission_id = mission_id
        self._log = log
        # Packages still unsent when run() returned (only StoredSender can leave any).
        self.undelivered = 0

    @abstractmethod
    async def run(self, inp: Queue) -> None:
        """Runs send loop on input queue"""
