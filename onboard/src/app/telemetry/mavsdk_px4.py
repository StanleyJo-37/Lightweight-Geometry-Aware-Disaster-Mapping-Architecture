import asyncio

from mavsdk import System

from app.camera.types import Frame
from app.telemetry.base import Position, PositionBuffer, Telemetry
from app.utils import clock


class MavsdkTelemetry(Telemetry):
    """Position and heading from PX4 over MAVLink (MAVSDK).

    `run()` connects, then keeps a short history of positions. Frames are
    tagged with the sample closest to their capture time.
    """

    def __init__(
        self,
        address: str = "udpin://0.0.0.0:14540",
        keep_s: float = 30.0,
        max_age_s: float = 2.0,
        system_factory=System,  # the seam for tests
    ):
        self._address = address
        self._max_age_s = max_age_s
        self._system_factory = system_factory
        self._buffer = PositionBuffer(keep_s)
        self._heading: float | None = None

    def position_for(self, frame: Frame) -> Position | None:
        return self._buffer.at(frame.captured_at, self._max_age_s)

    async def run(self) -> None:
        drone = self._system_factory()
        await drone.connect(system_address=self._address)
        async for state in drone.core.connection_state():
            if state.is_connected:
                break
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._read_heading(drone))
            tg.create_task(self._read_position(drone))

    async def _read_heading(self, drone) -> None:
        async for h in drone.telemetry.heading():
            self._heading = h.heading_deg

    async def _read_position(self, drone) -> None:
        async for p in drone.telemetry.position():
            self._buffer.add(
                clock.now(),
                Position(p.latitude_deg, p.longitude_deg, p.relative_altitude_m, self._heading),
            )
