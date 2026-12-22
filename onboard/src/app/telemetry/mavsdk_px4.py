import asyncio
import math

from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync

from app.camera.types import Frame
from app.telemetry.base import Position, PositionBuffer, Telemetry
from app.utils import clock


def default_mavsdk() -> Mavsdk:
    """The drone app is a companion computer next to the autopilot."""
    return Mavsdk(Configuration.create_with_component_type(ComponentType.COMPANION_COMPUTER))


class MavsdkTelemetry(Telemetry):
    """Position and heading from PX4 over MAVLink (MAVSDK 4.x, the native binding).

    `run()` connects, then keeps a short history of positions. Frames are
    tagged with the sample closest to their capture time.
    """

    def __init__(
        self,
        address: str = "udp://:14540",
        keep_s: float = 30.0,
        max_age_s: float = 2.0,
        connect_timeout_s: float = 30.0,
        mavsdk_factory=default_mavsdk,  # the seams for tests
        telemetry_factory=TelemetryAsync,
    ):
        self._address = address
        self._max_age_s = max_age_s
        self._connect_timeout_s = connect_timeout_s
        self._mavsdk_factory = mavsdk_factory
        self._telemetry_factory = telemetry_factory
        self._buffer = PositionBuffer(keep_s)
        self._heading: float | None = None

    def position_for(self, frame: Frame) -> Position | None:
        return self._buffer.at(frame.captured_at, self._max_age_s)

    async def run(self) -> None:
        async with self._mavsdk_factory() as mavsdk:
            await mavsdk.add_any_connection(self._address)
            system = await mavsdk.first_autopilot(timeout_s=self._connect_timeout_s)
            if system is None:
                raise ConnectionError(
                    f"no autopilot found at {self._address} within {self._connect_timeout_s} s"
                )
            telemetry = self._telemetry_factory(system)
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._read_heading(telemetry))
                tg.create_task(self._read_position(telemetry))

    async def _read_heading(self, telemetry) -> None:
        async for h in telemetry.subscribe_heading():
            # MAVSDK reports a missing value as NaN.
            self._heading = None if math.isnan(h.heading_deg) else h.heading_deg

    async def _read_position(self, telemetry) -> None:
        async for p in telemetry.subscribe_position():
            alt = p.relative_altitude_m
            if math.isnan(alt):
                alt = p.absolute_altitude_m
            if math.isnan(p.latitude_deg) or math.isnan(p.longitude_deg) or math.isnan(alt):
                continue  # no usable fix yet
            self._buffer.add(
                clock.now(), Position(p.latitude_deg, p.longitude_deg, alt, self._heading)
            )
