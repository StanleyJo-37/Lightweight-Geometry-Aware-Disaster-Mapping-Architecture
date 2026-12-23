#!/usr/bin/env python3
"""Fly the simulated drone over an area: take off, sweep it in parallel lanes, return, land.

    docker compose run --rm pilot                                  # 60 m, 400 x 200 m around the spawn point
    docker compose run --rm pilot --alt 40 --width 300 --height 150
    docker compose run --rm pilot --hover 120                      # go up, stay there, come down
    python3 fly_survey.py --dry-run                                # print the lanes, fly nothing

    docker compose run --rm pilot --record michael                 # fly once and keep the pictures

With --record the survey's pictures (first lane to last, all at --alt) and the
drone's positions are saved in ../onboard/recordings/<name>, in the format of the
drone app's replay camera. Replaying it gives every run the same pictures at the
same times, which a live flight never does: ./run_matrix.py --recording <name>.
Without --record it only flies.

Lanes run east-west, --width long, and are spread over --height, north to south.
Their spacing comes from what the camera sees at --alt and --sidelap. The nose
stays east on every lane, so all pictures have the same orientation.
Ctrl-C (or an error) sends the drone home to land.

It talks to PX4 on its onboard MAVLink port (14580), which leaves the broadcast
link on 14550 to the drone app's telemetry.
"""

import argparse
import asyncio
import contextlib
import json
import math
import os
import shutil
import time
from pathlib import Path

# x500_mono_cam_down's camera: 1.74 rad across, 1280 x 960. The image's top is the
# drone's nose, so its width is across the lane.
HFOV_RAD = 1.74
ASPECT = 960 / 1280
EARTH_M = 6371000.0
NOSE_DEG = 90.0  # east
STALL_S = 60  # give up when the drone gets no closer to its target for this long


def footprint(alt_m: float) -> tuple[float, float]:
    """Ground covered by one picture from `alt_m`: (across the lane, along it), metres."""
    across = 2 * alt_m * math.tan(HFOV_RAD / 2)
    return across, across * ASPECT


def lanes(width: float, height: float, spacing: float) -> list[tuple[float, float]]:
    """The sweep as (east, north) points around the area's centre, north lane first."""
    n = max(1, math.ceil(height / spacing))
    step = height / n
    points = []
    for i in range(n):
        north = height / 2 - step * (i + 0.5)
        ends = [(-width / 2, north), (width / 2, north)]
        points += ends if i % 2 == 0 else ends[::-1]
    return points


def offset(lat: float, lon: float, east: float, north: float) -> tuple[float, float]:
    return (lat + math.degrees(north / EARTH_M),
            lon + math.degrees(east / (EARTH_M * math.cos(math.radians(lat)))))


def distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    north = math.radians(lat2 - lat1) * EARTH_M
    east = math.radians(lon2 - lon1) * EARTH_M * math.cos(math.radians(lat1))
    return math.hypot(east, north)


class Recorder:
    """Saves camera frames and positions as a recording for the replay camera.

    Frame N gets the time N x interval: the camera is sampled in sim time, so this
    is the flight's own timing even when the sim runs slower than real time.
    Written to <name>.part and renamed at the end, so a recording is always whole.
    """

    def __init__(self, folder: Path, camera, telemetry, interval_s: float):
        self.folder, self.part = folder, folder.with_name(folder.name + ".part")
        self.camera, self.telemetry, self.interval_s = camera, telemetry, interval_s
        self.count = 0
        self._position, self._heading = None, None
        self._tasks: list[asyncio.Task] = []

    def start(self) -> None:
        shutil.rmtree(self.part, ignore_errors=True)
        (self.part / "frames").mkdir(parents=True)
        self._tasks = [asyncio.create_task(t) for t in
                       (self._follow_position(), self._follow_heading(), self._save_frames())]

    async def _follow_position(self) -> None:
        async for self._position in self.telemetry.subscribe_position():
            pass

    async def _follow_heading(self) -> None:
        async for h in self.telemetry.subscribe_heading():
            self._heading = h.heading_deg

    async def _save_frames(self) -> None:
        from PIL import Image

        while self._position is None or self._heading is None:
            await asyncio.sleep(0.02)
        async with contextlib.aclosing(self.camera.frames()) as frames:
            with open(self.part / "index.jsonl", "w") as index:
                async for frame in frames:
                    p, name = self._position, f"frames/{self.count:06d}.png"
                    entry = {"seq": self.count, "offset_s": round(self.count * self.interval_s, 3), "file": name,
                             "position": {"lat": p.latitude_deg, "lon": p.longitude_deg,
                                          "alt_m": p.relative_altitude_m, "heading_deg": self._heading}}
                    image = Image.fromarray(frame.image.numpy())
                    await asyncio.to_thread(image.save, self.part / name, compress_level=1)
                    index.write(json.dumps(entry) + "\n")
                    self.count += 1

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        results = await asyncio.gather(*self._tasks, return_exceptions=True)
        failed = [r for r in results if isinstance(r, Exception)]
        if failed:
            raise RuntimeError(f"recording failed: {failed[0]!r}") from failed[0]

    def finish(self) -> None:
        if not self.count:
            raise RuntimeError("the camera gave no pictures")
        # The container runs as root: hand the files to whoever owns the folder.
        owner = self.folder.parent.stat()
        for path in (self.part, *self.part.rglob("*")):
            os.chown(path, owner.st_uid, owner.st_gid)
        self.part.rename(self.folder)
        print(f"recorded {self.count} pictures, {(self.count - 1) * self.interval_s:.0f} s: {self.folder.name}", flush=True)


class Pilot:
    def __init__(self, action, telemetry):
        self.action, self.telemetry = action, telemetry

    async def first(self, stream, ok, what: str, timeout: float):
        """The first value of a telemetry stream that passes `ok`."""
        async def wait():
            async for v in stream:
                if ok(v):
                    return v
        try:
            return await asyncio.wait_for(wait(), timeout)
        except TimeoutError:
            raise RuntimeError(f"timed out after {timeout:.0f} s waiting for {what}") from None

    async def approach(self, left, what: str, tolerance: float) -> None:
        """Wait until `left(position)` metres is within tolerance. The sim can run
        slower than real time, so only a lack of progress is a failure."""
        best, since = math.inf, time.monotonic()
        while True:
            d = left(await self.first(self.telemetry.subscribe_position(), lambda p: True, "a position", 10))
            if d <= tolerance:
                return
            if d < best - 0.5:
                best, since = d, time.monotonic()
            elif time.monotonic() - since > STALL_S:
                raise RuntimeError(f"stuck {d:.0f} m from {what}")
            await asyncio.sleep(0.2)

    async def take_off(self, alt: float):
        print("waiting for a position fix", flush=True)
        await self.first(self.telemetry.subscribe_health(),
                         lambda h: h.is_global_position_ok and h.is_home_position_ok and h.is_armable,
                         "PX4 to be ready to arm", 180)
        home = await self.first(self.telemetry.subscribe_home(), lambda h: True, "the home position", 10)
        await self.action.set_takeoff_altitude(alt)
        await self.action.arm()
        await self.action.takeoff()
        print(f"taking off to {alt:.0f} m", flush=True)
        await self.approach(lambda p: abs(alt - p.relative_altitude_m), f"{alt:.0f} m altitude", 1.5)
        return home

    async def survey(self, home, points, alt: float, speed: float, recorder=None) -> None:
        for i, (east, north) in enumerate(points):
            lat, lon = offset(home.latitude_deg, home.longitude_deg, east, north)
            await self.action.goto_location(lat, lon, home.absolute_altitude_m + alt, NOSE_DEG)
            await self.action.set_current_speed(speed)
            await self.approach(lambda p: distance(p.latitude_deg, p.longitude_deg, lat, lon),
                                f"point {i + 1}", 3.0)
            if i == 0:
                print("survey start", flush=True)
                if recorder:
                    recorder.start()
            print(f"  point {i + 1}/{len(points)}  east {east:+.0f} m, north {north:+.0f} m", flush=True)
        if recorder:
            await recorder.stop()
        print("survey end", flush=True)

    async def go_home(self) -> None:
        print("returning and landing", flush=True)
        await self.action.return_to_launch()
        await self.first(self.telemetry.subscribe_armed(), lambda armed: not armed, "the landing", 600)
        print("landed", flush=True)


async def fly(args, points) -> None:
    from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
    from mavsdk.asyncio.plugins.action import ActionAsync
    from mavsdk.asyncio.plugins.telemetry import TelemetryAsync

    config = Configuration.create_with_component_type(ComponentType.GROUND_STATION)
    async with Mavsdk(config) as mavsdk:
        await mavsdk.add_any_connection(args.address)
        system = await mavsdk.first_autopilot(timeout_s=180)  # the sim may still be starting
        if system is None:
            raise RuntimeError(f"no autopilot answered at {args.address}")
        telemetry, recorder = TelemetryAsync(system), None
        pilot = Pilot(ActionAsync(system), telemetry)
        if args.record:
            from app.camera.gazebo import GazeboCamera  # the drone app's own camera

            recorder = Recorder(args.record, GazeboCamera(args.topic, 1 / args.fps), telemetry, 1 / args.fps)
        try:
            home = await pilot.take_off(args.alt)
            if args.hover:
                print("survey start", flush=True)
                await asyncio.sleep(args.hover)
                print("survey end", flush=True)
            else:
                await pilot.survey(home, points, args.alt, args.speed, recorder)
        finally:
            await pilot.go_home()
        if recorder:
            recorder.finish()


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--alt", type=float, default=60, help="metres above the takeoff point (depth is clipped above 65)")
    ap.add_argument("--width", type=float, default=400, help="east-west size of the area, metres")
    ap.add_argument("--height", type=float, default=200, help="north-south size of the area, metres")
    ap.add_argument("--speed", type=float, default=8, help="metres per second")
    ap.add_argument("--sidelap", type=float, default=0.3, help="overlap between neighbouring lanes, 0 to 0.9")
    ap.add_argument("--hover", type=float, default=0, help="stay above the takeoff point this many seconds instead")
    ap.add_argument("--record", metavar="NAME", help="save the survey's pictures as this recording")
    ap.add_argument("--fps", type=float, default=2, help="pictures per second of flight, with --record")
    ap.add_argument("--topic", default=os.environ.get("DRONE_CAMERA__GAZEBO_TOPIC"), help="the camera's Gazebo topic")
    ap.add_argument("--recordings", type=Path, default=Path("/recordings"), help="folder the recordings go in")
    ap.add_argument("--address", default="udpout://172.28.3.10:14580", help="PX4's MAVLink address")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()
    if min(args.alt, args.width, args.height, args.speed) <= 0 or not 0 <= args.sidelap <= 0.9:
        ap.error("sizes and speed must be positive, and --sidelap between 0 and 0.9")

    if args.record:
        if args.hover or args.fps <= 0 or not args.topic or Path(args.record).name != args.record:
            ap.error("--record needs a plain name, a camera --topic, a positive --fps and no --hover")
        args.record = args.recordings / args.record
        if args.record.exists():
            print(f"recording {args.record.name} exists already, not flying (delete it to record again)")
            return

    across, along = footprint(args.alt)
    points = lanes(args.width, args.height, across * (1 - args.sidelap))
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    print(f"{args.alt:.0f} m up, one picture covers {across:.0f} x {along:.0f} m; "
          + (f"hover {args.hover:.0f} s" if args.hover else
             f"{len(points) // 2} lane(s), {length:.0f} m, about {length / args.speed:.0f} s"), flush=True)
    if args.dry_run:
        for east, north in points:
            print(f"  east {east:+.0f} m, north {north:+.0f} m")
        return
    asyncio.run(fly(args, points))


if __name__ == "__main__":
    main()
