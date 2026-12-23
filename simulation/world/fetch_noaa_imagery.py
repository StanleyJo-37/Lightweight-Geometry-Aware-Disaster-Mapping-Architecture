#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["rasterio>=1.4", "numpy", "pillow"]
# ///
"""Download NOAA's Hurricane Michael aerial imagery and mosaic it into one ground texture.

    ./fetch_noaa_imagery.py                       # Mexico Beach, FL, 1000 m square
    ./fetch_noaa_imagery.py --lat 30.15 --lon -85.65 --size-m 2000
    ./fetch_noaa_imagery.py --list-collections    # the flights that cover the area, then stop

The imagery is NOAA's National Geodetic Survey Emergency Response Imagery, in the
open AWS bucket `noaa-eri-pds` (no account needed). Each flight ("collection") is a
set of 0.025 x 0.025 degree tiles of about 30 cm per pixel. The script picks the
flight that covers the area best, downloads only the tiles it needs (about 45 MB
each, kept in `cache/`), and writes:

    michael_ground.jpg    the texture: a square, north up, in UTM metres
    michael_ground.json   where it is (center, size, resolution) for the world file

The area is a square of `--size-m` metres centred on `--lat/--lon`, resampled to
`--res` metres per pixel (the imagery's own is about 0.3). The world file
(michael.sdf) puts this texture on a plane of the same size, so keep the two in step.
"""

import argparse
import json
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

BUCKET = "https://noaa-eri-pds.s3.amazonaws.com"
EVENT = "2018_Hurricane_Michael/"
TILE_DEG = 0.025  # every tile is 1'30" on a side; its name gives the north-west corner
MAX_TEXTURE_PX = 8192  # bigger textures fail on many GPUs

HERE = Path(__file__).resolve().parent
TILE_NAME = re.compile(r"C(\d{3})(\d{2})(\d{2})w(\d{2})(\d{2})(\d{2})n\.tif$")


def list_tiles() -> list[tuple[str, str, float, float]]:
    """(collection, key, west, north) for every tile of the event."""
    tiles, token = [], None
    while True:
        query = {"list-type": "2", "prefix": EVENT}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}/?{urllib.parse.urlencode(query)}") as r:
            root = ET.fromstring(r.read())
        ns = {"s": root.tag.split("}")[0].strip("{")}
        for c in root.findall("s:Contents", ns):
            key = c.findtext("s:Key", namespaces=ns) or ""
            m = TILE_NAME.search(key)
            if not m:
                continue
            d, mi, s, d2, mi2, s2 = (int(g) for g in m.groups())
            west = -(d + mi / 60 + s / 3600)
            north = d2 + mi2 / 60 + s2 / 3600
            tiles.append((key.split("/")[1], key, west, north))
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            return tiles
        token = root.findtext("s:NextContinuationToken", namespaces=ns)


def utm_crs(lon: float) -> str:
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"  # northern hemisphere


def download(key: str, cache: Path) -> Path:
    path = cache / Path(key).name
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(f"{BUCKET}/{key}") as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {path.name}  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--lat", type=float, default=29.9473, help="centre latitude (default: Mexico Beach, FL, on the damaged shore)")
    ap.add_argument("--lon", type=float, default=-85.4167, help="centre longitude")
    ap.add_argument("--size-m", type=float, default=1000, help="side of the square area, metres")
    ap.add_argument("--res", type=float, default=0.3, help="metres per pixel of the texture")
    ap.add_argument("--collection", help="use this flight, e.g. 20181011a_RGB (default: the best coverage)")
    ap.add_argument("--list-collections", action="store_true", help="show the flights that cover the area, then stop")
    ap.add_argument("--out", type=Path, default=HERE / "michael_ground.jpg")
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    args = ap.parse_args()

    px = round(args.size_m / args.res)
    if px > MAX_TEXTURE_PX:
        ap.error(f"{px} px is over {MAX_TEXTURE_PX}: raise --res or lower --size-m")

    # The area, as a square in UTM metres, and its lon/lat box (to find the tiles).
    crs = utm_crs(args.lon)
    with rasterio.Env():
        from rasterio.warp import transform

        cx, cy = (v[0] for v in transform("EPSG:4326", crs, [args.lon], [args.lat]))
    half = px * args.res / 2
    bounds = (cx - half, cy - half, cx + half, cy + half)
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)

    # Tiles whose 0.025-degree box touches the area, grouped by flight.
    by_flight: dict[str, list[str]] = defaultdict(list)
    for flight, key, tw, tn in list_tiles():
        if tw < east and tw + TILE_DEG > west and tn > south and tn - TILE_DEG < north:
            by_flight[flight].append(key)
    if not by_flight:
        raise SystemExit("no Hurricane Michael imagery covers that area")

    needed = (math.ceil((east - 1e-9) / TILE_DEG) - math.floor(west / TILE_DEG)) * (
        math.ceil(north / TILE_DEG) - math.floor((south + 1e-9) / TILE_DEG)
    )
    print(f"area: {args.size_m:.0f} m square at {args.lat}, {args.lon} ({crs}); needs {needed} tile(s)")
    for flight, keys in sorted(by_flight.items()):
        print(f"  {flight}: {len(keys)} tile(s)")
    if args.list_collections:
        return

    flight = args.collection or max(sorted(by_flight, reverse=True), key=lambda f: len(by_flight[f]))
    if flight not in by_flight:
        raise SystemExit(f"{flight} has no tile in the area")
    keys = sorted(by_flight[flight])
    if len(keys) < needed:
        print(f"warning: {flight} covers {len(keys)} of {needed} tiles; the rest will be black")
    print(f"using {flight}: {len(keys)} tile(s)")

    paths = [download(k, args.cache) for k in keys]

    # Mosaic: each tile warped to UTM, cut to the area, first valid pixel wins.
    # Band 4 is an alpha of 0 outside the flight's footprint (nodata 0), so tiles
    # overlapping at their edges blend cleanly into the others.
    sources = [rasterio.open(p) for p in paths]
    vrts = [WarpedVRT(s, crs=crs, resampling=Resampling.bilinear, nodata=0) for s in sources]
    mosaic, _ = merge(vrts, bounds=bounds, res=args.res, indexes=[1, 2, 3], nodata=0,
                      resampling=Resampling.bilinear)
    for d in (*vrts, *sources):
        d.close()

    img = np.moveaxis(mosaic, 0, -1)
    if img.shape[:2] != (px, px):
        raise SystemExit(f"mosaic came out {img.shape[:2]}, expected {(px, px)}")
    empty = float((img.max(axis=-1) == 0).mean())
    Image.fromarray(img).save(args.out, quality=93)
    meta = {
        "source": f"NOAA NGS Emergency Response Imagery, {EVENT}{flight}",
        "center_lat": args.lat, "center_lon": args.lon,
        "size_m": px * args.res, "res_m": args.res, "pixels": px, "crs": crs,
        "north_up": True, "tiles": [Path(k).name for k in keys], "empty_fraction": round(empty, 4),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} ({px} x {px} px, {px * args.res:.0f} m, {empty:.1%} empty)")


if __name__ == "__main__":
    main()
