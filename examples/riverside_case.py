"""Worked case without downloads: a riverside block on a slope -> 3D model, flood exposure, walking time.

Builds a synthetic site (terrain rising 10 m from a river bank, six buildings, two streets, one bus stop) and runs
the three steps a real site goes through:

    1. geopro3d.site.build   footprints + roads + DTM + rules -> model.glb, elements.geojson (every window, door ...)
    2. geopro3d.flood.build  still-water level raised step by step, connected to the river -> per building and door
    3. geopro3d.walk.build   slope-aware (Tobler) walking time from every building to the bus stop

Run:  python examples/riverside_case.py [out_dir]       (default ./riverside_case)
For a real site replace the synthetic inputs with your own files; see the WVU case study in the README.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geopro3d import flood, walk
from geopro3d.site import Site, build

CRS = "EPSG:32617"                         # UTM 17N; any projected CRS in metres works
X0, Y0, RES, W, H = 500000.0, 4400000.0, 0.5, 240, 160   # 120 m x 80 m DTM at 0.5 m
RIVER_Z, BANK_X, RISE = 240.0, 10.0, 0.10  # river bed 240 m; ground rises 10 cm per m east of the bank
WATER = 241.0                              # normal river surface (m); the flood step raises it by d


def fc(features):
    return json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": CRS}},
                       "features": features})


def footprint(i, x, y, w, d, height, use):
    ring = list(box(X0 + x, Y0 + y, X0 + x + w, Y0 + y + d).exterior.coords)
    return {"type": "Feature", "properties": {"id": f"b{i}", "height": height, "use": use},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def line(coords, **props):
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": [[X0 + x, Y0 + y] for x, y in coords]}}


def write_inputs(root: Path) -> Path:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    # buildings: a row along the river (some below the flood range), a row further up the slope
    rows = [(14, 30, 12, 10, 7.0, "shop"), (28, 30, 10, 10, 9.0, "residential"), (40, 30, 14, 10, 12.0, "residential"),
            (60, 30, 12, 10, 9.0, "shop"), (80, 30, 12, 12, 15.0, "residential"), (96, 30, 10, 10, 6.0, "residential")]
    (data / "buildings.json").write_text(fc([footprint(i, *r) for i, r in enumerate(rows)]))
    streets = [line([(12, 24), (118, 24)], nature="residential", name="River Street"),
               line([(70, 2), (70, 78)], nature="residential", name="Hill Street")]
    (data / "roads.json").write_text(fc(streets))
    (data / "lc_roads.json").write_text(fc(streets))       # walking network (OSM highway values in "nature")
    xs = X0 + (np.arange(W) + 0.5) * RES
    z = np.where(xs - X0 < BANK_X, RIVER_Z, RIVER_Z + 1.5 + (xs - X0 - BANK_X) * RISE)
    with rasterio.open(data / "terrain.tif", "w", driver="GTiff", height=H, width=W, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(X0, Y0 + H * RES, RES, RES), nodata=-9999) as w:
        w.write(np.tile(z, (H, 1)).astype("float32"), 1)
    return data


def attrs(p):
    return {"eave": p["height"], "floors": max(1, round(p["height"] / 3)),
            "usage": "Commercial et services" if p["use"] == "shop" else "Résidentiel"}


def main(root: Path):
    data = write_inputs(root)
    site = Site(data=data, out=root / "out", crs=CRS, attrs_fn=attrs, id_field="id", name="riverside")

    run = build(site, use_lidar=False, out_dir=site.out / "model")   # flood.build reads out/model/elements.geojson
    print("model:", {k: run[k] for k in ("footprints", "lots", "elements", "triangles", "lots_failed")})

    # flood: one still-water level W for the whole DTM, seeded in the river channel, raised from -1 to +6 m
    with rasterio.open(data / "terrain.tif") as r:
        shape = r.shape
    fl = flood.build(site, np.full(shape, WATER), box(X0, Y0, X0 + BANK_X - 1, Y0 + H * RES), lo=-1.0, hi=6.0)
    print("flood:", {k: fl["summary"][k] for k in ("buildings", "doors", "touched_at_0", "flooded_m2_at_0")})
    for bid, v in sorted(fl["buildings"].items()):    # None = still dry at the top of the range
        print(f"  {bid}: wall wet at d = {v['touch']} m, first door wet at d = {v['door']} m")

    # walking: one bus stop at the uphill (east) end of River Street
    fu = site.out / "furniture"
    fu.mkdir(parents=True, exist_ok=True)
    (fu / "furniture.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": "stop1", "cat": "bus_stop", "x": X0 + 118, "y": Y0 + 24},
         "geometry": {"type": "Point", "coordinates": [X0 + 118, Y0 + 24]}}]}))
    wk = walk.build(site)
    for bid, v in sorted(wk["buildings"].items()):
        print(f"  {bid}: {v['min']} min to the bus stop, {v['m']} m, climb {v['climb_m']} m")
    print("outputs in", site.out.resolve())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("riverside_case"))
