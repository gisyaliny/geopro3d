"""River inundation: static ("bathtub") flood extent with hydraulic connectivity, per building and per door.

    surface     a reference water-surface elevation raster W on the DTM grid (e.g. a regulatory 1 % annual-
                chance water surface interpolated from cross-sections); a scenario is an offset d (m) of the
                whole surface, so one run serves every river stage (the explorer's slider).
    ground      the LiDAR street DTM (site.street_dtm); building footprints block the water.
    connectivity a cell floods at offset d only if a path of open cells with ground <= W + d joins it to the
                river (seed cells, e.g. LiDAR water). Its spill offset t is the lowest such d, found by sweeping d
                in STEP_M increments with 8-connected component labelling; scenario d floods {t <= d} with
                depth W + d - z (so t is quantised to STEP_M).
    buildings   'touch': lowest d at which water reaches open ground within RING_M of the footprint (nan beyond hi);
                'margin': lowest ground there above W (m), defined at any height (no connectivity).
    doors       generated entrances (out/model/elements.geojson, label 'entrance', sill z0); a door floods when the
                water in front of it (open cells within DOOR_M) is above its sill: d_door = max(t_front, z0 - W).

Outputs: out/flood/spill.tif (t, float32, nan = not reached in [lo, hi]), surface.tif (W), flood.json, summary.json.
Not modelled: flow, timing and velocity, rainfall and storm drains (backflow), defences or openings not in the DTM, bridge blockage, basements.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import shapely
from affine import Affine
from scipy import ndimage

STEP_M = 0.1
RING_M = 1.0
DOOR_M = 2.0
EIGHT = np.ones((3, 3), bool)


def spill(z, w, seeds, blocked, lo, hi, step=STEP_M):
    """Lowest offset d in [lo, hi] (multiple of step) at which each cell is wet and connected to a seed cell
    through cells with z <= w + d that are not blocked. nan where never reached."""
    h = z - w
    t = np.full(z.shape, np.nan, np.float32)
    for d in np.round(np.arange(lo, hi + step / 2, step), 6):
        wet = (h <= d) & ~blocked
        lab, _ = ndimage.label(wet, structure=EIGHT)
        keep = np.unique(lab[seeds & wet])
        conn = np.isin(lab, keep[keep > 0])
        t[conn & np.isnan(t)] = d
    return t


def door_window(transform, shape, east, north, radius=DOOR_M):
    """Clip the search to the raster; a door centred outside the grid has no coverage."""
    row, col = rasterio.transform.rowcol(transform, east, north)
    height, width = shape
    if not (0 <= row < height and 0 <= col < width):
        return None
    pad = int(np.ceil(radius / abs(transform.a)))
    return (slice(max(0, row - pad), min(height, row + pad + 1)),
            slice(max(0, col - pad), min(width, col + pad + 1)))


def build(site, surface, seeds, lo=-6.0, hi=6.0, step=STEP_M, meta=None) -> dict:
    """surface: W raster aligned with site.street_dtm (same shape); seeds: shapely geometry of the river.
    -> out/flood/ (spill.tif, surface.tif, flood.json per building and door, summary.json)."""
    from . import site as S
    with rasterio.open(S.street_dtm(site)) as r:
        z, tr, prof, nod = r.read(1).astype(float), r.transform, r.profile, r.nodata
    if surface.shape != z.shape:
        raise ValueError(f"surface {surface.shape} != DTM {z.shape}")
    bad = (z == nod) | ~np.isfinite(z) | ~np.isfinite(surface)
    b = gpd.read_file(site.data / "buildings.json").to_crs(site.crs)
    blocked = rasterio.features.geometry_mask(b.geometry, z.shape, tr, invert=True) | bad
    seed = rasterio.features.geometry_mask([seeds], z.shape, tr, invert=True) & ~blocked
    if not seed.any():
        raise ValueError("no open DTM cell inside the river seed geometry")
    zz = np.where(bad, np.inf, z)
    t = spill(zz, np.where(bad, 0, surface), seed, blocked, lo, hi, step)
    res = abs(tr.a)

    # doors: water in front = the open cell within DOOR_M that floods first
    el = gpd.read_file(site.out / "model" / "elements.geojson")
    el = el[el["label"] == "entrance"].to_crs(site.crs)
    doors = {}
    outside = 0
    for _, e in el.iterrows():
        sl = door_window(tr, t.shape, e.geometry.x, e.geometry.y)
        if sl is None:
            outside += 1
            doors.setdefault(e["lot"].split("/")[0], []).append(None)
            continue
        tt = np.where(blocked[sl] | np.isnan(t[sl]), np.inf, t[sl])
        if not np.isfinite(tt).any():
            doors.setdefault(e["lot"].split("/")[0], []).append(None)
            continue
        i = np.unravel_index(np.argmin(tt), tt.shape)
        wd = float(surface[sl][i])
        doors.setdefault(e["lot"].split("/")[0], []).append(
            {"d": round(max(float(tt[i]), e["z0"] - wd), 2), "z0": round(float(e["z0"]), 2), "w": round(wd, 2)})
    out = {}
    for _, row in b.iterrows():
        g = shapely.force_2d(row.geometry)
        ring = g.buffer(RING_M).difference(g)
        x0, y0, x1, y1 = ring.bounds
        r0, c0 = (max(v, 0) for v in rasterio.transform.rowcol(tr, x0, y1))
        r1, c1 = rasterio.transform.rowcol(tr, x1, y0)
        rs, cs = slice(r0, r1 + 1), slice(c0, c1 + 1)
        sub = t[rs, cs]
        m = rasterio.features.geometry_mask([ring], sub.shape, tr * Affine.translation(c0, r0), invert=True) & ~blocked[rs, cs]
        tt = sub[m]
        tt = tt[np.isfinite(tt)]
        hh = (zz[rs, cs] - surface[rs, cs])[m]                  # ground height above W next to the walls
        hh = hh[np.isfinite(hh)]
        bid = row[site.id_field]
        ds = [x["d"] for x in doors.get(bid, []) if x]
        out[bid] = {"touch": round(float(tt.min()), 2) if len(tt) else None,
                    "margin": round(float(hh.min()), 2) if len(hh) else None,
                    "door": round(min(ds), 2) if ds else None, "doors": doors.get(bid, [])}
    d = site.out / "flood"
    d.mkdir(parents=True, exist_ok=True)
    prof.update(dtype="float32", nodata=np.nan, count=1, compress="deflate")
    for name, a in (("spill.tif", t), ("surface.tif", surface.astype(np.float32))):
        with rasterio.open(d / name, "w", **prof) as o:
            o.write(a.astype(np.float32), 1)
    touch = [v["touch"] for v in out.values() if v["touch"] is not None]
    summary = {"buildings": len(out), "doors": int(len(el)), "range": [lo, hi], "step": step,
               "doors_outside_grid": outside,
               "touched_at_0": int(sum(x <= 0 for x in touch)),
               "doors_wet_at_0": int(sum(1 for v in out.values() for x in v["doors"] if x and x["d"] <= 0)),
               "buildings_door_wet_at_0": int(sum(1 for v in out.values() if v["door"] is not None and v["door"] <= 0)),
               "flooded_m2_at_0": round(float(np.sum(t <= 0) * res * res)),
               "params": {"RING_M": RING_M, "DOOR_M": DOOR_M},
               "method": "static inundation with 8-connectivity to the river seed; buildings block flow",
               "not_modelled": __doc__.strip().splitlines()[-1].removeprefix("Not modelled: "), **(meta or {})}
    (d / "flood.json").write_text(json.dumps({"summary": summary, "buildings": out}, separators=(",", ":")), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"summary": summary, "buildings": out, "spill": t}


if __name__ == "__main__":
    # self-check: a basin behind a 2 m ridge stays dry until the water tops the ridge, even though its floor
    # is below the water; a blocked wall cell cuts the connection.
    z = np.array([[0, 0, 2, -1, -1]], float)
    t = spill(z, np.zeros_like(z), np.array([[1, 0, 0, 0, 0]], bool), np.zeros_like(z, bool), -2, 3, 0.5)
    assert t[0, 1] == 0 and t[0, 3] == 2 and t[0, 4] == 2, t
    t = spill(z, np.zeros_like(z), np.array([[1, 0, 0, 0, 0]], bool), np.array([[0, 0, 1, 0, 0]], bool), -2, 3, 0.5)
    assert np.isnan(t[0, 3]), t
    print("ok", t.tolist())
