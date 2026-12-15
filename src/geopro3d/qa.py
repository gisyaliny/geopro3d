"""Model quality checks: the physical errors a viewer would otherwise find by eye.

check_model(lots, elements_fc, dtm_path) -> report dict, with a count and examples per check:
  unsound_footprints   lots that still have parts narrower than rules.MIN_WIDTH (expected 0)
  opening_overlaps     doors / windows / shopfronts of different facades occupying the same spot
  outside_ground       lots not fully on the terrain raster (no ground mesh under them)
  floating             lots whose wall foot is > FLOAT_TOL m above the ground just outside them
  buried_openings      doors / windows / shopfronts starting > STEP_TOL m below the street in front
  floating_doors       doors starting > DOOR_STEP m above the street in front (no step modelled)
  blank_upper_floors   street facades > BLANK_H m high above the street with no window above UPPER_Z m
                       (side walls built against a neighbour are legitimately blank)
(dtm_path is the street DTM; a wall foot below the street on a slope is a stone socle by design.)
check_facilities(rows) adds duplicate_shops: the same sign read on two facades within DUP_DIST m.
"""
from __future__ import annotations

import difflib

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from shapely.geometry.polygon import orient

from .rules import sound_footprint

OPENINGS = ("entrance", "window", "shopfront")
FLOAT_TOL, STEP_TOL, DOOR_STEP = 0.3, 0.2, 0.5     # m
BLANK_H, UPPER_Z = 8.0, 4.5                         # m above the street
GROUND_OFFSET = 0.7                                 # m in front of the wall (as rules.ground())
DUP_DIST, DUP_SIGN = 15.0, 0.85     # m, SequenceMatcher ratio
N_EXAMPLES = 10


# re-cleaning a sound lot can still bevel a sharp corner tip a little more (~1-2 % on 20 m2 lots);
# a narrow part shows up as a split, a vanished lot or a larger loss
UNSOUND_TOL = 0.02

def _report(items):
    return {"count": len(items), "examples": items[:N_EXAMPLES]}


def check_model(lots, elements_fc: dict, dtm_path, crs: str = "EPSG:2154") -> dict:
    out = {}
    out["unsound_footprints"] = _report([
        l.id for l in lots
        if len(p := sound_footprint(l.polygon)) != 1 or abs(p[0].area - l.polygon.area) > UNSOUND_TOL * l.polygon.area])

    # openings: centre (x, y), half width from u0/u1, height range z0..z1
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ops = [f["properties"] for f in elements_fc["features"] if f["properties"]["label"] in OPENINGS]
    xy = np.array([tr.transform(*f["geometry"]["coordinates"][:2]) for f in elements_fc["features"]
                   if f["properties"]["label"] in OPENINGS]).reshape(-1, 2)
    half = np.array([abs((p.get("u1") or 0) - (p.get("u0") or 0)) / 2 for p in ops])
    tree, pairs = cKDTree(xy), []
    for i, j in sorted(tree.query_pairs(r=1.5)):
        a, b = ops[i], ops[j]
        if a["facade"] == b["facade"]:
            continue                       # one facade's layout never overlaps itself (split semantics)
        if np.hypot(*(xy[i] - xy[j])) < min(half[i], half[j]) and min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]) > 0.3:
            pairs.append([a["id"], b["id"]])
    out["opening_overlaps"] = _report(pairs)

    with rasterio.open(dtm_path) as r:
        bounds, nod = shapely.box(*r.bounds), r.nodata
        out["outside_ground"] = _report([l.id for l in lots if not bounds.contains(l.polygon)])
        floating = []
        for l in lots:
            ring = shapely.get_exterior_ring(max(shapely.get_parts(l.polygon.buffer(0.5, join_style="mitre")),
                                                 key=lambda g: g.area))       # old (unsound) lots can be multi-part
            n = max(int(ring.length / 0.5), 4)
            z = np.array([v[0] for v in r.sample([ring.interpolate(k / n, normalized=True).coords[0] for k in range(n)])])
            z = z[np.isfinite(z) & (z != nod)] if nod is not None else z[np.isfinite(z)]
            if not len(z):
                continue
            if l.base_z - z.min() > FLOAT_TOL:
                floating.append([l.id, round(l.base_z - float(z.min()), 2)])
    out["floating"] = _report(floating)
    out.update(_openings_vs_street(lots, elements_fc, dtm_path, tr))
    return out


def _openings_vs_street(lots, elements_fc, dtm_path, tr) -> dict:
    """Compare each opening with the street ground GROUND_OFFSET m in front of its wall plane."""
    by_id = {l.id: l for l in lots}
    edges = {}                                    # facade id -> (a, unit outward normal)

    def front(fid, lid):
        if fid not in edges:
            poly = orient(shapely.force_2d(by_id[lid].polygon), 1.0)
            ri, i = (int(v) for v in fid.rsplit("/f", 1)[1].split("."))   # f<ring>.<edge>, ring 0 = exterior
            ring = np.asarray((poly.exterior if ri == 0 else poly.interiors[ri - 1]).coords)
            d = ring[i + 1] - ring[i]
            edges[fid] = ring[i], np.array([d[1], -d[0]]) / np.hypot(*d)   # right-hand normal = outward (orient 1.0)
        return edges[fid]

    feats = [f for f in elements_fc["features"] if f["properties"]["label"] in OPENINGS
             and f["properties"].get("facade") and f["properties"]["lot"] in by_id]
    if not feats:
        return {k: _report([]) for k in ("buried_openings", "floating_doors", "blank_upper_floors")}
    xy = np.array([tr.transform(*f["geometry"]["coordinates"][:2]) for f in feats])
    pts = []
    for f, p in zip(feats, xy):               # recessed openings: measure from the wall plane, like rules.ground()
        a, n = front(f["properties"]["facade"], f["properties"]["lot"])
        pts.append(p + (GROUND_OFFSET - np.dot(p - a, n)) * n)
    with rasterio.open(dtm_path) as r:
        g = np.array([v[0] for v in r.sample(pts)], float)
    buried, floating, upper, street = [], [], {}, {}
    for f, z in zip(feats, g):
        p = f["properties"]
        if p["z0"] < z - STEP_TOL:
            buried.append([p["id"], round(float(z - p["z0"]), 2)])
        if p["label"] == "entrance" and p["z0"] > z + DOOR_STEP:
            floating.append([p["id"], round(float(p["z0"] - z), 2)])
        street.setdefault(p["facade"], z)
        upper[p["facade"]] = upper.get(p["facade"], False) or (p["label"] == "window" and p["z0"] > z + UPPER_Z)
    def is_street(fid):
        l, (ri, i) = by_id[fid.rsplit("/f", 1)[0]], (int(v) for v in fid.rsplit("/f", 1)[1].split("."))
        return ri == 0 and bool(l.edge_tags) and i < len(l.edge_tags) and l.edge_tags[i] == "street"

    blank = [fid for fid, has in upper.items() if not has and is_street(fid) and
             (l := by_id[fid.rsplit("/f", 1)[0]]).base_z + l.attrs.get("eave", 0) - street[fid] > BLANK_H]
    return {"buried_openings": _report(sorted(buried, key=lambda b: -b[1])),
            "floating_doors": _report(sorted(floating, key=lambda b: -b[1])),
            "blank_upper_floors": _report(blank)}


def check_facilities(rows: list[dict], crs: str = "EPSG:2154") -> dict:
    """Shops with the same sign on different facades within DUP_DIST m (one shop counted twice)."""
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    shops = [r for r in rows if r["kind"] == "shop" and r.get("sign_text")]
    xy = np.array([tr.transform(r["lon"], r["lat"]) for r in shops]).reshape(-1, 2)
    dup = []
    for i, j in sorted(cKDTree(xy).query_pairs(r=DUP_DIST)) if len(shops) > 1 else []:
        a, b = shops[i], shops[j]
        if a["facade"] != b["facade"] and difflib.SequenceMatcher(
                None, a["sign_text"].lower(), b["sign_text"].lower()).ratio() >= DUP_SIGN:
            dup.append([a["sign_text"], a["facade"], b["facade"]])
    return {"duplicate_shops": _report(dup)}


def summary(report: dict) -> str:
    return ", ".join(f"{k} {v['count']}" for k, v in report.items())
