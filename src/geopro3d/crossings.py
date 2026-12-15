"""Painted pedestrian crossings: OSM + Mapillary candidates, land-cover extent, orthophoto check, stripe geometry.

    candidates   OSM highway=crossing nodes and footway=crossing ways (data/osm_crossings.json), and Mapillary
                 'marking--discrete--crosswalk-zebra' detections (data/mapillary_features.json); merged within
                 MERGE_M. OSM tags say whether a crossing is painted (crossing=unmarked, crossing:markings=no).
    direction    a crossing way gives it; otherwise perpendicular to the nearest centreline open to cars (lc_roads.json).
    extent       centred on that centreline, as long as its carriageway width (lc_roads.json largeur_de_chaussee,
                 the width that made the land-cover roadway class; land-cover pedestrian areas often cover
                 intersections, so walking the roadway cells fails there); without a width, the roadway run
                 in out/landcover/landcover.tif. A crossing must span MIN_LEN..MAX_LEN m.
    ortho check  white paint raises the bright tail of the orthophoto: score = 75th-percentile lightness inside
                 the crossing minus that of the same rectangle shifted SHIFT_M up and down the road. The
                 threshold is the 95th percentile of the score at random roadway points (so ~5 % false
                 positives by construction), not a hand-picked value. The check is used only if it finds paint at
                 >= 10 % of the OSM-painted crossings (2x its false-positive rate); otherwise only recorded. Cf. aerial-image sidewalk and crosswalk
                 mapping (Hosseini et al. 2023, CEUS, Tile2Net); here only a check, not a detector.
    keep rule    OSM painted (zebra / marked / uncontrolled / traffic_signals / markings=*) -> kept (hand-mapped;
                 trees, shadows or an older photo can hide paint); OSM untagged or Mapillary-only -> kept if
                 the orthophoto shows paint or both sources agree; OSM unmarked -> kept only if the photo shows
                 paint (the tag may be stale).
    geometry     'zebra' (continental bars along the road: BAR_W wide, BAR_GAP apart, WIDTH long) or 'lines'
                 (two transverse lines, crossing:markings=lines). Dimensions are rule defaults, not surveyed.

Outputs: out/crossings/crossings.geojson (rectangles, WGS84, every candidate with its decision), summary.json.
"""
from __future__ import annotations

import json
from collections import Counter

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import Transformer

MERGE_M = 10.0          # OSM node / way / Mapillary detections of one crossing
WIDTH = 3.0             # crossing width along the road (m)
BAR_W, BAR_GAP = 0.5, 0.6
MIN_LEN, MAX_LEN = 3.0, 30.0
SNAP_M = 5.0            # a candidate off the carriageway (Mapillary triangulation) moves to the nearest roadway cell
SHIFT_M = 7.0
PAINTED = {"zebra", "marked", "uncontrolled", "traffic_signals"}
MLY_ZEBRA = "marking--discrete--crosswalk-zebra"


def painted_tag(tags: dict) -> str:
    """'yes' | 'no' | 'unknown' from OSM crossing tags."""
    m, c = tags.get("crossing:markings"), tags.get("crossing")
    if m == "no" or c == "unmarked":
        return "no"
    if (m and m != "no") or c in PAINTED or tags.get("crossing_ref") == "zebra":
        return "yes"
    return "unknown"


def _candidates(site, to_crs):
    out = []
    p = site.data / "osm_crossings.json"
    for f in json.loads(p.read_text(encoding="utf-8"))["features"] if p.exists() else []:
        t, g = f["properties"], f["geometry"]
        xy = np.array(to_crs.transform(*np.array(g["coordinates"], float).reshape(-1, 2).T)).T
        c = {"x": float(xy[:, 0].mean()), "y": float(xy[:, 1].mean()), "src": {"osm"}, "painted": painted_tag(t),
             "style": "lines" if t.get("crossing:markings") == "lines" else "zebra", "osm_id": [t["osm_id"]], "axis": None}
        if g["type"] == "LineString":
            # the way's middle part crosses the road; its overall direction is the crossing axis
            d = xy[-1] - xy[0]
            if np.hypot(*d) > 1.0:
                c["axis"] = d / np.hypot(*d)
            mid = shapely.LineString(xy).interpolate(0.5, normalized=True)
            c["x"], c["y"] = mid.x, mid.y
        out.append(c)
    p = site.data / "mapillary_features.json"
    for f in json.loads(p.read_text(encoding="utf-8"))["features"] if p.exists() else []:
        if f["properties"].get("object_value") == MLY_ZEBRA:
            x, y = to_crs.transform(*f["geometry"]["coordinates"])
            out.append({"x": x, "y": y, "src": {"mapillary"}, "painted": "yes", "style": "zebra", "osm_id": [], "axis": None,
                        "mly_id": [f["properties"]["id"]]})
    return out


def _merge(cands):
    """Greedy: ways first (they carry the axis), then nodes, then Mapillary; join within MERGE_M."""
    order = sorted(cands, key=lambda c: (c["axis"] is None, "osm" not in c["src"]))
    kept = []
    for c in order:
        hit = next((k for k in kept if np.hypot(k["x"] - c["x"], k["y"] - c["y"]) < MERGE_M), None)
        if hit is None:
            kept.append({**c, "src": set(c["src"]), "mly_id": list(c.get("mly_id", []))})
            continue
        hit["src"] |= c["src"]
        hit["osm_id"] += c["osm_id"]
        hit["mly_id"] += c.get("mly_id", [])
        if "osm" in c["src"]:      # OSM 'no'/'yes' beats 'unknown'; 'yes' beats 'no' (node and way disagree: paint is positive evidence)
            if hit["painted"] == "unknown" or (c["painted"] == "yes" and hit["painted"] == "no"):
                hit["painted"] = c["painted"]
            if c["style"] == "lines":
                hit["style"] = "lines"
    return kept


class _Raster:
    def __init__(self, arr, transform):
        self.a, self.inv = arr, ~transform

    def at(self, x, y):
        c, r = self.inv * (np.asarray(x), np.asarray(y))
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        ok = (r >= 0) & (r < self.a.shape[0]) & (c >= 0) & (c < self.a.shape[1])
        out = np.full(np.shape(r), np.nan)
        out[ok] = self.a[r[ok], c[ok]]
        return out


def _extent(cx, cy, u, road: _Raster, step=0.25, gap=1.0):
    """Roadway run through (cx, cy) along u: (t_min, t_max) in m, allowing gaps <= `gap` (markings, manholes)."""
    ends = []
    for sgn in (-1, 1):
        t, last, miss = 0.0, 0.0, 0.0
        while t < MAX_LEN:
            t += step
            if road.at(cx + sgn * t * u[0], cy + sgn * t * u[1]) == 1:
                last, miss = t, 0.0
            else:
                miss += step
                if miss > gap:
                    break
        ends.append(sgn * last)
    return ends[0], ends[1]


def _rect_samples(cx, cy, u, v, t0, t1, w=WIDTH, step=0.3):
    """Sample points of the rectangle [t0, t1] along u x [-w/2, w/2] along v."""
    a, b = np.meshgrid(np.arange(t0, t1, step), np.arange(-w / 2, w / 2 + 1e-6, step))
    return cx + a.ravel() * u[0] + b.ravel() * v[0], cy + a.ravel() * u[1] + b.ravel() * v[1]


def _score(cx, cy, u, v, t0, t1, light: _Raster):
    q = lambda xs, ys: np.nanpercentile(light.at(xs, ys), 75) if np.isfinite(light.at(xs, ys)).any() else np.nan  # noqa: E731
    inside = q(*_rect_samples(cx, cy, u, v, t0, t1))
    bg = [q(*_rect_samples(cx + s * SHIFT_M * v[0], cy + s * SHIFT_M * v[1], u, v, t0, t1)) for s in (-1, 1)]
    return float(inside - np.nanmin(bg)) if np.isfinite(bg).any() else np.nan


def build(site) -> dict:
    """All candidates with extent, ortho score and decision -> out/crossings/ (crossings.geojson, summary.json)."""
    from .landcover import CODE
    to_crs = Transformer.from_crs(4326, site.crs, always_xy=True)
    with rasterio.open(site.out / "landcover" / "landcover.tif") as r:
        lcl, ltr = r.read(1), r.transform
    is_road = lcl == CODE["roadway"]
    road = _Raster(is_road.astype(np.uint8), ltr)
    with rasterio.open(site.data / "ortho_rgb.tif") as r:
        rgb = r.read([1, 2, 3]).astype(np.float32)
        light = _Raster(rgb.mean(0), r.transform)
    # carriageways only (the land-cover roadway rule, geopro3d.layers): footways, including the footway=crossing
    # way itself, must not be the 'nearest road'
    from .layers import OPEN_TO_CARS
    rd = gpd.read_file(site.data / "lc_roads.json").to_crs(site.crs)
    rd = rd[rd["acces_vehicule_leger"].isin(OPEN_TO_CARS) & (rd["nature"] != "Sentier")]
    rd = rd.assign(geometry=shapely.force_2d(rd.geometry)).explode(index_parts=False)
    rd = rd[rd.geometry.length > 1]
    roads = list(rd.geometry)
    width = (rd["largeur_de_chaussee"].astype(float).to_numpy() if "largeur_de_chaussee" in rd
             else np.full(len(roads), np.nan))
    tree = shapely.STRtree(roads)

    def across(x, y, axis):
        """Crossing frame at (x, y): centre on the nearest road centreline, length = that road's carriageway
        width (the same width that made the land-cover roadway class), widened for a skewed crossing axis.
        Fallback without a width: the roadway run in the land cover. -> (cx, cy, u, t0, t1) or reason str."""
        p = shapely.Point(x, y)
        k = int(tree.nearest(p))
        line, w = roads[k], width[k]
        s0 = line.project(p)
        q = line.interpolate(s0)
        a, b = line.interpolate(max(s0 - 2, 0)), line.interpolate(min(s0 + 2, line.length))
        along = np.array([b.x - a.x, b.y - a.y])
        along /= max(np.hypot(*along), 1e-9)
        perp = np.array([-along[1], along[0]])
        u = perp if axis is None else np.asarray(axis, float)
        if np.dot(u, perp) < 0:
            u = -u
        if np.isfinite(w):
            if p.distance(q) > w / 2 + SNAP_M:
                return "off carriageway"
            half = w / 2 / max(abs(float(np.dot(u, perp))), 0.5)   # a 60-deg skew at most doubles the length
            return q.x, q.y, u, -half, half
        if road.at(x, y) != 1:
            return "off carriageway (no road width)"
        t0, t1 = _extent(x, y, u, road)
        return x, y, u, t0, t1

    items = []
    for c in _merge(_candidates(site, to_crs)):
        col, row = (int(v) for v in np.floor(~ltr * (c["x"], c["y"])))
        if not (0 <= row < lcl.shape[0] and 0 <= col < lcl.shape[1]):
            continue
        f = across(c["x"], c["y"], c["axis"])
        if isinstance(f, str):
            items.append({**c, "reason": f, "kept": False})
            continue
        cx, cy, u, t0, t1 = f
        length = t1 - t0
        it = {**c, "x": cx, "y": cy, "u": u.tolist(), "t0": t0, "t1": t1, "length_m": round(length, 1)}
        if not MIN_LEN <= length <= MAX_LEN:
            items.append({**it, "reason": f"carriageway {length:.1f} m", "kept": False})
            continue
        it["ortho_score"] = _score(cx, cy, u, np.array([-u[1], u[0]]), t0, t1, light)
        items.append(it)

    # threshold: random roadway points, framed by the same rule as the candidates
    rng = np.random.default_rng(0)
    rr, cc = np.nonzero(is_road)
    base = []
    for k in rng.choice(len(rr), size=min(400, len(rr)), replace=False):
        f = across(*(ltr * (cc[k] + 0.5, rr[k] + 0.5)), None)
        if not isinstance(f, str) and MIN_LEN <= f[4] - f[3] <= MAX_LEN:
            x, y, u, t0, t1 = f
            base.append(_score(x, y, u, np.array([-u[1], u[0]]), t0, t1, light))
    base = np.array([b for b in base if np.isfinite(b)])
    thr = float(np.percentile(base, 95)) if len(base) else np.inf

    for it in items:
        if "kept" not in it:
            it["ortho_paint"] = bool(np.isfinite(it["ortho_score"]) and it["ortho_score"] > thr)
    # self-validation: the check must find paint at OSM-painted crossings clearly more often than its 5 % false-
    # positive rate on random roadway (>= 2x, >= 10 such crossings). Otherwise (e.g. NAIP 0.6 m at WVU, where
    # 0.5 m bars are barely resolved) it is recorded but not used to keep or drop anything.
    ref = [it["ortho_paint"] for it in items if "ortho_paint" in it and it["painted"] == "yes" and "osm" in it["src"]]
    informative = bool(len(ref) >= 10 and np.mean(ref) >= 0.10)
    for it in items:
        if "kept" in it:
            continue
        seen = bool(it["ortho_paint"] and informative)
        both = {"osm", "mapillary"} <= it["src"]
        if it["painted"] == "yes" and "osm" in it["src"]:
            it["kept"], it["reason"] = True, "OSM tagged painted"
        elif it["painted"] == "no":
            no_photo = "photo shows paint" if seen else "no paint in photo" if informative else "photo check not usable"
            it["kept"], it["reason"] = seen, "OSM unmarked; " + no_photo
        else:
            it["kept"] = seen or both
            it["reason"] = ("photo shows paint" if seen else "OSM and Mapillary agree" if both else
                            "unconfirmed (one source" + ("" if informative else "; photo check not usable") + ")")
    return _write(site, items, thr, base, informative)


def _rect(it):
    u, v = np.array(it["u"]), np.array([-it["u"][1], it["u"][0]])
    c = np.array([it["x"], it["y"]])
    return [c + a * u + b * v for a, b in ((it["t0"], -WIDTH / 2), (it["t1"], -WIDTH / 2), (it["t1"], WIDTH / 2),
                                           (it["t0"], WIDTH / 2), (it["t0"], -WIDTH / 2))]


def _write(site, items, thr, base, informative):
    out = site.out / "crossings"
    out.mkdir(parents=True, exist_ok=True)
    to_wgs = Transformer.from_crs(site.crs, 4326, always_xy=True)
    feats = []
    for i, it in enumerate(items):
        if "u" in it:
            ring = [list(to_wgs.transform(*p)) for p in _rect(it)]
            geom = {"type": "Polygon", "coordinates": [ring]}
        else:
            geom = {"type": "Point", "coordinates": list(to_wgs.transform(it["x"], it["y"]))}
        props = {k: (sorted(v) if isinstance(v, set) else v) for k, v in it.items() if k not in ("axis",)}
        props["sources"] = "+".join(sorted(it["src"]))
        props.pop("src", None)
        feats.append({"type": "Feature", "geometry": geom, "properties": {"id": f"crossing_{i:04d}", **props}})
    (out / "crossings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                                                       "attribution": "© OpenStreetMap contributors (ODbL); Mapillary map features (CC BY-SA 4.0)"}),
                                           encoding="utf-8")
    kept = [it for it in items if it["kept"]]
    s = {"candidates": len(items), "kept": len(kept),
         "by_source_kept": dict(Counter("+".join(sorted(it["src"])) for it in kept)),
         "reasons": dict(Counter(it["reason"] for it in items)),
         "ortho_threshold": round(thr, 1), "ortho_baseline_n": int(len(base)), "ortho_check_used": bool(informative),
         "ortho_paint_rate": {"osm_painted": _rate(items, lambda it: it["painted"] == "yes" and "osm" in it["src"]),
                              "osm_unmarked": _rate(items, lambda it: it["painted"] == "no"),
                              "mapillary_only": _rate(items, lambda it: it["src"] == {"mapillary"})},
         "length_m_median": round(float(np.median([it["length_m"] for it in kept])), 1) if kept else None,
         "style": dict(Counter(it["style"] for it in kept)),
         "dimensions": {"width_m": WIDTH, "bar_m": BAR_W, "gap_m": BAR_GAP, "note": "rule defaults, not surveyed"}}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return {"summary": s, "items": items}


def _rate(items, pred):
    xs = [it.get("ortho_paint") for it in items if pred(it) and "ortho_paint" in it]
    return {"n": len(xs), "paint_seen": int(sum(xs))}


def mesh(items, ground, lift=0.06):
    """Stripe quads (V, F) for the kept crossings, draped `lift` m above the street DTM."""
    V, F = [], []

    def quad(pts):
        z = ground(np.array(pts))
        if not np.isfinite(z).all():
            return
        n = len(V)
        V.extend([[p[0], p[1], zz + lift] for p, zz in zip(pts, z)])
        F.extend([[n, n + 1, n + 2], [n, n + 2, n + 3]])

    for it in items:
        if not it.get("kept") or "u" not in it:
            continue
        u, v = np.array(it["u"]), np.array([-it["u"][1], it["u"][0]])
        c = np.array([it["x"], it["y"]])
        at = lambda a, b: list(c + a * u + b * v)  # noqa: E731
        if it["style"] == "lines":              # two transverse lines bounding the crossing
            for b in (-WIDTH / 2, WIDTH / 2 - 0.3):
                quad([at(it["t0"], b), at(it["t1"], b), at(it["t1"], b + 0.3), at(it["t0"], b + 0.3)])
            continue
        a = it["t0"] + 0.3
        while a + BAR_W <= it["t1"] - 0.3:     # bars parallel to the road, across the carriageway
            quad([at(a, -WIDTH / 2), at(a + BAR_W, -WIDTH / 2), at(a + BAR_W, WIDTH / 2), at(a, WIDTH / 2)])
            a += BAR_W + BAR_GAP
    return np.array(V, float).reshape(-1, 3), np.array(F, int).reshape(-1, 3)


if __name__ == "__main__":   # self-check of the tag rule and the stripe count on a flat 10 m crossing
    assert painted_tag({"crossing": "unmarked"}) == "no"
    assert painted_tag({"crossing:markings": "zebra"}) == "yes"
    assert painted_tag({}) == "unknown"
    it = {"kept": True, "u": [1.0, 0.0], "x": 0.0, "y": 0.0, "t0": -5.0, "t1": 5.0, "style": "zebra"}
    V, F = mesh([it], lambda xy: np.zeros(len(xy)))
    assert len(F) == 2 * 9, len(F)           # (10 - 0.6) m / 1.1 m -> 9 bars (last one ends 0.3 m from the kerb)
    print("ok")
