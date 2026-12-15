"""Street furniture from OpenStreetMap nodes and Mapillary map features: one de-duplicated point layer.

Categories: street_light, bench, waste, bollard, traffic_sign, bus_stop, utility_pole.
Mapillary map features are objects detected in street imagery and triangulated (positions off by metres;
the two Mapillary detectors often report the same object twice). OSM nodes are mapped by hand but
coverage is uneven. Merge rule per category: cluster points within `MERGE_M`; a cluster's position is
the OSM node if it has one (hand-placed), else the mean of its Mapillary points.

Placement fixes against the footprints: a point inside a building is moved to the nearest open ground
(triangulation error); a street light within WALL_M of a wall is wall-mounted (bracket lamp on the
facade, typical of narrow old-town streets) rather than on a pole.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

CATS = ("street_light", "bench", "waste", "bollard", "traffic_sign", "bus_stop", "utility_pole")
ZH = {"street_light": "路灯", "bench": "长椅", "waste": "垃圾桶", "bollard": "路桩", "traffic_sign": "交通牌",
      "bus_stop": "公交站", "utility_pole": "电线杆"}
COLORS = {"street_light": "#f9ab00", "bench": "#8d6e63", "waste": "#188038", "bollard": "#5f6368",
          "traffic_sign": "#d93025", "bus_stop": "#1a73e8",
          "utility_pole": "#6d4c41"}
# traffic signs: 8 m because the same sign detected in different years lands a few metres apart (complete
# linkage, so a row of identical signs along a street is not chained into one)
MERGE_M = {"street_light": 4.0, "bench": 2.5, "waste": 2.5, "bollard": 1.0, "traffic_sign": 8.0, "bus_stop": 15.0,
           "utility_pole": 3.0}
WALL_M = 1.5
SIGN_WALL_M = 2.0          # a sign this close to a facade is fixed to it (old town), not on its own post
POST_M = 1.5               # signs this close share one post, or hang on a street-light pole
SIGN_MIN_IMAGES, SIGN_MIN_SPAN = 3, 15.0     # triangulation: >= 3 images from directions >= 15 deg apart
CAR_SIGN_MAX_M = 6.0       # signs addressed to drivers stand at most this far from the carriageway

MLY = {"object--street-light": "street_light", "object--bench": "bench", "object--trash-can": "waste",
       "object--support--utility-pole": "utility_pole"}
# sign plate style: "fr" (Avignon: discs, triangles) or "us" (MUTCD: octagon, yield, yellow diamond, white
# rectangle; plates and U-channel post from components/us_signs.json, Blend Swap 18929, CC0). A site sets it.
SIGN_REGION = "fr"
_US = None


def us_mesh(name, trimesh):
    global _US
    if _US is None:
        import json
        from pathlib import Path
        f = Path(__file__).resolve().parent / "assets" / "us_signs.json"
        _US = json.loads(f.read_text())["meshes"]
    return trimesh.Trimesh(np.array(_US[name]["v"]), np.array(_US[name]["f"]), process=False)


def osm_category(tags: dict) -> tuple[str, str] | None:
    """(category, kind) for an OSM node's tags, or None."""
    h, a, b = tags.get("highway"), tags.get("amenity"), tags.get("barrier")
    if h == "street_lamp" or tags.get("man_made") == "street_lamp":
        return "street_light", "lamp"
    if a == "bench" or tags.get("leisure") == "picnic_table":
        return "bench", "bench"
    if a == "waste_basket":
        return "waste", "basket"
    if a in ("waste_disposal", "recycling"):
        return "waste", "container"
    if b in ("bollard", "block"):
        return "bollard", b
    if "traffic_sign" in tags or h in ("stop", "give_way"):
        return "traffic_sign", tags.get("traffic_sign") or h
    if h == "bus_stop" or tags.get("public_transport") == "platform":
        # stop_position nodes sit on the carriageway; the platform/bus_stop node is where people wait
        return ("bus_stop", "stop") if tags.get("public_transport") != "stop_position" else None
    return None


def mly_category(props: dict) -> tuple[str, str] | None:
    v = props.get("object_value", "")
    if v in MLY:
        return MLY[v], "detected"
    if props.get("object_type") == "trafficsign" and not v.startswith("other-sign"):
        return "traffic_sign", v
    return None


def sign_geometry(x: float, y: float, cams: np.ndarray) -> tuple[int, float]:
    """(number of detecting images, angular span in degrees of the directions from the sign to the
    cameras). Few images or a narrow span means the triangulated position (or the detection) is weak."""
    if len(cams) == 0:
        return 0, 0.0
    a = np.sort(np.degrees(np.arctan2(cams[:, 1] - y, cams[:, 0] - x)) % 360)
    gaps = np.diff(np.r_[a, a[0] + 360])
    return len(cams), float(360 - gaps.max())


def sign_reliable(n: int, span: float) -> bool:
    return n >= SIGN_MIN_IMAGES and span >= SIGN_MIN_SPAN


def car_only(kind: str) -> bool:
    """Mapillary sign classes addressed to drivers (regulatory, warning, their complementary plates),
    except pedestrian and cycle signs, which also stand in pedestrian areas."""
    return kind.startswith(("regulatory--", "warning--", "complementary--")) and not any(
        w in kind for w in ("pedestrian", "bicycle", "cycl", "shared"))


def merge(points: list[dict]) -> list[dict]:
    """points: dicts with cat, kind, x, y, source ("osm" | "mapillary"), id. One record per object."""
    out = []
    for cat in CATS:
        P = [p for p in points if p["cat"] == cat]
        if not P:
            continue
        xy = np.array([[p["x"], p["y"]] for p in P])
        if cat == "traffic_sign":
            # different sign faces on one post stay separate signs; same face within MERGE_M is one sign
            groups = {}
            for i, p in enumerate(P):
                groups.setdefault(p["kind"], []).append(i)
            lab = np.zeros(len(P), int)
            nxt = 0
            for idx in groups.values():
                sub = _cluster(xy[idx], MERGE_M[cat], "complete")
                lab[idx] = sub + nxt
                nxt += sub.max() + 1
        else:
            lab = _cluster(xy, MERGE_M[cat])
        for k in np.unique(lab):
            m = [P[i] for i in np.nonzero(lab == k)[0]]
            osm = [p for p in m if p["source"] == "osm"]
            ref = osm or m
            x, y = np.mean([[p["x"], p["y"]] for p in ref], axis=0)
            srcs = sorted({p["source"] for p in m})
            out.append({"cat": cat, "kind": (osm[0] if osm else m[0])["kind"], "x": float(x), "y": float(y),
                        "sources": "+".join(srcs), "n_detections": sum(p["source"] == "mapillary" for p in m),
                        "ids": [p["id"] for p in m]})
    return out


def _cluster(xy: np.ndarray, d: float, method: str = "single") -> np.ndarray:
    if len(xy) == 1:
        return np.zeros(1, int)
    # ponytail: single linkage can chain a row of lamps 4 m apart into one; fine at street-light spacing
    # (> 10 m), revisit if dense objects (bollard rows) come from detections rather than OSM
    return fcluster(linkage(xy, method), t=d, criterion="distance") - 1


def place(items: list[dict], buildings, wall_m: float = WALL_M, max_inside: float = 3.0) -> list[dict]:
    """Move points just inside a building (<= max_inside m: facade-mounted objects, triangulation error) out
    to the street, drop points deeper inside (mis-triangulated: a far sign given the wrong depth), flag
    wall-mounted lamps, store the distance to the nearest wall. Returns the kept items.
    buildings: shapely geometry (union of footprints) in the same CRS."""
    import shapely
    from shapely.ops import nearest_points
    walls = buildings.boundary
    kept = []
    for it in items:
        p = shapely.Point(it["x"], it["y"])
        it["moved_m"] = 0.0
        if buildings.contains(p):
            q = nearest_points(walls, p)[0]
            d = np.array([q.x - p.x, q.y - p.y])
            n = np.linalg.norm(d)
            if n > max_inside and it["sources"] == "mapillary":
                continue
            step = d / n * (n + 0.4) if n > 0 else np.zeros(2)          # 0.4 m clear of the wall
            it["moved_m"] = round(float(n + 0.4), 2)
            it["x"], it["y"] = it["x"] + float(step[0]), it["y"] + float(step[1])
            p = shapely.Point(it["x"], it["y"])
        it["wall_dist_m"] = round(float(walls.distance(p)), 2)
        near = {"street_light": wall_m, "traffic_sign": SIGN_WALL_M}.get(it["cat"], -1.0)
        it["mount"] = "wall" if it["wall_dist_m"] <= near else "ground"
        if it["mount"] == "wall":
            q = nearest_points(walls, p)[0]
            it["wall_xy"] = [float(q.x), float(q.y)]
        kept.append(it)
    return kept


def posts(items: list[dict], d: float = POST_M) -> None:
    """Free-standing signs within d m of each other share one post (plates stacked); a sign within d m of a
    pole-mounted street light hangs on the lamp pole. Sets mount ("post" | "lamp" | "wall"), post id,
    stack index (0 = top plate) and moves the sign to its post. In place."""
    lamps = np.array([[it["x"], it["y"]] for it in items if it["cat"] == "street_light" and it["mount"] == "ground"])
    S = [it for it in items if it["cat"] == "traffic_sign" and it["mount"] != "wall"]
    if not S:
        return
    xy = np.array([[it["x"], it["y"]] for it in S])
    lab = _cluster(xy, d)
    for k in np.unique(lab):
        idx = np.nonzero(lab == k)[0]
        c = xy[idx].mean(axis=0)
        on_lamp = len(lamps) and np.hypot(*(lamps - c).T).min() <= d
        if on_lamp:
            c = lamps[np.argmin(np.hypot(*(lamps - c).T))]
        for s, i in enumerate(idx):
            S[i].update(x=float(c[0]), y=float(c[1]), mount="lamp" if on_lamp else "post", post=int(k), stack=s)
    for it in items:
        if it["cat"] == "traffic_sign" and it["mount"] == "wall":
            it["stack"] = 0


def facing(items: list[dict], road: np.ndarray, transform) -> None:
    """Set it["face"] (radians, map frame, 0 = east, counter-clockwise): the direction from each ground item
    to the nearest carriageway cell, so benches and bins front the street; wall-mounted items face away
    from their wall. road: boolean grid (True = carriageway); transform: its affine (rasterio)."""
    from scipy import ndimage
    if not items:
        return
    _, (ri, ci) = ndimage.distance_transform_edt(~road, return_indices=True)
    inv = ~transform
    for it in items:
        if "wall_xy" in it and it.get("mount") == "wall":
            it["face"] = float(np.arctan2(it["y"] - it["wall_xy"][1], it["x"] - it["wall_xy"][0]))
            continue
        c, r = inv * (it["x"], it["y"])
        r, c = int(np.clip(r, 0, road.shape[0] - 1)), int(np.clip(c, 0, road.shape[1] - 1))
        tx, ty = transform * (ci[r, c] + 0.5, ri[r, c] + 0.5)
        it["face"] = float(np.arctan2(ty - it["y"], tx - it["x"])) if road.any() else 0.0


SIGN_BLUE = ("keep-", "turn-", "go-straight", "bicycles-only", "pedestrians-only", "buses-only", "information--",
             "priority-over")


def sign_style(kind: str) -> tuple[str, str]:
    """(plate shape, render class) of a Mapillary sign class: French signs are red-rimmed discs (prohibitions),
    blue discs (obligations), red triangles (warnings) and blue / white rectangles (information, plates).
    US (SIGN_REGION "us"): red octagon (stop), red yield triangle, yellow diamond (warnings), green guide
    plates (information, direction), white rectangles (other regulatory, plaques)."""
    k = kind or ""
    if SIGN_REGION == "us":
        if k.startswith("regulatory--stop") or k == "stop":              # OSM highway=stop
            return "octagon", "sign"
        if k.startswith("regulatory--yield") or k == "give_way":
            return "yield", "sign"
        if k.startswith("warning--"):
            return "diamond", "sign_yellow"
        if k.startswith(("information--", "direction--")) or "direction" in k:
            return "guide", "sign_green"
        return "rect", "sign_white"
    if k.startswith("warning--"):
        return "triangle", "sign"
    if k.startswith("complementary--"):
        return "plate", "sign_white"
    if k.startswith("information--"):
        return "square", "sign_blue"
    return "disc", "sign_blue" if any(w in k for w in SIGN_BLUE) else "sign"


def meshes(items: list[dict], ground) -> list[tuple]:
    """Simple stand-in geometry per category, merged per category: (name, V, F, colour) for write_glb.
    ground: callable (N, 2) xy -> (N,) z.  ponytail: primitive shapes; CC0 models for the realistic look later."""
    import trimesh
    parts = {}
    z0 = ground(np.array([[it["x"], it["y"]] for it in items])) if items else []
    for it, z in zip(items, z0):
        if not np.isfinite(z):
            continue
        # bench length and sign face both run along the kerb: across the item -> street direction
        rot = trimesh.transformations.rotation_matrix(it.get("face", 0.0) + np.pi / 2, [0, 0, 1])
        for m, cls in _shape(it, trimesh):
            if it["cat"] in ("bench", "traffic_sign", "utility_pole") and it.get("mount") != "wall":
                m.apply_transform(rot)                       # front (+x) toward the street
            m.apply_translation([it["x"], it["y"], z])
            parts.setdefault((it["cat"], cls), []).append(m)
    out = []
    for (cat, cls), ms in parts.items():
        m = trimesh.util.concatenate(ms)
        color = {"metal": "#3c4043", "lamp": "#fff3c4", "wood": "#8d6e63", "bin": "#2e7d32", "sign": "#d93025",
                 "sign_blue": "#1f5fbf", "sign_white": "#eeeeee", "stone": "#bdb5a6", "glass": "#a7c7e7",
                 "sign_yellow": "#f2c200", "sign_green": "#1b6e3b"}[cls]
        # the category is the 4th name part, so a viewer can swap one category for detailed models
        out.append((f"furniture|{color}|{cls}|{cat}", m.vertices, m.faces, color))
    return out


def _plate(kind, z, trimesh):
    """Sign plate centred at height z, face normal along y, 4 cm thick: (mesh, render class)."""
    shape, cls = sign_style(kind)
    if shape in ("octagon", "yield", "diamond", "rect", "guide"):
        m = us_mesh(shape, trimesh)
    elif shape == "disc":
        m = trimesh.creation.cylinder(radius=0.32, height=0.04, sections=20)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    elif shape == "triangle":
        # a 3-sided cylinder is a triangular prism; circumradius 0.42 m = 0.7 m sides, apex up after the turns
        m = trimesh.creation.cylinder(radius=0.42, height=0.04, sections=3)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    else:
        m = trimesh.creation.box([0.6, 0.04, 0.6 if shape == "square" else 0.25])
    m.apply_translation([0, 0, z])
    return m, cls


def _shape(it, trimesh):
    """Meshes at the origin (z up) for one item: [(mesh, render class)]."""
    c, cyl, box = it["cat"], trimesh.creation.cylinder, trimesh.creation.box
    up = lambda m, z: (m.apply_translation([0, 0, z]), m)[1]  # noqa: E731
    if c == "street_light":
        if it.get("mount") == "wall" and "wall_xy" in it:     # bracket lamp on the facade at ~4.5 m
            dx, dy = it["wall_xy"][0] - it["x"], it["wall_xy"][1] - it["y"]
            arm = up(box([max(np.hypot(dx, dy), 0.3), 0.06, 0.06]), 4.6)
            arm.apply_transform(trimesh.transformations.rotation_matrix(np.arctan2(dy, dx), [0, 0, 1]))
            arm.apply_translation([dx / 2, dy / 2, 0])
            return [(arm, "metal"), (up(box([0.35, 0.35, 0.45]), 4.3), "lamp")]
        return [(up(cyl(radius=0.07, height=5.0, sections=8), 2.5), "metal"), (up(box([0.4, 0.4, 0.35]), 5.1), "lamp")]
    if c == "bench":
        return [(up(box([1.6, 0.45, 0.08]), 0.45), "wood"), (up(box([1.6, 0.06, 0.4]), 0.75), "wood"),
                (up(box([0.08, 0.4, 0.42]), 0.21), "metal")]
    if c == "waste":
        if it["kind"] == "container":
            return [(up(box([1.4, 1.0, 1.3]), 0.65), "bin")]
        return [(up(cyl(radius=0.25, height=0.9, sections=12), 0.45), "bin")]
    if c == "bollard":
        if it["kind"] == "block":
            return [(up(box([1.0, 0.5, 0.6]), 0.3), "stone")]
        # cast-iron street bollard: flared foot, slim shaft, collar and domed cap (radius, height) in m
        prof = [(0, 0), (0.11, 0), (0.11, 0.04), (0.08, 0.09), (0.07, 0.72), (0.09, 0.76), (0.09, 0.81),
                (0.075, 0.84), (0.05, 0.9), (0, 0.92)]
        return [(trimesh.creation.revolve(np.array(prof), sections=14), "metal")]
    if c == "traffic_sign":
        # stacked plates on a shared post. ponytail: from the 4th plate on they overlap the 3rd; split into
        # several posts if real clusters that large show up
        z = 2.4 - 0.7 * min(it.get("stack", 0), 2)
        if it.get("mount") == "wall" and "wall_xy" in it:     # plate flat on the facade at 2.6 m
            dx, dy = it["wall_xy"][0] - it["x"], it["wall_xy"][1] - it["y"]
            n = max(np.hypot(dx, dy), 1e-6)
            plate, cls = _plate(it.get("kind", ""), 2.6, trimesh)
            plate.apply_transform(trimesh.transformations.rotation_matrix(np.arctan2(dy, dx) + np.pi / 2, [0, 0, 1]))
            plate.apply_translation([dx - 0.05 * dx / n, dy - 0.05 * dy / n, 0])
            return [(plate, cls)]
        plate = _plate(it.get("kind", ""), z if it.get("mount") != "lamp" else z + 0.4, trimesh)
        if it.get("mount") == "lamp" or it.get("stack", 0) > 0:   # the lamp pole / top plate's post holds it
            return [plate]
        if SIGN_REGION == "us":
            return [(us_mesh("post", trimesh), "metal"), plate]
        return [(up(cyl(radius=0.04, height=2.6, sections=6), 1.3), "metal"), plate]
    if c == "utility_pole":
        # wooden distribution pole (US class 4-5: ~10 m above ground) with one crossarm across the street
        return [(up(cyl(radius=0.14, height=10.0, sections=10), 5.0), "wood"),
                (up(box([2.4, 0.1, 0.1]), 9.3), "wood")]
    if c == "bus_stop":
        return [(up(box([3.0, 1.4, 0.08]), 2.5), "glass"), (up(box([3.0, 0.05, 2.4]), 1.2), "glass"),
                (up(cyl(radius=0.05, height=2.8, sections=6), 1.4), "metal")]
    return []
