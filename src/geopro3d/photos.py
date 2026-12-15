"""Street photos -> facades: camera model, photo-to-facade association, facade crops.

Photos are STAC items as served by Panoramax (position, compass azimuth, field of view).
Phone GPS is typically 5-20 m off and the compass a few to tens of degrees, so the
association here is a *proposal*: crops are taken with generous margins and the
perception step checks each view against the model (geopro3d.perceive).
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer

USER_AGENT = "geopro3d/0.0 (open-source research software)"


@dataclass
class Photo:
    id: str
    x: float                 # projected metres, possibly snapped to the street
    y: float
    azimuth: float | None    # compass degrees, clockwise from north
    fov: float               # horizontal field of view, degrees
    fov_assumed: bool
    datetime: str
    accuracy_m: float | None
    url: str
    license: str
    author: str
    raw_xy: tuple = ()
    snapped_m: float = 0.0
    pano: bool = False       # 360-degree equirectangular panorama (azimuth = heading of the centre column)
    tilt: tuple = (0.0, 0.0)  # panorama tilt (A, a0) in degrees: the image sphere is raised by A towards
                              # image azimuth a0 (clockwise from the centre column); (0, 0) = level
    pose: dict = field(default_factory=dict)   # skyline alignment result (align_pano)


@dataclass
class Facade:
    """One street wall of a lot: p -> q along the wall, outward normal to the right."""
    id: str
    lot: str
    p: np.ndarray
    q: np.ndarray
    base_z: float
    eave_z: float
    floors: int
    street: str = ""
    attrs: dict = field(default_factory=dict)

    @property
    def length(self) -> float:
        return float(np.hypot(*(self.q - self.p)))

    @property
    def normal(self) -> np.ndarray:
        d = (self.q - self.p) / self.length
        return np.array([d[1], -d[0]])


def load_photos(stac_geojson, crs: str, default_fov: float = 65.0) -> list[Photo]:
    fc = json.loads(Path(stac_geojson).read_text(encoding="utf-8"))
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = []
    for f in fc["features"]:
        p = f["properties"]
        io = p.get("pers:interior_orientation") or {}
        x, y = tr.transform(*f["geometry"]["coordinates"][:2])
        fov = io.get("field_of_view")
        pano = fov == 360
        # panoramas: full resolution (sd is ~6 px/degree, too coarse for a facade 20-40 degrees wide)
        url = f["assets"]["hd" if pano and "hd" in f["assets"] else "sd"]["href"]
        out.append(Photo(id=f["id"], x=x, y=y, azimuth=p.get("view:azimuth"), fov=float(fov or default_fov),
                         fov_assumed=fov is None, datetime=p.get("datetime", ""),
                         accuracy_m=p.get("quality:horizontal_accuracy"), url=url,
                         license=p.get("license", ""), author=p.get("geovisio:producer", ""), raw_xy=(x, y), pano=pano))
    return out


def snap_to_street(photos: list[Photo], street_lines, max_dist: float = 15.0) -> None:
    """Move each camera to the nearest point of the street centrelines (in place).

    A pedestrian camera stands in the street, so this removes most cross-street GPS
    error; the along-street error remains and is handled downstream.
    """
    for ph in photos:
        pt = shapely.Point(ph.raw_xy)
        d = street_lines.distance(pt)
        if d <= max_dist:
            s = street_lines.interpolate(street_lines.project(pt))
            ph.x, ph.y, ph.snapped_m = s.x, s.y, float(d)


def _bearing(dx, dy):
    return math.degrees(math.atan2(dx, dy)) % 360


def _rel(b, az):
    return (b - az + 180) % 360 - 180


def views(facade: Facade, photos: list[Photo], k: int = 3, min_dist: float = 3.0, max_dist: float = 30.0):
    """Best k photos of a facade: [(photo, score, info)], highest score first.

    Score favours frontal views that show the whole wall large in the frame and are close.
    """
    cand = []
    n = facade.normal
    mid = (facade.p + facade.q) / 2
    for ph in photos:
        if ph.azimuth is None:
            continue
        c = np.array([ph.x, ph.y])
        v = mid - c
        dist = float(np.hypot(*v))
        if not (min_dist <= dist <= max_dist) or np.dot(-v, n) <= 0:      # camera must be in front
            continue
        r1 = _rel(_bearing(*(facade.p - c)), ph.azimuth)
        r2 = _rel(_bearing(*(facade.q - c)), ph.azimuth)
        half = ph.fov / 2
        lo, hi = max(min(r1, r2), -half), min(max(r1, r2), half)
        if hi <= lo:
            continue
        span = abs(r2 - r1)
        visible = (hi - lo) / span if span > 0 else 0.0
        frontal = float(np.dot(-v / dist, n))           # 1 = looking straight at the wall
        score = visible * frontal * min(1.0, span / 25.0) - 0.005 * dist
        if ph.pano:
            # survey-grade position (about 3-4 m vs about 10 m for phones), no compass error, and a
            # virtual camera can be aimed at the wall: prefer panoramas over phone photos.
            # ponytail: fixed bonus; learn it from audit outcomes if the mix of views matters.
            score *= PANO_BONUS
        if visible < 0.5 or frontal < 0.3:
            continue
        cand.append((ph, score, {"dist_m": round(dist, 1), "visible": round(visible, 2),
                                 "frontal": round(frontal, 2), "span_deg": round(span, 1)}))
    return sorted(cand, key=lambda t: -t[1])[:k]


def fetch(photo: Photo, cache_dir: Path) -> Path:
    """Download the photo's standard-definition image once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{photo.id}.jpg"
    if not path.exists():
        req = urllib.request.Request(photo.url, headers={"User-Agent": USER_AGENT})
        data = urllib.request.urlopen(req, timeout=120).read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


PANO_BONUS = 1.5
PANO_CAM_H = 2.5      # camera height above the street, metres (roof-mounted car rig or pole)


PANO_MIN_HFOV = 40.0  # degrees: narrow walls keep their neighbours in view, for spatial context


def pano_view(img: Image.Image, photo: Photo, facade: Facade, margin: float = 0.12, roof_m: float = 1.5,
              max_side: int = 1024, marks: bool = True):
    """Perspective image of the facade rendered from an equirectangular panorama.

    A virtual pinhole camera at the panorama position is aimed at the wall: yaw halfway between the
    wall ends, pitch and vertical field of view chosen so that the street level and the roof edge
    (eave + roof_m) both fit, plus `margin` on every side. Square pixels; fields of view capped at
    120 degrees. Assumes a level panorama (no pitch/roll correction).
    """
    from scipy.ndimage import map_coordinates
    W, H = img.size
    c = np.array([photo.x, photo.y])
    bp, bq = _bearing(*(facade.p - c)), _bearing(*(facade.q - c))
    half = abs(_rel(bq, bp)) / 2
    yaw = (bp + _rel(bq, bp) / 2) % 360
    hfov = min(max(2 * half * (1 + 2 * margin), PANO_MIN_HFOV), 120.0)
    seg = shapely.LineString([facade.p, facade.q])
    dmin = max(seg.distance(shapely.Point(c)), 1.0)
    cam_z = facade.base_z + photo.pose.get("cam_h", PANO_CAM_H)
    el_top = math.degrees(math.atan2(facade.eave_z + roof_m - cam_z, dmin))
    el_bot = math.degrees(math.atan2(facade.base_z - cam_z, dmin))
    pitch = (el_top + el_bot) / 2
    vfov = min((el_top - el_bot) * (1 + 2 * margin), 120.0)
    tw, tv = math.tan(math.radians(hfov / 2)), math.tan(math.radians(vfov / 2))
    w, h = (max_side, max(64, round(max_side * tv / tw))) if tw >= tv else (max(64, round(max_side * tw / tv)), max_side)
    f = (w / 2) / tw
    y_, p_ = math.radians(yaw), math.radians(pitch)
    F = np.array([math.sin(y_) * math.cos(p_), math.cos(y_) * math.cos(p_), math.sin(p_)])   # east, north, up
    R = np.array([math.cos(y_), -math.sin(y_), 0.0])
    U = np.cross(R, F)
    jj, ii = np.mgrid[0:h, 0:w]
    d = ((ii - w / 2 + 0.5)[..., None] * R + (h / 2 - jj - 0.5)[..., None] * U + f * F)
    az, el = _to_image(d, photo)
    u = ((az / 360.0 + 0.5) % 1.0) * W - 0.5
    v = (0.5 - el / 180.0) * H - 0.5
    src = np.asarray(img.convert("RGB"))
    out = Image.fromarray(np.stack([map_coordinates(src[..., k], [v, u], order=1, mode="wrap") for k in range(3)], axis=-1))
    if marks:
        # red ticks on the top and bottom edges at the wall ends (see perceive.FACADE_PROMPT)
        from PIL import ImageDraw
        dr, t = ImageDraw.Draw(out), max(6, h // 25)
        for b_ in (bp, bq):
            x = w / 2 + f * math.tan(math.radians(max(min(_rel(b_, yaw), 89.0), -89.0)))
            for y0, y1 in ((0, t), (h - 1 - t, h - 1)):
                dr.line([(x, y0), (x, y1)], fill=(255, 0, 0), width=max(3, w // 200))
    return out, {"pano": True, "yaw": round(yaw, 1), "pitch": round(pitch, 1),
                                  "hfov": round(hfov, 1), "vfov": round(vfov, 1), "dist_m": round(dmin, 1)}


def _tilt_matrix(A: float, a0: float) -> np.ndarray:
    """Rotation (heading frame: x right of the centre column, y = centre column, z up) that raises the
    direction at image azimuth a0 by A degrees: Rodrigues about the horizontal axis (cos a0, -sin a0, 0)."""
    k = np.array([math.cos(math.radians(a0)), -math.sin(math.radians(a0)), 0.0])
    t = math.radians(A)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _to_image(d: np.ndarray, photo: Photo):
    """World directions (..., 3: east, north, up) -> panorama (azimuth from the centre column, elevation), degrees."""
    h = math.radians(photo.azimuth)
    # into the heading frame (y along the centre column), then the camera tilt
    x = d[..., 0] * math.cos(h) - d[..., 1] * math.sin(h)
    y = d[..., 0] * math.sin(h) + d[..., 1] * math.cos(h)
    v = np.stack([x, y, d[..., 2]], axis=-1)
    if photo.tilt[0]:
        v = v @ _tilt_matrix(*photo.tilt).T
    return np.degrees(np.arctan2(v[..., 0], v[..., 1])), np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))


# ---- panorama pose from the skyline ---------------------------------------------------------
# Street panoramas carry metre-level position error (Mapillary SfM positions on Rue Thiers: median shift
# 2-4 m), a few degrees of heading error (raw compass headings can be tens of degrees off) and tilt
# (handheld and helmet rigs: median 4-8 deg). In a street canyon a sideways tilt and a lateral
# position error look alike, so both are searched. The LiDAR surface model gives the true skyline around
# the camera; matching it to the sky boundary in the image recovers position, heading and tilt (camera
# height is fixed: not identifiable). Trees are handled as a band between the surface with and without
# vegetation; only building-defined skyline columns can accept a pose. Unmatched panoramas are rejected.
SKY_COLS = 720            # image skyline sampled every 0.5 deg
ALIGN_MAX_RES = 3.0       # deg: median |skyline residual| above this = pose not recovered
ALIGN_MAX_P75 = 6.0       # deg: and the 75th percentile (with a free position, a wrong place can fit half the skyline)
ALIGN_MIN_COLS = 0.35     # share of columns with a readable sky boundary
ALIGN_FIRM_BAND = 1.0     # deg: columns where the leaf-on and leaf-off skylines differ less are "firm"
ALIGN_BAND_W = 0.3        # search cost per deg from the leaf-on skyline inside a tree band
ALIGN_MIN_FIRM = 0.30     # share of readable columns that must be firm to accept a pose
ALIGN_TRUNC = 10.0        # deg: per-column error cap in the search objective
ALIGN_TILT_COST = 0.03    # deg of residual charged per deg of tilt (prefers a position shift; see align_pano)
ALIGN_TOP_POS = 20        # positions kept from the coarse search for the full tilt search


def image_skyline(img: Image.Image, cols: int = SKY_COLS) -> np.ndarray:
    """Elevation (deg) of the sky boundary in each column of an equirectangular image (nan if unreadable).

    Sky = blue-ish or bright unsaturated (cloud) pixels; the boundary is the first run of >= 3 non-sky
    rows below sky that starts at the top row (overhead wires of 1-2 px are skipped).
    """
    a = np.asarray(img.convert("RGB").resize((cols, cols // 2), Image.BILINEAR), float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v, mn = a.max(-1), a.min(-1)
    sat = (v - mn) / np.maximum(v, 1)
    sky = (v > 100) & (((b > r + 8) & (b >= g - 4)) | ((sat < 0.10) & (v > 175)))
    rows = cols // 2
    out = np.full(cols, np.nan)
    for c in range(cols):
        col = sky[: rows // 2, c]                         # upper hemisphere only
        if not col[:3].all():
            continue
        solid = np.convolve(~col, np.ones(3), "valid") >= 3
        k = int(np.argmax(solid)) if solid.any() else None
        if k is not None and k > 0:
            out[c] = 90.0 - (k + 0.5) * 180.0 / rows
    return out


def dsm_skyline(dsm, dsm_transform, x: float, y: float, z: float, n: int = SKY_COLS,
                max_d: float = 80.0, step: float = 0.5) -> np.ndarray:
    """Horizon elevation (deg) in n world azimuths (0 = north, clockwise) seen from (x, y, z) over a DSM array."""
    az = np.radians(np.arange(n) * 360.0 / n)
    d = np.arange(1.0, max_d, step)
    px = x + np.outer(np.sin(az), d)
    py = y + np.outer(np.cos(az), d)
    inv = ~dsm_transform
    cc, rr = inv * (px, py)
    rr, cc = np.floor(rr).astype(int), np.floor(cc).astype(int)
    ok = (rr >= 0) & (rr < dsm.shape[0]) & (cc >= 0) & (cc < dsm.shape[1])
    h = np.full(px.shape, -np.inf)
    h[ok] = dsm[rr[ok], cc[ok]]
    return np.degrees(np.arctan2(h - z, d[None, :])).max(axis=1).clip(min=0.0)


def _sky_dirs(world_sky: np.ndarray) -> np.ndarray:
    n = len(world_sky)
    az = np.radians(np.arange(n) * 360.0 / n)
    e = np.radians(world_sky)
    return np.stack([np.sin(az) * np.cos(e), np.cos(az) * np.cos(e), np.sin(e)], axis=-1)


_GRID = (np.arange(SKY_COLS) + 0.5) * 360.0 / SKY_COLS - 180.0      # image azimuth of each column


def _predict_dirs(d: np.ndarray, heading: float, A: float, a0: float) -> np.ndarray:
    """World skyline directions -> skyline elevation in each image column, for a heading and tilt."""
    h = math.radians(heading)
    M = np.array([[math.cos(h), -math.sin(h), 0.0], [math.sin(h), math.cos(h), 0.0], [0.0, 0.0, 1.0]])
    if A:
        M = _tilt_matrix(A, a0) @ M
    v = d @ M.T
    ia = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
    ie = np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
    o = np.argsort(ia)
    return np.interp(_GRID, ia[o], ie[o], period=360.0)


def _predict(world_sky: np.ndarray, heading: float, A: float, a0: float, cols: int = SKY_COLS) -> np.ndarray:
    """World skyline (per world azimuth) as seen in `cols` image columns for a given heading and tilt."""
    pred = _predict_dirs(_sky_dirs(world_sky), heading, A, a0)
    if cols == SKY_COLS:
        return pred
    g = (np.arange(cols) + 0.5) * 360.0 / cols - 180.0
    return np.interp(g, _GRID, pred, period=360.0)


def align_pano(img: Image.Image, photo: Photo, dsm, dsm_transform, ground,
               cam_heights=(2.0,), max_offset: float = 90.0, max_tilt: float = 24.0,
               pos_radius: float = 5.0, pos_step: float = 1.0, dsm_low=None) -> dict:
    """Recover a panorama's heading offset, tilt and camera height from the skyline; updates `photo`.

    Coarse exact search (heading 2 deg, tilt 4 deg x 30 deg direction), then a local refinement.
    Camera height is not identifiable from the skyline (0.5 m moves a wall top 3 m away by < 0.5 deg),
    so it is fixed (helmet or pole, about 2 m) unless several cam_heights are given. ground: callable (N, 2) xy -> (N,) ground z. Returns the pose dict (also in
    photo.pose); pose["ok"] is False when the skyline does not match (the photo is then left unchanged).
    dsm_low: optional surface without vegetation on the same grid; a sky boundary between the two skylines
    is consistent (bare winter trees, sparse crowns) and costs nothing.
    """
    sky = image_skyline(img)
    valid = np.isfinite(sky)
    share = float(valid.mean())
    if share < ALIGN_MIN_COLS:
        photo.pose = {"ok": False, "reason": "sky boundary unreadable", "sky_cols": round(share, 2)}
        return photo.pose
    obs = sky[valid]
    inv = ~dsm_transform

    def surface(x, y):
        c, r = inv * (x, y)
        r, c = int(math.floor(r)), int(math.floor(c))
        return float(dsm[r, c]) if 0 <= r < dsm.shape[0] and 0 <= c < dsm.shape[1] else -np.inf

    def errors(d, off, A, a0, search=True):
        """Per-column error, and which columns are firm (skyline set by buildings, not trees)."""
        hi = _predict_dirs(d[0], photo.azimuth + off, A, a0)[valid]
        if d[1] is None:
            return np.abs(obs - hi), np.ones(len(obs), bool)
        lo = _predict_dirs(d[1], photo.azimuth + off, A, a0)[valid]
        band = np.maximum(np.maximum(np.minimum(lo, hi) - obs, obs - np.maximum(lo, hi)), 0.0)
        firm = np.abs(hi - lo) < ALIGN_FIRM_BAND
        if search:
            # inside a tree band the sky boundary is tolerated but still drawn towards the leaf-on skyline,
            # else a pose that buries the whole skyline in trees costs nothing
            band = band + ALIGN_BAND_W * np.abs(obs - hi) * ~firm
        return band, firm

    def resid(d, off, A, a0):
        # truncated mean, not the median: with the vegetation band many columns cost exactly 0 and a
        # median objective goes flat; truncation keeps segmentation outliers from dominating
        return float(np.minimum(errors(d, off, A, a0)[0], ALIGN_TRUNC).mean())

    def score(d, off, A, a0):
        # In a street canyon a sideways tilt mimics a lateral position error (near wall higher, far wall
        # lower); the small tilt penalty makes the search prefer the position shift in that case.
        return resid(d, off, A, a0) + ALIGN_TILT_COST * A

    # Stage 1: SfM positions are off by metres; search position + heading (6 deg) + coarse tilt (10 deg, 8
    # directions; a level-only stage discards the true position of a tilted camera).
    # Positions where the DSM is above the camera (roof, tree canopy) are skipped.
    offs = np.arange(-pos_radius, pos_radius + 1e-6, pos_step)
    coarse = [(0.0, 0.0)] + [(10.0, a) for a in range(0, 360, 45)]
    _dirs = {}

    def dirs(ch, dx, dy):
        """Skyline directions from a shifted camera; None inside the surface or beyond the search radius."""
        k = (ch, round(dx, 2), round(dy, 2))
        if k not in _dirs:
            x, y = photo.x + dx, photo.y + dy
            gz = float(ground(np.array([[x, y]]))[0])
            ok = math.hypot(dx, dy) <= pos_radius + 1e-6 and np.isfinite(gz) and surface(x, y) <= gz + ch - 0.3
            _dirs[k] = ((_sky_dirs(dsm_skyline(dsm, dsm_transform, x, y, gz + ch)),
                         None if dsm_low is None else _sky_dirs(dsm_skyline(dsm_low, dsm_transform, x, y, gz + ch)))
                        if ok else None)
        return _dirs[k]

    stage1 = []
    for ch in cam_heights:
        for dx in offs:
            for dy in offs:
                d = dirs(ch, dx, dy)
                if d is None:
                    continue
                sc, off0 = min((score(d, off, A, a0), off) for A, a0 in coarse
                               for off in np.arange(-max_offset, max_offset + 0.5, 6.0))
                stage1.append((sc, ch, dx, dy, d, off0))
    if not stage1:
        photo.pose = {"ok": False, "reason": "camera inside the LiDAR surface at every nearby position",
                      "sky_cols": round(share, 2)}
        return photo.pose
    stage1.sort(key=lambda t: t[0])

    # Stage 2: full tilt search, heading within +-12 deg of stage 1's, at the best ALIGN_TOP_POS positions.
    tilts = [(0.0, 0.0)] + [(A, a0) for A in np.arange(4.0, max_tilt + 0.1, 4.0) for a0 in range(0, 360, 30)]
    best = None
    for _, ch, dx, dy, d, off0 in stage1[:ALIGN_TOP_POS]:
        for A, a0 in tilts:
            for off in np.arange(off0 - 12.0, off0 + 12.5, 2.0):
                sc = score(d, off, A, a0)
                if best is None or sc < best[0]:
                    best = (sc, ch, dx, dy, off, A, a0)
    sc, ch, dx, dy, off, A, a0 = best

    # Stage 3: joint local descent over position, heading, tilt and tilt direction (stage 1's coarse grid
    # cannot rank positions 1 m apart, so position must stay free while the angles are refined).
    for sp, so, sA, sa in ((1.0, 2.0, 2.0, 15.0), (0.5, 1.0, 1.0, 5.0), (0.25, 0.5, 0.5, 5.0)):
        for _ in range(8):
            cand = [(sc, dx, dy, off, A, a0)]
            for ex in (-sp, 0.0, sp):
                for ey in (-sp, 0.0, sp):
                    d = dirs(ch, dx + ex, dy + ey)
                    if d is None:
                        continue
                    for do in (-so, 0.0, so):
                        for dA in (-sA, 0.0, sA):
                            for da in (-sa, 0.0, sa):
                                Ak = min(max(A + dA, 0.0), max_tilt)
                                if abs(off + do) > max_offset:
                                    continue
                                cand.append((score(d, off + do, Ak, a0 + da), dx + ex, dy + ey, off + do, Ak, a0 + da))
            nxt = min(cand)
            if nxt[0] >= sc - 1e-9:
                break
            sc, dx, dy, off, A, a0 = nxt
    d = dirs(ch, dx, dy)
    # acceptance on firm columns only: tree columns can neither confirm nor refute a pose
    err, firm = errors(d, off, A, a0, search=False)
    firm_share = float(firm.mean())
    err = err[firm] if firm.any() else np.array([np.inf])
    res = float(np.median(err))
    p75 = float(np.percentile(err, 75))
    pose = {"ok": res <= ALIGN_MAX_RES and p75 <= ALIGN_MAX_P75 and firm_share >= ALIGN_MIN_FIRM, "heading_offset": round(float(off), 1), "tilt_deg": round(float(A), 1),
            "tilt_towards": round(float(a0) % 360, 1), "cam_h": ch, "dx": round(float(dx), 1),
            "dy": round(float(dy), 1), "x": round(photo.x + float(dx), 2), "y": round(photo.y + float(dy), 2),
            "residual_deg": round(res, 2),
            "residual_p75": round(p75, 2), "firm_cols": round(firm_share, 2),
            "sky_cols": round(share, 2), "heading_raw": photo.azimuth}
    if pose["ok"]:
        apply_pose(photo, pose)
    else:
        pose["reason"] = "skyline does not match the LiDAR surface"
    photo.pose = pose
    return pose


def apply_pose(photo: Photo, pose: dict) -> bool:
    """Apply an accepted align_pano result (fresh or cached as JSON) to a freshly loaded photo."""
    if not pose.get("ok"):
        return False
    photo.azimuth = (pose["heading_raw"] + pose["heading_offset"]) % 360
    photo.tilt = (float(pose["tilt_deg"]), float(pose["tilt_towards"]))
    if "x" in pose:
        photo.x, photo.y = pose["x"], pose["y"]
    else:                                                          # older records: shift from the raw position
        photo.x, photo.y = photo.raw_xy[0] + pose["dx"], photo.raw_xy[1] + pose["dy"]
    photo.pose = pose
    return True


def crop(img: Image.Image, photo: Photo, facade: Facade, margin: float = 0.25, max_side: int = 1024):
    """Horizontal crop of the wall's predicted extent (plus margins), full image height.
    Panoramas are rendered as a perspective view aimed at the wall instead (pano_view)."""
    if photo.pano:
        return pano_view(img, photo, facade, max_side=max_side)
    W, H = img.size
    f = (W / 2) / math.tan(math.radians(photo.fov / 2))
    c = np.array([photo.x, photo.y])
    xs = []
    for pt in (facade.p, facade.q):
        r = max(min(_rel(_bearing(*(pt - c)), photo.azimuth), 89.0), -89.0)
        xs.append(W / 2 + f * math.tan(math.radians(r)))
    a, b = sorted(xs)
    pad = margin * (b - a)
    x0, x1 = int(max(0, a - pad)), int(min(W, b + pad))
    if x1 - x0 < 64:
        x0, x1 = max(0, int((a + b) / 2) - 32), min(W, int((a + b) / 2) + 32)
    out = img.crop((x0, 0, x1, H))
    s = max_side / max(out.size)
    if s < 1:
        out = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return out, {"x0": x0, "x1": x1, "W": W, "H": H}
