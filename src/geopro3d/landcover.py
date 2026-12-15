"""Ground-cover classes on a raster grid from footprints, road centrelines, NDVI and area polygons.

Site-agnostic: callers rasterise their own sources onto one grid (e.g. the LiDAR DTM grid) and pass
boolean masks / id grids. Tree canopy is a separate layer (geopro3d.canopy); here every non-building
cell gets the class of the ground surface, also under crowns.

Rules, in order of precedence:
  building    footprint
  structure   roofed or walled ground missing from the footprints (city walls, annexes): LiDAR building
              returns standing > 2.5 m, more than 1.5 m from any footprint (see structures())
  water       water polygons, pools
  green       visible lawn / shrub: a reference land-cover mask (e.g. IGN CoSIA) when given, else
              NDVI >= ndvi_min where the ground is seen (canopy < canopy_max)
  bare        visible bare / permeable ground (reference mask) outside street space
  parking     parking polygons
  roadway     within half the carriageway width of a road open to cars
  pedestrian  square / pedestrian-area polygons, and street space whose nearest road is closed to cars
  sidewalk    other street space (nearest road open to cars)
  courtyard   paved open ground not reached from a road centreline within `street_reach` metres
Ground hidden under a crown outside street space takes the class of the nearest visible open ground
(a paved yard with a tree stays paved), or green beyond `hidden_max` metres (a grove) or in a green polygon.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CLASSES = {0: "building", 1: "roadway", 2: "sidewalk", 3: "pedestrian", 4: "green", 5: "water", 6: "courtyard",
           7: "parking", 8: "bare", 9: "structure"}
CODE = {v: k for k, v in CLASSES.items()}
COLORS = {"building": "#9aa0a6", "roadway": "#5f6368", "sidewalk": "#d7ccc8", "pedestrian": "#f0c987",
          "green": "#81c784", "water": "#4fc3f7", "courtyard": "#bcaaa4", "parking": "#7986cb", "bare": "#d9c49a",
          "structure": "#8d6e63"}
ZH = {"building": "建筑", "roadway": "车行道", "sidewalk": "人行道", "pedestrian": "广场/步行街", "green": "绿地",
      "water": "水面", "courtyard": "庭院（硬质铺装）", "parking": "停车场", "bare": "裸土/碎石", "structure": "构筑物（城墙等）"}


def street_space(open_: np.ndarray, centre: np.ndarray, res: float, reach: float) -> np.ndarray:
    """Open cells within `reach` metres of a road centreline, walking only through open cells (a geodesic
    distance), so a courtyard behind a building row is not street space unless a passage leads in."""
    seed = centre & open_
    if not seed.any():
        return np.zeros_like(open_)
    out = ndimage.binary_dilation(seed, structure=ndimage.generate_binary_structure(2, 2),
                                  iterations=max(int(round(reach / res)), 1), mask=open_)
    return out | seed


def classify(building, water, ndvi, canopy, road_id, road_open, road_width, green_poly, pedestrian_poly,
             parking_poly, res: float, ndvi_min: float | None = None, canopy_max: float = 2.0,
             street_reach: float = 20.0, sidewalk_max: float = 6.0, pedestrian_max: float = 8.0,
             lawn=None, bare=None, structure=None, hidden_max: float = 8.0, clean: bool = False) -> np.ndarray:
    """Class codes (CODE) per cell.

    road_id: int grid, k+1 on cells crossed by road centreline k, 0 elsewhere.
    road_open: (n,) bool, road k open to cars. road_width: (n,) carriageway width in metres (nan = 3 m).
    *_poly: bool grids rasterised from area polygons.
    ndvi_min: None = calibrate on this image (ndvi_threshold); only used when no `lawn` mask is given.
    clean: NDVI green through clean_green (hysteresis + minimum mapping unit) instead of a per-cell threshold.
    lawn / bare: optional bool grids from a reference land-cover product (visible lawn or shrub; bare or
    permeable ground); structure: optional bool grid (structures()).
    sidewalk_max / pedestrian_max: widest sidewalk beyond the carriageway edge / widest half pedestrian
    street. Footprint data has no yard walls or gates, so open ground beyond these (school yards, private
    forecourts) is left as courtyard; squares come from the area polygons instead.
    """
    z = np.zeros(building.shape, bool)
    structure = z if structure is None else structure & ~building
    open_ = ~building & ~structure
    cls = np.full(building.shape, CODE["courtyard"], np.uint8)
    centre = road_id > 0
    street = street_space(open_, centre, res, street_reach) | (open_ & (pedestrian_poly | parking_poly))
    # nearest centreline for every cell (Voronoi on the grid) and the distance to it
    dist, (ri, ci) = ndimage.distance_transform_edt(~centre, sampling=res, return_indices=True)
    k = road_id[ri, ci] - 1                                              # nearest road index
    has = k >= 0
    kk = np.where(has, k, 0)
    width = np.where(np.isfinite(road_width[kk]), road_width[kk], 3.0)
    car = has & road_open[kk]
    roadway = street & car & (dist <= width / 2)
    cls[street & ~car & (dist <= pedestrian_max)] = CODE["pedestrian"]
    cls[street & car & (dist <= width / 2 + sidewalk_max)] = CODE["sidewalk"]
    cls[pedestrian_poly & open_] = CODE["pedestrian"]
    cls[roadway] = CODE["roadway"]
    cls[parking_poly & open_] = CODE["parking"]
    private = open_ & (cls == CODE["courtyard"])
    seen = canopy < canopy_max
    if lawn is None:
        if ndvi_min is None:
            ndvi_min = ndvi_threshold(ndvi, canopy, open_)
        lawn = clean_green(ndvi, ndvi_min, open_, res) if clean else ndvi >= ndvi_min
    cls[lawn & seen & open_ & (cls != CODE["roadway"])] = CODE["green"]
    if bare is not None:
        cls[bare & seen & private] = CODE["bare"]
    # ground under crowns outside street space: the nearest visible open ground decides
    hidden = private & ~seen
    if hidden.any():
        vis = open_ & seen
        d, (vi, vj) = ndimage.distance_transform_edt(~vis, sampling=res, return_indices=True)
        cls[hidden] = cls[vi, vj][hidden]
        cls[hidden & ((d > hidden_max) | green_poly)] = CODE["green"]
    cls[water & open_] = CODE["water"]
    cls[structure] = CODE["structure"]
    cls[building] = CODE["building"]
    return cls


def structures(building: np.ndarray, roof_returns: np.ndarray, height: np.ndarray, res: float,
               min_height: float = 2.5, wall_gap: float = 1.5, min_area: float = 6.0) -> np.ndarray:
    """Roofed or walled ground missing from the building footprints (city walls, annexes, sheds).

    roof_returns: LiDAR building-class returns per cell; height: highest return above the DTM per cell.
    Eaves and balconies overhang the street by up to ~1 m, so only roof cells farther than `wall_gap`
    from every footprint seed a structure (cores of at least `min_area` m2); each core is then grown over
    the connected roof cells farther than 0.6 m from a footprint.
    """
    roof = (roof_returns > 0) & (height > min_height) & ~building
    if not roof.any():
        return np.zeros_like(building)
    d = ndimage.distance_transform_edt(~building, sampling=res)
    core = ndimage.binary_opening(roof & (d > wall_gap))
    lab, n = ndimage.label(core)
    if not n:
        return np.zeros_like(building)
    area = ndimage.sum(core, lab, range(1, n + 1)) * res * res
    keep = np.isin(lab, np.flatnonzero(area >= min_area) + 1)
    return ndimage.binary_propagation(keep, mask=roof & (d > 0.6))


def clean_green(ndvi: np.ndarray, t: float, open_: np.ndarray, res: float, band: float = 0.05,
                mmu: float = 2.0) -> np.ndarray:
    """Green mask from NDVI without per-cell speckle.

    Hysteresis (as in Canny edge linking): cells clearly above the threshold (t + band) seed green, which
    then grows through connected cells above t - band, so a lawn darkened by shade stays one patch while an
    isolated noisy cell on paving does not start one. Then a minimum mapping unit: green patches and
    non-green holes inside green smaller than `mmu` m2 are flipped.
    """
    seed, weak = (ndvi >= t + band) & open_, (ndvi >= t - band) & open_
    g = ndimage.binary_propagation(seed, mask=weak)
    px = mmu / (res * res)
    for target in (True, False):                      # drop small green islands, then fill small holes
        lab, n = ndimage.label(g == target)
        if n:
            small = np.flatnonzero(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)) < px) + 1
            g[np.isin(lab, small) & (open_ if target is False else True)] = not target
    return g


def ndvi_threshold(ndvi: np.ndarray, canopy: np.ndarray, open_: np.ndarray, tree_min: float = 8.0) -> float:
    """Green threshold for this image: midpoint between the median NDVI of open ground without canopy
    (mostly paving) and of tall LiDAR crowns (certainly vegetation). Web orthophotos are colour-stretched,
    so absolute NDVI is not comparable between images (here paving ~ -0.27, crowns ~ +0.18)."""
    bare, tree = open_ & (canopy < 0.5), canopy >= tree_min
    if bare.sum() < 100 or tree.sum() < 100:
        return 0.2                                   # textbook value for radiometric NDVI
    return float((np.median(ndvi[bare]) + np.median(ndvi[tree])) / 2)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    nir, red = nir.astype("float32"), red.astype("float32")
    return np.where(nir + red > 0, (nir - red) / np.maximum(nir + red, 1e-6), 0.0)


def shares(cls: np.ndarray, open_only: bool = True) -> dict:
    """Area share per class (of open ground when open_only)."""
    m = cls != CODE["building"] if open_only else np.ones(cls.shape, bool)
    n = max(int(m.sum()), 1)
    return {CLASSES[c]: round(float((cls[m] == c).sum()) / n, 3) for c in CLASSES if not (open_only and c == 0)}


# Kerb cross-section (across, up) in metres; across > 0 points to the sidewalk. A gutter flush with the road,
# a 12 cm riser and a 15 cm cap that falls back to the sidewalk: the surfaces either side stay at the DTM,
# so no door or facade foot is buried (profile after UCA-3D's curb_strip, scripts/game_streets_detail.py).
KERB_PROFILE = ((-0.40, 0.01), (-0.10, 0.03), (-0.07, 0.15), (0.08, 0.155), (0.12, 0.01))
KERB_SIDES = ("sidewalk", "pedestrian", "green")     # a kerb where the carriageway meets one of these
KERB_SMOOTH_PX = 1.5                                  # gaussian sigma (cells) of the carriageway edge


def road_field(cls: np.ndarray, smooth_px: float = KERB_SMOOTH_PX) -> np.ndarray:
    """Smoothed roadway mask in [0, 1]; its 0.5 level is the carriageway edge (kerbs, ground texture)."""
    return ndimage.gaussian_filter((cls == CODE["roadway"]).astype("float32"), smooth_px)


def kerb_lines(cls: np.ndarray, transform, smooth_px: float = KERB_SMOOTH_PX, probe: float = 0.8,
               min_len: float = 2.0) -> list[np.ndarray]:
    """Kerb centrelines (n, 2) in map coordinates, sidewalk side on the left of the direction of travel.

    The carriageway edge is the 0.5 contour of the smoothed roadway mask, so it is a smooth curve rather
    than the raster staircase. A vertex is kept where the cell `probe` m to one side is roadway and to the
    other side a KERB_SIDES class (not a facade, a courtyard or the edge of the map).
    transform: affine of the grid (rasterio), cell (row, col) centre at transform * (col + .5, row + .5).
    """
    import contourpy
    road = road_field(cls, smooth_px)
    side = np.isin(cls, [CODE[k] for k in KERB_SIDES])
    inv = ~transform
    out = []
    for rc in contourpy.contour_generator(z=road).lines(0.5):          # (col, row) array-index coordinates
        xy = np.c_[transform * (rc[:, 0] + 0.5, rc[:, 1] + 0.5)]
        if len(xy) < 3:
            continue
        t = np.gradient(xy, axis=0)
        n = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]   # left normal

        def at(p, grid):
            c, r = inv * (p[:, 0], p[:, 1])
            c, r = np.floor(c).astype(int), np.floor(r).astype(int)
            ok = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
            v = np.zeros(len(p), bool)
            v[ok] = grid[r[ok], c[ok]]
            return v
        isroad = cls == CODE["roadway"]
        left = at(xy + n * probe, side) & at(xy - n * probe, isroad)
        right = at(xy - n * probe, side) & at(xy + n * probe, isroad)
        for keep, flip in ((left, False), (right, True)):
            # runs of kept vertices -> polylines
            idx = np.flatnonzero(keep)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(run) < 2:
                    continue
                p = xy[run[0]:run[-1] + 1]
                if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() >= min_len:
                    out.append(p[::-1] if flip else p)
    return out


def kerb_mesh(lines: list[np.ndarray], ground, step: float = 0.5,
              profile=KERB_PROFILE) -> tuple[np.ndarray, np.ndarray]:
    """Sweep the kerb profile along each line (resampled every `step` m), standing on ground(xy) -> z.
    Returns (V, F), z up, map coordinates."""
    Vs, Fs, base = [], [], 0
    P = np.asarray(profile, float)
    k = len(P)
    for line in lines:
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        u = np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1)
        p = np.c_[np.interp(u, s, line[:, 0]), np.interp(u, s, line[:, 1])]
        t = np.gradient(p, axis=0)
        n = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]   # to the sidewalk
        z = ground(p)
        if not np.isfinite(z).all():
            z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
        V = (p[:, None, :] + n[:, None, :] * P[None, :, 0:1]).reshape(-1, 2)
        V = np.c_[V, (z[:, None] + P[None, :, 1]).ravel()]
        m = len(p)
        i = (np.arange(m - 1)[:, None] * k + np.arange(k - 1)).ravel()   # quad corners (station, profile point)
        F = np.concatenate([np.c_[i, i + 1, i + k], np.c_[i + 1, i + k + 1, i + k]])
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.concatenate(Vs), np.concatenate(Fs)


def structure_mesh(polygons, heights, ground, sink: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Prisms for structures(): each shapely Polygon from ground(xy) - sink up to ground + height.

    The top follows the terrain (a wall on a slope keeps its height above the street); it is triangulated
    with GEOS's constrained Delaunay, so holes and concave outlines are kept. Returns (V, F), z up.
    """
    import shapely
    Vs, Fs, base = [], [], 0
    for poly, h in zip(polygons, heights):
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        top = np.array([np.asarray(t.exterior.coords)[:3] for t in tris]).reshape(-1, 2)
        rings = [np.asarray(poly.exterior.coords)] + [np.asarray(r.coords) for r in poly.interiors]
        wall = []
        for r in rings:                                   # closed rings: point i to i+1, both orientations kept
            a, b = r[:-1], r[1:]
            wall.append(np.stack([a, b], 1))
        wall = np.concatenate(wall).reshape(-1, 2)
        xy = np.r_[top, wall]
        g = ground(xy)
        g = np.where(np.isfinite(g), g, np.nanmedian(g) if np.isfinite(g).any() else 0.0)
        nt, nw = len(top), len(wall) // 2
        V = np.r_[np.c_[top, g[:nt] + h],                                  # roof triangles
                  np.c_[wall, g[nt:] + h], np.c_[wall, g[nt:] - sink]]     # wall tops, wall feet
        F = [np.arange(nt).reshape(-1, 3)]
        i = nt + 2 * np.arange(nw)                         # segment j: top a, top b at i, i+1; feet at +2nw
        F.append(np.c_[i, i + 2 * nw, i + 1])
        F.append(np.c_[i + 1, i + 2 * nw, i + 2 * nw + 1])
        Vs.append(V)
        Fs.append(np.concatenate(F) + base)
        base += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.concatenate(Vs), np.concatenate(Fs)
