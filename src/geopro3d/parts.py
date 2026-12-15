"""Split footprints into roof-height parts from airborne LiDAR.

One cadastral footprint often covers several roof levels (main block, lower wing,
annex, terrace) but carries one height. This module rasterises the building returns
inside each footprint, grows regions of continuous roof height (adjacent cells closer
than `step` m), removes open courtyards seen only by non-building returns, and turns
each region into its own Lot with heights measured from the returns.

Caller re-tags walls afterwards (geopro3d.lots.tag_lots): part boundaries become
party walls between parts. fit_roofs then fits each lot's roof parameters (eave, pitch,
rise) to the returns, using the same eave definition as the roofHip rule operation.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import shape as to_shape

from .rules import Lot, eave_lines, sound_footprint


def split_lots(lots: list[Lot], bld_xyz: np.ndarray, other_xy: np.ndarray | None = None, **kw) -> list[Lot]:
    """split_lot for every lot; bld_xyz = (n,3) building returns, other_xy = (m,2) all other returns."""
    btree = shapely.STRtree(shapely.points(bld_xyz[:, :2]))
    otree = shapely.STRtree(shapely.points(other_xy)) if other_xy is not None and len(other_xy) else None
    out = []
    for lot in lots:
        b = btree.query(lot.polygon, predicate="contains")
        o = otree.query(lot.polygon, predicate="contains") if otree is not None else []
        out += split_lot(lot, bld_xyz[b], other_xy[o] if len(o) else np.zeros((0, 2)), **kw)
    return out


def split_lot(lot: Lot, bld_xyz: np.ndarray, other_xy: np.ndarray, cell: float = 1.0, step: float = 1.0,
              min_area: float = 12.0, min_void: float = 6.0, min_points: int = 10,
              eave_q: float = 5.0, ridge_q: float = 98.0) -> list[Lot]:
    """Roof-height parts of one lot. Returns [lot with LiDAR heights] if it does not split,
    [lot] unchanged if there are fewer than `min_points` returns.

    Part heights: eave = `eave_q` percentile, ridge = `ridge_q` percentile of its returns
    (robust to gutters and chimneys). Floors are scaled with the eave height.
    """
    if len(bld_xyz) < min_points:
        return [lot]
    fp = lot.polygon
    x0, y0, x1, y1 = fp.bounds
    nx, ny = max(1, math.ceil((x1 - x0) / cell)), max(1, math.ceil((y1 - y0) / cell))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * cell, y1 - (np.arange(ny) + 0.5) * cell)
    inside = shapely.contains_xy(fp, gx, gy)

    def cell_index(xy):
        c = np.clip(((xy[:, 0] - x0) / cell).astype(int), 0, nx - 1)
        r = np.clip(((y1 - xy[:, 1]) / cell).astype(int), 0, ny - 1)
        return r * nx + c

    bi = cell_index(bld_xyz)
    u = np.unique(bi)
    zc = np.full(ny * nx, np.nan)
    # cell maximum: boundary cells also hold returns from the walls below the eaves
    zc[u] = ndimage.maximum(bld_xyz[:, 2], labels=bi, index=u)
    zc = zc.reshape(ny, nx)
    known = inside & np.isfinite(zc)
    if known.sum() < 4:
        return [lot]
    other = np.bincount(cell_index(other_xy), minlength=ny * nx).reshape(ny, nx) if len(other_xy) else np.zeros((ny, nx))
    # open space: inside the footprint, seen by the scanner, but no building return
    void = inside & ~known & (other >= 2)
    vl, nv = ndimage.label(void)
    if nv:
        small = np.flatnonzero(ndimage.sum(void, vl, np.arange(1, nv + 1)) * cell ** 2 < min_void) + 1
        void &= ~np.isin(vl, small)
    # fill unobserved cells with the nearest observed height, then grow regions of continuous height
    near = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    zf = zc[near[0], near[1]]
    valid = inside & ~void
    lab = _grow(zf, valid, step)
    sizes = np.bincount(lab[lab >= 0])
    big = valid & (lab >= 0) & (sizes[np.maximum(lab, 0)] * cell ** 2 >= min_area)
    if not big.any():
        big = valid
        lab = np.where(valid, 0, -1)
    near = ndimage.distance_transform_edt(~big, return_distances=False, return_indices=True)
    lab = np.where(valid, lab[near[0], near[1]], -1)          # small regions join their nearest big one
    if len(np.unique(lab[lab >= 0])) == 1 and not void.any():
        return [_part(lot, lot.polygon, bld_xyz, lot.id, eave_q, ridge_q)]

    tr = from_origin(x0, y1, cell, cell)
    shapes = defaultdict(list)
    for g, v in features.shapes(lab.astype(np.int32), mask=lab >= 0, transform=tr):
        shapes[int(v)].append(to_shape(g))
    voids = shapely.union_all([to_shape(g) for g, _ in features.shapes(void.astype(np.uint8), mask=void, transform=tr)]) \
        if void.any() else shapely.Polygon()
    polys = _clean_partition(fp, [shapely.union_all(v) for v in shapes.values()], voids, cell, min_area / 4)
    return [_part(lot, p, bld_xyz, f"{lot.id}/p{k}", eave_q, ridge_q) for k, p in enumerate(polys)]


def _grow(z, valid, step):
    """Label 4-connected cells whose heights differ by less than `step`; -1 outside `valid`."""
    ny, nx = z.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    pairs = []
    for a, b, za, zb, va, vb in ((idx[:, :-1], idx[:, 1:], z[:, :-1], z[:, 1:], valid[:, :-1], valid[:, 1:]),
                                 (idx[:-1], idx[1:], z[:-1], z[1:], valid[:-1], valid[1:])):
        m = va & vb & (np.abs(za - zb) < step)
        pairs.append(np.c_[a[m], b[m]])
    e = np.concatenate(pairs)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(ny * nx, ny * nx))
    _, lab = connected_components(g, directed=False)
    lab = lab.reshape(ny, nx)
    lab = np.where(valid, lab, -1)
    _, lab_c = np.unique(lab, return_inverse=True)           # consecutive ids; -1 maps to 0 if present
    lab_c = lab_c.reshape(ny, nx) - (1 if (lab == -1).any() else 0)
    return np.where(valid, lab_c, -1)


def _clean_partition(fp, raw, voids, cell, min_piece):
    """Simplify raster regions into polygons that exactly partition fp minus voids."""
    target = fp.difference(voids) if not voids.is_empty else fp
    parts = []
    for p in sorted(raw, key=lambda g: -g.area):          # larger parts keep contested cells
        q = shapely.simplify(p, cell).intersection(target)
        for prev in parts:
            q = q.difference(prev)
        parts.append(q)
    parts = [shapely.make_valid(p) for p in parts]
    gaps = target.difference(shapely.union_all(parts))
    for g in shapely.get_parts(gaps):
        if g.area > 1e-6 and isinstance(g, shapely.Polygon):
            j = int(np.argmax([g.boundary.intersection(p.buffer(1e-6)).length for p in parts]))
            parts[j] = parts[j].union(g)
    pieces = [g for p in parts for g in shapely.get_parts(shapely.make_valid(p))
              if isinstance(g, shapely.Polygon) and g.area > 1e-3]
    keep = [g for g in pieces if g.area >= min_piece]
    for g in (g for g in pieces if g.area < min_piece):        # slivers join their longest neighbour
        if keep:
            j = int(np.argmax([g.boundary.intersection(k.buffer(1e-6)).length for k in keep]))
            keep[j] = keep[j].union(g)
    # physical constraint (rules.sound_footprint): sliver joins leave spikes, and collinear
    # vertices from intersection and gap filling would each start a separate facade
    return [q for g in keep for q in sound_footprint(g)]


def _part(lot, poly, bld_xyz, pid, eave_q, ridge_q, inset=0.5):
    # heights from returns at least `inset` m inside the part: wall returns near the outline
    # span ground to eaves and would drag the eave percentile down
    core = poly.buffer(-inset)
    z = bld_xyz[shapely.contains_xy(core, bld_xyz[:, 0], bld_xyz[:, 1]), 2] if not core.is_empty else np.zeros(0)
    if len(z) < 5:
        z = bld_xyz[shapely.contains_xy(poly.buffer(0.01), bld_xyz[:, 0], bld_xyz[:, 1]), 2]
    attrs = dict(lot.attrs, parent=lot.id)
    if len(z) >= 5:
        eave, ridge = np.percentile(z, [eave_q, ridge_q])
        old = attrs.get("eave")
        attrs["eave"] = max(float(eave - lot.base_z), 1.0)
        attrs["rise"] = float(np.clip(ridge - eave, 0.0, 6.0))
        attrs["roof_median"] = float(np.median(z))
        if old and attrs.get("floors"):
            attrs["floors"] = max(1, round(attrs["floors"] * attrs["eave"] / old))
        attrs["height_source"] = "lidar"
    return Lot(pid, poly, lot.base_z, attrs, base_known=lot.base_known)


PITCHES = np.arange(0.0, 46.0, 5.0)     # degrees
RISES = np.arange(0.0, 6.01, 0.5)       # m above the eaves


def fit_roofs(lots: list[Lot], bld_xyz: np.ndarray, inset: float = 0.5, min_points: int = 15,
              max_points: int = 4000) -> None:
    """Fit eave, pitch and rise of each lot's roofHip(pitch, rise) to building returns, in place.

    Model: z = eave + min(tan(pitch) * d, rise), d = distance to the lot's eave edges (party
    walls excluded, as in roofHip; lots must be tagged). L1 fit by grid search over pitch and
    rise; for each pair the eave is the median residual. Near-ties go to the flatter roof.
    Lots with fewer than `min_points` returns inside the inset outline keep their attributes.
    """
    tree = shapely.STRtree(shapely.points(bld_xyz[:, :2]))
    tans = np.tan(np.radians(PITCHES))[:, None, None]
    for lot in lots:
        core = lot.polygon.buffer(-inset)
        idx = tree.query(core, predicate="contains") if not core.is_empty else []
        if len(idx) < min_points:
            continue
        if len(idx) > max_points:   # deterministic thinning keeps the fit fast
            idx = np.sort(np.random.default_rng(len(idx)).choice(idx, max_points, replace=False))
        pts = bld_xyz[idx]
        eaves, _ = eave_lines(lot.polygon, [t != "party" for t in lot.edge_tags] if lot.edge_tags else None)
        d = shapely.distance(shapely.points(pts[:, :2]), eaves)
        res = pts[:, 2][None, None, :] - np.minimum(tans * d, RISES[None, :, None])
        e = np.median(res, axis=2)
        cost = np.mean(np.abs(res - e[..., None]), axis=2)
        cost = cost + 1e-3 * (PITCHES[:, None] / 45 + RISES[None, :] / 6)
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        old = lot.attrs.get("eave")
        eave = max(float(e[i, j] - lot.base_z), 1.0)
        lot.attrs.update(eave=eave, pitch=float(PITCHES[i]), rise=float(RISES[j]) if PITCHES[i] > 0 else 0.0,
                         roof_fit_mae=float(cost[i, j]), height_source="lidar_fit")
        if old and lot.attrs.get("floors"):
            lot.attrs["floors"] = max(1, round(lot.attrs["floors"] * eave / old))
