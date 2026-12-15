"""Canopy layer from classified LiDAR: canopy height model (CHM) and individual trees.

Inputs are site-agnostic arrays: LiDAR returns (x, y, z, class) in a projected CRS and a DTM grid.
High vegetation is ASPRS class 5 (IGN LiDAR HD follows it). Classification is automatic, so isolated
"vegetation" returns on roofs and awnings are filtered: a treetop must lie outside building footprints
and a crown must reach a minimum area.

Tree delineation: treetops are local maxima of the smoothed CHM with a height-dependent search radius;
every canopy cell is given to its nearest treetop within the same connected canopy patch.
ponytail: nearest-treetop split, not marker watershed; under-segments touching crowns of very unequal
size. Switch to skimage.segmentation.watershed if per-tree crown areas matter.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

HIGH_VEG = 5


def chm(x, y, z, cls, dtm: np.ndarray, transform, fill_gaps: int = 1) -> np.ndarray:
    """Canopy height (m above the DTM) on the DTM grid: highest class-5 return per cell, 0 elsewhere.

    fill_gaps: grey closing radius in cells; at 0.5 m cells a leaf-on crown still has empty cells
    where no pulse returned, which would split one crown into many.
    """
    h = np.zeros(dtm.shape, "float32")
    k = cls == HIGH_VEG
    col, row = ~transform * (x[k], y[k])
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    ok = (row >= 0) & (row < h.shape[0]) & (col >= 0) & (col < h.shape[1])
    row, col = row[ok], col[ok]
    above = (z[k][ok] - dtm[row, col]).astype("float32")
    good = np.isfinite(above)
    np.maximum.at(h, (row[good], col[good]), above[good])
    if fill_gaps:
        size = 2 * fill_gaps + 1
        h = np.maximum(h, ndimage.grey_closing(h, size=(size, size)))
    return np.clip(h, 0, None)


def crown_radius(height):
    """Search radius (m) for treetops by height; a loose urban-tree allometry, not species-specific.
    Tall urban broadleaves (plane trees) reach ~0.25 x height; the cap keeps a row of street trees apart."""
    return np.clip(1.0 + 0.22 * np.asarray(height, float), 1.5, 7.0)


def trees(h: np.ndarray, transform, min_height: float = 3.0, min_area: float = 4.0, exclude=None,
          points=None) -> tuple[list[dict], np.ndarray]:
    """Individual trees from a CHM.

    exclude: boolean grid, True where a treetop may not stand (building footprints).
    points: optional (x, y, height-above-ground) of class-5 returns, for the crown base.
    Returns (trees, crown label grid: 0 = none, i+1 = trees[i]).
    """
    res = abs(transform.a)
    canopy = h >= min_height
    hs = ndimage.gaussian_filter(h, 1.0)
    # local maxima with a variable window: test each candidate against the max within its own radius
    cand = (hs == ndimage.maximum_filter(hs, size=3)) & canopy
    if exclude is not None:
        cand &= ~exclude
    rr, cc = np.nonzero(cand)
    order = np.argsort(-hs[rr, cc])
    taken = np.zeros_like(canopy)
    tops = []
    for i in order:                                          # tallest first; suppress lower tops nearby
        r, c = rr[i], cc[i]
        if taken[r, c]:
            continue
        rad = int(np.ceil(crown_radius(h[r, c]) / res))
        r0, r1 = max(r - rad, 0), min(r + rad + 1, h.shape[0])
        c0, c1 = max(c - rad, 0), min(c + rad + 1, h.shape[1])
        yy, xx = np.ogrid[r0 - r:r1 - r, c0 - c:c1 - c]
        taken[r0:r1, c0:c1] |= (yy ** 2 + xx ** 2) <= rad ** 2
        tops.append((r, c))
    if not tops:
        return [], np.zeros(h.shape, int)
    seeds = np.zeros(h.shape, int)
    for i, (r, c) in enumerate(tops):
        seeds[r, c] = i + 1
    # nearest treetop for each canopy cell, but only within the same canopy patch
    patch, _ = ndimage.label(canopy)
    _, (ri, ci) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    lab = np.where(canopy, seeds[ri, ci], 0)
    lab[patch != patch[ri, ci]] = 0
    out, keep = [], np.zeros(len(tops) + 1, int)
    areas = np.bincount(lab.ravel(), minlength=len(tops) + 1) * res * res
    base = _crown_base(points, lab, transform, len(tops)) if points is not None else None
    for i, (r, c) in enumerate(tops):
        if areas[i + 1] < min_area:
            continue
        x, y = transform * (c + 0.5, r + 0.5)
        ht = float(h[r, c])
        cb = float(base[i + 1]) if base is not None and np.isfinite(base[i + 1]) else 0.35 * ht
        cb = float(np.clip(cb, 1.5, 0.8 * ht))               # trunk at least 1.5 m, crown at least 20 %
        out.append({"x": float(x), "y": float(y), "height": round(ht, 2), "crown_area": round(float(areas[i + 1]), 1),
                    "crown_radius": round(float(np.sqrt(areas[i + 1] / np.pi)), 2), "crown_base": round(cb, 2)})
        keep[i + 1] = len(out)
    return out, keep[lab]


def _crown_base(points, lab, transform, n):
    """Per crown: 5th percentile height of its class-5 returns (lowest foliage), ignoring the lowest 1.5 m
    (shrubs and street furniture under the crown)."""
    px, py, ph = points
    col, row = ~transform * (px, py)
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    ok = (row >= 0) & (row < lab.shape[0]) & (col >= 0) & (col < lab.shape[1]) & (ph > 1.5)
    t = lab[row[ok], col[ok]]
    hh = ph[ok]
    out = np.full(n + 1, np.nan)
    srt = np.lexsort((hh, t))
    t, hh = t[srt], hh[srt]
    starts = np.searchsorted(t, np.arange(n + 1))
    ends = np.searchsorted(t, np.arange(n + 1), side="right")
    for i in range(1, n + 1):
        if ends[i] - starts[i] >= 5:
            out[i] = hh[starts[i] + int(0.05 * (ends[i] - starts[i]))]
    return out


def tree_mesh(t: dict, ground_z: float, segments: int = 10):
    """Simple tree: trunk cylinder + crown ellipsoid (vertices, faces, part) for one tree in world coordinates.
    ponytail: geometric stand-in; swap for CC0 tree models in the realistic look."""
    import trimesh
    cr = max(t["crown_radius"], 0.8)
    trunk_r = float(np.clip(0.04 * t["height"], 0.12, 0.45))
    trunk = trimesh.creation.cylinder(radius=trunk_r, height=t["crown_base"] + 0.5 * (t["height"] - t["crown_base"]),
                                      sections=segments)
    trunk.apply_translation([0, 0, trunk.extents[2] / 2])
    crown = trimesh.creation.icosphere(subdivisions=2)
    crown.apply_scale([cr, cr, (t["height"] - t["crown_base"]) / 2])
    crown.apply_translation([0, 0, (t["height"] + t["crown_base"]) / 2])
    off = np.array([t["x"], t["y"], ground_z])
    return (trunk.vertices + off, trunk.faces), (crown.vertices + off, crown.faces)


def tree_meshes(trees: list[dict]) -> list[tuple]:
    """All trees as two merged meshes for export.write_glb(extra_meshes=...): (name, V, F, colour).
    Each tree needs "ground_z". Names follow the GLB "lot|colour|class" convention."""
    out = []
    for k, (cls, color) in enumerate((("bark", "#6b4f3a"), ("foliage", "#4f7d3a"))):
        Vs, Fs, n = [], [], 0
        for t in trees:
            V, F = tree_mesh(t, t["ground_z"])[k]
            Vs.append(V), Fs.append(F + n)
            n += len(V)
        if Vs:
            out.append((f"trees|{color}|{cls}", np.concatenate(Vs), np.concatenate(Fs), color))
    return out
