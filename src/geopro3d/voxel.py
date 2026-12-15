"""A built GeoPro3D site as a VoxCity model (pip install voxcity), for VoxCity's solar and view simulators.

    from geopro3d.voxel import to_voxcity
    vc = to_voxcity(site, res=1.0)           # after geopro3d.site.build(site) (and optionally geopro3d.layers)
    # out_dir / name: as given to build() when the model was not written to site.out / site.name

Grids are sampled at cell centres on the street DTM extent:
  buildings   top of the generated model (<out_dir>/<name>.glb) inside the footprints: roofs as fitted
              and generated, not footprint heights; overhangs outside footprints (awnings, eaves) are not
              voxelised. Structures (landcover/structures.geojson) are added as buildings at their LiDAR height.
  land cover  geopro3d.landcover classes mapped to VoxCity "Standard" codes (majority per cell); the full
              GeoPro3D classes stay in `extras["geopro3d"]["landcover"]`. Building land cover without a modelled
              building (footprints outside the street model) becomes No Data (14) and is flagged in
              `extras["geopro3d"]["unmodelled_building"]`: simulator results next to those cells miss their shade.
  trees       canopy/chm.tif (cell maximum, zero inside footprints); crown base per tree from
              canopy/trees.geojson where a crown covers the cell, else VoxCity's default trunk ratio.
  terrain     street DTM (ground under buildings filled), cell mean.

Every grid is south-up (axis 0 = south -> north), as VoxCity expects.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject

from .export import Z_UP_TO_Y_UP
from .landcover import CLASSES
from .site import Site, street_dtm

NON_BUILDING = {"terrain", "trees", "furniture", "street", "structure"}   # GLB node prefixes (site.write_model)
# geopro3d.landcover class -> VoxCity Standard (1 Bareland, 2 Rangeland, 9 Water, 11 Developed space, 12 Road,
# 13 Building, 14 No Data)
TO_VOXCITY = {"building": 13, "roadway": 12, "sidewalk": 11, "pedestrian": 11, "green": 2, "water": 9,
              "courtyard": 11, "parking": 11, "bare": 1, "structure": 13}
NO_DATA = 14
TRUNK_RATIO = 11.76 / 19.98        # VoxCity's default crown base / tree height


def _resample(path, tr, shape, how, dtype="float32", fill=0):
    flt = np.issubdtype(np.dtype(dtype), np.floating)
    nod = np.nan if flt else fill                     # NaN keeps true zeros (e.g. no canopy) apart from nodata
    with rasterio.open(path) as r:
        out = np.full(shape, nod, dtype)
        reproject(rasterio.band(r, 1), out, dst_transform=tr, dst_crs=r.crs, resampling=how,
                  src_nodata=r.nodata, dst_nodata=nod)
    if flt and not (isinstance(fill, float) and math.isnan(fill)):
        out[np.isnan(out)] = fill
    return out


def _building_top(glb, origin, x, y):
    """Highest generated building surface above each point (NaN where none): non-vertical triangles only."""
    import trimesh
    scene = trimesh.load(glb)
    V, F, k = [], [], 0
    for name, m in scene.geometry.items():
        if name.split("|")[0] in NON_BUILDING:
            continue
        V.append(np.asarray(m.vertices) @ Z_UP_TO_Y_UP + origin)        # inverse of export._add
        F.append(np.asarray(m.faces) + k)
        k += len(m.vertices)
    out = np.full(len(x), np.nan)
    if not V:
        return out
    tri = np.concatenate(V)[np.concatenate(F)]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    den = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = np.abs(den) > 1e-6                                           # walls have no plan area
    tri, den = tri[keep], den[keep]
    pi, ti = shapely.STRtree(shapely.polygons(tri[:, :, :2])).query(shapely.points(x, y), predicate="intersects")
    a, b, c, d = tri[ti, 0], tri[ti, 1], tri[ti, 2], den[ti]
    px, py = x[pi] - a[:, 0], y[pi] - a[:, 1]
    s = (px * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * py) / d
    t = ((b[:, 0] - a[:, 0]) * py - px * (b[:, 1] - a[:, 1])) / d
    z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
    hi = np.full(len(x), -np.inf)
    np.maximum.at(hi, pi, z)
    return np.where(np.isfinite(hi), hi, np.nan)


def _features(path):
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def grids(site: Site, res: float = 1.0, out_dir=None, name=None) -> dict:
    """North-up grids on a `res` m lattice over the street DTM: dem, height, ids, landcover (VoxCity codes),
    geopro3d_landcover, canopy_top, canopy_bottom, plus transform, crs and the footprint id table."""
    import geopandas as gpd
    dtm_path = street_dtm(site)
    with rasterio.open(dtm_path) as r:
        b = r.bounds
    nx, ny = int(math.floor((b.right - b.left) / res)), int(math.floor((b.top - b.bottom) / res))
    tr = rasterio.transform.from_origin(b.left, b.top, res, res)
    shape = (ny, nx)
    dem = _resample(dtm_path, tr, shape, Resampling.average, fill=np.nan)
    dem = np.where(np.isfinite(dem), dem, np.nanmin(dem))

    fp = gpd.read_file(site.data / "buildings.json").to_crs(site.crs).reset_index(drop=True)
    ids = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(fp.geometry)), out_shape=shape,
                                      transform=tr, dtype="int32")       # cell centre inside the footprint
    model = Path(out_dir or site.out)
    run = json.loads((model / "run.json").read_text(encoding="utf-8"))
    rows, cols = np.nonzero(ids)
    x, y = rasterio.transform.xy(tr, rows, cols)
    top = _building_top(model / f"{name or site.name}.glb", np.array(run["glb_origin"], float),
                        np.asarray(x), np.asarray(y))
    height = np.zeros(shape, np.float32)
    h = top - dem[rows, cols]
    ok = np.isfinite(h) & (h > 0.5)
    height[rows[ok], cols[ok]] = h[ok]
    ids[rows[~ok], cols[~ok]] = 0                                       # footprint cell with nothing built on it
    id_table = {i + 1: str(v) for i, v in enumerate(fp[site.id_field])}

    st = site.out / "landcover" / "structures.geojson"
    sg = gpd.read_file(st) if st.exists() else None
    if sg is not None and len(sg):
        sg = sg.to_crs(site.crs).reset_index(drop=True)
        n0 = len(fp) + 1
        sid = rasterio.features.rasterize(((g, n0 + i) for i, g in enumerate(sg.geometry)), out_shape=shape,
                                          transform=tr, dtype="int32")
        add = (sid > 0) & (ids == 0)
        ids[add] = sid[add]
        height[add] = np.asarray(sg["height_median"], np.float32)[sid[add] - n0]
        id_table.update({n0 + i: f"structure_{v}" for i, v in enumerate(sg["id"])})

    lc_path = site.out / "landcover" / "landcover.tif"
    if lc_path.exists():
        g3d = _resample(lc_path, tr, shape, Resampling.mode, dtype="uint8", fill=255)
        lut = np.full(256, NO_DATA, np.int32)
        for code, name in CLASSES.items():
            lut[code] = TO_VOXCITY[name]
        lc = lut[g3d]
    else:
        g3d, lc = np.full(shape, 255, np.uint8), np.full(shape, 11, np.int32)   # all "developed space"
    # building land cover with no building column: footprints outside the modelled set (e.g. the land-cover
    # extent is wider than the street model). They would be flat ground to the simulators: mark No Data.
    unmodelled = (lc == 13) & (ids == 0)
    lc[unmodelled] = NO_DATA
    lc[ids > 0] = 13

    top_c, bottom = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    chm = site.out / "canopy" / "chm.tif"
    if chm.exists():
        top_c = _resample(chm, tr, shape, Resampling.max)
        top_c[(ids > 0) | (top_c < 0)] = 0
        bottom = top_c * TRUNK_RATIO
        crowns, trees = site.out / "canopy" / "crowns.tif", site.out / "canopy" / "trees.geojson"
        if crowns.exists() and trees.exists():
            lab = _resample(crowns, tr, shape, Resampling.mode, dtype="int32", fill=0)
            base = np.r_[0.0, [f["properties"]["crown_base"] for f in _features(trees)]].astype(np.float32)
            m = (lab > 0) & (lab < len(base)) & (top_c > 0)
            bottom[m] = np.minimum(base[lab[m]], top_c[m] * 0.95)
    return {"dem": dem.astype(np.float32), "height": height, "ids": ids, "landcover": lc,
            "geopro3d_landcover": g3d, "canopy_top": top_c, "canopy_bottom": bottom, "transform": tr,
            "crs": site.crs, "res": res, "id_table": id_table, "unmodelled_building": unmodelled}


def to_voxcity(site: Site, res: float = 1.0, out_dir=None, name=None):
    """The built site as a voxcity.models.VoxCity at `res` m (needs the voxcity package)."""
    from voxcity.generator.voxelizer import Voxelizer
    from voxcity.models import BuildingGrid, CanopyGrid, DemGrid, GridMetadata, LandCoverGrid, VoxCity, VoxelGrid

    g = grids(site, res, out_dir, name)
    su = {k: np.ascontiguousarray(g[k][::-1]) for k in
          ("dem", "height", "ids", "landcover", "geopro3d_landcover", "canopy_top", "canopy_bottom", "unmodelled_building")}
    seg = np.empty(su["ids"].shape, dtype=object)
    for i in range(seg.size):
        seg.flat[i] = [[0.0, float(su["height"].flat[i])]] if su["ids"].flat[i] else []
    vox = Voxelizer(res, "Standard").generate_combined(su["height"], seg, su["ids"], su["landcover"], su["dem"],
                                                       su["canopy_top"], su["canopy_bottom"], print_class_info=False)
    tr, (ny, nx) = g["transform"], su["ids"].shape
    x0, y1 = tr.c, tr.f
    x1, y0 = x0 + nx * res, y1 - ny * res
    to_wgs = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True)
    meta = GridMetadata("EPSG:4326", to_wgs.transform_bounds(x0, y0, x1, y1), res)
    extras = {"rectangle_vertices": [list(to_wgs.transform(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
              "model_crs": site.crs, "origin_xy_m": [x0, y0], "vertical_origin_m": float(su["dem"].min()),
              "geopro3d": {"site": site.name, "landcover": su["geopro3d_landcover"], "landcover_classes": CLASSES,
                           "building_ids": g["id_table"], "unmodelled_building": su["unmodelled_building"],
                           "unmodelled_building_cells": int(su["unmodelled_building"].sum()), "canopy_bottom": "per-tree crown base where a crown covers the cell"}}
    return VoxCity(VoxelGrid(vox, meta), BuildingGrid(su["height"], seg, su["ids"], meta), LandCoverGrid(su["landcover"], meta),
                   DemGrid(su["dem"], meta), CanopyGrid(su["canopy_top"], meta, su["canopy_bottom"]), extras)
