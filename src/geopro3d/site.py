"""One site, end to end: footprints + roads + LiDAR + DTM -> lots -> rules -> GLB, element table, run.json.

A `Site` says where a site's inputs are and how to read them; nothing here is tied to a country or vendor.
The adapters a site supplies are small:

    attrs_fn(properties) -> rule attributes for one footprint (None skips it). With "base_z" (ground
        altitude from the data) the eave is kept at its absolute level when the LiDAR DTM moves the base;
        without it, "eave" is a height above the DTM ground
    lidar() -> (x, y, z, cls, ...) arrays in the site CRS (only for LiDAR parts, roofs, surface_noveg)

Inputs in `data` (names fixed, any OGR / GDAL format readable by geopandas / rasterio):
    buildings.json  footprints        roads.json  road centrelines
    terrain.tif     LiDAR ground DTM  surface.tif LiDAR surface (only for surface_noveg)
Optional products in `out` (each added to the model when present): landcover/landcover.tif and
structures.geojson (geopro3d.landcover), canopy/trees.geojson (geopro3d.canopy), furniture/furniture.geojson.

    from geopro3d.site import Site, build
    site = Site(data=Path("data/my_site"), out=Path("output/my_site"), crs="EPSG:26917",
                attrs_fn=my_attrs, lidar=my_lidar)
    run = build(site)
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
import rasterio.features
from scipy import ndimage

from . import qa
from .export import element_table, write_glb
from .lots import load_lots, read_roads, tag_lots
from .parts import fit_roofs, split_lots
from .rules import RuleError, RuleSet

GPR = Path(__file__).parent / "gpr"            # rule files shipped with the package
DEFAULT_RULES = GPR / "avignon.gpr"


@dataclass
class Site:
    data: Path
    out: Path
    crs: str
    attrs_fn: Callable[[dict], dict | None]
    id_field: str = "id"
    rules: Path = DEFAULT_RULES
    lidar: Callable[[], tuple] | None = None
    lidar_files: tuple[Path, ...] = ()           # LiDAR inputs, for cache invalidation and run.json hashes
    name: str = "site"
    building_class: int = 6                      # ASPRS codes (LiDAR HD and 3DEP use the same)
    open_classes: tuple[int, ...] = (2, 3, 4, 5)  # ground and vegetation reveal open space inside a footprint
    vegetation: tuple[int, ...] = (3, 4, 5)
    terrain_stride: int = 4                      # DTM cells per terrain-mesh step (0.5 m DTM -> 2 m mesh)
    meta: dict = field(default_factory=dict)     # copied into run.json (site name, sources ...)
    # facade_fn(lot) -> {facade id: rule attrs} for the lot's walls, called on the final (LiDAR-split) lots;
    # facade ids are f"{lot.id}/f{ring}.{edge}" over orient(lot.polygon) (rules.py), e.g. photo-read bays
    facade_fn: Callable | None = None

    def __post_init__(self):
        self.data, self.out, self.rules = Path(self.data), Path(self.out), Path(self.rules)

    def points(self):
        """LiDAR x, y, z, class in the site CRS."""
        if self.lidar is None:
            raise ValueError(f"site {self.name!r} has no LiDAR reader")
        x, y, z, c = self.lidar()[:4]
        return x, y, np.asarray(z, float), c


def street_dtm(site: Site) -> Path:
    """Path of the LiDAR DTM with every cell under a building footprint (or nodata) replaced by
    the nearest street cell; built from terrain.tif + buildings.json and cached as terrain_street.tif.

    Under a building the LiDAR DTM is interpolated across the footprint (often down to a back
    courtyard), so the terrain mesh dipped into a pit at wall feet and facades read a street level
    that is not there. The raw terrain.tif is left untouched.
    """
    src, fp, out = site.data / "terrain.tif", site.data / "buildings.json", site.data / "terrain_street.tif"
    if out.exists() and out.stat().st_mtime > max(src.stat().st_mtime, fp.stat().st_mtime):
        return out
    import geopandas as gpd
    with rasterio.open(src) as r:
        z, prof, nod = r.read(1), r.profile, r.nodata
        under = rasterio.features.geometry_mask(gpd.read_file(fp).to_crs(site.crs).geometry, z.shape, r.transform,
                                                invert=True)
    hole = under | ~np.isfinite(z) | ((z == nod) if nod is not None else False)
    _, (ri, ci) = ndimage.distance_transform_edt(hole, return_indices=True)
    with rasterio.open(out, "w", **prof) as w:
        w.write(z[ri, ci], 1)
    return out


def surface_noveg(site: Site) -> Path:
    """Path of a surface model without vegetation, on the surface.tif grid (cached as surface_noveg.tif):
    per cell the highest non-vegetation LiDAR return, else the DTM. Trees are seasonal and partly
    transparent, so a panorama's sky boundary may lie anywhere between this and surface.tif."""
    src, out = site.data / "surface.tif", site.data / "surface_noveg.tif"
    if out.exists() and out.stat().st_mtime > max(p.stat().st_mtime for p in [src, *site.lidar_files]):
        return out
    x, y, z, c = site.points()
    keep = ~np.isin(c, site.vegetation)
    with rasterio.open(src) as r, rasterio.open(site.data / "terrain.tif") as t:
        prof, tr, shape = r.profile, r.transform, r.shape
        s = t.read(1).astype("float32")
        if t.nodata is not None:
            s[s == t.nodata] = np.nan
    col, row = ~tr * (x[keep], y[keep])
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    np.fmax.at(s, (row[ok], col[ok]), z[keep][ok].astype("float32"))
    prof.update(dtype="float32", nodata=-9999.0)
    with rasterio.open(out, "w", **prof) as w:
        w.write(np.nan_to_num(s, nan=-9999.0), 1)
    return out


class GroundSampler:
    """In-memory street DTM lookup for the rule engine's ground(): (N, 2) xy -> (N,) z (nan outside)."""

    def __init__(self, path):
        with rasterio.open(path) as r:
            self.z, self.t = r.read(1).astype(float), ~r.transform

    def __call__(self, xy):
        c, r = self.t * (xy[:, 0], xy[:, 1])
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        ok = (r >= 0) & (r < self.z.shape[0]) & (c >= 0) & (c < self.z.shape[1])
        out = np.full(len(xy), np.nan)
        out[ok] = self.z[r[ok], c[ok]]
        return out


def terrain_mesh(path, stride):
    with rasterio.open(path) as r:
        z = r.read(1)[::stride, ::stride].astype(float)
        t = r.transform
        rows, cols = np.mgrid[0:r.height:stride, 0:r.width:stride]
        x, y = t * (cols + 0.5, rows + 0.5)
        z[z == r.nodata] = np.nan
    z = np.where(np.isnan(z), np.nanmin(z), z)
    h, w = z.shape
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    i = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel()
    F = np.concatenate([np.c_[i, i + w, i + 1], np.c_[i + 1, i + w, i + w + 1]])
    return V, F


def terrain_parts(site: Site, V, F):
    """Terrain mesh split by land cover (out/landcover/landcover.tif) as "terrain|colour|class" parts;
    one plain "terrain" part when the layer has not been built."""
    path = site.out / "landcover" / "landcover.tif"
    if not path.exists():
        return [("terrain", V, F, "#b8ad9a")]
    from .landcover import CLASSES, COLORS
    with rasterio.open(path) as r:
        cls, t = r.read(1), ~r.transform
    c = V[F].mean(1)                                                   # triangle centroids
    col, row = t * (c[:, 0], c[:, 1])
    row = np.clip(np.floor(row).astype(int), 0, cls.shape[0] - 1)
    col = np.clip(np.floor(col).astype(int), 0, cls.shape[1] - 1)
    k = cls[row, col]
    out = []
    for code, name in CLASSES.items():
        f = F[k == code]
        if len(f):
            used, f = np.unique(f, return_inverse=True)               # keep only this part's vertices
            out.append((f"terrain|{COLORS[name]}|{name}", V[used], f.reshape(-1, 3), COLORS[name]))
    return out


def ground_lots(lots, dtm_path, step=0.5, offset=0.5):
    """Set each lot's base_z to the lowest LiDAR DTM ground just outside its walls, in place.

    Footprint ground altitudes from national databases come from coarser DEMs (BD TOPO disagreed with
    the LiDAR DTM by up to ~2.6 m on slopes and corners, which made 115 of 804 Avignon parts float).
    The DTM is sampled every `step` m along the footprint ring pushed `offset` m outward (under the
    building the DTM is interpolated, not measured). Taking the lowest point means no wall floats; on
    a slope the uphill wall is buried instead. The eave keeps its absolute altitude (fit_roofs refits it
    from LiDAR anyway). Returns the base_z changes in metres.
    """
    deltas = []
    with rasterio.open(dtm_path) as r:
        nod = r.nodata
        for lot in lots:
            grown = lot.polygon.buffer(offset, join_style=2)
            xy = []
            for g in getattr(grown, "geoms", [grown]):   # a part can be a MultiPolygon
                ring = g.exterior
                n = max(int(ring.length / step), 4)
                xy += [ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)]
            z = np.array([v[0] for v in r.sample(xy)], float)
            z = z[(z != nod) & np.isfinite(z)] if nod is not None else z[np.isfinite(z)]
            if not len(z):
                continue                                  # outside the DTM: keep the footprint's own value
            new = float(z.min())
            if "eave" in lot.attrs and lot.base_known:   # else eave is a height above ground: keep it
                lot.attrs["eave"] = max(lot.attrs["eave"] + lot.base_z - new, 1.0)
            deltas.append(new - lot.base_z)
            lot.base_z = new
    return np.array(deltas)


def build_lots(site: Site, use_lidar: bool = True):
    """Footprints -> tagged lots; with LiDAR, split into roof-height parts with fitted roofs."""
    lots = load_lots(site.data / "buildings.json", site.data / "roads.json", id_field=site.id_field,
                     attrs_fn=site.attrs_fn, crs=site.crs)
    n_footprints = len(lots)
    dtm = street_dtm(site)
    if use_lidar:
        x, y, z, cls = site.points()
        bld = np.c_[x, y, z][cls == site.building_class]
        lots = split_lots(lots, bld, np.c_[x, y][np.isin(cls, site.open_classes)])
        tag_lots(lots, read_roads(site.data / "roads.json", site.crs))
        d = ground_lots(lots, dtm)
        logging.info("base_z from LiDAR DTM: %d lots, change median %.2f m, min %.2f, max %.2f",
                     len(d), np.median(d), d.min(), d.max())
        fit_roofs(lots, bld)
    else:
        ground_lots(lots, dtm)
    sampler = GroundSampler(dtm)
    for lot in lots:
        lot.ground = sampler        # ground(): ground floors stand on the street, not the lowest point
        if site.facade_fn:
            lot.facade_attrs.update(site.facade_fn(lot))
    return lots, n_footprints


def _features(path):
    return [f["properties"] for f in json.loads(Path(path).read_text(encoding="utf-8"))["features"]]


def write_model(site: Site, lots, rules: RuleSet, out_dir=None, name=None):
    """Generate every lot and write <name>.glb (buildings, terrain, and the optional layers present in
    site.out) and elements.geojson. Returns leaves, failed lots {id: error}, GLB origin, element table."""
    out_dir, name = Path(out_dir or site.out), name or site.name
    leaves, failed = [], {}
    for lot in lots:
        try:
            leaves += rules.generate(lot)
        except RuleError as e:
            failed[lot.id] = str(e)
    allv = np.concatenate([l.vertices for l in leaves])
    origin = np.round(np.r_[(allv[:, :2].min(0) + allv[:, :2].max(0)) / 2, allv[:, 2].min()])
    dtm = street_dtm(site)
    tV, tF = terrain_mesh(dtm, site.terrain_stride)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = terrain_parts(site, tV, tF)
    trees = site.out / "canopy" / "trees.geojson"
    if trees.exists():
        from .canopy import tree_meshes
        extra += tree_meshes(_features(trees))
    lc_tif = site.out / "landcover" / "landcover.tif"
    furn = site.out / "furniture" / "furniture.geojson"
    if furn.exists():
        from .furniture import meshes as furniture_meshes
        items = _features(furn)
        if lc_tif.exists():                                         # benches and signs run along the kerb
            from .furniture import facing
            from .landcover import CODE
            with rasterio.open(lc_tif) as r:
                facing(items, r.read(1) == CODE["roadway"], r.transform)
        extra += furniture_meshes(items, GroundSampler(dtm))
    cw = site.out / "crossings" / "crossings.geojson"              # painted pedestrian crossings (geopro3d.crossings)
    if cw.exists():
        from .crossings import mesh as crossing_mesh
        cV, cF = crossing_mesh(_features(cw), GroundSampler(dtm))
        if len(cF):
            extra.append(("street|#f4f4f0|paint|crossing", cV, cF, "#f4f4f0"))
    if lc_tif.exists():                                             # kerbs along the carriageway edge
        from .landcover import kerb_lines, kerb_mesh
        with rasterio.open(lc_tif) as r:
            kV, kF = kerb_mesh(kerb_lines(r.read(1), r.transform), GroundSampler(dtm))
        if len(kF):
            extra.append(("street|#c9c4b8|kerb", kV, kF, "#c9c4b8"))
    st = site.out / "landcover" / "structures.geojson"             # walls, annexes missing from the footprints
    if st.exists():
        import geopandas as gpd
        from .landcover import structure_mesh
        sg = gpd.read_file(st)
        sV, sF = (structure_mesh(sg.to_crs(site.crs).geometry, sg["height_median"], GroundSampler(dtm))
                  if len(sg) else (None, []))                       # a site may have none (empty file, no columns)
        if len(sF):
            extra.append(("structure|#a89a84|wall_stone", sV, sF, "#a89a84"))
    write_glb(leaves, out_dir / f"{name}.glb", origin, extra_meshes=extra)
    fc = element_table(leaves, site.crs, out_dir / "elements.geojson")
    return leaves, failed, origin, fc


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(site: Site, use_lidar: bool = True, out_dir=None, name=None) -> dict:
    """Lots -> rules -> GLB + elements.geojson + run.json (inputs and rules hashed, counts, QA, timings).
    Returns the run record; the GLB origin (site CRS) is run["glb_origin"]."""
    t0 = time.perf_counter()
    lots, n_footprints = build_lots(site, use_lidar)
    t_lots = time.perf_counter() - t0
    rules = RuleSet.load(site.rules)
    out_dir = Path(out_dir or site.out)
    leaves, failed, origin, fc = write_model(site, lots, rules, out_dir, name)
    t_gen = time.perf_counter() - t0 - t_lots
    inputs = [site.data / n for n in ("buildings.json", "roads.json", "terrain.tif")] + list(site.lidar_files)
    run = {
        **site.meta,
        "rules": site.rules.name, "rules_sha256": _sha(site.rules),
        "inputs": {f.name: _sha(f) for f in inputs if f.exists()},
        "mode": "lidar parts + fitted roofs" if use_lidar else "footprint heights only",
        "crs": site.crs, "glb_origin": origin.tolist(), "glb_axes": "x=east, y=up, z=-north (glTF)",
        "footprints": n_footprints, "lots": len(lots), "lots_failed": failed,
        "heights": dict(Counter(l.attrs.get("height_source", "footprint") for l in lots)),
        "wall_tags": dict(Counter(t for l in lots for t in (l.edge_tags or []))),
        "elements": dict(Counter(f["properties"]["label"] for f in fc["features"])),
        "leaves": len(leaves), "triangles": int(sum(len(l.faces) for l in leaves)),
        "qa": {k: v["count"] for k, v in qa.check_model(lots, fc, street_dtm(site), site.crs).items()},
        "seconds": {"lots": round(t_lots, 1), "generate": round(t_gen, 1), "total": round(time.perf_counter() - t0, 1)},
        "python": sys.version.split()[0], "platform": platform.platform(),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    return run
