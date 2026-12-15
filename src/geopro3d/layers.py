"""Site layers: canopy, land cover and street furniture for a `geopro3d.site.Site`.

Each layer reads inputs from `site.data`, writes its products to `site.out/<layer>/` (where
`geopro3d.site.write_model` picks them up) and returns its summary with the arrays a figure needs.
Figures and photo checks stay in the example scripts.

Order: canopy -> landcover (uses canopy/chm.tif) -> furniture (uses landcover/).

Input files in `site.data` (field names follow IGN BD TOPO; other sources are mapped to them on preparation):
    terrain.tif              DTM; also the grid of every layer
    buildings.json           footprints (canopy: no trees on roofs)
    lc_buildings.json        footprints for land cover and furniture placement
    lc_roads.json            road centre lines: nature, largeur_de_chaussee, acces_vehicule_leger
    water.json               optional water polygons
    osm_landcover.json       OpenStreetMap areas (tags in OSM_AREAS)
    ortho_irc.tif            colour-infrared image (NIR, R, G) for NDVI
    cosia.gpkg               optional reference land cover (IGN CoSIA classes in COSIA)
    osm_furniture.json, mapillary_features.json, mapillary_sign_images.json   furniture sources (optional)
"""
from __future__ import annotations

import json
from collections import Counter

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from scipy import ndimage

from . import canopy as cp
from . import furniture as fu
from . import landcover as lc
from .export import write_glb
from .site import Site

OPEN_TO_CARS = {"Libre"}           # BD TOPO acces_vehicule_leger; "Restreint aux ayants droit" = pedestrian zone
OSM_AREAS = {"green": {"leisure": {"park", "garden", "playground", "pitch"},
                       "landuse": {"grass", "flowerbed", "village_green"}, "natural": {"grassland", "scrub"}},
             "pedestrian": {"place": {"square"}, "highway": {"pedestrian"}, "area:highway": None},
             "parking": {"amenity": {"parking"}},
             "water": {"natural": {"water"}}}
# IGN CoSIA classes (field `numero`): 2 zone perméable, 4 piscine, 10 broussaille, 12 pelouse
COSIA = {"lawn": (10, 12), "bare": (2,), "water": (4,)}


def _dtm(site: Site):
    with rasterio.open(site.data / "terrain.tif") as r:
        dtm, tr, prof = r.read(1).astype(float), r.transform, r.profile
        if r.nodata is not None:
            dtm[dtm == r.nodata] = np.nan
    return dtm, tr, prof


# --- canopy ---------------------------------------------------------------------------------------------------

def canopy(site: Site, source: str = "lidar_class5", note: str = "LiDAR class 5") -> dict:
    """CHM, individual trees and 3D trees -> out/canopy/ chm.tif, crowns.tif, trees.geojson, trees.glb, summary.json.

    `source` is stored on every tree, `note` in the summary (name the LiDAR survey and its season: leaf-off
    surveys under-detect deciduous crowns)."""
    out = site.out / "canopy"
    x, y, z, c, _ = site.lidar()
    dtm, tr, prof = _dtm(site)
    fp = gpd.read_file(site.data / "buildings.json").to_crs(site.crs)
    inside = rasterio.features.geometry_mask(fp.geometry, dtm.shape, tr, invert=True)
    h = cp.chm(x, y, z, c, dtm, tr)
    k = c == cp.HIGH_VEG
    col, row = ~tr * (x[k], y[k])
    row = np.clip(np.floor(row).astype(int), 0, dtm.shape[0] - 1)
    col = np.clip(np.floor(col).astype(int), 0, dtm.shape[1] - 1)
    pts = (x[k], y[k], z[k] - dtm[row, col])
    trees, crowns = cp.trees(h, tr, exclude=inside, points=pts)
    for t in trees:
        cc, rr = np.floor(~tr * (t["x"], t["y"])).astype(int)
        t["ground_z"] = round(float(dtm[rr, cc]), 2)
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out / "chm.tif", "w", **dict(prof, dtype="float32", nodata=-9999.0, count=1)) as w:
        w.write(h.astype("float32"), 1)
    with rasterio.open(out / "crowns.tif", "w", **dict(prof, dtype="int32", nodata=0, count=1)) as w:
        w.write(crowns.astype("int32"), 1)
    to_wgs = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True)
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": list(to_wgs.transform(t["x"], t["y"]))},
              "properties": {"id": f"tree_{i:04d}", **t, "source": source}} for i, t in enumerate(trees)]
    (out / "trees.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    # trees alone (origin: DTM centre at z=0); the city model gets them through site.write_model
    b = rasterio.transform.array_bounds(*dtm.shape, tr)          # west, south, east, north
    write_glb([], out / "trees.glb", np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.0]),
              extra_meshes=cp.tree_meshes(trees))
    s = {"trees": len(trees), "canopy_m2": round(float((h >= 3).sum()) * abs(tr.a) ** 2, 0),
         "canopy_cover_open_space": round(float((h[~inside] >= 3).mean()), 3),
         "height_m": {q: round(float(np.percentile([t["height"] for t in trees], p)), 1)
                      for q, p in (("p10", 10), ("median", 50), ("p90", 90))},
         "crown_radius_m_median": round(float(np.median([t["crown_radius"] for t in trees])), 2),
         "veg_returns_on_roofs": int((inside[row, col] & (pts[2] > 2)).sum()),
         "lidar": note}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return {"summary": s, "chm": h, "crowns": crowns, "trees": trees, "transform": tr, "footprints": fp}


# --- land cover -----------------------------------------------------------------------------------------------

def osm_mask(osm, kind, shape, tr):
    sel = np.zeros(len(osm), bool)
    for tag, values in OSM_AREAS[kind].items():
        if tag in osm:
            sel |= osm[tag].notna() if values is None else osm[tag].isin(values)
    geoms = list(osm.geometry[sel])
    return rasterio.features.geometry_mask(geoms, shape, tr, invert=True) if geoms else np.zeros(shape, bool)


def grid(site: Site):
    with rasterio.open(site.data / "terrain.tif") as r:
        return r.shape, r.transform, r.profile


def cosia_masks(site: Site, shape, tr):
    """Reference masks from CoSIA ({} when the clip is absent: classify falls back to NDVI)."""
    if not (site.data / "cosia.gpkg").exists():
        return {}
    cos = gpd.read_file(site.data / "cosia.gpkg").to_crs(site.crs)
    return {k: rasterio.features.geometry_mask(cos.geometry[cos["numero"].isin(v)], shape, tr, invert=True)
            if cos["numero"].isin(v).any() else np.zeros(shape, bool) for k, v in COSIA.items()}


def lidar_grids(site: Site, shape, tr):
    """Per cell: LiDAR building-class returns and the highest building return above the DTM."""
    x, y, z, c, _ = site.lidar()
    m = c == site.building_class
    col, row = ~tr * (x[m], y[m])
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    row, col, z = row[ok], col[ok], z[m][ok]
    with rasterio.open(site.data / "terrain.tif") as r:
        dtm = r.read(1).astype(float)
    count = np.zeros(shape, np.int32)
    np.add.at(count, (row, col), 1)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, (row, col), z - dtm[row, col])
    return count, np.where(count > 0, top, 0.0)


def landcover_inputs(site: Site, shape, tr):
    """Keyword inputs of geopro3d.landcover.classify (plus `height`, the LiDAR roof height) and the road table."""
    d = site.data
    bld = gpd.read_file(d / "lc_buildings.json").to_crs(site.crs)
    roads = gpd.read_file(d / "lc_roads.json").to_crs(site.crs).reset_index(drop=True)
    water = gpd.read_file(d / "water.json") if (d / "water.json").exists() and (d / "water.json").stat().st_size > 50 else None
    osm = gpd.read_file(d / "osm_landcover.json").to_crs(site.crs)
    building = rasterio.features.geometry_mask(bld.geometry, shape, tr, invert=True)
    road_id = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(roads.geometry)), out_shape=shape,
                                          transform=tr, all_touched=True, dtype="int32")
    road_open = (roads["acces_vehicule_leger"].isin(OPEN_TO_CARS) & (roads["nature"] != "Sentier")).to_numpy()
    road_width = roads["largeur_de_chaussee"].astype(float).to_numpy()
    wat = osm_mask(osm, "water", shape, tr)
    if water is not None and len(water):
        wat |= rasterio.features.geometry_mask(water.to_crs(site.crs).geometry, shape, tr, invert=True)
    # NDVI: colour-infrared image (NIR, R, G) averaged onto the grid
    with rasterio.open(d / "ortho_irc.tif") as r:
        irc = r.read(out_shape=(3, *shape), resampling=Resampling.average)
    with rasterio.open(site.out / "canopy" / "chm.tif") as r:
        chm = r.read(1)
    ref = cosia_masks(site, shape, tr)
    if "water" in ref:
        wat |= ref.pop("water")
    roof, height = lidar_grids(site, shape, tr)
    structure = lc.structures(building, roof, height, abs(tr.a))
    return dict(lawn=ref.get("lawn"), bare=ref.get("bare"), structure=structure, height=height,
                building=building, water=wat, ndvi=lc.ndvi(irc[0], irc[1]), canopy=chm, road_id=road_id,
                road_open=road_open, road_width=road_width, green_poly=osm_mask(osm, "green", shape, tr),
                pedestrian_poly=osm_mask(osm, "pedestrian", shape, tr),
                parking_poly=osm_mask(osm, "parking", shape, tr)), roads


def _polygons(site: Site, cls, tr):
    feats = []
    for geom, v in rasterio.features.shapes(cls, transform=tr):
        g = shapely.geometry.shape(geom).simplify(0.3)
        if not g.is_empty and g.area >= 1.0:
            feats.append({"class": lc.CLASSES[int(v)], "area_m2": round(g.area, 1), "geometry": g})
    gdf = gpd.GeoDataFrame(feats, crs=site.crs).to_crs(4326)
    gdf.to_file(site.out / "landcover" / "landcover.geojson", driver="GeoJSON")
    return len(gdf)


def _structure_polygons(site: Site, cls, height, tr, source):
    """structures.geojson: one polygon per connected structure, with LiDAR roof-height statistics."""
    lab, n = ndimage.label(cls == lc.CODE["structure"])
    feats = []
    for geom, v in rasterio.features.shapes(lab.astype("int32"), mask=lab > 0, transform=tr):
        g = shapely.geometry.shape(geom).simplify(0.3)
        h = height[lab == int(v)]
        feats.append({"id": int(v), "area_m2": round(g.area, 1), "height_median": round(float(np.median(h)), 2),
                      "height_p90": round(float(np.percentile(h, 90)), 2), "source": source, "geometry": g})
    gdf = gpd.GeoDataFrame(feats, geometry="geometry", crs=site.crs) if feats else gpd.GeoDataFrame(geometry=[], crs=site.crs)
    gdf.to_file(site.out / "landcover" / "structures.geojson", driver="GeoJSON")   # site CRS, as the 3D model reads it
    return n, round(float(gdf.area.sum()), 1) if feats else 0.0


def landcover(site: Site, structure_source: str = "LiDAR class 6, not in footprints") -> dict:
    """Ground classes -> out/landcover/ landcover.tif (codes: geopro3d.landcover.CLASSES), landcover.geojson
    (EPSG:4326), structures.geojson (roofed or walled ground missing from the footprints), summary.json."""
    shape, tr, prof = grid(site)
    inputs, roads = landcover_inputs(site, shape, tr)
    height = inputs.pop("height")
    cls = lc.classify(**inputs, res=abs(tr.a))
    out = site.out / "landcover"
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out / "landcover.tif", "w", **dict(prof, dtype="uint8", nodata=255, count=1)) as w:
        w.write(cls, 1)
        w.update_tags(classes=json.dumps(lc.CLASSES))
    s = {"grid": f"{shape[1]}x{shape[0]} @ {abs(tr.a)} m", "share_of_open_ground": lc.shares(cls),
         "building_share_of_area": round(float((cls == 0).mean()), 3), "polygons": _polygons(site, cls, tr),
         "roads_open_to_cars": int(inputs["road_open"].sum()), "roads": len(roads),
         "structures": dict(zip(("count", "area_m2"), _structure_polygons(site, cls, height, tr, structure_source))),
         "reference": "CoSIA 2024 (lawn, bare, pools)" if inputs["lawn"] is not None else "NDVI only",
         "ndvi_threshold": round(lc.ndvi_threshold(inputs["ndvi"], inputs["canopy"], ~inputs["building"]), 3)}
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"summary": s, "classes": cls, "transform": tr, "roads": roads}


# --- street furniture -----------------------------------------------------------------------------------------

def furniture_points(site: Site) -> list[dict]:
    """Categorised OSM and Mapillary points inside the DTM extent, in the site CRS."""
    tr = Transformer.from_crs(4326, site.crs, always_xy=True)
    pts = []
    for name, source, cat_fn, id_key in (("osm_furniture.json", "osm", fu.osm_category, "osm_id"),
                                         ("mapillary_features.json", "mapillary", fu.mly_category, "id")):
        path = site.data / name
        if not path.exists():
            continue
        for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
            ck = cat_fn(f["properties"])
            if ck:
                x, y = tr.transform(*f["geometry"]["coordinates"][:2])
                pts.append({"cat": ck[0], "kind": ck[1], "x": x, "y": y, "source": source, "id": str(f["properties"][id_key])})
    with rasterio.open(site.data / "terrain.tif") as r:
        b = r.bounds
    return [p for p in pts if b.left <= p["x"] <= b.right and b.bottom <= p["y"] <= b.top]


def reliable_detections(site: Site, raw):
    """Drop Mapillary objects (signs, street lights, bins, benches) seen in < 3 images or from directions
    < 15 deg apart: single or weak detections (shop signs read as road signs, wall lanterns or reflections
    read as street lights, wrong depth). Multi-view consistency as in Krylov et al. (2018); objects whose
    images were not fetched are kept. Returns (kept points, dropped count per category)."""
    path = site.data / "mapillary_sign_images.json"
    if not path.exists():
        print("no mapillary_sign_images.json (scripts/fetch_furniture.py): Mapillary objects not filtered")
        return raw, {}
    cams = json.loads(path.read_text(encoding="utf-8"))
    tr = Transformer.from_crs(4326, site.crs, always_xy=True)
    out = []
    for p in raw:
        if p["source"] == "mapillary" and p["id"] in cams:
            c = np.array(cams[p["id"]], float).reshape(-1, 2)
            c = np.c_[tr.transform(c[:, 0], c[:, 1])] if len(c) else c
            p["n_images"], p["ray_span_deg"] = fu.sign_geometry(p["x"], p["y"], c)
            if not fu.sign_reliable(p["n_images"], p["ray_span_deg"]):
                continue
        out.append(p)
    kept = Counter(p["cat"] for p in out)
    return out, {c: n - kept.get(c, 0) for c, n in Counter(p["cat"] for p in raw).items() if n - kept.get(c, 0)}


def furniture(site: Site) -> dict:
    """Street furniture -> out/furniture/ furniture.geojson, summary.json (needs out/landcover/landcover.tif)."""
    raw = furniture_points(site)
    n_sign_raw = sum(p["cat"] == "traffic_sign" for p in raw)
    raw, dropped_weak = reliable_detections(site, raw)
    items = fu.merge(raw)
    n_sign_merged = sum(it["cat"] == "traffic_sign" for it in items)
    bld = gpd.read_file(site.data / "lc_buildings.json").to_crs(site.crs).geometry.union_all()
    st = site.out / "landcover" / "structures.geojson"          # city walls etc.: lamps and signs fix to them too
    if st.exists():
        bld = bld.union(gpd.read_file(st).to_crs(site.crs).geometry.union_all())
    merged = len(items)
    items = fu.place(items, bld)
    dropped_inside = merged - len(items)
    # Mapillary-only objects must stand in public space (street, square, public green); OSM nodes are
    # hand-placed and kept anywhere (a bench in a school yard is real)
    with rasterio.open(site.out / "landcover" / "landcover.tif") as r:
        lcl, ltr, px = r.read(1), ~r.transform, abs(r.transform.a)
    C = lc.CODE
    public = {C["roadway"], C["sidewalk"], C["pedestrian"], C["green"], C["parking"]}

    def cell(it):
        col, row = (int(v) for v in np.floor(ltr * (it["x"], it["y"])))
        return row, col
    n = len(items)
    items = [it for it in items if "osm" in it["sources"] or int(lcl[cell(it)]) in public]
    dropped_private = n - len(items)
    # driver-facing signs (stop, no entry, speed limit, warnings) far from any carriageway: misdetections
    # or signs of a street they are not on (Mapillary-only; OSM signs are hand-placed)
    road_d = ndimage.distance_transform_edt(lcl != C["roadway"]) * px
    n = len(items)
    items = [it for it in items if not (it["cat"] == "traffic_sign" and it["sources"] == "mapillary"
                                        and fu.car_only(it["kind"]) and road_d[cell(it)] > fu.CAR_SIGN_MAX_M)]
    dropped_car_signs = n - len(items)
    fu.posts(items)
    out = site.out / "furniture"
    out.mkdir(parents=True, exist_ok=True)
    to_wgs = Transformer.from_crs(site.crs, 4326, always_xy=True)
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": list(to_wgs.transform(it["x"], it["y"]))},
              "properties": {"id": f"{it['cat']}_{i:04d}", **it}} for i, it in enumerate(items)]
    (out / "furniture.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                                                       "attribution": "© OpenStreetMap contributors (ODbL); Mapillary map features (CC BY-SA 4.0)"}),
                                           encoding="utf-8")
    s = {"raw_points": dict(Counter(f"{p['cat']}/{p['source']}" for p in raw)), "merged": merged,
         "dropped_deep_inside_buildings": dropped_inside, "dropped_mapillary_outside_public_space": dropped_private,
         "traffic_signs": {"raw_points": n_sign_raw, "dropped_weak_triangulation": dropped_weak.get("traffic_sign", 0),
                           "after_merge": n_sign_merged, "dropped_driver_signs_far_from_carriageway": dropped_car_signs,
                           "mount": dict(Counter(it["mount"] for it in items if it["cat"] == "traffic_sign")),
                           "posts": len({it["post"] for it in items if it.get("mount") == "post"})},
         "dropped_weak_triangulation": dropped_weak,
         "objects": dict(Counter(it["cat"] for it in items)),
         "by_source": {c: dict(Counter(it["sources"] for it in items if it["cat"] == c)) for c in fu.CATS},
         "street_lights_wall_mounted": sum(it["mount"] == "wall" for it in items if it["cat"] == "street_light"),
         "moved_out_of_buildings": sum(it["moved_m"] > 0 for it in items),
         "moved_m_median": round(float(np.median([it["moved_m"] for it in items if it["moved_m"] > 0] or [0])), 2)}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return {"summary": s, "items": items}
