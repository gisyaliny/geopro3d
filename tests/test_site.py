"""geopro3d.site and geopro3d.layers end to end on a synthetic site: no national data. Run: python tests/test_site.py"""
import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geopro3d import layers
from geopro3d.site import Site, build

CRS = "EPSG:32617"


def _site(tmp: Path) -> Site:
    data = tmp / "data"
    data.mkdir()

    def fc(features):
        return json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": CRS}},
                           "features": features})

    def poly(x0, y0, w, d, **p):
        ring = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + d], [x0, y0 + d], [x0, y0]]
        return {"type": "Feature", "properties": p, "geometry": {"type": "Polygon", "coordinates": [ring]}}
    (data / "buildings.json").write_text(fc([poly(500010, 4400010, 12, 10, id="a", h=9.0),
                                             poly(500022, 4400010, 10, 10, id="b", h=12.0)]))
    (data / "roads.json").write_text(fc([{"type": "Feature", "properties": {},
                                          "geometry": {"type": "LineString",
                                                       "coordinates": [[500000, 4400004], [500045, 4400004]]}}]))
    with rasterio.open(data / "terrain.tif", "w", driver="GTiff", height=80, width=100, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(500000, 4400040, 0.5, 0.5), nodata=-9999) as w:
        w.write(np.full((80, 100), 250.0, "float32"), 1)
    return Site(data=data, out=tmp / "out", crs=CRS, name="synthetic",
                attrs_fn=lambda p: {"eave": p["h"], "rise": 1.5, "floors": round(p["h"] / 3), "usage": "Résidentiel"})


def test_build_synthetic_site():
    with tempfile.TemporaryDirectory() as d:
        run = build(_site(Path(d)), use_lidar=False)
        out = Path(d) / "out"
        assert (out / "synthetic.glb").stat().st_size > 1000 and (out / "elements.geojson").exists()
        assert run["footprints"] == 2 and run["lots"] == 2 and not run["lots_failed"]
        assert run["elements"].get("window", 0) > 0 and run["glb_origin"][2] == 250.0   # walls stand on the DTM
        assert json.loads((out / "run.json").read_text(encoding="utf-8"))["rules"] == "avignon.gpr"


def _lidar():
    """One 10 m dome-shaped crown (class 5) in the open, and roof returns (class 6) over building a."""
    g = np.mgrid[-3:3:0.25, -3:3:0.25].reshape(2, -1)
    r = np.hypot(*g)
    g, r = g[:, r < 3], r[r < 3]
    tx, ty, tz = g[0] + 500042, g[1] + 4400030, 250 + 10 - r ** 2 / 3
    rx, ry = np.mgrid[500011:500021:0.5, 4400011:4400019:0.5].reshape(2, -1)
    x, y = np.r_[tx, rx], np.r_[ty, ry]
    return x, y, np.r_[tz, np.full(rx.size, 259.0)], np.r_[np.full(tx.size, 5), np.full(rx.size, 6)], (0, 0)


def test_canopy_layer_synthetic_site():
    with tempfile.TemporaryDirectory() as d:
        st = _site(Path(d))
        st.lidar = _lidar
        r = layers.canopy(st)
        assert len(r["trees"]) == 1 and abs(r["trees"][0]["height"] - 10) < 0.5
        assert r["trees"][0]["ground_z"] == 250.0
        t = json.loads((st.out / "canopy" / "trees.geojson").read_text(encoding="utf-8"))["features"]
        assert t[0]["properties"]["source"] == "lidar_class5" and (st.out / "canopy" / "trees.glb").exists()


def test_voxcity_export_synthetic_site():
    try:
        import voxcity  # noqa: F401
    except ImportError:                                  # optional dependency
        return
    from geopro3d.voxel import to_voxcity
    with tempfile.TemporaryDirectory() as d:
        st = _site(Path(d))
        st.lidar = _lidar
        layers.canopy(st)
        build(st, use_lidar=False)
        vc = to_voxcity(st, res=1.0)
        v, ids, h = vc.voxels.classes, vc.buildings.ids, vc.buildings.heights
        assert v.shape[:2] == (40, 50) and set(np.unique(ids)) == {0, 1, 2}
        top_b = h[ids == 2].max()                         # building b: 12 m eave + roof rise, on flat ground
        assert 12.0 <= top_b <= 14.5 and h[ids == 1].max() < top_b
        # south-up: the tree at y = 4400030 sits in row 30; trunk below the crown base stays empty
        col = v[30, 42]
        k = np.nonzero(col == -2)[0]
        assert len(k) and k.min() >= 2 and 9 <= k.max() <= 11
        assert (vc.land_cover.classes[ids > 0] == 13).all()


if __name__ == "__main__":
    test_build_synthetic_site()
    test_canopy_layer_synthetic_site()
    test_voxcity_export_synthetic_site()
    print("ok")
