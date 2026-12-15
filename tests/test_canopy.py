"""Canopy: CHM from class-5 returns and tree delineation on a synthetic scene."""
import numpy as np
from rasterio.transform import from_origin

from geopro3d import canopy


def scene():
    """Two trees 12 m apart (15 m and 8 m tall) on flat ground at z=10, plus a roof with a stray class-5 return."""
    rng = np.random.default_rng(0)
    pts = []
    for cx, cy, h, r in ((10.0, 20.0, 15.0, 4.0), (22.0, 20.0, 8.0, 2.5)):
        a, d = rng.uniform(0, 2 * np.pi, 4000), r * np.sqrt(rng.uniform(0, 1, 4000))
        z = 10 + h - (h * 0.4) * (d / r) ** 2                       # dome crown
        pts.append(np.c_[cx + d * np.cos(a), cy + d * np.sin(a), z, np.full(4000, 5)])
    pts.append([[35.0, 20.0, 22.0, 5]])                              # on the roof
    p = np.concatenate(pts)
    tr = from_origin(0, 40, 0.5, 0.5)
    dtm = np.full((80, 100), 10.0)
    roof = np.zeros_like(dtm, bool)
    roof[30:50, 64:80] = True                                        # x 32..40, y 15..25
    return p, tr, dtm, roof


def test_two_trees_found_and_roof_return_ignored():
    p, tr, dtm, roof = scene()
    h = canopy.chm(p[:, 0], p[:, 1], p[:, 2], p[:, 3].astype(int), dtm, tr)
    assert abs(h.max() - 15.0) < 0.2
    trees, lab = canopy.trees(h, tr, exclude=roof, points=(p[:, 0], p[:, 1], p[:, 2] - 10))
    assert len(trees) == 2, trees
    big, small = sorted(trees, key=lambda t: -t["height"])
    assert np.hypot(big["x"] - 10, big["y"] - 20) < 1.0 and abs(big["height"] - 15) < 0.5
    assert np.hypot(small["x"] - 22, small["y"] - 20) < 1.0 and abs(small["height"] - 8) < 0.5
    assert 3.0 < big["crown_radius"] < 5.0 and big["crown_base"] < big["height"]
    assert lab.max() == 2


def test_tree_mesh_spans_ground_to_top():
    t = {"x": 5.0, "y": 6.0, "height": 12.0, "crown_base": 4.0, "crown_radius": 3.0}
    (tv, _), (cv, _) = canopy.tree_mesh(t, ground_z=100.0)
    assert abs(tv[:, 2].min() - 100.0) < 1e-6
    assert abs(cv[:, 2].max() - 112.0) < 0.05 and abs(cv[:, 2].min() - 104.0) < 0.05


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
