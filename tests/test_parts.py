"""Self-checks for LiDAR roof-part splitting. Run: python tests/test_parts.py"""
import numpy as np
from shapely.geometry import Polygon, box

from geopro3d.parts import fit_roofs, split_lot
from geopro3d.rules import Lot

rng = np.random.default_rng(0)


def scan(poly_fn, n=4000):
    xy = rng.uniform([0, 0], [20, 10], (n, 2))
    return xy[poly_fn(xy)]


def test_two_levels_and_courtyard():
    lot = Lot("b", Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]), base_z=10.0,
              attrs={"eave": 12.0, "rise": 1.0, "floors": 4})
    court = box(12, 3, 16, 7)
    xy = scan(lambda p: ~((p[:, 0] > 12) & (p[:, 0] < 16) & (p[:, 1] > 3) & (p[:, 1] < 7)))
    z = np.where(xy[:, 0] < 10, 20.0, 14.0) + rng.normal(0, 0.05, len(xy))
    ground = rng.uniform([12, 3], [16, 7], (200, 2))
    parts = split_lot(lot, np.c_[xy, z], ground)
    assert len(parts) == 2, [p.id for p in parts]
    hi, lo = sorted(parts, key=lambda p: -p.attrs["eave"])
    assert abs(hi.attrs["eave"] - 10) < 0.3 and abs(lo.attrs["eave"] - 4) < 0.3
    assert abs(hi.polygon.area - 100) < 6 and abs(lo.polygon.area - (100 - 16)) < 6
    assert lo.polygon.intersection(court).area < 3          # courtyard left open
    assert hi.polygon.intersection(lo.polygon).area < 1e-6   # exact partition, no overlap
    assert lo.attrs["floors"] < hi.attrs["floors"] and all(p.attrs["parent"] == "b" for p in parts)


def test_pitched_roof_stays_one_part():
    lot = Lot("g", Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]), base_z=0.0, attrs={"eave": 9.0})
    xy = scan(lambda p: np.ones(len(p), bool))
    z = 9 + 0.6 * (5 - np.abs(xy[:, 1] - 5))                # 31-degree gable, ridge 3 m above eaves
    parts = split_lot(lot, np.c_[xy, z], np.zeros((0, 2)))
    assert len(parts) == 1 and parts[0].polygon.equals(lot.polygon)
    # known bias: heights come from returns >= 0.5 m inside the outline, so the eave reads
    # high by about slope x 0.5 m (0.3 m here; ~0.15 m on Avignon's 17-degree roofs)
    assert 0 < parts[0].attrs["eave"] - 9 < 0.5 and abs(parts[0].attrs["rise"] - 3) < 0.5


def test_fit_recovers_terrace_gable():
    # street and back walls are eaves, ends are party walls: ridge along x, 25 degrees, capped at 2 m
    lot = Lot("f", Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]), base_z=5.0, attrs={"eave": 3.0, "floors": 1},
              edge_tags=["street", "party", "side", "party"])
    xy = scan(lambda p: np.ones(len(p), bool))
    z = 5 + 8 + np.minimum(np.tan(np.radians(25)) * np.minimum(xy[:, 1], 10 - xy[:, 1]), 2.0) + rng.normal(0, 0.05, len(xy))
    fit_roofs([lot], np.c_[xy, z])
    a = lot.attrs
    assert a["pitch"] == 25 and a["rise"] == 2.0 and abs(a["eave"] - 8) < 0.1, a
    assert a["floors"] == 3 and a["roof_fit_mae"] < 0.1


def test_too_few_points_unchanged():
    lot = Lot("e", box(0, 0, 5, 5), attrs={"eave": 6.0})
    assert split_lot(lot, np.zeros((3, 3)), np.zeros((0, 2))) == [lot]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
