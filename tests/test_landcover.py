"""Land cover rules on a synthetic block: a car street, a pedestrian street, a closed courtyard, grass."""
import numpy as np

from geopro3d import landcover as lc


def scene():
    """100 x 100 cells at 0.5 m. Car street along row 20, pedestrian street along column 80 (rows 40..99),
    a building block rows 30..99 x cols 0..69 with an enclosed courtyard rows 50..79 x cols 20..49."""
    n, res = 100, 0.5
    building = np.zeros((n, n), bool)
    building[30:, :70] = True
    building[50:80, 20:50] = False                     # courtyard, no passage to the street
    building[:12, :] = True                            # facades across the car street (street 9 m wide)
    road_id = np.zeros((n, n), np.int32)
    road_id[20, :] = 1                                 # road 0: open to cars, 4 m carriageway
    road_id[40:, 80] = 2                               # road 1: closed to cars
    ndvi = np.full((n, n), -0.3, np.float32)
    ndvi[60:70, 25:35] = 0.3                           # lawn in the courtyard
    canopy = np.zeros((n, n), np.float32)
    canopy[40:46, 90:96] = 10.0                        # street tree on the pedestrian street
    z = np.zeros((n, n), bool)
    args = dict(building=building, water=z, ndvi=ndvi, canopy=canopy, road_id=road_id,
                road_open=np.array([True, False]), road_width=np.array([4.0, np.nan]), green_poly=z,
                pedestrian_poly=z, parking_poly=z, res=res)
    return args


def test_classes():
    a = scene()
    cls = lc.classify(**a, ndvi_min=0.0)
    C = lc.CODE
    assert cls[20, 50] == C["roadway"] and cls[19, 50] == C["roadway"]            # within 2 m of the centreline
    assert cls[25, 50] == C["sidewalk"]                                            # 2.5 m off, beyond the carriageway
    assert cls[60, 85] == C["pedestrian"]                                          # pedestrian street
    assert cls[43, 93] == C["pedestrian"]                                          # under the tree: ground class kept
    assert cls[55, 40] == C["courtyard"]                                           # enclosed yard
    assert cls[65, 30] == C["green"]                                               # lawn by NDVI
    assert cls[90, 10] == C["building"]
    assert set(np.unique(cls)) <= set(lc.CLASSES)


def test_ndvi_threshold_calibrates_between_paving_and_crowns():
    ndvi = np.r_[np.full(500, -0.3), np.full(500, 0.2)].reshape(10, 100).astype(np.float32)
    canopy = np.r_[np.zeros(500), np.full(500, 12.0)].reshape(10, 100).astype(np.float32)
    t = lc.ndvi_threshold(ndvi, canopy, np.ones((10, 100), bool))
    assert abs(t - (-0.05)) < 1e-6


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_kerbs_follow_carriageway_edge_only():
    from rasterio.transform import from_origin
    a = scene()
    cls = lc.classify(**a, ndvi_min=0.0)
    T = from_origin(0, 50, 0.5, 0.5)                   # x = col * 0.5, y = 50 - row * 0.5
    lines = lc.kerb_lines(cls, T)
    assert lines, "no kerb found"
    allp = np.concatenate(lines)
    # the 4 m carriageway on row 20 (y = 39.75) has its edges ~2 m either side; the north side faces the
    # sidewalk band rows 12..17, the south side the sidewalk rows 23..29
    assert np.all(np.abs(np.abs(allp[:, 1] - 39.75) - 2.0) < 0.6)
    V, F = lc.kerb_mesh(lines, lambda p: np.zeros(len(p)))
    assert len(F) and F.max() < len(V) and V[:, 2].max() < 0.2
    # sidewalk side is to the left: the cap (profile x > 0) lies farther from the road centre than the gutter
    L = lines[0]
    t = L[1] - L[0]
    n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
    assert abs((L[0] + n * 0.1)[1] - 39.75) > abs((L[0] - n * 0.1)[1] - 39.75)


def test_reference_masks_hidden_ground_parking_structures():
    a = scene()
    C = lc.CODE
    n = a["building"].shape[0]
    lawn = np.zeros((n, n), bool)
    lawn[60:70, 25:35] = True                          # visible lawn in the courtyard (reference product)
    bare = np.zeros((n, n), bool)
    bare[72:78, 40:48] = True                          # gravel patch in the courtyard
    canopy = a["canopy"].copy()
    canopy[52:56, 40:44] = 9.0                         # tree over the paved part of the courtyard
    parking = np.zeros((n, n), bool)
    parking[14:18, 0:10] = True
    a.update(canopy=canopy, parking_poly=parking)
    cls = lc.classify(**a, lawn=lawn, bare=bare)
    assert cls[65, 30] == C["green"] and cls[75, 44] == C["bare"]
    assert cls[54, 42] == C["courtyard"]              # paved yard under a tree stays paved (nearest visible ground)
    assert cls[16, 5] == C["parking"] and cls[20, 50] == C["roadway"]
    # structures: a 4 x 4 m roofed block 5 m from any footprint, and an eave strip 0.5 m from a wall
    b = np.zeros((n, n), bool)
    b[:, :20] = True
    roof = np.zeros((n, n), int)
    roof[40:48, 40:48] = 3
    roof[:, 20] = 2
    h = np.where(roof > 0, 5.0, 0.0)
    s = lc.structures(b, roof, h, 0.5)
    assert s[44, 44] and not s[50, 20]


def test_structure_mesh_prism():
    from shapely.geometry import Polygon
    sq = Polygon([(0, 0), (4, 0), (4, 2), (0, 2)], [[(1, 0.5), (2, 0.5), (2, 1.5), (1, 1.5)]])
    V, F = lc.structure_mesh([sq], [5.0], lambda xy: np.full(len(xy), 10.0))
    assert V[:, 2].max() == 15.0 and np.isclose(V[:, 2].min(), 9.7)
    tops = F[(V[F][:, :, 2] == 15.0).all(1)]
    u, w = V[tops[:, 1], :2] - V[tops[:, 0], :2], V[tops[:, 2], :2] - V[tops[:, 0], :2]
    area = 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]).sum()
    assert np.isclose(area, 8.0 - 1.0)                  # roof keeps the hole
    assert len(F) == len(tops) + 2 * 8                  # 8 wall segments (outer + hole), 2 triangles each


def test_clean_green_hysteresis_and_mmu():
    """A shaded lawn edge joins its lawn; an isolated noisy cell on paving and a 1-cell hole do not survive."""
    nd = np.full((40, 40), -0.3)
    nd[5:25, 5:25] = 0.2                                   # lawn
    nd[5:25, 25:28] = -0.08                                # shaded edge: below t, inside the hysteresis band
    nd[15, 15] = -0.3                                      # one paved cell inside the lawn
    nd[35, 35] = 0.2                                       # speckle on paving
    g = lc.clean_green(nd, -0.04, np.ones_like(nd, bool), res=0.5)
    assert g[5:25, 5:28].all() and not g[35, 35] and not g[30:, :].any()
