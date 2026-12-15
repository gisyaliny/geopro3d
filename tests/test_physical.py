"""Self-check for the physical footprint constraint. Run: python tests/test_physical.py"""
from shapely.geometry import Polygon, box

from geopro3d.site import DEFAULT_RULES
from geopro3d.rules import MIN_WIDTH, Lot, RuleSet, sound_footprint


def test_square_is_unchanged():
    (p,) = sound_footprint(box(0, 0, 10, 8))
    assert abs(p.area - 80) < 1e-6 and len(p.exterior.coords) == 5


def test_spike_is_removed():
    # 10 x 8 block with a 0.2 m wide, 3 m long spike out of the top wall (out and back along itself)
    spiky = Polygon([(0, 0), (10, 0), (10, 8), (5.1, 8), (5.1, 11), (4.9, 11), (4.9, 8), (0, 8)])
    (p,) = sound_footprint(spiky)
    assert abs(p.area - 80) < 1e-6 and p.bounds == (0, 0, 10, 8)


def test_sliver_vanishes():
    assert sound_footprint(box(0, 0, 18.5, 0.25)) == []          # the Rue Thiers 25 cm "building"


def test_pinch_becomes_two_lots():
    # two rooms joined by a 0.5 m neck: both survive, the neck does not
    dumbbell = box(0, 0, 6, 6).union(box(6, 2.75, 8, 3.25)).union(box(8, 0, 14, 6))
    parts = sound_footprint(dumbbell)
    assert len(parts) == 2 and all(abs(q.area - 36) < 1e-6 for q in parts)


def test_wide_alley_keeps_l_shape():
    L = Polygon([(0, 0), (10, 0), (10, 2 * MIN_WIDTH), (2 * MIN_WIDTH, 2 * MIN_WIDTH), (2 * MIN_WIDTH, 10), (0, 10)])
    (p,) = sound_footprint(L)
    assert abs(p.area - L.area) < 1e-6


CLEAR_RULES = RuleSet("""
Lot    --> extrude(6) Mass
Mass   --> comp(f) { all: Facade | top: NIL | bottom: NIL }
Facade --> split(x) { { ~1.5: W }* }
W      --> case clearance() < 1 or depth() < 1: Wall
           else: Win
Win    --> label("window")
""")


def _windows(poly):
    return sum(l.attrs.get("label") == "window" for l in CLEAR_RULES.generate(Lot("t", poly)))


def test_square_corners_keep_their_windows():
    # 90° inner corner: the walls never face each other, every bay keeps its window
    L = Polygon([(0, 0), (12, 0), (12, 6), (6, 6), (6, 12), (0, 12)])
    n_bays = sum(round(len_ / 1.5) for len_ in (12, 6, 6, 6, 6, 12))
    assert _windows(L) == n_bays


def test_acute_inner_corner_has_no_colliding_windows():
    # a V-shaped bite (about 23°) into the front wall: near its tip the two sides are < 1 m apart
    V = Polygon([(0, 0), (4, 0), (6, 10), (8, 0), (14, 0), (14, 14), (0, 14)])
    leaves = CLEAR_RULES.generate(Lot("t", V))
    tips = [l for l in leaves if l.attrs.get("label") == "window" and 4 < l.vertices[:, 0].mean() < 8
            and 7.5 < l.vertices[:, 1].mean() < 10]                       # inside the V, near its tip
    assert not tips, "windows deep in the V would face the opposite wall within 1 m"
    assert _windows(V) > 0



def test_wedge_tip_has_no_windows():
    # a sharp convex wedge (about 17°): near its tip the building is < 1 m deep behind the wall
    wedge = Polygon([(0, 0), (20, 3), (0, 6)])
    leaves = CLEAR_RULES.generate(Lot("t", wedge))
    tip = [l for l in leaves if l.attrs.get("label") == "window" and l.vertices[:, 0].mean() > 17]   # last 3 m: < 0.9 m deep
    assert not tip and _windows(wedge) > 0


def test_mitre_does_not_regrow_spikes():
    # a 2 m deep, 0.3 m wide notch + a sharp 10° corner must not come back as zero-width spikes
    sharp = Polygon([(0, 0), (30, 0), (0, 5.3), (0, 3), (-0.3, 3), (-0.3, 1), (0, 1)])
    for q in sound_footprint(sharp):
        c = list(q.exterior.coords)[:-1]
        for i in range(len(c)):
            (ax, ay), (bx, by), (dx, dy) = c[i - 1], c[i], c[(i + 1) % len(c)]
            ux, uy, vx, vy = bx - ax, by - ay, dx - bx, dy - by
            cos = (ux * vx + uy * vy) / ((ux * ux + uy * uy) ** .5 * (vx * vx + vy * vy) ** .5)
            assert cos > -0.99, f"spike at {c[i]}"



def test_sloping_street_and_storey_height():
    # 24 x 10 m shop building, 14 m high, listed as 1 storey; the street rises 3 m along its front.
    # Openings must stand on the street (none below it, doors not floating), and the building gets
    # upper floors with windows because a storey is at most max_storey (4.5 m) high.
    import numpy as np
    rules = RuleSet.load(DEFAULT_RULES)
    street = lambda xy: np.where(xy[:, 1] < 0, 0.125 * xy[:, 0], 0.0)      # y < 0 is the street side
    lot = Lot("slope", box(0, 0, 24, 10), 0.0, {"eave": 14.0, "floors": 1, "usage": "Commercial et services",
                                                 "n_shops": 3}, ground=street)
    leaves = rules.generate(lot)
    front = [l for l in leaves if l.vertices[:, 1].max() < 0.5 and l.attrs.get("label")]   # on the street wall
    assert front, "no labelled elements on the street wall"
    for l in front:
        x, z0 = l.vertices[:, 0], l.vertices[:, 2].min()
        if l.attrs["label"] in ("entrance", "shopfront", "window"):
            assert z0 >= 0.125 * x.max() - 0.2, (l.attrs["label"], x.mean(), z0)          # not buried
        if l.attrs["label"] == "entrance":
            assert z0 <= 0.125 * x.min() + 0.5, (x.mean(), z0)                            # not floating
    assert any(l.attrs["label"] == "window" and l.vertices[:, 2].min() > 3 + 4.5 for l in front), "blank upper floors"


def test_reading_the_model_back_on_a_slope_counts_upper_windows_only():
    # residential front on a street rising 3 m: the socle lifts ground-floor windows above gh; reading the
    # model back must still report the rule's 3 upper window columns (it used to count the ground row too)
    import numpy as np
    from geopro3d.harness import describe_model
    rules = RuleSet.load(DEFAULT_RULES)
    street = lambda xy: np.where(xy[:, 1] < 0, 0.2 * xy[:, 0], 0.0)
    lot = Lot("slope2", box(0, 0, 16, 10), 0.0, {"eave": 14.0, "floors": 4, "usage": "Résidentiel"}, ground=street)
    fid = next(l.attrs["facade"] for l in rules.generate(lot) if l.attrs.get("label") and l.vertices[:, 1].max() < 0.5)
    lot.facade_attrs[fid] = {"n_bays": 3, "bay_w": 5.0, "ground_type": "door", "n_doors": 1, "n_shops": 0}
    leaves = rules.generate(lot)
    lifted = [l for l in leaves if l.attrs.get("facade") == fid and l.attrs.get("level") == "ground"
              and l.attrs.get("label") == "window"]
    assert lifted, "test needs ground-floor windows"
    assert describe_model(leaves, fid)["bays"] == 3, describe_model(leaves, fid)


def test_reading_the_model_back_reports_the_floors_actually_built():
    # 5 storeys requested on an 11 m wall: storeys are at least min_storey (2.5 m) high, so fewer are built,
    # and the read-back (used to ask the photos about the model) must say what was built, not what was asked
    from geopro3d.harness import describe_model
    rules = RuleSet.load(DEFAULT_RULES)
    lot = Lot("low", box(0, 0, 12, 10), 0.0, {"eave": 11.0, "floors": 3, "usage": "Résidentiel"})
    fid = next(l.attrs["facade"] for l in rules.generate(lot) if l.attrs.get("label") and l.vertices[:, 1].max() < 0.5)
    lot.facade_attrs[fid] = {"floors": 5}
    leaves = rules.generate(lot)
    rows = {round(float(l.vertices[:, 2].mean())) for l in leaves
            if l.attrs.get("facade") == fid and l.attrs.get("label") == "window" and l.attrs.get("level") != "ground"}
    got = describe_model(leaves, fid)["floors"]
    assert got == 1 + len(rows) and got < 5, (got, rows)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
