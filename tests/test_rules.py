"""Self-checks for the GPR interpreter. Run: python tests/test_rules.py"""
import numpy as np
from shapely.geometry import Polygon, box

from geopro3d.rules import Lot, RuleError, RuleSet

LOT = Lot("b1", Polygon([(0, 0), (10, 0), (10, 6), (0, 6)]),  # edge 0 = 10 m street side
           base_z=20.0, edge_tags=["street", "party", "side", "side"])


def areas(leaves, label):
    out = []
    for l in leaves:
        if l.attrs.get("label") == label:
            t = l.vertices[l.faces]
            out.append(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
    return out


def test_facade_grid():
    rs = RuleSet("""
        attr eave = 9
        Lot    --> extrude(eave) comp(f) { street: Facade | side: Facade | party: NIL | top: NIL | bottom: NIL }
        Facade --> split(y) { { ~3: Floor }* }
        Floor  --> split(x) { { ~2.5: Bay }* }
        Bay    --> label("bay")
    """)
    leaves = rs.generate(LOT)
    bays = areas(leaves, "bay")
    # edges 10 street, 6 party (dropped), 10 side, 6 side: 4+4+round(2.4)=2 bays per floor, 3 floors
    assert len(bays) == 3 * (4 + 4 + 2), len(bays)
    assert abs(sum(bays) - 9 * (10 + 10 + 6)) < 1e-6
    z = np.concatenate([l.vertices[:, 2] for l in leaves])
    assert z.min() == 20.0 and abs(z.max() - 29.0) < 1e-9
    # facade-local frame and ids are attached to every element
    assert all(l.attrs["facade"].startswith("b1/f0.") for l in leaves)


def test_split_sizes_and_case():
    rs = RuleSet("""
        Lot --> extrude(3) comp(f) { street: F | all: NIL }
        F   --> split(x) { 2: A | '0.2: B | ~1: C | ~3: D }
        A --> label("a")
        B --> case scope.sx > 1.9 and face == "street": label("b") else: NIL
        C --> label("c")
        D --> label("d")
    """)
    leaves = rs.generate(LOT)
    widths = {k: sum(areas(leaves, k)) / 3 for k in "abcd"}
    # 10 m: A=2, B=0.2*10=2, floats share 6 m in 1:3
    assert np.allclose([widths[k] for k in "abcd"], [2, 2, 1.5, 4.5]), widths


def test_absolute_overflow_is_cut():
    rs = RuleSet("""
        Lot --> extrude(3) comp(f) { street: F | all: NIL }
        F   --> split(x) { 6: A | 6: B }
        A --> label("a")
        B --> label("b")
    """)
    leaves = rs.generate(LOT)
    assert np.isclose(sum(areas(leaves, "b")), 4 * 3)


def test_determinism_and_isolation():
    src = """
        attr c = pick("r", "g", "b", "y", "k", "w")
        Lot --> extrude(3) comp(f) { all: F }
        F   --> split(x) { { ~1: T }* }
        T   --> set(v, rand()) label(c)
    """
    a = [l.attrs["v"] for l in RuleSet(src).generate(LOT)]
    b = [l.attrs["v"] for l in RuleSet(src).generate(LOT)]
    assert a == b and len(set(a)) > 10          # reproducible, yet varied per shape
    other = Lot("b2", LOT.polygon, edge_tags=LOT.edge_tags)
    assert [l.attrs["v"] for l in RuleSet(src).generate(other)] != a


def test_overrides_and_roof():
    rs = RuleSet("""
        attr eave = 5
        attr pitch = 30
        Lot  --> extrude(eave) comp(f) { top: roofHip(pitch, 1.0) label("roof") | all: NIL }
    """)
    leaves = rs.generate(Lot("b", box(0, 0, 10, 6), attrs={"eave": 7.0}))
    roof = [l for l in leaves if l.attrs.get("label") == "roof"][0]
    assert np.isclose(roof.vertices[:, 2].min(), 7.0) and np.isclose(roof.vertices[:, 2].max(), 8.0)
    # roof covers the footprint once (a flat-capped hip roof's plan area equals the lot area)
    t = roof.vertices[roof.faces][:, :, :2]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    plan = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()
    assert abs(plan - 60) < 0.5, plan


def test_terrace_gable_roof():
    # street and back walls are eaves, both 6 m ends are party walls -> one ridge along x at y=3
    lot = Lot("t", Polygon([(0, 0), (10, 0), (10, 6), (0, 6)]), edge_tags=["street", "party", "side", "party"])
    rs = RuleSet("""Lot --> extrude(6) comp(f) { top: roofHip(30, 9) | all: NIL }""")
    leaves = rs.generate(lot)
    roof = [l for l in leaves if l.path[-1] == "top"][0]
    gables = [l for l in leaves if l.path[-1] == "gable"]
    ridge = 6 + 3 * np.tan(np.radians(30))
    assert np.isclose(roof.vertices[:, 2].max(), ridge, atol=1e-6)
    top = roof.vertices[np.isclose(roof.vertices[:, 2], ridge)]
    assert np.allclose(top[:, 1], 3.0) and top[:, 0].min() < 0.1 and top[:, 0].max() > 9.9   # straight full-length ridge
    g = gables[0]
    t = g.vertices[g.faces]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    assert np.isclose(area, 2 * 0.5 * 6 * (ridge - 6), rtol=1e-3), area   # two triangular gables


def test_guards():
    for src in ["Lot --> A\nA --> A", "Lot --> split(q) { 1: A }", "Lot --> wobble(1)", "Lot --> extrude("]:
        try:
            RuleSet(src).generate(LOT)
        except RuleError:
            continue
        raise AssertionError(f"no RuleError for {src!r}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
