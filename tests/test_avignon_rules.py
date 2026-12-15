"""Self-checks for observation-driven details in geopro3d/gpr/avignon.gpr. Run: python tests/test_avignon_rules.py"""

import numpy as np
from shapely.geometry import Polygon

from geopro3d.site import DEFAULT_RULES
from geopro3d.rules import Lot, RuleSet

RULES = RuleSet.load(DEFAULT_RULES)
SHOP = {"eave": 12.0, "usage": "Commercial et services"}
POLY = Polygon([(0, 0), (12, 0), (12, 8), (0, 8)])
TAGS = ["street", "party", "side", "party"]


def leaves_for(fa):
    lot = Lot("s", POLY, attrs=SHOP, edge_tags=TAGS)
    fid = {l.attrs.get("facade") for l in RULES.generate(lot)} - {None}
    street = sorted(fid)[0]
    return RULES.generate(Lot("s", POLY, attrs=SHOP, edge_tags=TAGS, facade_attrs={street: fa})), street


def test_observed_awning_and_wall_material():
    on, fid = leaves_for({"ground_type": "shopfront", "n_shops": 2, "awning": True, "mat": "wall"})
    aw = [l for l in on if l.attrs.get("label") == "awning"]
    assert len(aw) == 2, len(aw)                                   # one per shop bay
    for l in aw:                                                   # projects 1.1 m from the wall, above 2.9 m
        assert l.attrs["mat"] == "fabric" and np.ptp(l.vertices[:, 2]) <= 0.81
        assert l.vertices[:, 2].min() >= 2.9
    walls = {l.attrs["mat"] for l in on if l.attrs.get("facade") == fid and l.attrs.get("label") is None
             and l.attrs["mat"].startswith("wall")}
    assert walls == {"wall"}, walls
    off, _ = leaves_for({"ground_type": "shopfront", "n_shops": 2, "awning": False, "mat": "wall_stone"})
    assert not [l for l in off if l.attrs.get("label") == "awning"]
    assert "wall_stone" in {l.attrs["mat"] for l in off if l.attrs.get("facade") == fid}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
