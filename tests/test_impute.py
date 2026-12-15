"""Facade imputation: a facade without photos takes its style from the nearest OTHER building."""
import numpy as np

from geopro3d.harness import impute, impute_check
from geopro3d.photos import Facade
from geopro3d.rules import Lot


def _f(fid, x):
    return Facade(fid, fid.rsplit("/", 1)[0], np.array([x, 0.0]), np.array([x + 8.0, 0.0]), 0.0, 12.0, 4, "R")


def _obs(fid, gt, sh):
    return {"id": fid, "lot": fid.rsplit("/", 1)[0], "status": "consensus", "length_m": 8.0,
            "consensus": {"ground_floor": gt, "shutters": sh, "wall_material": "stone"},
            "procedural": {"ground_floor": "door", "shutters": "mixed"},
            "attrs": {"ground_type": gt, "n_shops": 2, "n_doors": 0, "shutters": sh, "mat": "wall_stone",
                      "floors": 5, "n_bays": 3}}


def test_impute_uses_other_building_and_keeps_floors():
    facades = [_f("A/p0/f0.1", 0), _f("A/p0/f0.2", 9), _f("B/p0/f0.1", 30), _f("C/p0/f0.1", 200)]
    states = [_obs("A/p0/f0.1", "shopfront", "open"),
              {"id": "A/p0/f0.2", "lot": "A/p0", "status": "procedural", "length_m": 16.0},  # sibling of A/f0.1
              _obs("B/p0/f0.1", "door", "closed"),
              {"id": "C/p0/f0.1", "lot": "C/p0", "status": "procedural", "length_m": 8.0}]    # nobody within 60 m
    lots = {i: Lot(i, None) for i in ("A/p0", "B/p0", "C/p0")}
    assert impute(states, facades, lots) == 1
    s = states[1]
    assert s["imputed_from"] == "B/p0/f0.1"            # not its own building's other wall, though closer
    assert s["attrs"]["ground_type"] == "door" and s["attrs"]["n_doors"] == 1 and s["attrs"]["shutters"] == "closed"
    assert "floors" not in s["attrs"] and "n_bays" not in s["attrs"]
    assert lots["A/p0"].facade_attrs["A/p0/f0.2"]["source"] == "imputed"
    assert "imputed_from" not in states[3] and not lots["C/p0"].facade_attrs
    mid = {f.id: (f.p + f.q) / 2 for f in facades}
    chk = impute_check(states, mid)
    assert chk["ground_floor"]["n"] == 2 and chk["ground_floor"]["neighbour"] == 0.0 and chk["ground_floor"]["rules"] == 0.5


if __name__ == "__main__":
    test_impute_uses_other_building_and_keeps_floors()
    print("ok")
