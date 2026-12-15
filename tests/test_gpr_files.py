"""Shipped rule files and the docs/gpr.md example: they parse and build the documented elements."""
import re
from pathlib import Path

import pytest
from shapely.geometry import box

from geopro3d import Lot, RuleSet
from geopro3d.site import GPR

DOC = Path(__file__).resolve().parents[1] / "docs" / "gpr.md"


def _labels(rules, **attrs):
    lot = Lot("b1", box(0, 0, 14, 9), attrs={"eave": 11, "rise": 1.5, "floors": 3, **attrs})
    lot.edge_tags = ["street", "side", "side", "side"]
    return {lf.attrs.get("label") for lf in rules.generate(lot)} - {None}


@pytest.mark.parametrize("name", ["avignon.gpr", "us_campus.gpr"])
def test_shipped_rules(name):
    labels = _labels(RuleSet.load(GPR / name), usage="Commercial et services")
    assert {"roof", "window", "shopfront"} <= labels


def test_us_campus_has_no_shutters():
    assert "shutter" not in _labels(RuleSet.load(GPR / "us_campus.gpr"))


@pytest.mark.skipif(not DOC.exists(), reason="docs/ not in this checkout")
def test_doc_example():
    text = re.search(r"## A minimal rule file\s+```\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S)[1]
    assert _labels(RuleSet(text)) == {"entrance", "roof", "window"}
