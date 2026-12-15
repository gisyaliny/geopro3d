"""Self-check for geopro3d.facilities. Run: python tests/test_facilities.py"""
import json
import tempfile
from pathlib import Path

from geopro3d.facilities import building_type, category_from_sign, facility_rows, load, load_states, query


def el(i, label, u0, path):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [4.8, 43.9, 20.0]},
            "properties": {"id": f"L/Lot/f0.0/{path}", "lot": "L", "facade": "L/f0.0", "label": label, "u0": u0, "u1": u0 + 1}}


ELEMENTS = {"features": [
    el(0, "shopfront", 6.0, "Ground/#3/ShopBay/#0/Shopfront/bottom/Glazing"),   # right shop listed first on purpose
    el(1, "signage", 6.0, "Ground/#3/ShopBay/#1/FasciaBoard"),
    el(2, "shopfront", 1.0, "Ground/#1/ShopBay/#0/Shopfront/bottom/Glazing"),
    el(3, "signage", 1.0, "Ground/#1/ShopBay/#1/FasciaBoard"),
    el(4, "entrance", 9.0, "Ground/#5/Door/DoorPanel"),
]}
STATE = {"id": "L/f0.0", "status": "consensus", "views": [
    {"photo": "p1", "crop": "c1.jpg", "accepted": True, "observation": {"shops": [{"sign_text": "CHEZ PAUL"}]}},
    {"photo": "p2", "crop": "c2.jpg", "accepted": True, "observation": {"shops": [{"sign_text": "Chez Paul."}]}}],
         "consensus": {"shops": [{"category": "bakery_food", "sign_text": "Chez Paul", "state": "open"},
                                 {"category": "cafe_bar", "sign_text": "", "state": "closed_shutter"}],
                       "entrances": [{"type": "shop", "step": "one_step"}, {"type": "shop", "step": "level"},
                                     {"type": "residential", "step": "several_steps"}]}}


def test_only_current_facades_are_loaded_after_rebuild():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        walls = root / "facades"
        walls.mkdir()
        (walls / "current.json").write_text(json.dumps(STATE), encoding="utf-8")
        (walls / "obsolete.json").write_text(json.dumps({"id": "old"}), encoding="utf-8")
        assert set(load_states(root)) == {STATE["id"], "old"}
        manifest = root / "run.json"
        manifest.write_text(json.dumps({"facade_ids": [STATE["id"]]}), encoding="utf-8")
        assert load_states(root) == {STATE["id"]: STATE}
        manifest.write_text(json.dumps({"facade_ids": []}), encoding="utf-8")
        assert load(root) == []


def test_left_to_right_matching_and_query():
    rows = facility_rows(ELEMENTS, {"L/f0.0": STATE}, "R X")
    shops = query(rows, kind="shop")
    assert [s["sign_text"] for s in sorted(shops, key=lambda r: r["u0"])] == ["Chez Paul", ""]
    assert [s["step"] for s in sorted(shops, key=lambda r: r["u0"])] == ["one_step", "level"]
    (door,) = query(rows, kind="entrance")
    assert door["entrance_type"] == "residential" and door["step"] == "several_steps"
    assert len(query(rows, kind="shop", category=("cafe_bar", "restaurant"))) == 1
    assert len(shops) == 2                       # glazing + sign of one bay are one shop
    assert all(r["source"] == "observed" and r["evidence"] == ["p1", "p2"] for r in rows)
    by_u = sorted(shops, key=lambda r: r["u0"])
    assert by_u[0]["sign_views"] == 2 and by_u[1]["sign_views"] == 0   # case/punctuation-insensitive match


def test_facade_without_photos_is_procedural():
    rows = facility_rows(ELEMENTS, {}, "R X")
    assert {r["source"] for r in rows} == {"procedural"}
    assert {r["category"] for r in query(rows, kind="shop")} == {"unknown"}


def test_category_from_sign():
    assert category_from_sign("PIZZA DEL NONNO") == "restaurant"
    assert category_from_sign("THÉÂTRE BRUNES") == "culture_leisure"
    assert category_from_sign("ité Immobilier") == "bank_insurance_estate"
    assert category_from_sign("CYBER CAFE E@SY WEB") == "cafe_bar"
    assert category_from_sign("OGUERIE QUINCAILLERIE BRICO DADO") == "other_retail"
    assert category_from_sign("Atelier Partage") is None          # ambiguous: left unknown
    assert category_from_sign("BARBARA") is None                  # whole words only, not "bar"
    assert category_from_sign("") is None


def test_building_type():
    # shops below registered flats -> mixed, not "retail"
    assert building_type("Résidentiel", None, 4, ["shopfront"], 4) == ("mixed", "official+photo")
    # unregistered building: photos decide; shops on a multi-storey building -> flats above
    assert building_type("Indifférencié", None, None, ["shop_and_door"], 4) == ("mixed", "photo")
    assert building_type("Indifférencié", None, None, ["shopfront"], 1) == ("commercial", "photo")
    assert building_type("Indifférencié", None, None, ["garage"], 1) == ("annex_garage", "photo")
    assert building_type("Indifférencié", None, None, ["door", "blank"], 3) == ("residential", "photo")
    # registered commercial without dwellings stays commercial unless a street door shows flats above
    assert building_type("Commercial et services", None, 0, ["shopfront"], 3) == ("commercial", "official+photo")
    assert building_type("Commercial et services", None, 0, ["shop_and_door"], 3) == ("mixed", "official+photo")
    # official special uses win; no photo -> official only
    assert building_type("Religieux", None, None, ["door"], 2) == ("public_religious", "official+photo")
    assert building_type("Résidentiel", None, 2, [], 3) == ("residential", "official")
    assert building_type("Indifférencié", None, None, ["not_visible"], 3) == ("unknown", "official")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
