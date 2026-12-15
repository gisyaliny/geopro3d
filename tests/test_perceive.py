"""Self-checks for VLM observation checks and consensus (no VLM needed). Run: python tests/test_perceive.py"""
from geopro3d.perceive import CORRECTION_FIELDS, check, consensus, vote, verify_prompt

OBS = dict(target_visible=True, roofline_visible=True, floors=4, bays=3, ground_floor="door", shopfronts=0, doors=1,
           shutters="open", shutter_color="green", wall_color="cream", wall_material="render", balconies=0,
           awning=False, confidence=0.9)


def test_partial_view_is_not_a_floor_mismatch():
    # street-level photo cut off at the second floor: not evidence of the wrong building
    assert check({**OBS, "roofline_visible": False, "floors": 2}, 10, 4) == ["floors_partial"]
    assert check({**OBS, "floors": 2}, 10, 4) == ["reject:floors_mismatch"]
    assert check({**OBS, "target_visible": False}, 10, 4) == ["reject:not_visible"]


def test_consensus_floors_only_from_full_height_views():
    partial = {**OBS, "roofline_visible": False, "floors": 2}
    c, _ = consensus([partial, OBS])
    assert c["floors"] == 4
    c, _ = consensus([partial])
    assert c["floors"] is None                      # caller falls back to the LiDAR count


MODEL = dict(floors=4, bays=2, ground_floor="door", shopfronts=0, doors=1, shutters="mixed")


def answer(**over):
    a = {k: {"verdict": "agree", "photo_value": None} for k in CORRECTION_FIELDS}
    for k, (verdict, value) in over.items():
        a[k] = {"verdict": verdict, "photo_value": value}
    return a


def test_vote_needs_a_consistent_majority_of_seeing_views():
    shop = ("disagree", "shopfront")
    assert vote([answer(ground_floor=shop), answer(ground_floor=shop), answer()], MODEL) == {"ground_floor": "shopfront"}
    assert vote([answer(ground_floor=shop), answer(), answer()], MODEL) == {}             # outvoted
    assert vote([answer(ground_floor=shop), answer(ground_floor=("disagree", "garage"))], MODEL) == {}   # no agreement
    blind = ("cannot_see", None)
    only_one_sees = [answer(shutters=("disagree", "open")), answer(shutters=blind), answer(shutters=blind)]
    assert vote(only_one_sees, MODEL) == {"shutters": "open"}                           # only the view that sees counts
    assert vote([answer(doors=("disagree", 1))], MODEL) == {}                             # "disagree" with the same value


def test_verify_prompt_states_every_claim():
    p = verify_prompt(MODEL)
    assert all(f"- {k}:" in p for k in CORRECTION_FIELDS)


def test_facility_lists_follow_the_majority_count():
    from geopro3d.perceive import list_consensus
    a = [{"category": "bakery_food", "sign_text": "Chez Paul", "state": "open"}]
    b = [{"category": "cafe_bar", "sign_text": "", "state": "open"}, {"category": "unknown", "sign_text": "", "state": "open"}]
    c = [{"category": "restaurant", "sign_text": "U Sushi", "state": "open"}]
    assert list_consensus([b, a, c]) == a          # median count 1: first (best) view with one shop
    assert list_consensus([[], []]) == []
    with_old = dict(OBS); with_old.pop("entrances", None); with_old.pop("shops", None)
    out, _ = consensus([with_old])                 # pre-v0.3 observations have no facility fields
    assert out["entrances"] == [] and out["shops"] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
