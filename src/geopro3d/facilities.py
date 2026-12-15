"""Facility table: one row per shop and per street entrance, queryable by street, type and step.

Joins the model's element table (geometry, position along the wall) with the perception results
(facades/*.json: per-facade lists of shops and entrances, left to right). Shops are matched to the
facade's shop bays in left-to-right order; entrances of type "shop" give the step of the matching
shop; other entrances are matched to the facade's door elements in order. Facades without photos
keep their modelled shop bays and doors with unknown attributes and source "procedural".
"""
from __future__ import annotations

import json
from pathlib import Path

import difflib
import re
import unicodedata

UNKNOWN_SHOP = {"category": "unknown", "sign_text": "", "state": "not_visible"}
SIGN_MATCH = 0.7      # SequenceMatcher ratio for "the same sign read in another photo"


def sign_support(text: str, views: list[dict]) -> int:
    """Number of accepted views whose own shop list contains a sign similar to `text`.
    On Rue Thiers (2026-12-09) 27 signs were read, 5 seen in two photos: single-view names are mostly
    real but partly cut off or invented, so they are flagged rather than dropped."""
    if not text:
        return 0
    n = 0
    for v in views:
        shops = (v.get("observation") or {}).get("shops") or []
        n += any(difflib.SequenceMatcher(None, text.lower(), x["sign_text"].lower()).ratio() >= SIGN_MATCH
                 for x in shops if x.get("sign_text"))
    return n


# French shop-sign words -> category, first match wins. Used only when the VLM said "unknown": the sign
# name is often readable when the window display is not. Ambiguous words (atelier, comptoir, maison)
# are deliberately absent. Matched on whole words, accents and case ignored.
SIGN_KEYWORDS = [
    ("restaurant", "restaurant pizza pizzeria snack kebab sushi bistrot bistro brasserie crêperie creperie burger traiteur"),
    ("cafe_bar", "cafe café coffee bar pub tabac"),
    ("bakery_food", "boulangerie patisserie pâtisserie glacier glaces chocolatier confiserie boucherie fromagerie"),
    ("grocery", "epicerie épicerie supermarché supermarche primeur superette supérette"),
    ("pharmacy_health", "pharmacie optique opticien dentaire médical medical"),
    ("beauty_hair", "coiffure coiffeur barbier barber beauté beaute esthétique esthetique onglerie"),
    ("bank_insurance_estate", "banque immobilier immobilière immobiliere assurance assurances crédit credit"),
    ("hotel", "hôtel hotel"),
    ("culture_leisure", "théâtre theatre cinéma cinema galerie musée musee librairie"),
    ("other_retail", "presse quincaillerie droguerie brico fleuriste bijouterie cordonnerie"),
]


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


_SIGN_RE = [(cat, re.compile(r"\b(" + "|".join(sorted({_fold(w) for w in words.split()}, key=len, reverse=True)) + r")\b"))
            for cat, words in SIGN_KEYWORDS]


def category_from_sign(text: str) -> str | None:
    """Shop category implied by a word on the sign, or None. e.g. "PIZZA DEL NONNO" -> restaurant."""
    t = _fold(text or "")
    return next((cat for cat, rx in _SIGN_RE if rx.search(t)), None)


def _shop_bays(elements: list[dict]) -> list[dict]:
    """Shopfront elements grouped by shop bay (one bay has one glazing leaf and one signage leaf)."""
    bays = {}
    for e in elements:
        if e["label"] in ("shopfront", "signage") and "/ShopBay/" in e["id"]:
            # ".../Ground/#3/ShopBay/#0/Shopfront/..." and ".../Ground/#3/ShopBay/#1/Fascia...": the split
            # index before ShopBay identifies the bay; the one after it is the bay's own vertical split
            bays.setdefault(e["id"].split("/ShopBay/")[0], []).append(e)
    out = []
    for parts in bays.values():
        glass = next((p for p in parts if p["label"] == "shopfront"), parts[0])
        out.append(glass)
    return sorted(out, key=lambda e: e.get("u0", 0.0))


def facility_rows(elements_fc: dict, states: dict[str, dict], street: str = "") -> list[dict]:
    """elements_fc: elements.geojson; states: facade id -> facades/*.json record (may be empty)."""
    by_facade: dict[str, list[dict]] = {}
    for f in elements_fc["features"]:
        p = f["properties"]
        if p.get("facade"):
            by_facade.setdefault(p["facade"], []).append({**p, "lon": f["geometry"]["coordinates"][0],
                                                          "lat": f["geometry"]["coordinates"][1],
                                                          "z": f["geometry"]["coordinates"][2]})
    rows = []
    for fid, els in by_facade.items():
        st = states.get(fid)
        if st is None and states:                      # a street run given: keep only its facades
            continue
        evidence = [v["photo"] for v in (st or {}).get("views", []) if v.get("accepted")]
        observed = bool(evidence) and (st or {}).get("status") != "procedural"
        c = ((st or {}).get("consensus") or {}) if observed else {}
        crops = [v["crop"] for v in (st or {}).get("views", []) if v.get("accepted")]
        base = {"facade": fid, "lot": els[0]["lot"], "street": street, "source": "observed" if observed else "procedural",
                "evidence": evidence, "crops": crops}
        shops = c.get("shops") or []
        ents = c.get("entrances") or []
        shop_steps = [e["step"] for e in ents if e["type"] == "shop"]
        other_ents = [e for e in ents if e["type"] != "shop"]
        for i, bay in enumerate(_shop_bays(els)):
            s = shops[i] if i < len(shops) else UNKNOWN_SHOP
            cat, src = s["category"], "vlm"
            if cat == "unknown":
                guess = category_from_sign(s["sign_text"])
                cat, src = (guess, "sign_keyword") if guess else (cat, "none")
            rows.append({**base, "kind": "shop", "category": cat, "category_source": src, "sign_text": s["sign_text"],
                         "sign_views": sign_support(s["sign_text"], [v for v in (st or {}).get("views", [])
                                                                     if v.get("accepted")]),
                         "state": s["state"], "step": shop_steps[i] if i < len(shop_steps) else "not_visible",
                         "lon": bay["lon"], "lat": bay["lat"], "z": bay["z"], "u0": bay.get("u0"), "u1": bay.get("u1"),
                         "matched": i < len(shops)})
        doors = sorted([e for e in els if e["label"] == "entrance"], key=lambda e: e.get("u0", 0.0))
        for i, d in enumerate(doors):
            e = other_ents[i] if i < len(other_ents) else {"type": "residential" if not observed else "other",
                                                          "step": "not_visible"}
            rows.append({**base, "kind": "entrance", "entrance_type": e["type"], "step": e["step"],
                         "lon": d["lon"], "lat": d["lat"], "z": d["z"], "u0": d.get("u0"), "u1": d.get("u1"),
                         "matched": i < len(other_ents)})
    return rows


def load_states(out_dir: Path) -> dict[str, dict]:
    """Use the run's facade list so a rebuild cannot inherit obsolete walls."""
    out_dir = Path(out_dir)
    manifest = out_dir / "run.json"
    active = json.loads(manifest.read_text(encoding="utf-8")).get("facade_ids") if manifest.exists() else None
    states = {}
    for p in sorted((out_dir / "facades").glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        states[s["id"]] = s
    return states if active is None else {key: states[key] for key in active}


def load(out_dir: Path, street: str = "") -> list[dict]:
    """Facility rows of one street run directory (elements.geojson + facades/*.json)."""
    out_dir = Path(out_dir)
    states = load_states(out_dir)
    if not states and (out_dir / "facades").is_dir():
        return []
    fc = json.loads((out_dir / "elements.geojson").read_text(encoding="utf-8"))
    return facility_rows(fc, states, street)


def query(rows: list[dict], **where) -> list[dict]:
    """Rows whose fields equal every given value; a list/tuple value means "any of".
    e.g. query(rows, kind="shop", category=("cafe_bar", "restaurant")), query(rows, step="several_steps")."""
    def ok(r):
        return all(r.get(k) in (v if isinstance(v, (list, tuple, set)) else (v,)) for k, v in where.items())
    return [r for r in rows if ok(r)]


# ---- building type -----------------------------------------------------------------------------
# Old-town buildings are mostly shops below flats: a single label ("retail") loses the flats, so
# "mixed" is its own type. Official use (IGN BD TOPO usage_1/usage_2, dwellings) is the base; the
# ground floors seen in the photos fill "Indifférencié" (28% of Rue Thiers) and catch shops opened in
# buildings registered as residential.
BUILDING_TYPES = ("residential", "mixed", "commercial", "public_religious", "annex_garage", "unknown")
_OFFICIAL = {"Résidentiel": "residential", "Commercial et services": "commercial", "Religieux": "public_religious",
             "Sportif": "public_religious", "Annexe": "annex_garage", "Industriel": "commercial",
             "Agricole": "annex_garage"}


def building_type(usage_1: str | None, usage_2: str | None, dwellings: float | None,
                  ground_floors: list[str], floors: int = 1) -> tuple[str, str]:
    """(type, source) of one building. ground_floors: observed ground-floor types of its street
    facades (perceive vocabulary; empty if no accepted photo). source: official | photo | official+photo."""
    off = _OFFICIAL.get(usage_1 or "")
    housing = off == "residential" or usage_2 == "Résidentiel" or (dwellings or 0) > 0
    seen = [g for g in ground_floors if g and g != "not_visible"]
    shop = any(g in ("shopfront", "shop_and_door") for g in seen)
    if off in ("public_religious", "annex_garage"):
        return off, "official+photo" if seen else "official"
    if shop:
        if housing:
            return "mixed", "official+photo"
        if off == "commercial":
            # registered commercial, no dwellings on record: offices/shops above unless the photos show doors
            mixed = any(g == "shop_and_door" for g in seen) and floors >= 2
            return ("mixed" if mixed else "commercial"), "official+photo"
        return ("mixed" if floors >= 2 else "commercial"), "photo"      # unregistered: shops below, flats above
    if seen:
        if off:
            return off, "official+photo"
        if all(g == "garage" for g in seen):
            return "annex_garage", "photo"
        return ("residential" if any(g in ("door",) for g in seen) else "unknown"), "photo"
    return (off or ("residential" if housing else "unknown")), "official"


def building_types(lots, states: dict[str, dict]) -> dict[str, dict]:
    """Type of every building that has a facade in `states` (facade id -> state). LiDAR roof parts
    ("<building>/p<k>") are one building; official attributes come from its lots."""
    seen: dict[str, list[str]] = {}
    for s in states.values():
        b = s["lot"].split("/")[0]
        g = (s.get("consensus") or {}).get("ground_floor") if s.get("status") != "procedural" else None
        seen.setdefault(b, []).extend([g] if g else [])
    out = {}
    for lot in lots:
        b = lot.id.split("/")[0]
        if b not in seen or b in out:
            continue
        a = lot.attrs
        parts = [l for l in lots if l.id.split("/")[0] == b]
        floors = max(int(l.attrs.get("floors") or 1) for l in parts)
        t, src = building_type(a.get("usage"), a.get("usage_2"), a.get("dwellings"), seen[b], floors)
        out[b] = {"type": t, "source": src, "official_usage": a.get("usage"), "official_usage_2": a.get("usage_2"),
                  "dwellings": a.get("dwellings"), "ground_floors_seen": seen[b], "floors": floors}
    return out
