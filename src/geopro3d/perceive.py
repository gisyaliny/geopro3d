"""VLM perception of facades: schema-constrained observations, checks, consensus.

The VLM only returns parameters that validate against a JSON schema. It never edits
geometry: observations become per-facade rule attributes, compiled deterministically.

The prompt deliberately does not tell the VLM how many floors the model expects, so
that floor agreement with the LiDAR/cadastre model remains an independent check that
the photo shows the intended building.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image

GROUND = ["shopfront", "door", "shop_and_door", "garage", "blank", "not_visible"]
SHUTTERS = ["open", "closed", "mixed", "none", "not_visible"]
SHUTTER_COLORS = ["green", "blue", "grey", "white", "brown", "red", "other", "none"]
WALL_COLORS = ["cream", "ochre", "beige", "white", "grey", "pink", "stone", "other"]
# Facilities (v0.3): every street-level entrance and every shop, listed left to right.
ENTRANCE_TYPES = ["residential", "shop", "carriage", "garage", "service", "other"]
ENTRANCE_STEPS = ["level", "one_step", "several_steps", "ramp", "not_visible"]
SHOP_CATEGORIES = ["restaurant", "cafe_bar", "bakery_food", "grocery", "clothing_fashion", "beauty_hair",
                   "pharmacy_health", "bank_insurance_estate", "hotel", "culture_leisure", "souvenir_gift",
                   "services_other", "other_retail", "vacant", "unknown"]
SHOP_STATES = ["open", "closed_shutter", "vacant", "not_visible"]
LIST_FIELDS = ("entrances", "shops")

FACADE_SCHEMA = {
    "type": "object",
    "properties": {
        "target_visible": {"type": "boolean"},
        "roofline_visible": {"type": "boolean"},
        "floors": {"type": "integer", "minimum": 0, "maximum": 12},
        "bays": {"type": "integer", "minimum": 0, "maximum": 20},
        "ground_floor": {"type": "string", "enum": GROUND},
        "shopfronts": {"type": "integer", "minimum": 0, "maximum": 8},
        "doors": {"type": "integer", "minimum": 0, "maximum": 6},
        "shutters": {"type": "string", "enum": SHUTTERS},
        "shutter_color": {"type": "string", "enum": SHUTTER_COLORS},
        "wall_color": {"type": "string", "enum": WALL_COLORS},
        "wall_material": {"type": "string", "enum": ["render", "stone", "brick", "other"]},
        "balconies": {"type": "integer", "minimum": 0, "maximum": 20},
        "awning": {"type": "boolean"},
        "entrances": {"type": "array", "maxItems": 6, "items": {
            "type": "object", "properties": {"type": {"type": "string", "enum": ENTRANCE_TYPES},
                                             "step": {"type": "string", "enum": ENTRANCE_STEPS}},
            "required": ["type", "step"]}},
        "shops": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "properties": {"category": {"type": "string", "enum": SHOP_CATEGORIES},
                                             "sign_text": {"type": "string", "maxLength": 60},
                                             "state": {"type": "string", "enum": SHOP_STATES}},
            "required": ["category", "sign_text", "state"]}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["target_visible", "roofline_visible", "floors", "bays", "ground_floor", "shopfronts", "doors", "shutters",
                 "shutter_color", "wall_color", "wall_material", "balconies", "awning", "entrances", "shops", "confidence"],
}

FACADE_PROMPT = """This crop from a street photo should show one building facade in its centre; \
neighbouring buildings may appear at the left and right edges. Describe ONLY the facade in the centre. If short red tick marks appear on the top and bottom edges of the image, the target facade lies exactly between the left and right ticks; everything outside them belongs to neighbouring buildings.
- target_visible: false if the centre does not clearly show a building facade (sky, street, vehicle, tree, blocked view).
- roofline_visible: true only if the top of the facade (eaves or roof edge) is inside the crop.
- floors: number of storeys above the street, counting the ground floor; if the roofline is not visible, count only the storeys you can see.
- bays: number of vertical columns of windows on the upper floors; 0 if no complete upper-floor window is visible.
- ground_floor: shopfront (shop windows), door (street door(s), no shop), shop_and_door, garage, blank (no openings), not_visible.
- shopfronts, doors: how many on the ground floor (a shop entrance belongs to its shopfront, do not count it as a door).
- shutters: state of the window shutters on the upper floors; none only if visible upper-floor windows have no shutters; not_visible if the upper-floor windows are cut off or hidden.
- shutter_color: none if there are no visible shutters. wall_color and wall_material of the facade above the ground floor (of the ground floor if nothing above is visible).
- balconies: number of balconies; awning: true if a fabric awning is present.
- entrances: every street-level entrance of this facade, left to right, shop doors included. type: residential (door to flats or a house), shop (door of a shop, cafe or restaurant), carriage (large double door or porte-cochere), garage, service (utility or back door), other. step: level (no step at the threshold), one_step, several_steps, ramp, not_visible.
- shops: every shopfront, left to right. category from the goods or signs visible; vacant if empty or to let; unknown if you cannot tell. sign_text: the shop name exactly as written on the sign, "" if none is legible (do not guess or translate). state: open, closed_shutter (roller shutter down), vacant, not_visible.
- confidence: how sure you are that the description matches the facade in the centre.
Be literal; describe only what is visible."""

CORRECTION_FIELDS = {
    "floors": {"type": ["integer", "null"], "minimum": 1, "maximum": 12},
    "bays": {"type": ["integer", "null"], "minimum": 0, "maximum": 20},
    "ground_floor": {"type": ["string", "null"], "enum": GROUND[:-1] + [None]},
    "shopfronts": {"type": ["integer", "null"], "minimum": 0, "maximum": 8},
    "doors": {"type": ["integer", "null"], "minimum": 0, "maximum": 6},
    "shutters": {"type": ["string", "null"], "enum": SHUTTERS[:-1] + [None]},
}
VERDICT = {"type": "string", "enum": ["agree", "disagree", "cannot_see"]}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "object", "properties": {"verdict": VERDICT, "photo_value": v},
                       "required": ["verdict", "photo_value"]} for k, v in CORRECTION_FIELDS.items()},
    "required": list(CORRECTION_FIELDS),
}

_CLAIM = {
    "floors": "the building has {} storeys including the ground floor",
    "bays": "each upper floor has {} vertical column(s) of windows",
    "ground_floor": "the ground floor is: {}",
    "shopfronts": "the ground floor has {} shopfront(s)",
    "doors": "the ground floor has {} street door(s) that are not shop entrances",
    "shutters": "the upper-floor window shutters are: {}",
}


def verify_prompt(model: dict) -> str:
    """Self-check (L5): our compiled model, stated as claims, to be checked against one photo.
    Text claims replace the schematic elevation, which the VLM could not match to photos
    (it answered 'different building' for 38/38 facades in the 2026-12-09 run)."""
    claims = "\n".join(f"- {k}: {_CLAIM[k].format(str(model[k]).replace('_', ' '))}" for k in CORRECTION_FIELDS)
    return f"""This crop from a street photo should show one building facade in its centre; neighbouring \
buildings may appear at the edges. Our 3D model makes these claims about that facade:
{claims}
For each claim give a verdict about the facade in the centre: agree, disagree, or cannot_see (that part of \
the facade is cut off, hidden, or too unclear to judge; upper floors are often outside a street-level photo). \
photo_value: the value you see, only when the verdict is disagree; otherwise null."""


def vote(answers: list[dict], model: dict) -> dict:
    """Corrections supported by the views: per field, the views that can see it must mostly
    disagree with the model AND agree among themselves on the replacement value."""
    out = {}
    for k in CORRECTION_FIELDS:
        seen = [a[k] for a in answers if a[k]["verdict"] != "cannot_see"]
        alt = [x["photo_value"] for x in seen if x["verdict"] == "disagree" and x["photo_value"] not in (None, model[k])]
        if not alt or 2 * len(alt) <= len(seen):
            continue
        value, n = Counter(alt).most_common(1)[0]
        if 2 * n > len(seen):
            out[k] = value
    return out


WALL_HEX = {"cream": "#ead7b5", "ochre": "#d9a066", "beige": "#d8c3a0", "white": "#efe9df", "grey": "#b9b4ab",
            "pink": "#e0b8a8", "stone": "#cdbb9c"}
SHUTTER_HEX = {"green": "#6f8f72", "blue": "#5d7c8a", "grey": "#8a9ba3", "white": "#e6e2d8", "brown": "#7a5b45",
               "red": "#8e3b2f"}
KEY_FIELDS = ("floors", "bays", "ground_floor", "shutters", "wall_color")
MIN_BAY_W = 0.9          # m; narrower window columns are implausible


class InvalidOutput(Exception):
    """The VLM answer still violated the schema after a corrective retry."""


class VLM:
    """OpenAI-compatible chat client (llama.cpp llama-server, also Ollama's /v1) with a
    content-addressed response cache, so reruns are free and identical."""

    def __init__(self, url: str, model: str, cache_dir: Path, seed: int = 17, timeout: int = 900,
                 api_key: str | None = None):
        self.url, self.model, self.cache, self.seed, self.timeout = url.rstrip("/"), model, Path(cache_dir), seed, timeout
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
        self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = self.hits = 0
        self.seconds = 0.0

    def _get(self, path: str) -> dict:
        return json.load(urllib.request.urlopen(urllib.request.Request(self.url + path, headers=self.headers), timeout=30))

    def digest(self) -> str | None:
        """Model provenance: the GGUF path and build (llama-server /props); None if unavailable."""
        try:
            p = self._get("/props")
            return f"{p.get('model_path')} build {p.get('build_info')}"
        except Exception:                            # not llama-server (e.g. Ollama): no /props
            return None

    def ask(self, prompt: str, images: list[Image.Image], schema: dict) -> dict:
        """Schema-valid answer. Grammar-constrained decoding enforces types but not numeric
        ranges, so an invalid answer is retried once with the error appended (L6 recovery)."""
        try:
            return self._ask(prompt, images, schema)
        except jsonschema.ValidationError as e:
            where = "/".join(map(str, e.path))
            fix = f"{prompt}\n\nYour previous answer was invalid: {e.message} (field {where}). Return valid JSON."
            try:
                return self._ask(fix, images, schema)
            except jsonschema.ValidationError as e2:
                raise InvalidOutput(e2.message) from None

    def _cache_input(self, prompt: str, images: list[Image.Image], schema: dict) -> tuple[Path, list[bytes]]:
        blobs = []
        for im in images:
            b = io.BytesIO()
            im.convert("RGB").save(b, "JPEG", quality=90)
            blobs.append(b.getvalue())
        key = hashlib.sha256(json.dumps([self.model, self.seed, prompt, schema, "v1-nothink"], sort_keys=True).encode()
                             + b"".join(hashlib.sha256(x).digest() for x in blobs)).hexdigest()
        return self.cache / f"{key}.json", blobs

    def _ask(self, prompt: str, images: list[Image.Image], schema: dict) -> dict:
        path, blobs = self._cache_input(prompt, images, schema)
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(x).decode()}} for x in blobs]
        body = {"model": self.model, "temperature": 0, "seed": self.seed, "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": False},     # parameters only; thinking costs ~5x tokens
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
                "messages": [{"role": "user", "content": content}]}
        t = time.perf_counter()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            f"{self.url}/v1/chat/completions", json.dumps(body).encode(), self.headers), timeout=self.timeout))
        dt = time.perf_counter() - t
        self.calls += 1
        self.seconds += dt
        text = r["choices"][0]["message"].get("content") or ""
        try:                                         # tolerate ```json fences / stray prose around the object
            response = json.loads(text[text.index("{"):text.rindex("}") + 1])
        except ValueError:
            raise jsonschema.ValidationError(f"not a JSON object: {text[:120]!r}") from None
        jsonschema.validate(response, schema)        # L6: never pass on an invalid observation
        path.write_text(json.dumps({"model": self.model, "seed": self.seed, "seconds": round(dt, 2),
                                    "image_sha256": [hashlib.sha256(x).hexdigest() for x in blobs],
                                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                    "response": response}, indent=1), encoding="utf-8")
        return response


def check(obs: dict, facade_length: float, model_floors: int | None) -> list[str]:
    """Flags for one observation. Flags starting with 'reject' discard the view."""
    flags = []
    if not obs["target_visible"]:
        return ["reject:not_visible"]
    if not obs["roofline_visible"]:
        flags.append("floors_partial")               # street-level photos often cut off upper floors
    elif model_floors and obs["floors"] and abs(obs["floors"] - model_floors) >= 2:
        flags.append("reject:floors_mismatch")       # most likely the wrong building
    elif model_floors and obs["floors"] and obs["floors"] != model_floors:
        flags.append("floors_differ_by_1")
    if obs["bays"] * MIN_BAY_W > facade_length:
        flags.append("bays_implausible")
    if obs["floors"] == 0:
        flags.append("floors_zero")
    return flags


def consensus(obs: list[dict]) -> tuple[dict, float]:
    """Majority / median over accepted views, with agreement in [0, 1] over KEY_FIELDS."""
    out, agree = {}, []
    for k in FACADE_SCHEMA["properties"]:
        if k in LIST_FIELDS:                                 # per-item lists cannot be voted item by item;
            out[k] = list_consensus([o.get(k) or [] for o in obs])   # absent in pre-v0.3 observations
            continue
        vals = [o[k] for o in obs]
        if k in ("target_visible", "confidence"):
            continue
        if k == "floors":                                    # only views that see the whole facade height
            vals = [o[k] for o in obs if o["roofline_visible"]]
            if not vals:
                out[k] = None
                continue
        if isinstance(vals[0], bool) or isinstance(vals[0], str):
            v, c = Counter(vals).most_common(1)[0]            # ties: earlier (better-scored) view wins
            out[k] = v
            a = c / len(vals)
        else:
            out[k] = int(round(float(np.median(vals))))
            a = float(np.mean([abs(x - out[k]) <= (0 if k in ("doors", "shopfronts") else 1) for x in vals]))
        if k in KEY_FIELDS:
            agree.append(a)
    out["confidence"] = float(np.mean([o["confidence"] for o in obs]))
    return out, float(np.mean(agree))


def list_consensus(lists: list[list]) -> list:
    """The list of the best-scored view whose length equals the median length over views
    (views are ordered best first). ponytail: no item-level matching across views; add it when
    audits show views disagree on item order rather than on counts."""
    n = int(round(float(np.median([len(x) for x in lists]))))
    return next((x for x in lists if len(x) == n), lists[0])


def to_rule_attrs(obs: dict, facade_length: float, flags: list[str]) -> dict:
    """Observed facade parameters -> per-facade rule attributes (see geopro3d/gpr/avignon.gpr)."""
    a = {}
    if obs["floors"] and "floors_zero" not in flags:
        a["floors"] = obs["floors"]
    if obs["bays"] >= 1 and "bays_implausible" not in flags:
        a["bay_w"] = max((facade_length - 1.0) / obs["bays"], MIN_BAY_W)
        a["n_bays"] = obs["bays"]
    if obs["ground_floor"] != "not_visible":
        a["ground_type"] = obs["ground_floor"]
        a["n_shops"] = max(obs["shopfronts"], 1 if "shop" in obs["ground_floor"] else 0)
        a["n_doors"] = max(obs["doors"], 1 if obs["ground_floor"] in ("door", "shop_and_door") else 0)
        a["awning"] = bool(obs["awning"])
    if obs["shutters"] != "not_visible":
        a["shutters"] = obs["shutters"]
    if obs["shutter_color"] in SHUTTER_HEX:
        a["shutter_color"] = SHUTTER_HEX[obs["shutter_color"]]
    if obs["wall_color"] in WALL_HEX:
        a["wall_color"] = WALL_HEX[obs["wall_color"]]
    if obs["wall_material"] in ("stone", "render"):   # render material only; brick/other keep the default
        a["mat"] = "wall_stone" if obs["wall_material"] == "stone" else "wall"
    return a
