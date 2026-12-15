"""Street-scale perception harness: photos -> VLM parameters -> rules -> check -> correct.

Per facade (L3 orchestration, deterministic; the VLM is called only at two points):
  1. views: best k photos (geopro3d.photos.views), cropped to the wall's predicted extent
  2. observe: one schema-constrained VLM observation per view (cached, seeded)
  3. check: reject views that are not visible or (roofline in view) disagree with the model by >= 2 floors
  4. consensus over accepted views -> per-facade rule attributes (source="observed")
  5. compile with the rules, draw the facade elevation
  6. verify: the compiled model is stated as claims; every accepted photo answers agree /
     disagree / cannot_see per claim. A correction needs a majority of the photos that can
     see that part, agreeing on the value, and must pass the rule constraints. At most
     `rounds` rounds; stops when nothing changes
  7. risk score; the riskiest `review_share` of observed facades go to a human queue
Every step is written to the facade's state file (L4) and summarised in run.json and
index.html (L5). Facades without a usable view keep the procedural floors and bays and take the style
(ground floor, shutters, colours, material) of the nearest observed facade of another building (impute).
"""
from __future__ import annotations

import csv
import html
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from PIL import Image  # noqa: E402

from . import perceive  # noqa: E402
from .photos import Facade, crop, fetch, views  # noqa: E402

EVAL_FIELDS = ("floors", "bays", "ground_floor", "shopfronts", "doors", "shutters", "wall_color")


def safe(fid: str) -> str:
    return fid.replace("/", "_").replace(":", "_")


def street_facades(lots, roads, street: str, min_len: float = 3.0, probe: float = 3.0) -> list[Facade]:
    """Street-tagged walls (>= min_len m) whose nearest road, seen from just in front, is `street`.

    roads: GeoDataFrame with a 'name' column, in the lots' CRS.
    """
    names = roads["name"].values
    tree = shapely.STRtree(roads.geometry.values)
    out = []
    for lot in lots:
        r = np.asarray(lot.polygon.exterior.coords)[:, :2]
        for i, tag in enumerate(lot.edge_tags or []):
            if tag != "street":
                continue
            p, q = r[i], r[i + 1]
            L = float(np.hypot(*(q - p)))
            if L < min_len:
                continue
            n = np.array([q[1] - p[1], p[0] - q[0]]) / L
            j = tree.nearest(shapely.Point((p + q) / 2 + probe * n))
            if names[j] != street:
                continue
            out.append(Facade(f"{lot.id}/f0.{i}", lot.id, p, q, lot.base_z, lot.base_z + lot.attrs["eave"],
                              int(lot.attrs.get("floors") or 0), street))
    return out


WALL_NAME = {v: k for k, v in perceive.WALL_HEX.items()}


def describe_model(leaves, fid: str) -> dict:
    """What the compiled model of one facade actually contains, in the observation vocabulary.
    Read from the generated elements, so rule-side choices (e.g. shutters="auto") are included."""
    sel = [lf for lf in leaves if lf.attrs.get("facade") == fid]
    if not sel:
        return {}
    a0 = sel[0].attrs
    P, ex, ey = a0["facade_frame"]
    of = lambda name: [lf for lf in sel if lf.attrs.get("label") == name]   # noqa: E731
    # storey from the rule's level tag; height above gh only for rule files without it (a socle on a
    # sloping street lifts ground-floor windows above gh)
    upper = [lf for lf in of("window") if lf.attrs.get("level", "upper" if float(((lf.vertices - P) @ ey).mean())
                                                        > a0.get("gh", 3.5) else "ground") != "ground"]
    cols = sorted(float(((lf.vertices - P) @ ex).mean()) for lf in upper)
    bays = sum(1 for i, u in enumerate(cols) if i == 0 or u - cols[i - 1] > 0.5)
    # floors as built: ground storey + rows of upper windows. The floors attribute is only a request; the
    # storey-height limits can build fewer (e.g. 5 asked, wall height fits 4). Without upper windows (blank
    # or narrow walls) the request is all there is.
    rows = sorted(float(((lf.vertices - P) @ ey).mean()) for lf in upper)
    n_rows = sum(1 for i, v in enumerate(rows) if i == 0 or v - rows[i - 1] > 1.0)
    floors = 1 + n_rows if n_rows else int(a0.get("floors") or 0)
    closed = sum(lf.attrs.get("report", {}).get("state") == "shuttered" for lf in upper)
    opened = len(of("shutter")) // 2           # ponytail: open shutters come as a pair of panels per window
    shops, doors, garage = len(of("shopfront")), len(of("entrance")), len(of("garage"))
    return {
        "floors": floors, "bays": bays,
        "ground_floor": "garage" if garage else "shop_and_door" if shops and doors else "shopfront" if shops
                        else "door" if doors else "blank",
        "shopfronts": shops, "doors": doors,
        "shutters": "none" if not (closed or opened) else "open" if not closed else "closed" if not opened else "mixed",
        "wall_color": WALL_NAME.get(a0.get("wall_color")),
    }


def elevation(leaves, fid: str, path: Path, title: str = "") -> None:
    """Orthographic front elevation of one facade from its generated leaves."""
    sel = [lf for lf in leaves if lf.attrs.get("facade") == fid]
    if not sel:
        return
    P, ex, ey = sel[0].attrs["facade_frame"]
    ez = np.cross(ex, ey)
    items = []
    for lf in sel:
        V = lf.vertices - P
        u, v, w = V @ ex, V @ ey, V @ ez
        for tri in lf.faces:
            items.append((float(w[tri].mean()), np.c_[u[tri], v[tri]], lf.attrs.get("color", "#cccccc")))
    items.sort(key=lambda t: t[0])                                    # back to front
    allu = np.concatenate([t[1][:, 0] for t in items]); allv = np.concatenate([t[1][:, 1] for t in items])
    w_m, h_m = allu.max() - allu.min(), allv.max() - allv.min()
    fig = plt.figure(figsize=(max(2.0, 5.0 * w_m / max(h_m, 1)), 5.0), dpi=110)
    ax = fig.add_axes([0, 0, 1, 0.93 if title else 1])
    for _, uv, c in items:
        ax.add_patch(MplPolygon(uv, closed=True, facecolor=c, edgecolor=c, linewidth=0.3))
    ax.set_xlim(allu.min(), allu.max()); ax.set_ylim(allv.min(), allv.max()); ax.set_aspect("equal"); ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def _risk(st: dict) -> float:
    if st["status"] == "procedural":
        return 0.0
    r = 0.4 if st["status"] == "single_view" else 0.0
    r += 0.6 * (1 - st["agreement"]) + 0.3 * (1 - st["consensus"]["confidence"])
    r += 0.2 * st["views_rejected"] / max(1, st["views_total"])
    if st["rounds"] and st["rounds"][0].get("disputed"):
        r += 0.15 * len(st["rounds"][0]["disputed"])                 # photos contradict the first model
    if st["rounds"] and st["rounds"][-1].get("applied"):
        r += 0.2                                                      # still changing at the last round
    return round(r, 3)


# copied as is; ground floor rescaled below. Wall material is NOT copied: on R THIERS the rules' stone default
# agreed with the observations more often (0.92) than a neighbour's material (0.85; impute_benchmark.py)
STYLE_KEYS = ("shutters", "shutter_color", "wall_color")


def _donor(fid: str, observed: list[dict], mid: dict, max_d: float) -> dict | None:
    """Nearest observed facade of ANOTHER building within max_d m (a sibling wall of the same building would
    make the leave-one-out check below optimistic, and is not what a facade without photos has)."""
    b = fid.split("/")[0]
    cand = [(float(np.hypot(*(mid[s["id"]] - mid[fid]))), s) for s in observed if s["id"].split("/")[0] != b]
    cand = [c for c in cand if c[0] <= max_d]
    return min(cand, key=lambda c: c[0])[1] if cand else None


def impute_attrs(donor: dict, length: float) -> dict:
    """Style attributes for a facade without a usable photo, from a neighbour's observed attributes.
    Floors and bays are not copied: those come from the LiDAR/cadastre height and the wall length."""
    a = {k: donor["attrs"][k] for k in STYLE_KEYS if k in donor["attrs"]}
    gt = donor["attrs"].get("ground_type")
    if gt:
        scale = length / max(donor["length_m"], 1.0)
        a["ground_type"] = gt
        a["n_shops"] = max(round(donor["attrs"].get("n_shops", 0) * scale), 1 if "shop" in gt else 0)
        a["n_doors"] = max(round(donor["attrs"].get("n_doors", 0) * scale), 1 if gt in ("door", "shop_and_door") else 0)
    return a


def impute_check(states: list[dict], mid: dict, max_d: float = 60.0) -> dict:
    """Leave-one-building-out check on the observed facades: does the nearest other building's observation
    predict a facade's observed ground floor / shutters / wall material better than the rule defaults?
    The reference is the VLM consensus, not human truth."""
    obs = [s for s in states if s["status"] != "procedural"]
    hit = {"ground_floor": [0, 0, 0], "shutters": [0, 0, 0], "wall_material": [0, 0, 0]}   # n, donor ok, rules ok
    for s in obs:
        d = _donor(s["id"], obs, mid, max_d)
        if d is None:
            continue
        for k, h in hit.items():
            ref = s["consensus"].get(k)
            if ref in (None, "not_visible"):
                continue
            h[0] += 1
            h[1] += d["consensus"].get(k) == ref
            h[2] += k != "wall_material" and s["procedural"].get(k) == ref   # rules state no wall material
    return {k: {"n": n, "neighbour": round(a / n, 3) if n else None, "rules": round(r / n, 3) if n and k != "wall_material" else None}
            for k, (n, a, r) in hit.items()}


def impute(states: list[dict], facades: list[Facade], lots_by_id: dict, max_d: float = 60.0) -> int:
    """Facades without a usable photo take style attributes from the nearest observed facade of another
    building (source "imputed"). The Avignon benchmark (VoxCity_test/hgnn_imputation) found this
    nearest-neighbour copy as good as a heterogeneous graph network; impute_check reports it per run."""
    mid = {f.id: (np.asarray(f.p) + np.asarray(f.q)) / 2 for f in facades}
    obs = [s for s in states if s["status"] != "procedural" and s.get("attrs")]
    n = 0
    for s in states:
        if s["status"] != "procedural":
            continue
        d = _donor(s["id"], obs, mid, max_d)
        if d is None:
            s.pop("imputed_from", None)
            continue
        s["attrs"] = impute_attrs(d, s["length_m"])
        s["imputed_from"] = d["id"]
        lots_by_id[s["lot"]].facade_attrs[s["id"]] = {**s["attrs"], "source": "imputed", "evidence": d["id"]}
        n += 1
    return n


def run_street(lots, rules, photos, facades: list[Facade], vlm: perceive.VLM, out: Path, photo_dir: Path,
               k: int = 3, rounds: int = 2, review_share: float = 0.10, log=print) -> dict:
    out = Path(out)
    for d in ("crops", "elev", "facades"):
        (out / d).mkdir(parents=True, exist_ok=True)
    by_id = {l.id: l for l in lots}
    t0 = time.perf_counter()
    states = []
    for n, f in enumerate(facades, 1):
        lot = by_id[f.lot]
        proc_leaves = rules.generate(replace(lot, facade_attrs={}))
        st = {"id": f.id, "lot": f.lot, "street": f.street, "length_m": round(f.length, 2), "model_floors": f.floors,
              "procedural": describe_model(proc_leaves, f.id), "views": [], "flags": [], "rounds": []}
        elevation(proc_leaves, f.id, out / "elev" / f"{safe(f.id)}__procedural.png", "procedural")
        accepted = []
        for ph, score, info in views(f, photos, k=k):
            v = {"photo": ph.id, "score": round(score, 3), **info, "date": ph.datetime[:10], "author": ph.author,
                 "license": ph.license, "fov_assumed": ph.fov_assumed, "snapped_m": round(ph.snapped_m, 1)}
            try:
                img = Image.open(fetch(ph, photo_dir))
            except Exception as e:                                    # L6: a failed download skips the view
                v["error"] = f"fetch: {e}"
                st["views"].append(v)
                continue
            c, cinfo = crop(img, ph, f)
            cpath = out / "crops" / f"{safe(f.id)}__{ph.id}.jpg"
            c.save(cpath, quality=88)
            v["crop"] = cpath.name
            try:
                obs = vlm.ask(perceive.FACADE_PROMPT, [c], perceive.FACADE_SCHEMA)
            except perceive.InvalidOutput as e:
                v.update(flags=[f"reject:invalid_output: {e}"], accepted=False)
                st["views"].append(v)
                continue
            v["observation"] = obs
            v["flags"] = perceive.check(obs, f.length, f.floors or None)
            v["accepted"] = not any(x.startswith("reject") for x in v["flags"])
            if v["accepted"]:
                accepted.append((v, c))
            st["views"].append(v)
        st["views_total"] = len(st["views"])
        st["views_rejected"] = sum(1 for v in st["views"] if not v.get("accepted"))
        if not accepted:
            st.update(status="procedural", consensus={"confidence": 0.0}, agreement=0.0, attrs={})
            st["risk"] = _risk(st)
            _save(out, st)
            states.append(st)
            log(f"[{n}/{len(facades)}] {f.id}: procedural ({st['views_total']} views, none accepted)")
            continue
        cons, agree = perceive.consensus([v["observation"] for v, _ in accepted])
        if cons["floors"] is None:                  # no view saw the roofline: keep the LiDAR/cadastre count
            cons["floors"] = f.floors
        flags = sorted({x for v, _ in accepted for x in v["flags"]})
        st.update(status="consensus" if len(accepted) > 1 else "single_view", consensus=cons, agreement=round(agree, 3),
                  flags=flags)
        evidence = ",".join(v["photo"] for v, _ in accepted)

        def apply(c):
            attrs = perceive.to_rule_attrs(c, f.length, flags)
            lot.facade_attrs[f.id] = {**attrs, "source": "observed", "evidence": evidence}
            return attrs

        st["attrs"] = apply(cons)
        leaves = rules.generate(lot)
        model = describe_model(leaves, f.id)
        st["first_pass"] = {k_: model.get(k_) for k_ in EVAL_FIELDS}     # the model built from the observations
        elevation(leaves, f.id, out / "elev" / f"{safe(f.id)}__r0.png", "observed")
        unbuildable = {}                          # corrections the rules could not realise; not retried
        for r in range(1, rounds + 1):            # L5/L6: every accepted photo checks the model's claims
            answers, errors = [], []
            for v, c in accepted:
                try:
                    answers.append(vlm.ask(perceive.verify_prompt(model), [c], perceive.VERIFY_SCHEMA))
                except perceive.InvalidOutput as e:
                    errors.append(f"{v['photo']}: {e}")
            rd = {"round": r, "model": {k_: model[k_] for k_ in perceive.CORRECTION_FIELDS},
                  "verdicts": {k_: [a[k_]["verdict"] for a in answers] for k_ in perceive.CORRECTION_FIELDS},
                  "proposed": perceive.vote(answers, model), "applied": {}, "rejected": {}, "errors": errors}
            rd["disputed"] = [k_ for k_, vs in rd["verdicts"].items() if "disagree" in vs]
            for k_, v_ in rd["proposed"].items():
                if k_ == "floors" and (not cons["roofline_visible"] or (f.floors and abs(v_ - f.floors) >= 2)):
                    rd["rejected"][k_] = v_         # roofline unseen, or >= 2 floors off the model
                elif k_ == "bays" and v_ * perceive.MIN_BAY_W > f.length:
                    rd["rejected"][k_] = v_
                elif unbuildable.get(k_) == v_:
                    rd["rejected"][k_] = v_
                else:
                    rd["applied"][k_] = v_
            st["rounds"].append(rd)
            if not rd["applied"]:
                break
            cons = {**cons, **rd["applied"]}
            st["attrs"] = apply(cons)
            leaves = rules.generate(lot)
            model = describe_model(leaves, f.id)
            # e.g. open shutters on a window column too narrow for them: accepted, but the model cannot show it
            rd["not_realised"] = {k_: v_ for k_, v_ in rd["applied"].items() if model.get(k_) != v_}
            unbuildable.update(rd["not_realised"])
            elevation(leaves, f.id, out / "elev" / f"{safe(f.id)}__r{r}.png", f"after round {r}")
        st["final"] = {k_: model.get(k_) for k_ in EVAL_FIELDS}
        st["risk"] = _risk(st)
        _save(out, st)
        states.append(st)
        log(f"[{n}/{len(facades)}] {f.id}: {st['status']} agree={st['agreement']} rounds={len(st['rounds'])} "
            f"risk={st['risk']} vlm calls={vlm.calls} cached={vlm.hits}")

    n_imputed = impute(states, facades, by_id)
    observed = [s for s in states if s["status"] != "procedural"]
    n_review = math.ceil(review_share * len(observed)) if observed else 0
    queue = sorted(observed, key=lambda s: -s["risk"])[:n_review]
    for s in states:
        s["review"] = s in queue
        _save(out, s)
    summary = {
        "street": facades[0].street if facades else "", "facades": len(states),
        "facade_ids": [state["id"] for state in states],
        "status": {k_: sum(s["status"] == k_ for s in states) for k_ in ("consensus", "single_view", "procedural")},
        "imputed": n_imputed,
        "impute_check": impute_check(states, {f.id: (np.asarray(f.p) + np.asarray(f.q)) / 2 for f in facades}),
        "auto_accepted": len(observed) - n_review, "review_queue": [s["id"] for s in queue],
        "views_total": sum(s["views_total"] for s in states), "views_rejected": sum(s["views_rejected"] for s in states),
        "reject_reasons": _count(x for s in states for v in s["views"] for x in v.get("flags", []) if x.startswith("reject")),
        "verify_rounds": _count(len(s["rounds"]) for s in observed),
        "verdicts": {k_: _count(x for s in observed if s["rounds"] for x in s["rounds"][0]["verdicts"][k_])
                     for k_ in perceive.CORRECTION_FIELDS},
        "corrections_applied": _count(k_ for s in observed for rd in s["rounds"] for k_ in rd["applied"]),
        "corrections_not_realised": _count(k_ for s in observed for rd in s["rounds"] for k_ in rd.get("not_realised", {})),
        "median_agreement": float(np.median([s["agreement"] for s in observed])) if observed else None,
        "vlm": {"model": vlm.model, "calls": vlm.calls, "cache_hits": vlm.hits, "seconds": round(vlm.seconds, 1)},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    write_annotation_template(out, observed)
    write_report(out, states, summary)
    return summary


def _count(it):
    d = {}
    for x in it:
        d[str(x)] = d.get(str(x), 0) + 1
    return d


def _save(out: Path, st: dict):
    (out / "facades" / f"{safe(st['id'])}.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=str),
                                                           encoding="utf-8")


def write_annotation_template(out: Path, observed: list[dict], n: int = 10, seed: int = 0):
    """10 randomly drawn observed facades for a human to label from the photo (fills the blank columns)."""
    pick = sorted(random.Random(seed).sample(observed, min(n, len(observed))), key=lambda s: s["id"])
    with open(out / "annotations.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["facade_id", "crop", "photo_page", *EVAL_FIELDS, "notes"])
        for s in pick:
            v = next(v for v in s["views"] if v.get("accepted"))
            w.writerow([s["id"], f"crops/{v['crop']}", f"https://panoramax.openstreetmap.fr/#pic={v['photo']}",
                        *[""] * len(EVAL_FIELDS), ""])


def evaluate(out: Path) -> dict:
    """Accuracy of procedural defaults, first VLM pass and final values against annotations.csv.

    Counts are exact for categorical fields; for floors and bays both exact and within-1 are given.
    Blank annotation cells are skipped (field not judged).
    """
    rows = list(csv.DictReader(open(Path(out) / "annotations.csv", encoding="utf-8")))
    res = {}
    for field in EVAL_FIELDS:
        acc = {"procedural": [], "first_pass": [], "final": []}
        near = {"procedural": [], "first_pass": [], "final": []}
        for row in rows:
            truth = row[field].strip()
            if not truth:
                continue
            st = json.loads((Path(out) / "facades" / f"{safe(row['facade_id'])}.json").read_text(encoding="utf-8"))
            for stage in acc:
                pred = st.get(stage if stage != "procedural" else "procedural", {}).get(field)
                if pred is None:
                    continue
                if field in ("floors", "bays", "shopfronts", "doors"):
                    acc[stage].append(int(truth) == int(pred))
                    near[stage].append(abs(int(truth) - int(pred)) <= 1)
                else:
                    acc[stage].append(truth == str(pred))
        res[field] = {s: {"n": len(v), "exact": round(float(np.mean(v)), 3) if v else None,
                          **({"within_1": round(float(np.mean(near[s])), 3)} if near[s] else {})} for s, v in acc.items()}
    (Path(out) / "evaluation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def write_report(out: Path, states: list[dict], summary: dict):
    """Self-contained acceptance page (images by relative path)."""
    e = html.escape
    cards = []
    for s in sorted(states, key=lambda s: (-s.get("risk", 0), s["id"])):
        imgs = "".join(
            f'<figure><img src="crops/{e(v["crop"])}"><figcaption>{"✔" if v.get("accepted") else "✘ " + e(", ".join(v.get("flags", [])))}'
            f'<br><a href="https://panoramax.openstreetmap.fr/#pic={e(v["photo"])}">{e(v["date"])}</a> · {e(v["author"])} · {e(v["license"])}'
            f'<br>d={v["dist_m"]} m, frontal={v["frontal"]}</figcaption></figure>'
            for v in s["views"] if v.get("crop"))
        elevs = "".join(f'<figure><img src="elev/{e(safe(s["id"]))}__{tag}.png"><figcaption>{tag}</figcaption></figure>'
                        for tag in ["procedural", "r0"] + [f"r{rd['round']}" for rd in s["rounds"] if rd["applied"]]
                        if (out / "elev" / f"{safe(s['id'])}__{tag}.png").exists())
        rows = "".join(f"<tr><td>{f}</td><td>{e(str(s['procedural'].get(f)))}</td><td>{e(str(s.get('first_pass', {}).get(f, '')))}</td>"
                       f"<td>{e(str(s.get('final', {}).get(f, '')))}</td></tr>" for f in EVAL_FIELDS)
        rlog = "".join(f"<li>round {rd['round']}: verdicts={e(json.dumps(rd['verdicts']))} proposed={e(json.dumps(rd['proposed']))} "
                       f"applied={e(json.dumps(rd['applied']))} rejected={e(json.dumps(rd['rejected']))}</li>" for rd in s["rounds"])
        badge = "review" if s.get("review") else s["status"]
        cards.append(f'<section class="card {badge}"><h3>{e(s["id"])} <span class="b">{badge}</span> '
                     f'<small>{s["length_m"]} m · model floors {s["model_floors"]} · agreement {s.get("agreement")} · risk {s.get("risk")}</small></h3>'
                     f'<div class="row">{imgs}</div><div class="row">{elevs}</div>'
                     f'<table><tr><th>field</th><th>procedural</th><th>VLM first pass</th><th>final</th></tr>{rows}</table>'
                     f'<ul>{rlog}</ul></section>')
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>GeoPro3D facade run — {e(summary['street'])}</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;max-width:1300px;color:#222}}h1{{font-size:20px}}
pre{{background:#f4f2ee;padding:10px;overflow:auto}}.card{{border:1px solid #ddd;border-radius:6px;padding:10px;margin:14px 0}}
.card.review{{border-color:#c0392b}}.b{{font-size:11px;padding:2px 6px;border-radius:3px;background:#eee}}.review .b{{background:#c0392b;color:#fff}}
.row{{display:flex;gap:8px;flex-wrap:wrap;align-items:flex-start}}figure{{margin:0}}figure img{{height:220px;border:1px solid #ccc}}
figcaption{{font-size:11px;color:#555;max-width:260px}}table{{border-collapse:collapse;margin-top:6px}}td,th{{border:1px solid #ddd;padding:2px 8px;font-size:12px}}
small{{color:#666;font-weight:normal}}</style></head><body>
<h1>GeoPro3D facade perception run — {e(summary['street'])}</h1>
<p>Photos: Panoramax, CC-BY-SA-4.0, credited per image. Cards are sorted by risk; red = human review queue.</p>
<pre>{e(json.dumps(summary, indent=1, ensure_ascii=False))}</pre>{''.join(cards)}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
