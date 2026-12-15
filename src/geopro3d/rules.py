"""GeoPro3D Procedural Rules (GPR): an open, CGA-inspired shape grammar.

A rule file holds attribute declarations and production rules::

    attr eave   = 9                                   # default, overridden per building from data
    attr colour = pick("#d9b48a", "#e8d3a9")          # rolled once per lot, deterministically

    Lot    --> color(colour) extrude(eave) Mass
    Mass   --> comp(f) { street: Facade | side: Facade | party: Blind | top: Roof | bottom: NIL }
    Facade --> split(y) { 4: Ground | { ~3: Floor }* }
    Floor  --> split(x) { { ~3.2: Bay }* }
    Bay    --> case scope.sx > 2: split(x) { ~1: Wall | 1.1: Window | ~1: Wall }
               else: Wall
    Window --> extrude(-0.2) comp(f) { side: Reveal | bottom: Glass | top: NIL }
    Glass  --> color("#334") label("window")
    Roof   --> roofHip(17, 2.5)

Semantics (kept close to CGA so concepts from the literature transfer):

* A rule body is a sequence of operations on the current shape. A bare rule name hands
  a copy of the current shape to that rule; NIL drops it; split/comp consume it. A shape
  that is not consumed is emitted as a leaf. A rule name without a definition is a
  terminal: the shape is emitted under that name.
* Scope: every shape has a local frame (origin, x/y/z axes) and size (sx, sy, sz).
  Faces have sz = 0 and a polygon in local xy; extrude() turns a face into a prism.
  Wall faces from comp(f): x along the wall, y up, z outward.
* split sizes: ``2.5`` absolute metres, ``'0.3`` fraction of the scope, ``~3`` floating
  (stretched so the split fills the scope). ``{ ... }*`` repeats as often as fits.
* comp(f) selectors: ``top``, ``bottom`` and each wall's tag from the data (``street``,
  ``party``, ``side``); a wall falls back to ``side``, then ``all``. Unmatched faces are dropped.
* Names resolve in the shape's attributes (set(), comp's ``face`` tag, per-facade and
  per-lot overrides, attr defaults), then ``scope.sx/sy/sz``.
* label("window") marks a leaf as a semantic element; report(k, v) attaches properties.
* rand()/pick() are seeded from the lot id and the shape's derivation path, so a model
  rebuilds identically and editing one building never re-rolls its neighbours.

Physical constraints (applied to every lot before any rule runs, see sound_footprint and
lots.tag_lots): nothing narrower than MIN_WIDTH (1 m) is a building or a wall, so footprint
spikes and slivers are removed and a footprint that pinches below 1 m becomes separate lots;
a wall closer than MIN_WIDTH to another building is a party wall (no doors or windows open
onto a gap nobody can stand in). Without these, the two sides of a spike were laid out as two
facades and their doors and windows landed on top of each other.
Rules can also test the space in front of a wall shape (CGA-style occlusion query):
``clearance()`` is the free horizontal distance (m, capped at 10) in front of the current face,
up to the nearest wall of this building or of a neighbour (0 if another building stands there),
and ``depth()`` is how deep this building is behind the face, both measured at 10 %, 50 % and 90 %
of its width; ``ground()`` / ``ground("high")`` is the lowest / highest street ground in front of
the face relative to its bottom edge (0 without a terrain), so rules can lift openings onto the
street on a slope; e.g. ``Window --> case clearance() < 1 or depth() < 1: Wall else: ...`` keeps
openings out of acute inner corners (the two walls too close for a window on each) and out of
wedge tips (no room behind the window).
"""
from __future__ import annotations

import ast
import hashlib
import math
import operator
import random
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from lark import Lark, Transformer
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient

GRAMMAR = r"""
start: (attr_decl | rule)*
attr_decl: "attr" NAME "=" expr
rule: NAME "-->" (cases | body)
cases: case+ "else" ":" body
case: "case" expr ":" body
body: op*
op: NAME "(" [args] ")" [block]    -> call
  | "NIL"                           -> nil
  | NAME                            -> succ
args: expr ("," expr)*
block: "{" item ("|" item)* "}"
item: size ":" body                 -> part
    | "{" item ("|" item)* "}" "*"  -> repeat
size: "~" factor                    -> floating
    | "'" factor                    -> relative
    | expr                          -> absolute
?expr: or_test
?or_test: and_test ("or" and_test)*
?and_test: not_test ("and" not_test)*
?not_test: "not" not_test           -> not_
         | comparison
?comparison: arith (COMP arith)?
?arith: term (ADDOP term)*
?term: factor (MULOP factor)*
?factor: "-" factor                 -> neg
       | atom
?atom: NUMBER                       -> number
     | ESCAPED_STRING               -> string
     | "true"                       -> true
     | "false"                      -> false
     | NAME "(" [args] ")"          -> func
     | NAME ("." NAME)*             -> var
     | "(" expr ")"
COMP: "==" | "!=" | "<=" | ">=" | "<" | ">"
ADDOP: "+" | "-"
MULOP: "*" | "/" | "%"
NAME: /(?!(case|else|attr|NIL|and|or|not|true|false)\b)[A-Za-z_][A-Za-z0-9_]*/
COMMENT: /(\/\/|#)[^\n]*/
%import common.NUMBER
%import common.ESCAPED_STRING
%import common.WS
%ignore WS
%ignore COMMENT
"""

_PARSER = Lark(GRAMMAR, parser="earley")


class RuleError(Exception):
    """Invalid rule file or a rule that cannot be applied to its shape."""


# ---------------------------------------------------------------- parse tree -> tuples
def _fold(c):
    out = c[0]
    for i in range(1, len(c), 2):
        out = ("bin", str(c[i]), out, c[i + 1])
    return out


class _Build(Transformer):
    def start(self, items):
        attrs, rules = [], {}
        for it in items:
            if it[0] == "attr":
                attrs.append((it[1], it[2]))
            elif it[1] in rules:
                raise RuleError(f"rule {it[1]!r} is defined twice")
            else:
                rules[it[1]] = it[2]
        return attrs, rules

    def attr_decl(self, c): return ("attr", str(c[0]), c[1])
    def rule(self, c): return ("rule", str(c[0]), c[1])
    def cases(self, c): return ("cases", c[:-1], c[-1])
    def case(self, c): return (c[0], c[1])
    def body(self, c): return ("body", list(c))
    def call(self, c): return ("call", str(c[0]), c[1] or [], c[2])
    def nil(self, c): return ("nil",)
    def succ(self, c): return ("succ", str(c[0]))
    def args(self, c): return list(c)
    def block(self, c): return list(c)
    def part(self, c): return ("part", c[0][0], c[0][1], c[1][1])
    def repeat(self, c): return ("repeat", list(c))
    def floating(self, c): return ("float", c[0])
    def relative(self, c): return ("rel", c[0])
    def absolute(self, c): return ("abs", c[0])
    def or_test(self, c): return ("or", list(c))
    def and_test(self, c): return ("and", list(c))
    def not_(self, c): return ("not", c[0])
    def comparison(self, c): return ("cmp", str(c[1]), c[0], c[2])
    def arith(self, c): return _fold(c)
    def term(self, c): return _fold(c)
    def neg(self, c): return ("neg", c[0])
    def number(self, c): return ("const", float(c[0]))
    def string(self, c): return ("const", ast.literal_eval(str(c[0])))
    def true(self, c): return ("const", True)
    def false(self, c): return ("const", False)
    def func(self, c): return ("func", str(c[0]), c[1] or [])
    def var(self, c): return ("var", ".".join(map(str, c)))


# ---------------------------------------------------------------- expressions
_BIN = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "%": operator.mod, "==": operator.eq, "!=": operator.ne, "<": operator.lt,
        "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_FUNCS = {"min": min, "max": max, "abs": abs, "floor": math.floor, "ceil": math.ceil,
          "round": round, "sqrt": math.sqrt, "int": int, "float": float, "str": str,
          "sin": lambda d: math.sin(math.radians(d)), "cos": lambda d: math.cos(math.radians(d)),
          "tan": lambda d: math.tan(math.radians(d)), "iff": lambda c, a, b: a if c else b}


def _seed(*parts) -> random.Random:
    # hashlib, not hash(): str hashing is salted per process and would break reproducibility.
    return random.Random(int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big"))


CLEAR_REACH = 10.0   # m: clearance() looks this far


GROUND_OFFSET = 0.7     # m in front of the wall where ground() reads the street


def _ground(s, sample, how="low") -> float:
    """Street ground height in front of face shape `s`, relative to its bottom edge (m): the lowest
    ("low") or highest ("high") of points every <= 1 m across it, GROUND_OFFSET m out; 0 if unknown."""
    n = np.array(s.axes[2][:2], float)
    if sample is None or np.hypot(*n) < 0.5:
        return 0.0
    n /= np.hypot(*n)
    bottom = s.origin[2] + min(0.0, s.size[1] * s.axes[1][2])
    fs = np.linspace(0.05, 0.95, max(3, int(np.ceil(s.size[0]))))    # a long wall can hide a dip
    pts = np.array([(s.origin + f * s.size[0] * s.axes[0])[:2] + GROUND_OFFSET * n for f in fs])
    z = np.asarray(sample(pts), float)
    z = z[np.isfinite(z)]
    if not len(z):
        return 0.0
    return float((z.max() if how == "high" else z.min()) - bottom)


def _ray(s, walls, side, inside=None, reach=CLEAR_REACH) -> float:
    """Distance from face shape `s` to `walls` (2D lines) along its outward (side=+1) or inward (-1)
    horizontal normal, min over three points across it; 0 where the start lies inside `inside`."""
    n = side * np.array(s.axes[2][:2], float)
    if walls is None or np.hypot(*n) < 0.5:        # no walls known, or a horizontal face
        return reach
    n /= np.hypot(*n)
    best = reach
    for f in (0.1, 0.5, 0.9):
        c = s.origin + f * s.size[0] * s.axes[0] + 0.5 * s.size[1] * s.axes[1]
        p = c[:2] + 0.05 * n                       # just off the wall plane
        if inside is not None and inside.contains(shapely.Point(p)):
            return 0.0                             # in front of this wall stands another building
        hit = shapely.LineString([p, p + reach * n]).intersection(walls)
        if not hit.is_empty:
            best = min(best, shapely.Point(p).distance(hit) + 0.05)
    return best


class _Ctx:
    def __init__(self, attrs, shape, rng, occ=None):
        self.attrs, self.shape, self.rng = attrs, shape, rng
        self.occ = occ or {}         # walls (all outlines), own (this building's outline), others (neighbour areas)

    def lookup(self, name):
        if name in self.attrs:
            return self.attrs[name]
        if self.shape is not None and name in ("scope.sx", "scope.sy", "scope.sz"):
            return float(self.shape.size["xyz".index(name[-1])])
        raise RuleError(f"unknown name {name!r}")

    def eval(self, e):
        k = e[0]
        if k == "const":
            return e[1]
        if k == "var":
            return self.lookup(e[1])
        if k == "bin":
            a, b = self.eval(e[2]), self.eval(e[3])
            try:
                return _BIN[e[1]](a, b)
            except ZeroDivisionError:
                raise RuleError("division by zero") from None
        if k == "cmp":
            return _BIN[e[1]](self.eval(e[2]), self.eval(e[3]))
        if k == "and":
            return all(self.eval(x) for x in e[1])
        if k == "or":
            return any(self.eval(x) for x in e[1])
        if k == "not":
            return not self.eval(e[1])
        if k == "neg":
            return -self.eval(e[1])
        if k == "func":
            args = [self.eval(a) for a in e[2]]
            if e[1] == "rand":   # rand() in [0,1), rand(b) in [0,b), rand(a, b)
                lo, hi = (0.0, 1.0) if not args else (0.0, args[0]) if len(args) == 1 else args[:2]
                return self.rng.uniform(lo, hi)
            if e[1] == "ground":
                if self.shape is None:
                    raise RuleError("ground() needs a shape (not in attr defaults)")
                if args and args[0] not in ("low", "high"):
                    raise RuleError('ground() takes "low" (default) or "high"')
                return _ground(self.shape, self.occ.get("ground"), *args)
            if e[1] in ("clearance", "depth"):
                if self.shape is None:
                    raise RuleError(f"{e[1]}() needs a shape (not in attr defaults)")
                o = self.occ
                if e[1] == "clearance":
                    return _ray(self.shape, o.get("walls"), +1, o.get("others"))
                return _ray(self.shape, o.get("own"), -1)
            if e[1] == "pick":
                if not args:
                    raise RuleError("pick() needs at least one value")
                return self.rng.choice(args)
            if e[1] not in _FUNCS:
                raise RuleError(f"unknown function {e[1]}()")
            return _FUNCS[e[1]](*args)
        raise RuleError(f"bad expression {e!r}")


def _raw_name(e):
    if e[0] != "var":
        raise RuleError("expected a bare name")
    return e[1]


# ---------------------------------------------------------------- geometry
MIN_WIDTH = 1.0      # m: narrower than this is neither a building nor a wall (see module doc)


def _despike(g):
    """Drop ring vertices where the outline turns back on itself (out-and-back spikes, zero-width)."""
    if not isinstance(g, Polygon) or g.is_empty:
        return g

    def ring(c):
        c = list(np.asarray(c)[:-1, :2])
        changed = True
        while changed and len(c) > 3:
            changed = False
            for i in range(len(c)):
                a, b, d = c[i - 1], c[i], c[(i + 1) % len(c)]
                u, v = b - a, d - b
                nu, nv = np.hypot(*u), np.hypot(*v)
                if nu < 1e-9 or nv < 1e-9 or np.dot(u, v) / (nu * nv) < -0.99:
                    del c[i]
                    changed = True
                    break
        return c
    return Polygon(ring(g.exterior.coords), [ring(h.coords) for h in g.interiors])


def sound_footprint(poly: Polygon, min_width: float = MIN_WIDTH) -> list[Polygon]:
    """Physical constraint on a footprint: morphological opening by `min_width`.

    Removes spikes and slivers narrower than min_width; mitre joins keep square corners exact,
    so footprints without such parts come back unchanged up to collinear vertices (merged at
    5 cm, each would otherwise start its own facade). Returns the sound pieces, largest first,
    counter-clockwise; [] if nothing of the footprint is at least min_width wide.
    """
    r = min_width / 2

    def once(g):
        # mitre_limit 2: square corners stay exact, corners sharper than 60° are bevelled (a higher
        # limit re-grows long mitre spikes from sharp corners on the way back out)
        h = g.buffer(-r, join_style="mitre", mitre_limit=2).buffer(r, join_style="mitre", mitre_limit=2)
        h = shapely.make_valid(_despike(shapely.simplify(h, 0.05)))
        return [q for q in shapely.get_parts(h) if isinstance(q, Polygon) and q.area >= min_width * min_width]
    parts = once(shapely.make_valid(poly))
    for _ in range(6):              # to a fixed point: merging vertices can leave a new thin corner or neck
        nxt = [q for g in parts for q in once(g)]
        if len(nxt) == len(parts) and all(a.symmetric_difference(b).area < 1e-3 * a.area for a, b in zip(parts, nxt)):
            break
        parts = nxt
    return sorted((orient(q, 1.0) for q in parts), key=lambda q: -q.area)


@dataclass
class Lot:
    """One footprint polygon to generate from (projected metres)."""
    id: str
    polygon: Polygon
    base_z: float = 0.0
    attrs: dict = field(default_factory=dict)          # per-lot overrides of rule attrs
    facade_attrs: dict = field(default_factory=dict)   # facade id -> overrides (e.g. from a VLM)
    edge_tags: list | None = None                      # per edge of orient(polygon) exterior
    neighbours: object = None                          # nearby footprints (set by lots.tag_lots), for clearance()
    ground: object = None                              # callable: (N, 2) xy -> (N,) street ground z, for ground()
    base_known: bool = True                            # base_z came from the data (eave is then an absolute level)


@dataclass
class Shape:
    origin: np.ndarray
    axes: np.ndarray                 # rows: x, y, z unit vectors in world
    size: np.ndarray                 # sx, sy, sz
    poly: Polygon | MultiPolygon     # cross-section in local xy
    attrs: dict
    path: tuple = ()
    mesh: tuple | None = None        # (V local, F) for non-prismatic geometry
    edge_tags: tuple | None = None   # only on shapes still aligned with the lot footprint

    def but(self, **kw):
        kw.setdefault("attrs", dict(self.attrs))
        return replace(self, **kw)


@dataclass
class Leaf:
    vertices: np.ndarray   # world, float64
    faces: np.ndarray
    attrs: dict
    path: tuple


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polys(g):
    """Polygonal part of a geometry, or None if empty."""
    ps = [p for p in shapely.get_parts(g) if isinstance(p, Polygon) and p.area > 1e-8]
    return None if not ps else ps[0] if len(ps) == 1 else MultiPolygon(ps)


def _triangulate(poly):
    """Triangles (n,3,2), each counter-clockwise, covering poly (holes respected)."""
    tris = [t for p in shapely.get_parts(poly)
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p))]
    if not tris:
        return np.zeros((0, 3, 2))
    t = shapely.get_coordinates(np.array(tris)).reshape(-1, 4, 2)[:, :3]
    cw = _cross2(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) < 0
    t[cw] = t[cw][:, ::-1]
    return t


def _rings(poly):
    for p in shapely.get_parts(poly):
        p = orient(p, 1.0)          # exterior CCW, holes CW: solid always on the left
        for r in [p.exterior, *p.interiors]:
            yield np.asarray(r.coords)[:, :2]


def _local_mesh(s: Shape):
    if s.mesh is not None:
        return s.mesh
    t = _triangulate(s.poly)
    n = len(t)
    flat = np.concatenate([t.reshape(-1, 2), np.zeros((n * 3, 1))], axis=1)
    if s.size[2] == 0:
        return flat, np.arange(n * 3).reshape(-1, 3)
    h = s.size[2]
    top = flat + [0, 0, h]
    vs, fs, k = [flat, top], [np.arange(n * 3).reshape(-1, 3)[:, ::-1], n * 3 + np.arange(n * 3).reshape(-1, 3)], 6 * n
    for ring in _rings(s.poly):
        p, q = ring[:-1], ring[1:]
        m = len(p)
        quad = np.stack([np.c_[p, np.zeros(m)], np.c_[q, np.zeros(m)], np.c_[q, np.full(m, h)], np.c_[p, np.full(m, h)]], 1)
        vs.append(quad.reshape(-1, 3))
        base = k + 4 * np.arange(m)[:, None]
        fs.append(np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]))
        k += 4 * m
    return np.concatenate(vs), np.concatenate(fs)


def eave_lines(p: Polygon, eave_mask=None):
    """Eave edges of polygon p (oriented CCW): exterior edges flagged True in eave_mask
    (all, if the mask is missing, mismatched or all False) plus every courtyard ring."""
    p = orient(p, 1.0)
    ring = np.asarray(p.exterior.coords)[:, :2]
    mask = list(eave_mask) if eave_mask is not None and len(eave_mask) == len(ring) - 1 else None
    if mask is None or not any(mask):
        mask = [True] * (len(ring) - 1)
    segs = [ring[i:i + 2] for i in range(len(ring) - 1) if mask[i]]
    segs += [np.asarray(r.coords)[:, :2] for r in p.interiors]
    return shapely.multilinestrings([shapely.linestrings(sg) for sg in segs]), mask


def _hip_roof(poly, angle, maxrise, step, eave_mask=None):
    """Roof rising at `angle` from the eaves, capped at `maxrise`; plus gable walls.

    Height = slope x distance to the eave edges. Walls flagged False in `eave_mask`
    (party walls) are not eaves, so a terrace of houses gets one continuous pitched
    roof with gables on the party walls instead of a hip per house. Courtyard rings
    are always eaves. Ridges and valleys are kept sharp by inserting Voronoi vertices
    of the eave samples (an approximate medial axis) and the cap contour as vertices.

    ponytail: distance-to-segment field, not a straight skeleton: equal on convex plans,
    but reflex corners get cone patches instead of straight valleys.
    Returns ((V, F) roof, (V, F) gable walls), both in local coordinates.
    """
    slope = math.tan(math.radians(angle))
    roofs, gables = [], []
    for k, p in enumerate(shapely.get_parts(poly)):
        p = orient(p, 1.0)
        ring = np.asarray(p.exterior.coords)[:, :2]
        eaves, mask = eave_lines(p, eave_mask if k == 0 else None)

        def height(xy):
            return np.minimum(slope * shapely.distance(shapely.points(xy), eaves), maxrise)

        e_pts = shapely.get_coordinates(shapely.segmentize(eaves, step))
        b_pts = shapely.get_coordinates(shapely.segmentize(p, step).boundary)
        medial = shapely.get_coordinates(shapely.voronoi_polygons(shapely.multipoints(e_pts), only_edges=True))
        x0, y0, x1, y1 = p.bounds
        g = 3 * step
        gx, gy = np.meshgrid(np.arange(x0 + g / 2, x1, g), np.arange(y0 + g / 2, y1, g))
        cand = [b_pts, medial, np.c_[gx.ravel(), gy.ravel()]]
        if slope > 0 and maxrise < 1e8:
            cand.append(shapely.get_coordinates(shapely.segmentize(eaves.buffer(maxrise / slope).boundary, step)))
        pts = np.vstack(cand)
        inside = shapely.contains_xy(p.buffer(-1e-3), pts[:, 0], pts[:, 1])
        pts = np.unique(np.round(np.vstack([b_pts, pts[inside]]), 5), axis=0)
        tris = shapely.get_parts(shapely.delaunay_triangles(shapely.multipoints(pts)))
        keep = shapely.contains_xy(p, *shapely.get_coordinates(shapely.centroid(tris)).T)
        t = shapely.get_coordinates(tris[keep]).reshape(-1, 4, 2)[:, :3]
        cw = _cross2(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) < 0
        t[cw] = t[cw][:, ::-1]
        xy = t.reshape(-1, 2)
        roofs.append(np.c_[xy, height(xy)])
        for i in (i for i in range(len(ring) - 1) if not mask[i]):   # gable wall up to the roof line
            a, b = ring[i], ring[i + 1]
            L = float(np.hypot(*(b - a)))
            s = np.linspace(0, L, max(2, int(L / step) + 1))
            z = height(a + np.outer(s / L, b - a))
            if L < 0.05 or z.max() < 0.02:
                continue
            prof = _polys(shapely.make_valid(Polygon([(0, 0), (L, 0), *zip(s[::-1], z[::-1])])))
            if prof is None:
                continue
            tt = _triangulate(prof).reshape(-1, 2)
            gables.append(np.c_[a + np.outer(tt[:, 0] / L, b - a), tt[:, 1]])
    out = []
    for parts in (roofs, gables):
        V = np.concatenate(parts) if parts else np.zeros((0, 3))
        out.append((V, np.arange(len(V)).reshape(-1, 3)))
    return out


@lru_cache(maxsize=64)
def _asset(path: str):
    import trimesh
    m = trimesh.load(path, force="mesh")
    lo, hi = m.bounds
    return (m.vertices - lo) / np.where(hi - lo > 0, hi - lo, 1), np.asarray(m.faces), hi - lo


# ---------------------------------------------------------------- interpreter
class RuleSet:
    def __init__(self, text: str, base_dir: str | Path = "."):
        try:
            self.attrs, self.rules = _Build().transform(_PARSER.parse(text))
        except RuleError:
            raise
        except Exception as e:  # lark's parse/transform errors -> one error type for callers
            raise RuleError(str(e)) from None
        self.base_dir = Path(base_dir)

    @classmethod
    def load(cls, path: str | Path) -> "RuleSet":
        p = Path(path)
        return cls(p.read_text(encoding="utf-8"), p.parent)

    def generate(self, lot: Lot, start: str = "Lot", max_depth: int = 200,
                 max_leaves: int = 200_000) -> list[Leaf]:
        attrs = dict(lot.attrs)
        for name, expr in self.attrs:            # in order, so later defaults see overrides
            if name not in attrs:
                attrs[name] = _Ctx(attrs, None, _seed(lot.id, "attr", name)).eval(expr)
        attrs["lot"] = lot.id
        poly = orient(shapely.force_2d(lot.polygon), 1.0)
        x0, y0, x1, y1 = poly.bounds
        shape = Shape(np.array([x0, y0, lot.base_z]), np.eye(3), np.array([x1 - x0, y1 - y0, 0.0]),
                      affinity.translate(poly, -x0, -y0), attrs,
                      edge_tags=tuple(lot.edge_tags) if lot.edge_tags else ())
        self._lot, self._leaves, self._max_depth, self._max_leaves = lot, [], max_depth, max_leaves
        # occlusion queries: clearance() hits this building's outline or a neighbour's; depth() exits its own
        nb = lot.neighbours if lot.neighbours is not None and not lot.neighbours.is_empty else None
        self._occ = {"own": poly.boundary, "others": nb, "ground": lot.ground,
                     "walls": shapely.union_all([poly.boundary] + ([nb.boundary] if nb is not None else []))}
        self._apply(shape, start, 0)
        return self._leaves

    # -- control flow
    def _apply(self, s: Shape, name: str, depth: int):
        if depth > self._max_depth:
            raise RuleError(f"derivation deeper than {self._max_depth} at {'/'.join(s.path)}")
        s.path = s.path + (name,)
        rule = self.rules.get(name)
        if rule is None:
            return self._emit(s)
        if rule[0] == "cases":
            for i, (cond, body) in enumerate(rule[1]):
                if self._ctx(s, f"case{i}").eval(cond):
                    return self._run(s, body[1], depth)
            return self._run(s, rule[2][1], depth)
        self._run(s, rule[1], depth)

    def _ctx(self, s, tag):
        return _Ctx(s.attrs, s, _seed(self._lot.id, "/".join(s.path), tag), self._occ)

    def _run(self, s: Shape, ops, depth: int):
        consumed = False
        for k, op in enumerate(ops):
            if op[0] == "nil":
                consumed = True
            elif op[0] == "succ":
                self._apply(s.but(), op[1], depth + 1)
                consumed = True
            else:
                _, name, args, block = op
                ctx = self._ctx(s, k)
                if name in ("split", "comp"):
                    if block is None or len(args) != 1:
                        raise RuleError(f"{name}() needs one axis argument and a {{...}} block")
                    kids = (self._split if name == "split" else self._comp)(s, _raw_name(args[0]), block, ctx)
                    for child, body in kids:
                        self._run(child, body, depth + 1)
                    consumed = True
                else:
                    if block is not None:
                        raise RuleError(f"{name}() takes no block")
                    s = self._op(s, name, args, ctx)
        if not consumed:
            self._emit(s)

    def _emit(self, s: Shape):
        if len(self._leaves) >= self._max_leaves:
            raise RuleError(f"more than {self._max_leaves} leaves for lot {self._lot.id}")
        V, F = _local_mesh(s)
        if len(F):
            self._leaves.append(Leaf(s.origin + V @ s.axes, F, s.attrs, s.path))

    # -- shape operations
    def _op(self, s: Shape, name, args, ctx):
        if name == "set":
            s = s.but(); s.attrs[_raw_name(args[0])] = ctx.eval(args[1]); return s
        if name == "report":
            s = s.but(); s.attrs["report"] = {**s.attrs.get("report", {}), _raw_name(args[0]): ctx.eval(args[1])}
            return s
        a = [ctx.eval(x) for x in args]
        if name in ("color", "label"):
            s = s.but(); s.attrs[name] = str(a[0]); return s
        if name == "t":
            return s.but(origin=s.origin + np.array(a, float) @ s.axes)
        if name == "extrude":
            if s.mesh is not None or s.size[2] != 0:
                raise RuleError("extrude() needs a flat face")
            h = float(a[0])
            return s.but(origin=s.origin + min(h, 0.0) * s.axes[2], size=np.array([s.size[0], s.size[1], abs(h)]))
        if name == "roofHip":
            if s.mesh is not None or s.size[2] != 0:
                raise RuleError("roofHip() needs a flat face")
            if not 1 <= len(a) <= 3:
                raise RuleError("roofHip(angle[, max_rise[, step]])")
            angle, rise, step = (a + [1e9, 0.5][len(a) - 1:])[:3]
            mask = [t != "party" for t in s.edge_tags] if s.edge_tags else None
            (V, F), gable = _hip_roof(s.poly, float(angle), float(rise), float(step), mask)
            if len(gable[1]):   # gable walls keep the attributes current at roofHip (e.g. wall colour)
                self._emit(s.but(mesh=gable, path=s.path + ("gable",)))
            return s.but(mesh=(V, F), size=np.array([s.size[0], s.size[1], V[:, 2].max() if len(V) else 0.0]))
        if name == "i":
            V, F, ext = _asset(str((self.base_dir / str(a[0])).resolve()))
            depth = s.size[2] if s.size[2] > 0 else ext[2]   # zero-depth scope keeps the asset's own depth
            return s.but(mesh=(V * [s.size[0], s.size[1], depth], F))
        raise RuleError(f"unknown operation {name}()")

    def _split(self, s: Shape, axis, block, ctx):
        if axis not in ("x", "y", "z"):
            raise RuleError(f"split axis must be x, y or z, not {axis!r}")
        ax = "xyz".index(axis)
        if s.mesh is not None or (ax == 2 and s.size[2] == 0):
            raise RuleError(f"cannot split({axis}) this shape")
        x0, y0, x1, y1 = s.poly.bounds
        out = []
        for i, (a, b, body) in enumerate(split_intervals(block, float(s.size[ax]), ctx)):
            if b - a <= 1e-6:
                continue
            size = s.size.copy(); size[ax] = b - a
            poly, tags = s.poly, s.edge_tags
            if ax < 2:
                slab = box(a, y0 - 1, b, y1 + 1) if ax == 0 else box(x0 - 1, a, x1 + 1, b)
                poly, tags = _polys(s.poly.intersection(slab)), None
                if poly is None:
                    continue
                poly = affinity.translate(poly, -a * (ax == 0), -a * (ax == 1))
            out.append((s.but(origin=s.origin + a * s.axes[ax], size=size, poly=poly,
                              edge_tags=tags, path=s.path + (f"#{i}",)), body))
        return out

    def _comp(self, s: Shape, sel, block, ctx):
        if sel != "f":
            raise RuleError("only comp(f) is supported")
        if s.mesh is not None or s.size[2] == 0:
            raise RuleError("comp(f) needs a prism (extrude first)")
        table = {}
        for it in block:
            if it[0] != "part" or it[1] != "abs":
                raise RuleError("comp(f) items must be `selector: body`")
            table[_raw_name(it[2])] = it[3]

        def body_for(tag, wall):
            for key in ((tag, "side", "all") if wall else (tag, "all")):
                if key in table:
                    return table[key]

        out, X, Y, Z = [], *s.axes
        h = s.size[2]
        for tag, origin in (("bottom", s.origin), ("top", s.origin + h * Z)):
            if (b := body_for(tag, False)) is not None:
                c = s.but(origin=origin, size=np.array([s.size[0], s.size[1], 0.0]), path=s.path + (tag,))
                c.attrs["face"] = tag
                out.append((c, b))
        # still the building mass: its walls are facades. ponytail: a storey extruded from the
        # top face reuses these facade ids; qualify ids by storey if setbacks are modelled.
        on_lot = s.edge_tags is not None
        for ri, ring in enumerate(_rings(s.poly)):
            for ei in range(len(ring) - 1):
                p, q = ring[ei], ring[ei + 1]
                L = float(np.hypot(*(q - p)))
                if L < 0.05:
                    continue
                tag = s.edge_tags[ei] if on_lot and ri == 0 and ei < len(s.edge_tags) else "side"
                if (b := body_for(tag, True)) is None:
                    continue
                P = s.origin + p[0] * X + p[1] * Y
                ex = (q[0] - p[0]) * X / L + (q[1] - p[1]) * Y / L
                axes = np.array([ex, Z, np.cross(ex, Z)])
                c = s.but(origin=P, axes=axes, size=np.array([L, h, 0.0]), poly=box(0, 0, L, h),
                          edge_tags=None, path=s.path + (f"f{ri}.{ei}",))
                c.attrs["face"] = tag
                if on_lot:
                    fid = f"{self._lot.id}/f{ri}.{ei}"
                    c.attrs.update(facade=fid, facade_frame=(P, ex, Z), **self._lot.facade_attrs.get(fid, {}))
                out.append((c, b))
        return out


def split_intervals(block, total: float, ctx: _Ctx):
    """CGA-style split: [(start, end, body)] along a scope of length `total`.

    Absolute sizes are taken as given and cut off at the scope end; relative sizes
    are fractions of `total`; floating sizes share whatever is left in proportion.
    A repeat group is repeated round(rest/unit) times when it contains a floating
    item and floor(rest/unit) times otherwise (ponytail: CGA's exact repeat rule for
    mixed groups is not reproduced; this matches it for the common cases).
    """
    def resolve(it):
        kind, v = it[1], float(ctx.eval(it[2]))
        return ("abs" if kind == "rel" else kind, v * total if kind == "rel" else v, it[3])

    reps = [it for it in block if it[0] == "repeat"]
    if len(reps) > 1:
        raise RuleError("only one repeat group per split")
    outer = [resolve(it) for it in block if it[0] == "part"]
    n, group = 0, []
    if reps:
        if any(it[0] == "repeat" for it in reps[0][1]):
            raise RuleError("nested repeat groups are not supported")
        group = [resolve(it) for it in reps[0][1]]
        unit = sum(v for _, v, _ in group)
        rest = total - sum(v for _, v, _ in outer)
        if unit > 0 and rest > 0:
            n = round(rest / unit) if any(k == "float" for k, _, _ in group) else math.floor(rest / unit + 1e-9)
            n = min(max(n, 1), 10_000)
    flat = []
    for it in block:
        flat.extend(group * n if it[0] == "repeat" else [resolve(it)])
    fixed = sum(v for k, v, _ in flat if k != "float")
    floats = sum(v for k, v, _ in flat if k == "float")
    scale = max(total - fixed, 0.0) / floats if floats > 0 else 0.0
    out, pos = [], 0.0
    for kind, v, body in flat:
        w = min(v * scale if kind == "float" else v, total - pos)
        out.append((pos, pos + max(w, 0.0), body))
        pos += max(w, 0.0)
    return out
