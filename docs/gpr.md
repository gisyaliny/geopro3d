# GPR rule files

GeoPro3D builds every building from a rule file written in **GPR** (GeoPro3D Procedural Rules), a
small shape grammar modelled on CGA. The data and the VLM only set attribute values. The rules
decide all of the geometry.

The package ships two rule files in `geopro3d/gpr/`:

| File | Style | Used for |
|---|---|---|
| `avignon.gpr` | French town houses: stone and render walls, shutters, tiled roofs, génoise cornice | Avignon (IGN BD TOPO + LiDAR HD + Panoramax photos); the default |
| `us_campus.gpr` | US campus / downtown: brick and concrete walls, no shutters, grey membrane roofs, storeys up to 5.5 m | WVU Morgantown transfer case |

Both files use the same grammar and produce the same element labels (`window`, `entrance`,
`shopfront`, `roof`, ...), so the element table, the flood analysis and the VLM harness work the
same way with either. Pick one with `Site(rules=...)` or `RuleSet.load(...)`:

```python
from geopro3d import RuleSet
from geopro3d.site import GPR, Site

rules = RuleSet.load(GPR / "us_campus.gpr")
site = Site(..., rules=GPR / "us_campus.gpr")
```

To write your own, copy one of these files next to your project and edit it. Paths inside a rule
file, such as `i("awning.obj")`, are resolved relative to the rule file's own folder.

## A minimal rule file

```
attr eave   = 9
attr floors = 3
attr colour = pick("#d9b48a", "#e8d3a9")

Lot    --> color(colour) extrude(eave) Mass
Mass   --> comp(f) { street: Facade | side: Facade | party: NIL | top: Roof | bottom: NIL }
Facade --> split(y) { 4: Ground | { ~3: Floor }* }
Floor  --> split(x) { { ~3.2: Bay }* }
Bay    --> case scope.sx > 2: split(x) { ~1: Wall | 1.1: Window | ~1: Wall }
           else: Wall
Window --> extrude(-0.2) comp(f) { side: Reveal | bottom: Glass | top: NIL }
Glass  --> color("#334") label("window")
Ground --> split(x) { ~1: Wall | 1.2: Door | ~1: Wall }
Door   --> color("#5b4636") label("entrance")
Roof   --> roofHip(30, 2.5) label("roof")
```

Run it on one footprint:

```python
from shapely.geometry import box
from geopro3d import Lot, RuleSet

rules = RuleSet(open("my.gpr").read())
lot = Lot("b1", box(0, 0, 12, 8), attrs={"eave": 10})
lot.edge_tags = ["street", "side", "side", "side"]       # usually set by geopro3d.lots.tag_lots
leaves = rules.generate(lot)
print(sorted({lf.attrs.get("label") for lf in leaves} - {None}))   # ['entrance', 'roof', 'window']
```

Derivation starts at the rule `Lot`. Its shape is the footprint polygon at `base_z`.

## Syntax

- `attr name = expression` declares an attribute and its default.
  - The data overrides a default per building: `Lot.attrs`, filled by your `attrs_fn`.
  - Observed values override it per facade: `Lot.facade_attrs`, filled by the VLM harness.
  - Defaults are evaluated once per building, in file order, so a later default can use an earlier one.
- `Name --> body` defines a rule. The body is a sequence of operations applied to the current shape.
- `Name --> case cond: body case cond: body else: body` picks the first branch whose condition is true.
- A bare rule name in a body passes a copy of the current shape to that rule.
- `NIL` drops the shape.
- A shape that is not consumed by a rule name, `NIL`, `split` or `comp` is emitted as a leaf (a mesh in the output).
- A name with no rule is a terminal: the shape is emitted under that name.
- Comments start with `//` or `#`.

### Expressions

- Numbers, `"strings"`, `true` and `false`.
- Operators `+ - * / %`, `== != < <= > >=`, `and or not`, and parentheses.
- Names are resolved first in the shape's attributes, then as `scope.sx`, `scope.sy`, `scope.sz`
  (the current shape's size in metres). Attributes are assigned in this order, and a later
  assignment wins:
  1. `attr` defaults, but only where the lot has no value;
  2. per-lot values (`Lot.attrs`);
  3. `face` and the per-facade overrides (`Lot.facade_attrs`), set on each wall by `comp(f)`;
  4. `set(...)` in the rules.
- Functions:

| Function | Meaning |
|---|---|
| `min max abs floor ceil round sqrt int float str` | as in Python |
| `sin cos tan` | argument in degrees |
| `iff(c, a, b)` | `a` if `c` else `b` |
| `rand()`, `rand(b)`, `rand(a, b)` | uniform number in [0, 1), [0, b) or [a, b) |
| `pick(v1, v2, ...)` | one of the values |
| `clearance()` | free distance (m, up to 10) in front of the current wall shape, up to this building's or a neighbour's wall; 0 if another building stands there |
| `depth()` | how deep the building is behind the current wall shape (m) |
| `ground()`, `ground("high")` | lowest or highest street ground in front of the wall shape, relative to its bottom edge (m); 0 without a terrain |

`rand()` and `pick()` are seeded from the lot id and the shape's derivation path. A model
therefore rebuilds identically, and editing one building never re-rolls its neighbours.
`clearance()`, `depth()` and `ground()` need a shape, so they cannot be used in `attr` defaults.

### Shape operations

| Operation | Effect |
|---|---|
| `extrude(h)` | Turn a flat face into a prism `h` m deep; a negative `h` goes inward (window and door reveals) |
| `comp(f) { sel: body \| ... }` | Split a prism into faces. Selectors: `top`, `bottom`, and each wall's tag (`street`, `party`, `side`). A wall with no matching selector falls back to `side`, then `all`; faces with no match are dropped. Wall faces have x along the wall, y up, z outward |
| `split(x\|y\|z) { size: body \| ... }` | Cut the shape along an axis. Sizes: `2.5` absolute metres, `'0.3` fraction of the scope, `~3` floating (stretched to fill). `{ ... }*` repeats a group as often as it fits; only one repeat group per split, and repeats cannot be nested |
| `roofHip(angle[, max_rise[, step]])` | Pitched roof on a flat top face, rising at `angle` degrees from the eaves and capped at `max_rise` m. Party walls are not eaves, so a terrace gets one continuous roof with gables |
| `i("file.obj")` | Replace the shape with a mesh asset scaled to the scope (relative to the rule file) |
| `t(dx, dy, dz)` | Move the shape in its local frame |
| `color("#rrggbb")` | Colour of the emitted leaves |
| `label("window")` | Mark the leaf as a semantic element. Labelled leaves become rows of `elements.geojson` |
| `set(name, expr)` | Set an attribute for this shape and everything derived from it |
| `report(key, expr)` | Attach a property to the element (e.g. `report(state, "shuttered")`) |

## Conventions the rest of the library relies on

These are not grammar rules, but the analysis modules and the VLM harness read them:

- **Element labels.** Both files emit `window`, `entrance`, `shopfront`, `shutter`, `signage`,
  `garage`, `awning` and `roof`. The library reads some of them by name:
  - `flood` reads `entrance` (the first door that gets wet);
  - `facilities` reads `entrance`, `shopfront` and `signage`;
  - `qa` reads `entrance`, `window` and `shopfront`;
  - `harness.describe_model` reads `window`, `entrance`, `shopfront`, `garage` and `shutter`.
- **Facade attributes.** `perceive.to_rule_attrs` writes these per-facade overrides:
  `floors`, `n_bays`, `bay_w`, `ground_type`, `n_shops`, `n_doors`, `shutters`, `shutter_color`,
  `wall_color`, `mat` and `awning`.
  - A rule file that should accept VLM observations needs to read them.
  - Quantities derived from them must be computed inside rules with `set(...)`, not as `attr`
    defaults, because defaults are evaluated once per building.
- **Ground storey.** Mark everything the ground storey produces with `set(level, "ground")`.
  `describe_model` uses this to tell ground-floor windows from upper ones on a sloping street.
- **Material classes.** `set(mat, ...)` takes one of `wall`, `wall_stone`, `stone`, `roof`,
  `glass`, `painted_wood`, `wood`, `metal` or `fabric`. It appears in the GLB node name
  (`lot|colour|material`). `preview()` recolours by it, and renderers can map it to materials.

## Physical constraints applied before any rule runs

- Footprint parts narrower than 1 m are removed (`rules.sound_footprint`).
- A wall closer than 1 m to another building is tagged `party` (`lots.tag_lots`).

Both files use `clearance()`, `depth()` and `ground()` to keep openings out of acute inner
corners and wedge tips, and to lift doors onto a sloping street.

## Limits

- `comp` supports only `comp(f)`.
- Repeat groups that mix absolute and floating sizes follow CGA in the common cases, not exactly.
- `roofHip` uses a distance field, not a straight skeleton, so reflex corners get cone-shaped
  patches instead of straight valleys.
