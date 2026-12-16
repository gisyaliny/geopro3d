# GeoPro3D

[![PyPI](https://img.shields.io/pypi/v/geopro3d.svg)](https://pypi.org/project/geopro3d/)
[![Python](https://img.shields.io/pypi/pyversions/geopro3d.svg)](https://pypi.org/project/geopro3d/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25258666.svg)](https://doi.org/10.5281/zenodo.25258666)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/gisyaliny/geopro3d/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gisyaliny/geopro3d/blob/main/docs/examples/demo_quickstart.ipynb)

**Semantic, rule-based 3D city models from open data.** GeoPro3D builds a city block from building footprints,
road centrelines and a terrain model, and optionally LiDAR points and street-level photos. Every window, door,
shopfront and roof in the output is a separate, georeferenced element with its building, facade, height range and data source,
so the model can be queried and used in urban analysis. It is not only a picture.

<p align="center">
  <img src="https://raw.githubusercontent.com/gisyaliny/geopro3d/main/images/wvu_aerial.jpg" alt="GeoPro3D model of the WVU downtown campus" width="760"><br>
  <sub>WVU downtown campus, Morgantown, WV, built from OpenStreetMap, USGS 3DEP LiDAR, NAIP and Mapillary.
  <a href="https://gisyaliny.github.io/wvu_3d_campus/">Interactive explorer</a>. Map data © OpenStreetMap contributors (ODbL).</sub>
</p>

## Table of contents

- [Why GeoPro3D?](#why-geopro3d)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Tutorials and worked cases](#tutorials-and-worked-cases)
- [Key features](#key-features)
- [Usage guide](#usage-guide)
- [Outputs](#outputs)
- [Limitations](#limitations)
- [Data sources and licences](#data-sources-and-licences)
- [Citation](#citation)
- [License](#license)

## Why GeoPro3D?

- **Geometry comes from rules, not from a neural network.** A grammar file (`.gpr`) turns attributes such as
  floors, bays, ground-floor use and wall material into geometry. The same inputs always give the same model, and
  you edit the model by changing parameters.
- **A vision-language model (VLM) only reads parameters.** When street photos are available, a VLM returns
  facade parameters as schema-validated JSON (floors, bays, shopfronts, material). It never writes geometry.
  Answers are cached by content hash, so reruns are reproducible.
- **Elements are data.** `elements.geojson` has one row per window, door, shopfront and roof, so questions like
  "which doors are below the 1 % flood level?" are table queries.
- **Open inputs, portable rules.** Nothing is tied to a country or vendor. The same `Site` runs on French
  IGN data (Avignon) and US open data (OSM, 3DEP, NAIP, Mapillary).

## Installation

```sh
pip install geopro3d
```

Python ≥ 3.10. The dependencies are NumPy, SciPy, Shapely ≥ 2.1, GeoPandas, Rasterio, pyproj, trimesh, Lark,
jsonschema, Pillow and Matplotlib; all have wheels for Windows, macOS and Linux.

Optional extras:

```sh
pip install "geopro3d[voxcity]"   # export to VoxCity voxels for its solar and view simulators
pip install "geopro3d[test]"      # pytest, to run the test suite
```

From source:

```sh
git clone https://github.com/gisyaliny/geopro3d.git
cd geopro3d
pip install -e ".[test]"
pytest
```

## Quick start

A site is a folder with three files in one projected CRS (metres): `buildings.json` (footprints), `roads.json`
(centrelines) and `terrain.tif` (ground DTM). `attrs_fn` maps your footprint fields to rule attributes.

```python
from geopro3d.site import Site, build

site = Site(data="my_site/data", out="my_site/out", crs="EPSG:32617",
            attrs_fn=lambda p: {"eave": p["height"], "floors": round(p["height"] / 3)})
run = build(site, use_lidar=False)     # -> my_site/out/site.glb, elements.geojson, run.json
print(run["elements"])                  # e.g. {'roof': 2, 'entrance': 5, 'window': 60, ...}
```

[`docs/examples/demo_quickstart.ipynb`](docs/examples/demo_quickstart.ipynb) creates a small synthetic site and
builds it end to end, with no downloads.

## Tutorials and worked cases

| Case | What it shows | Data |
|---|---|---|
| [Quickstart notebook](docs/examples/demo_quickstart.ipynb) ([Colab](https://colab.research.google.com/github/gisyaliny/geopro3d/blob/main/docs/examples/demo_quickstart.ipynb)) | Inputs, `Site`, `build`, the element table | synthetic, offline |
| [Riverside notebook](docs/examples/demo_riverside.ipynb) ([Colab](https://colab.research.google.com/github/gisyaliny/geopro3d/blob/main/docs/examples/demo_riverside.ipynb)) | Model, flood exposure per building and door, slope-aware walking time to a bus stop; each result painted on the 3D model | synthetic, offline |
| [Facades from street photos](docs/examples/demo_vlm_facades.ipynb) ([Colab](https://colab.research.google.com/github/gisyaliny/geopro3d/blob/main/docs/examples/demo_vlm_facades.ipynb)) | The VLM step on nine Avignon town houses: photo crops, the model's JSON answers, checks and consensus, rule attributes, facades before and after in 2D and 3D. Replays recorded answers, so no model server is needed | IGN BD TOPO and LiDAR HD, Panoramax photos (2.5 MB in this repository) |
| [`examples/riverside_case.py`](examples/riverside_case.py) | The riverside case as a script (also run by CI) | synthetic, offline |
| [WVU downtown campus](https://github.com/gisyaliny/wvu_3d_campus) ([explorer](https://gisyaliny.github.io/wvu_3d_campus/), [method page](https://gisyaliny.github.io/wvu_3d_campus/how-it-works.html)) | The full pipeline on real open data: LiDAR building parts and roofs, photo-read storeys and window spacing, trees, land cover, street furniture, crossings, flood comparison with FEMA, walking access | OSM, USGS 3DEP, NAIP, Mapillary, FEMA NFHL |

<p align="center">
  <img src="https://raw.githubusercontent.com/gisyaliny/geopro3d/main/images/riverside_flood_3d.png" alt="Buildings coloured by flood exposure" width="420">
  <img src="https://raw.githubusercontent.com/gisyaliny/geopro3d/main/images/riverside_walk_3d.png" alt="Buildings coloured by walking time" width="420"><br>
  <sub>Riverside notebook, interactive in Jupyter and Colab. Left: water level at which the first door gets wet
  (red &lt; 1 m, orange 1–3 m, yellow 3–6 m, grey dry). Right: walking time to the bus stop (purple longest).</sub>
</p>

Run the riverside case as a script:

```sh
python examples/riverside_case.py      # writes ./riverside_case/out/{model,flood,walk}
```

Expected output (abridged):

```
model: {'footprints': 6, 'lots': 6, 'elements': {'roof': 6, 'entrance': 19, 'window': 209, 'shutter': 252}, ...}
  b0: wall wet at d = 0.9 m, first door wet at d = 0.88 m
  ...
  b0: 1.27 min to the bus stop, 92 m, climb 9.2 m
```

<p align="center">
  <img src="https://raw.githubusercontent.com/gisyaliny/geopro3d/main/images/wvu_flood.jpg" alt="Static flood layer compared with FEMA" width="760"><br>
  <sub>WVU case: the static flood layer at the FEMA 1 % water level, compared with the FEMA AE zone
  (FEMA NFHL, public domain). Buildings with a door under water are outlined in red.</sub>
</p>

## Key features

| Module | Purpose |
|---|---|
| `geopro3d.rules` | GPR grammar parser and interpreter: lots → building, floors, bays, windows, doors, shopfronts, roofs |
| `geopro3d.site` | `Site` and `build`: one site end to end, with input hashes, timings and QA in `run.json` |
| `geopro3d.parts` | Split footprints into roof-height parts from LiDAR building points; fit roofs |
| `geopro3d.perceive`, `photos`, `harness` | Street photos → facade views → VLM JSON → consensus → per-facade rule attributes |
| `geopro3d.canopy`, `tree_library` | Individual trees (height, crown, crown base) from LiDAR vegetation |
| `geopro3d.landcover` | Ground classes from roads, NDVI, OSM areas and LiDAR |
| `geopro3d.furniture`, `crossings`, `facilities` | Street lights, benches, bins, signs, poles, painted crossings (OSM + Mapillary detections) |
| `geopro3d.flood` | Static inundation connected to a river; first water level at each wall and door |
| `geopro3d.walk` | Walking time to the nearest bus stop on a slope-aware network (Tobler hiking function) |
| `geopro3d.voxel` | Voxel grids, and export to VoxCity for solar and view simulation |
| `geopro3d.qa`, `export` | Physical checks (overlapping openings, floating walls, buried or floating doors, blank upper floors); GLB and element-table export |

## Usage guide

### 1. Describe the site

```python
from pathlib import Path
from geopro3d.site import Site, DEFAULT_RULES, GPR

site = Site(
    data=Path("my_site/data"),        # buildings.json, roads.json, terrain.tif (+ surface.tif for LiDAR use)
    out=Path("my_site/out"),
    crs="EPSG:26917",
    attrs_fn=my_attrs,                # footprint properties -> rule attributes; return None to skip
    id_field="id",
    rules=DEFAULT_RULES,              # avignon.gpr; or GPR / "us_campus.gpr", or your own .gpr file
    lidar=my_lidar,                   # optional: () -> (x, y, z, class) arrays in the site CRS
)
```

The rule attributes `attrs_fn` can return include `eave` (m above ground, or absolute with `base_z`), `floors` and
`usage`.

Two rule files ship with the package. [`avignon.gpr`](src/geopro3d/gpr/avignon.gpr) (the default) builds French
town houses. [`us_campus.gpr`](src/geopro3d/gpr/us_campus.gpr) builds US campus and downtown buildings and is the
one used for WVU. To write your own, see the GPR syntax guide in [docs/gpr.md](docs/gpr.md).

### 2. Build the model

```python
from geopro3d.site import build
run = build(site, use_lidar=True, out_dir=site.out / "model")
```

With LiDAR, footprints are split into parts at roof-height steps and roofs are fitted to the points. Optional
layers in `out/` (land cover, trees, furniture) are added to the model when present:

```python
from geopro3d import layers
layers.canopy(site)       # trees from LiDAR class 5    -> out/canopy/
layers.landcover(site)    # ground classes              -> out/landcover/
layers.furniture(site)    # OSM + Mapillary furniture   -> out/furniture/
```

The input files each layer reads are listed in [`layers.py`](src/geopro3d/layers.py).

### 3. Read facades from street photos (optional)

`geopro3d.perceive.VLM` talks to any OpenAI-compatible chat endpoint (for example llama.cpp `llama-server` or
Ollama's `/v1`) and caches every answer by a hash of model, prompt, schema and image bytes:

```python
from geopro3d.perceive import VLM
vlm = VLM(url="http://localhost:8080", model="your-vlm", cache_dir="my_site/vlm_cache")
```

`geopro3d.harness.run_street` selects photos for each facade, asks the VLM, checks the answers against the model
(for example the storey count), and writes per-facade rule attributes. The
[facades notebook](docs/examples/demo_vlm_facades.ipynb) walks through each step on recorded answers.

### 4. Analyse

```python
from geopro3d import flood, walk
fl = flood.build(site, water_surface, river_polygon, lo=-6, hi=6)   # out/flood/: per building and door
wk = walk.build(site)                                               # out/walk/: minutes to the nearest bus stop

from geopro3d.voxel import to_voxcity                               # pip install "geopro3d[voxcity]"
vc = to_voxcity(site, res=1.0)
```

### 5. Look at the model in 3D

```python
from geopro3d.export import preview
preview("my_site/out/model/site.glb").show()                       # interactive in Jupyter / Colab
preview("my_site/out/model/site.glb", {"b12": "#c0392b"}).show()   # paint buildings by any per-building value
```

`preview` uses trimesh's notebook viewer (three.js), so nothing extra needs installing. The colours come from
the rules (no textures). Each view embeds the whole mesh in the notebook, which works well for a block of a few
dozen buildings and becomes slow above about 200k triangles; for a district, open the GLB in Blender or a web viewer.

## Outputs

| File | Content |
|---|---|
| `<name>.glb` | The 3D model (glTF binary), opens in Blender, three.js, Cesium and most viewers |
| `elements.geojson` | One row per element: `label` (window, entrance, shopfront, roof, …), `lot` (building part), `facade`, `z0`/`z1` (height range), `source` and `evidence` |
| `run.json` | Input and rule hashes, counts, QA results, timings, software versions |
| `flood/flood.json` | Per building: water level at which the wall and the first door get wet; margin above the river level |
| `walk/walk.json` | Per building: walking minutes, metres, climb and route to the nearest bus stop |

## Limitations

- Facade detail comes from rules and from photo-read parameters. Where no photo covers a wall, its storeys and
  windows are rule defaults, and the `source` column in `elements.geojson` records that.
- The flood layer is a still water level connected to the river. It is not a hydrodynamic simulation: it has no
  flow, timing, rainfall or drainage.
- Walking times do not model kerbs, waits at crossings, sidewalk gaps or building entrances.
- Two rule files are bundled: Avignon town houses and a US campus variant. Other building styles need rule
  changes ([docs/gpr.md](docs/gpr.md)).

## Data sources and licences

GeoPro3D downloads nothing by itself. Your inputs keep their own licences. For example, OpenStreetMap data is
ODbL (keep the attribution), Mapillary imagery is CC BY-SA 4.0, and USGS 3DEP and FEMA NFHL data are public domain.
The US sign meshes in `geopro3d/assets/` are derived from a CC0 model (Blend Swap 18929).
The sample data in [`docs/examples/data/fourbisseurs/`](docs/examples/data/fourbisseurs/) is not MIT-licensed;
its own licences apply:
- footprints, roads and terrain: IGN BD TOPO and LiDAR HD, Licence Ouverte 2.0;
- photo crops: Panoramax, CC BY-SA 4.0, by JLZIMMERMANN.

## Citation

A manuscript describing GeoPro3D is in preparation. Until it is published, please cite the software archive on Zenodo:

```bibtex
@software{geopro3d,
  author = {Yang, Yalin},
  title  = {GeoPro3D: semantic, rule-based 3D city models from open data},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25258666},
  url    = {https://github.com/gisyaliny/geopro3d},
  year   = {2026}
}
```

This DOI covers all versions and resolves to the latest one. To make results reproducible, cite the DOI of the
version you used, listed on the [Zenodo page](https://doi.org/10.5281/zenodo.25258666); for 0.1.2 it is
[10.5281/zenodo.25258667](https://doi.org/10.5281/zenodo.25258667).

## License

Code: [MIT](LICENSE). Bundled assets: CC0. GeoPro3D's voxel export uses
[VoxCity](https://github.com/kunifujiwara/VoxCity) (MIT) as an optional dependency.
