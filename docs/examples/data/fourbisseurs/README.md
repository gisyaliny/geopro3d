# Sample data: Rue des Fourbisseurs, Avignon

This is a small slice of the GeoPro3D street run, used by `../../demo_vlm_facades.ipynb`.
These files are **not** under the repository's MIT licence.

| File | Content | Source and licence |
|---|---|---|
| `lots.geojson` | 81 building parts (EPSG:2154). Footprints are split by LiDAR roof height; properties hold the fitted rule attributes | IGN BD TOPO and IGN LiDAR HD, [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) |
| `roads.geojson` | Road centrelines with names | IGN BD TOPO, Licence Ouverte 2.0 |
| `terrain.tif` | Street-level ground model, 0.5 m | Derived from IGN LiDAR HD, Licence Ouverte 2.0 |
| `crops/*.jpg` | Facade crops from street photos | [Panoramax](https://panoramax.fr), by JLZIMMERMANN, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The crops are adaptations of the original photos and are shared under the same licence |
| `views.json` | For each facade and photo: photo id, author, licence, date, crop file and the recorded VLM answer | The answers were produced by qwen3.8-flash-next-q6 on llama.cpp, temperature 0, seed 17, with `geopro3d.perceive.FACADE_PROMPT` and `FACADE_SCHEMA` |

The original photos are on the Panoramax instance `panoramax.openstreetmap.fr`. The photo id of
each crop is the part of its file name after `__`, and is also listed in `views.json`.
