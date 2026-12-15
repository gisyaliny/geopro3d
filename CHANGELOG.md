# Changelog

## 0.1.2 (2026-12-15)

- New rule file `gpr/us_campus.gpr` (US campus and downtown style, used for the WVU case).
- `docs/gpr.md`: syntax guide for GPR rule files.
- New notebook `docs/examples/demo_vlm_facades.ipynb`: the VLM facade step on Avignon street photos, from the
  recorded answers to facades before and after, with sample data in `docs/examples/data/fourbisseurs/`.

## 0.1.1 (2026-12-15)

- `geopro3d.export.preview`: interactive 3D view of a built model in Jupyter and Google Colab, with buildings
  optionally painted by a per-building value (flood level, walking time, ...).
- New notebook `docs/examples/demo_riverside.ipynb`: model, flood exposure and walking time, each shown in 3D.
- Quickstart notebook shows the model in 3D.

## 0.1.0 (2026-12-15)

First public release.

- Rule grammar (GPR) and interpreter; `Site` / `build` pipeline with run manifest and QA checks.
- LiDAR building parts and roof fitting; trees, land cover, street furniture and painted crossings.
- Facade parameters read from street photos by a vision-language model (schema-validated JSON, cached).
- Analyses: static flood exposure per building and door (`geopro3d.flood`); slope-aware walking time to bus
  stops (`geopro3d.walk`); VoxCity export (`geopro3d.voxel`, optional extra).
- Examples: quickstart notebook and an offline riverside case.
