# Changelog

## 0.1.0 (2026-12-15)

First public release.

- Rule grammar (GPR) and interpreter; `Site` / `build` pipeline with run manifest and QA checks.
- LiDAR building parts and roof fitting; trees, land cover, street furniture and painted crossings.
- Facade parameters read from street photos by a vision-language model (schema-validated JSON, cached).
- Analyses: static flood exposure per building and door (`geopro3d.flood`); slope-aware walking time to bus
  stops (`geopro3d.walk`); VoxCity export (`geopro3d.voxel`, optional extra).
- Examples: quickstart notebook and an offline riverside case.
