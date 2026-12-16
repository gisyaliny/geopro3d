# geopro3d for R

R interface to the Python library [geopro3d](https://github.com/gisyaliny/geopro3d): semantic, rule-based 3D city
models from footprints, roads, terrain and LiDAR.

```r
# install.packages("remotes")
remotes::install_github("gisyaliny/geopro3d", subdir = "r")
```

```r
library(geopro3d)
site <- gp_site(gp_example_data(), out = tempfile("out_"), crs = "EPSG:32617",
                attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
run <- gp_build(site)
gp_elements(site)      # every window, door and roof as an sf row
gp_preview(site)       # interactive 3D view
```

The first build downloads the Python library through 'reticulate' into a temporary environment. To use your own
environment, select it first with `reticulate::use_virtualenv()` and run `pip install "geopro3d>=0.1.2"` in it.

| Function | Purpose |
|---|---|
| `gp_site()` | Describe a site: data folder, coordinate system, attributes, rules, LiDAR |
| `gp_build()`, `gp_elements()`, `gp_preview()` | Build the model, read its elements, look at it |
| `gp_flood()` | Water level at which each building and door gets wet |
| `gp_walk()` | Walking time to the nearest bus stop |
| `gp_example_data()`, `gp_available()` | Example site; is the Python library there? |

`vignettes/geopro3d.Rmd` is made from `geopro3d.Rmd.orig` with
`knitr::knit("geopro3d.Rmd.orig", "geopro3d.Rmd")`, so that building the package needs no Python.
