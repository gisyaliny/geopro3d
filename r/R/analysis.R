# {id: {field: value or NULL}} -> data frame with one row per building
by_building <- function(x, fields) {
  col <- function(f) {
    v <- lapply(unname(x), function(b) if (is.null(b[[f]])) NA else b[[f]])
    unlist(v)
  }
  data.frame(id = names(x), stats::setNames(lapply(fields, col), names(fields)), stringsAsFactors = FALSE)
}

#' Static river flooding per building and door
#'
#' Raises a water surface step by step and finds the first level at which water
#' that is connected to the river reaches each building and each door.
#' Buildings block the water. Flow, timing, rainfall, drains and basements are
#' not modelled.
#'
#' @param site A site that has been built with [gp_build()].
#' @param surface Reference water-surface elevation in metres: one number, or a
#'   matrix on the grid of `terrain.tif` (first row is north), such as
#'   `terra::as.matrix(r, wide = TRUE)`.
#' @param river Where the water starts: an `sf` or `sfc` polygon, or a WKT
#'   string in the site's coordinate reference system.
#' @param lo,hi Range of water-level offsets to test, in metres relative to
#'   `surface`.
#' @return A list with `buildings`, a data frame, and `summary`, a list. The
#'   columns of `buildings` are `id`; `wall_m`, the offset at which water
#'   reaches the walls; `door_m`, the offset at which the first door gets wet;
#'   and `margin_m`, the height of the lowest ground at the walls above
#'   `surface`. `NA` means not reached up to `hi`. Files are written in
#'   `out/flood`.
#' @examplesIf geopro3d::gp_available()
#' site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
#'                 attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
#' run <- gp_build(site)
#' river <- paste("POLYGON ((500000 4400000, 500009 4400000, 500009 4400080,",
#'                "500000 4400080, 500000 4400000))")
#' gp_flood(site, surface = 241, river = river, lo = -1, hi = 6)$buildings
#' @export
gp_flood <- function(site, surface, river, lo = -6, hi = 6) {
  model_file(site, "elements.geojson")
  py <- py_site(site)
  if (inherits(river, c("sf", "sfc"))) {
    g <- sf::st_geometry(river)
    if (!is.na(sf::st_crs(g))) g <- sf::st_transform(g, site$crs)
    river <- sf::st_as_text(sf::st_union(g), digits = 15)
  }
  if (!is.matrix(surface)) {
    stopifnot(is.numeric(surface), length(surface) == 1)
    r <- reticulate::import("rasterio")$open(file.path(site$data, "terrain.tif"))
    surface <- matrix(as.numeric(surface), r$height, r$width)
    r$close()
  }
  storage.mode(surface) <- "double"
  res <- py_module("flood")$build(py, surface, reticulate::import("shapely")$from_wkt(river), lo = lo, hi = hi)
  list(buildings = by_building(res$buildings, c(wall_m = "touch", door_m = "door", margin_m = "margin")),
       summary = res$summary)
}

#' Walking time to the nearest bus stop
#'
#' Walking time from every building to the nearest bus stop on the street and
#' path network. Walking speed depends on slope (Tobler's hiking function).
#'
#' @param site A site from [gp_site()]. Its data folder also needs
#'   `lc_roads.json`, the walking network, with a column `nature` that has the
#'   road type (for OpenStreetMap data, the value of `highway`).
#' @param stops Data frame of bus stops with columns `x` and `y` in the site's
#'   coordinate reference system and, optionally, `id`. They replace the bus
#'   stops in `out/furniture/furniture.geojson`. With `NULL`, that file is used
#'   as it is.
#' @return A list with `buildings`, a data frame, and `summary`, a list. The
#'   columns of `buildings` are `id`, `minutes`, `metres`, `climb_m` and `stop`;
#'   `NA` means that no stop can be reached. Files are written in `out/walk`,
#'   including the routes.
#' @references Tobler, W. (1993). Three presentations on geographical analysis
#'   and modeling. National Center for Geographic Information and Analysis,
#'   Technical Report 93-1. <https://escholarship.org/uc/item/05r820mz>
#' @examplesIf geopro3d::gp_available()
#' site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
#'                 attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
#' gp_walk(site, stops = data.frame(x = 500118, y = 4400024))$buildings
#' @export
gp_walk <- function(site, stops = NULL) {
  net <- file.path(site$data, "lc_roads.json")
  if (!file.exists(net)) stop("missing the walking network: ", net, call. = FALSE)
  py <- py_site(site)
  if (!is.null(stops)) write_stops(site, stops)
  res <- py_module("walk")$build(py)
  list(buildings = by_building(res$buildings, c(minutes = "min", metres = "m", climb_m = "climb_m", stop = "stop")),
       summary = res$summary)
}

# Replace the bus stops in out/furniture/furniture.geojson, keeping every other object.
write_stops <- function(site, stops) {
  if (!all(c("x", "y") %in% names(stops)) || !nrow(stops)) {
    stop("`stops` needs the columns x and y and at least one row", call. = FALSE)
  }
  ids <- if (is.null(stops$id)) paste0("stop", seq_len(nrow(stops))) else as.character(stops$id)
  path <- file.path(site$out, "furniture", "furniture.geojson")
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  json <- reticulate::import("json", convert = FALSE)
  old <- if (file.exists(path)) {
    f <- reticulate::py_to_r(json$loads(paste(readLines(path, encoding = "UTF-8", warn = FALSE), collapse = "\n")))$features
    Filter(function(i) !identical(i$properties$cat, "bus_stop"), f)
  }
  new <- lapply(seq_len(nrow(stops)), function(i) {
    xy <- as.numeric(c(stops$x[i], stops$y[i]))
    list(type = "Feature", properties = list(id = ids[i], cat = "bus_stop", x = xy[1], y = xy[2]),
         geometry = list(type = "Point", coordinates = xy))
  })
  txt <- reticulate::py_to_r(json$dumps(list(type = "FeatureCollection", features = c(old, new))))
  writeLines(txt, path, useBytes = TRUE)
}
