#' Copy the example site
#'
#' A small synthetic site: six buildings on a slope beside a river, two streets
#' and a terrain model, in UTM zone 17N.
#'
#' @param dir Folder to create. The default is inside the session's temporary
#'   directory.
#' @return The path of the copied data folder, with `buildings.json`,
#'   `roads.json`, `lc_roads.json` and `terrain.tif`.
#' @examples
#' data_dir <- gp_example_data()
#' list.files(data_dir)
#' @export
gp_example_data <- function(dir = tempfile("riverside_")) {
  data <- file.path(dir, "data")
  dir.create(data, recursive = TRUE, showWarnings = FALSE)
  src <- system.file("extdata", "riverside", package = "geopro3d", mustWork = TRUE)
  file.copy(list.files(src, full.names = TRUE), data, overwrite = TRUE)
  data
}

#' Describe a site
#'
#' A site is a folder with three files in one projected coordinate reference
#' system, in metres: `buildings.json` (footprints), `roads.json` (road
#' centrelines) and `terrain.tif` (ground elevation).
#'
#' @param data Folder with the input files.
#' @param out Folder for the results.
#' @param crs Projected coordinate reference system, e.g. `"EPSG:32617"`.
#' @param attrs How to get rule attributes from the footprints. Either a
#'   character vector of columns in `buildings.json` that already have the
#'   names the rules expect, or a function that takes the properties of one
#'   footprint (a named list) and returns a named list of attributes, or `NULL`
#'   to skip that building. The main attributes are `eave` (eave height above
#'   ground, in metres), `floors` (number of floors) and `usage`.
#' @param lidar Optional LiDAR points: a data frame with columns `x`, `y`, `z`
#'   and `class` (ASPRS codes) in the site's coordinate reference system.
#' @param rules Rule file: `"avignon"` (French town houses) or `"us_campus"`
#'   (United States campus and downtown buildings), which ship with the Python
#'   library, or the path of your own `.gpr` file.
#' @param id_field Column with the building identifier.
#' @param name Name of the model file.
#' @return An object of class `gp_site`. Creating it does not start Python.
#' @examples
#' site <- gp_site(
#'   data = gp_example_data(),
#'   out = tempfile("out_"),
#'   crs = "EPSG:32617",
#'   attrs = function(p) list(eave = p$height, floors = max(1, round(p$height / 3)))
#' )
#' site
#' @export
gp_site <- function(data, out, crs, attrs = c("eave", "floors", "usage"),
                    lidar = NULL, rules = "avignon", id_field = "id", name = "site") {
  need <- file.path(data, c("buildings.json", "roads.json", "terrain.tif"))
  if (!all(file.exists(need))) {
    stop("missing input file(s): ", paste(need[!file.exists(need)], collapse = ", "), call. = FALSE)
  }
  if (!is.function(attrs) && !is.character(attrs)) {
    stop("`attrs` must be a function or a character vector of column names", call. = FALSE)
  }
  if (!is.null(lidar) && !all(c("x", "y", "z", "class") %in% names(lidar))) {
    stop("`lidar` needs the columns x, y, z and class", call. = FALSE)
  }
  if (!rules %in% c("avignon", "us_campus") && !file.exists(rules)) {
    stop("rule file not found: ", rules, call. = FALSE)
  }
  structure(
    list(data = normalizePath(data, "/"), out = normalizePath(out, "/", mustWork = FALSE), crs = crs,
         attrs = attrs, lidar = lidar, rules = rules, id_field = id_field, name = name),
    class = "gp_site"
  )
}

#' @export
print.gp_site <- function(x, ...) {
  cat("<gp_site> ", x$name, "\n  data:  ", x$data, "\n  out:   ", x$out, "\n  crs:   ", x$crs,
      "\n  rules: ", x$rules, "\n  lidar: ",
      if (is.null(x$lidar)) "none" else paste(nrow(x$lidar), "points"), "\n", sep = "")
  invisible(x)
}

# R attributes of one footprint -> what the rules expect: missing values dropped, whole numbers as integers
clean_attrs <- function(a) {
  if (is.null(a)) return(NULL)
  a <- as.list(a)
  a <- a[!vapply(a, function(v) is.null(v) || length(v) != 1 || is.na(v), logical(1))]
  if (!is.null(a$floors)) a$floors <- as.integer(round(a$floors))
  a
}

# gp_site -> geopro3d.site.Site
py_site <- function(site) {
  if (!inherits(site, "gp_site")) stop("`site` must come from gp_site()", call. = FALSE)
  S <- py_module("site")
  fn <- if (is.function(site$attrs)) {
    function(p) clean_attrs(site$attrs(p))
  } else {
    function(p) clean_attrs(p[intersect(site$attrs, names(p))])
  }
  rules <- if (site$rules %in% c("avignon", "us_campus")) {
    file.path(dirname(as.character(S$DEFAULT_RULES)), paste0(site$rules, ".gpr"))
  } else {
    site$rules
  }
  lidar <- if (!is.null(site$lidar)) {
    pts <- lapply(c("x", "y", "z", "class"), function(k) as.array(as.numeric(site$lidar[[k]])))
    function() pts
  }
  S$Site(data = site$data, out = site$out, crs = site$crs, attrs_fn = fn, id_field = site$id_field,
         rules = rules, lidar = lidar, name = site$name)
}
