model_file <- function(site, name) {
  f <- file.path(site$out, "model", name)
  if (!file.exists(f)) stop("no model in ", site$out, "; run gp_build(site) first", call. = FALSE)
  f
}

#' Build the 3D model
#'
#' Generates every building with the rules and writes, in `out/model`, the model
#' (`<name>.glb`, glTF binary), the element table (`elements.geojson`) and a
#' record of the run (`run.json`: hashes of the inputs and rules, counts,
#' checks and timings). A copy of the terrain with the ground under buildings
#' filled in from the street is cached as `terrain_street.tif` in the data folder.
#'
#' @param site A site from [gp_site()].
#' @return The run record, a named list. `elements` has the number of elements
#'   by label, `lots_failed` the buildings the rules could not generate, and
#'   `qa` the number of problems found by each physical check.
#' @details When the site has LiDAR points, footprints are split where the roof
#'   height changes and roofs are fitted to the points. Otherwise heights come
#'   from the `eave` attribute.
#' @seealso [gp_elements()], [gp_preview()]
#' @examplesIf geopro3d::gp_available()
#' site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
#'                 attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
#' run <- gp_build(site)
#' unlist(run$elements)
#' @export
gp_build <- function(site) {
  py <- py_site(site)
  py_module("site")$build(py, use_lidar = !is.null(site$lidar), out_dir = file.path(site$out, "model"))
}

#' Read the element table
#'
#' @param site A site that has been built with [gp_build()].
#' @return An `sf` data frame in longitude and latitude, with one row per
#'   window, door, shopfront, roof and other labelled element. Columns include
#'   `label`, `lot` (the building or building part), `facade`, `z0` and `z1`
#'   (bottom and top elevation, in metres) and `source`.
#' @examplesIf geopro3d::gp_available() && requireNamespace("sf", quietly = TRUE)
#' site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
#'                 attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
#' run <- gp_build(site)
#' table(gp_elements(site)$label)
#' @export
gp_elements <- function(site) {
  if (!requireNamespace("sf", quietly = TRUE)) stop("gp_elements() needs the 'sf' package", call. = FALSE)
  sf::st_read(model_file(site, "elements.geojson"), quiet = TRUE, stringsAsFactors = FALSE)
}

#' Look at the model in 3D
#'
#' Writes an interactive view of the model to an HTML file and, in an
#' interactive session, opens it. The colours come from the rules; there are no
#' textures. The whole mesh is embedded in the file, which suits a block of
#' buildings and becomes slow for a district. The page loads its viewer script
#' from the internet.
#'
#' @param site A site that has been built with [gp_build()].
#' @param colors Optional named character vector, `c(building_id = "#rrggbb")`,
#'   to paint buildings by a result. Buildings not named turn light grey.
#' @param file HTML file to write.
#' @param open Open the file in the viewer or browser?
#' @return The path of the HTML file, invisibly.
#' @examplesIf geopro3d::gp_available()
#' site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
#'                 attrs = function(p) list(eave = p$height, floors = round(p$height / 3)))
#' run <- gp_build(site)
#' gp_preview(site, colors = c(b0 = "#c0392b"))
#' @export
gp_preview <- function(site, colors = NULL, file = tempfile("geopro3d_", fileext = ".html"),
                       open = interactive()) {
  glb <- model_file(site, paste0(site$name, ".glb"))
  scene <- py_module("export")$preview(glb, if (!is.null(colors)) as.list(colors))
  html <- reticulate::import("trimesh.viewer.notebook")$scene_to_html(scene)
  writeLines(enc2utf8(html), file, useBytes = TRUE)
  if (open) getOption("viewer", utils::browseURL)(file)
  invisible(file)
}
