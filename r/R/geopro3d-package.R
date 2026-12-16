#' @section Python:
#' The models are built by the Python library `geopro3d`. The package declares
#' it with [reticulate::py_require()], so when no Python environment has been
#' chosen, 'reticulate' prepares a temporary one (it downloads Python packages,
#' about 200 MB, the first time a model is built; nothing is downloaded when the
#' package is installed or attached). To use your own environment, select it
#' before the first call, e.g. with [reticulate::use_virtualenv()], and run
#' `pip install "geopro3d>=0.1.2"` in it.
#' @keywords internal
"_PACKAGE"

PY_SPEC <- "geopro3d>=0.1.2,<0.2"

.onLoad <- function(libname, pkgname) {
  reticulate::py_require(PY_SPEC, python_version = ">=3.10")
}

# Import geopro3d.<name>, with one message that says what to do when it is missing.
py_module <- function(name) {
  tryCatch(
    reticulate::import(paste0("geopro3d.", name)),
    error = function(e) {
      used <- tryCatch(reticulate::py_config()$python, error = function(e) NULL)
      stop("The Python library 'geopro3d' could not be loaded.\n",
           "Python in use: ", if (is.null(used)) "none found" else used, "\n",
           "Either install the library there: pip install \"", PY_SPEC, "\"\n",
           "or let 'reticulate' prepare an environment: unset RETICULATE_PYTHON and VIRTUAL_ENV ",
           "and restart R (needs the internet the first time).\n",
           "Python said: ", conditionMessage(e), call. = FALSE)
    }
  )
}

#' Is the Python library available?
#'
#' @param initialize If `FALSE` (the default), only look at a Python session
#'   that is already running, so nothing is started or downloaded. If `TRUE`,
#'   start Python, which may download the library the first time.
#' @return `TRUE` or `FALSE`.
#' @examples
#' gp_available()
#' @export
gp_available <- function(initialize = FALSE) {
  if (!initialize && !reticulate::py_available()) return(FALSE)
  tryCatch({
    reticulate::import("geopro3d.site")
    TRUE
  }, error = function(e) FALSE)
}
