## Submission

This is a new package. It is an R interface, through 'reticulate', to the Python library 'geopro3d' by the same author.

* Nothing is downloaded when the package is installed, loaded or checked. The Python library is declared with
  `reticulate::py_require()` in `.onLoad()` and is only resolved when the user first builds a model.
* Examples that need Python run only when the library is already loaded (`@examplesIf`). Tests that need it are
  skipped on CRAN. Input checks and data handling are tested without Python.
* The vignette shows output computed beforehand, for the same reason.
* Files are written only to folders given by the user; examples and tests use `tempfile()`.

## Notes

* <https://escholarship.org/uc/item/05r820mz> may be reported as possibly invalid: the server answers automated
  requests with status 202 or 403. It opens in a browser and is the publisher's page of the cited report, which has
  no DOI.
