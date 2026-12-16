# These need no Python.
test_that("gp_site checks its inputs", {
  data <- gp_example_data()
  expect_s3_class(gp_site(data, tempfile(), "EPSG:32617"), "gp_site")
  expect_error(gp_site(tempdir(), tempfile(), "EPSG:32617"), "missing input")
  expect_error(gp_site(data, tempfile(), "EPSG:32617", attrs = 1), "attrs")
  expect_error(gp_site(data, tempfile(), "EPSG:32617", lidar = data.frame(x = 1)), "lidar")
  expect_error(gp_site(data, tempfile(), "EPSG:32617", rules = "nope.gpr"), "rule file")
  expect_output(print(gp_site(data, tempfile(), "EPSG:32617")), "EPSG:32617")
})

test_that("attributes are cleaned", {
  expect_null(clean_attrs(NULL))
  expect_identical(clean_attrs(list(eave = 9, floors = 3, usage = NA, x = NULL)), list(eave = 9, floors = 3L))
})

test_that("results become one row per building", {
  x <- list(b0 = list(touch = 0.9, door = NULL), b1 = list(touch = NULL, door = 2))
  expect_equal(by_building(x, c(wall_m = "touch", door_m = "door")),
               data.frame(id = c("b0", "b1"), wall_m = c(0.9, NA), door_m = c(NA, 2)))
})

test_that("a model is needed before reading it", {
  site <- gp_site(gp_example_data(), tempfile(), "EPSG:32617")
  expect_error(gp_preview(site), "gp_build")
})
