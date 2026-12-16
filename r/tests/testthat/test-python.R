# The whole pipeline, against values from the Python library's own riverside example.
test_that("build, flood, walk and preview work", {
  skip_on_cran()
  skip_if_not(gp_available(initialize = TRUE), "Python library geopro3d")
  site <- gp_site(gp_example_data(), tempfile("out_"), "EPSG:32617",
                  attrs = function(p) list(eave = p$height, floors = max(1, round(p$height / 3))))
  run <- gp_build(site)
  expect_equal(run$lots, 6)
  expect_length(run$lots_failed, 0)
  expect_equal(run$elements$roof, 6)

  river <- "POLYGON ((500000 4400000, 500009 4400000, 500009 4400080, 500000 4400080, 500000 4400000))"
  fl <- gp_flood(site, 241, river, lo = -1, hi = 6)$buildings
  expect_equal(fl$wall_m, c(0.9, 2.3, 3.5, 5.5, NA, NA))
  expect_error(gp_flood(site, matrix(241, 2, 2), river), "DTM")

  wk <- gp_walk(site, data.frame(x = 500118, y = 4400024))$buildings
  expect_equal(wk$minutes, c(1.27, 1.08, 0.79, 0.55, 0.32, 0.16))
  expect_equal(gp_walk(site, data.frame(x = 500012, y = 4400024))$summary$bus_stops, 1)

  f <- gp_preview(site, colors = c(b0 = "#c0392b"), open = FALSE)
  expect_gt(file.size(f), 1e5)

  skip_if_not_installed("sf")
  expect_equal(sum(gp_elements(site)$label == "window"), run$elements$window)
})

test_that("attrs can be column names", {
  skip_on_cran()
  skip_if_not(gp_available(initialize = TRUE), "Python library geopro3d")
  data <- gp_example_data()
  f <- file.path(data, "buildings.json")
  writeLines(gsub("\"height\"", "\"eave\"", readLines(f, warn = FALSE)), f)
  expect_equal(gp_build(gp_site(data, tempfile("out_"), "EPSG:32617"))$lots, 6)
})
