
from rasterio.transform import from_origin


from geopro3d.flood import door_window


def test_door_grid_coverage():
    transform = from_origin(0, 10, 0.5, 0.5)
    shape = (20, 30)
    for east, north in [(-2.6, 5), (5, 13), (-0.1, 5), (15, 5), (5, 0)]:
        assert door_window(transform, shape, east, north) is None
    assert door_window(transform, shape, 0, 10) == (slice(0, 5), slice(0, 5))
    assert door_window(transform, shape, 14.9, 0.1) == (slice(15, 20), slice(25, 30))
    assert door_window(transform, shape, 5, 5) == (slice(6, 15), slice(6, 15))


if __name__ == "__main__":
    test_door_grid_coverage()
    print("ok test_door_grid_coverage")
