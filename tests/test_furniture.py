"""Street furniture: tag mapping, de-duplication, OSM precedence, placement against footprints."""
import numpy as np
import shapely

from geopro3d import furniture as fu


def test_categories():
    assert fu.osm_category({"highway": "street_lamp"}) == ("street_light", "lamp")
    assert fu.osm_category({"amenity": "recycling"}) == ("waste", "container")
    assert fu.osm_category({"barrier": "bollard"}) == ("bollard", "bollard")
    assert fu.osm_category({"highway": "bus_stop", "public_transport": "platform"}) == ("bus_stop", "stop")
    assert fu.osm_category({"public_transport": "stop_position"}) is None
    assert fu.mly_category({"object_value": "object--trash-can"}) == ("waste", "detected")
    assert fu.mly_category({"object_value": "regulatory--no-entry--g1", "object_type": "trafficsign"})[0] == "traffic_sign"
    assert fu.mly_category({"object_value": "object--manhole"}) is None


def test_merge_dedups_and_prefers_osm_position():
    P = [{"cat": "street_light", "kind": "detected", "x": 0.0, "y": 0.0, "source": "mapillary", "id": "a"},
         {"cat": "street_light", "kind": "detected", "x": 1.0, "y": 0.0, "source": "mapillary", "id": "b"},
         {"cat": "street_light", "kind": "lamp", "x": 2.0, "y": 0.5, "source": "osm", "id": "n1"},
         {"cat": "street_light", "kind": "detected", "x": 30.0, "y": 0.0, "source": "mapillary", "id": "c"},
         # two different sign faces on one post stay two signs; the same face twice is one
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 5.0, "y": 5.0, "source": "mapillary", "id": "s1"},
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 5.5, "y": 5.0, "source": "mapillary", "id": "s2"},
         {"cat": "traffic_sign", "kind": "regulatory--no-parking--g1", "x": 5.0, "y": 5.2, "source": "mapillary", "id": "s3"}]
    out = fu.merge(P)
    lights = sorted((o for o in out if o["cat"] == "street_light"), key=lambda o: o["x"])
    assert len(lights) == 2
    assert lights[0]["sources"] == "mapillary+osm" and (lights[0]["x"], lights[0]["y"]) == (2.0, 0.5)
    assert len([o for o in out if o["cat"] == "traffic_sign"]) == 2


def test_place_moves_drops_and_mounts():
    block = shapely.box(0, 0, 20, 10)                                  # street along y < 0
    items = [{"cat": "street_light", "sources": "mapillary", "x": 5.0, "y": 0.5},      # 0.5 m inside: moved out
             {"cat": "traffic_sign", "sources": "mapillary", "x": 10.0, "y": 5.0},     # 5 m deep: dropped
             {"cat": "bench", "sources": "osm", "x": 10.0, "y": 5.0},                  # OSM: moved, kept
             {"cat": "street_light", "sources": "mapillary", "x": 5.0, "y": -4.0}]     # pole lamp
    kept = fu.place(items, block)
    assert len(kept) == 3
    lamp = kept[0]
    assert lamp["y"] < 0 and lamp["mount"] == "wall" and lamp["moved_m"] > 0
    assert kept[2]["mount"] == "ground" and kept[2]["wall_dist_m"] == 4.0


def test_sign_reliability_and_driver_signs():
    assert fu.sign_geometry(0, 0, np.empty((0, 2))) == (0, 0.0)
    n, span = fu.sign_geometry(0, 0, np.array([[10, 0], [10, 1], [10, -1]]))    # all from one spot
    assert n == 3 and span < 15 and not fu.sign_reliable(n, span)
    n, span = fu.sign_geometry(0, 0, np.array([[10, -5], [10, 0], [10, 5]]))    # a drive past: ~53 deg
    assert fu.sign_reliable(n, span)
    n, span = fu.sign_geometry(0, 0, np.array([[-10, 1], [-10, -1], [10, 0]]))  # seen from both sides (wraps)
    assert span > 170
    assert fu.car_only("regulatory--no-entry--g1") and fu.car_only("warning--road-bump--g1")
    assert not fu.car_only("regulatory--pedestrians-only--g1") and not fu.car_only("information--parking--g1")


def test_signs_cross_year_merge_and_posts():
    P = [{"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 0.0, "y": 0.0, "source": "mapillary", "id": "2017"},
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 6.0, "y": 0.0, "source": "mapillary", "id": "2021"},
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 30.0, "y": 0.0, "source": "mapillary", "id": "far"},
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 36.0, "y": 0.0, "source": "mapillary", "id": "far2"},
         {"cat": "traffic_sign", "kind": "regulatory--no-entry--g1", "x": 42.0, "y": 0.0, "source": "mapillary", "id": "far3"}]
    signs = fu.merge(P)
    assert len(signs) == 3          # 0/6 merge; 30/36/42 is a row, complete linkage keeps it from collapsing
    items = [{"cat": "traffic_sign", "kind": "a", "x": 0.0, "y": 0.0, "mount": "ground"},
             {"cat": "traffic_sign", "kind": "b", "x": 1.0, "y": 0.0, "mount": "ground"},       # same post
             {"cat": "traffic_sign", "kind": "c", "x": 20.0, "y": 0.0, "mount": "ground"},      # on the lamp
             {"cat": "street_light", "kind": "lamp", "x": 20.5, "y": 0.5, "mount": "ground"},
             {"cat": "traffic_sign", "kind": "d", "x": 50.0, "y": 0.0, "mount": "wall", "wall_xy": [50.0, 1.0]}]
    fu.posts(items)
    a, b, c, _, d = items
    assert a["post"] == b["post"] and (a["x"], b["x"]) == (0.5, 0.5) and {a["stack"], b["stack"]} == {0, 1}
    assert c["mount"] == "lamp" and (c["x"], c["y"]) == (20.5, 0.5)
    assert d["mount"] == "wall"
    names = {n.split("|")[2] for n, *_ in fu.meshes(items, lambda xy: np.zeros(len(xy)))}
    assert names == {"metal", "sign", "lamp"}
    # one pole for the shared post plus the lamp's pole: no post under the lamp sign or the wall sign
    poles = [m for m in (fu._shape(it, __import__("trimesh")) for it in (a, b, c, d))]
    assert [len(p) for p in poles] == [2, 1, 1, 1] or [len(p) for p in poles] == [1, 2, 1, 1]


def test_meshes_stand_on_ground():
    items = [{"cat": c, "kind": "x", "x": 3.0 * i, "y": -3.0, "mount": "ground"} for i, c in enumerate(fu.CATS)]
    parts = fu.meshes(items, lambda xy: np.full(len(xy), 100.0))
    zmin = min(V[:, 2].min() for _, V, _, _ in parts)
    assert abs(zmin - 100.0) < 1e-6 and {n.split("|")[0] for n, *_ in parts} == {"furniture"}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_sign_style_facing_and_tree_library():
    from rasterio.transform import from_origin
    from geopro3d import tree_library as tl
    assert fu.sign_style("warning--crossroads--g1") == ("triangle", "sign")
    assert fu.sign_style("regulatory--no-entry--g1") == ("disc", "sign")
    assert fu.sign_style("regulatory--keep-right--g1") == ("disc", "sign_blue")
    assert fu.sign_style("information--parking--g1") == ("square", "sign_blue")
    road = np.zeros((20, 20), bool)
    road[:, 15:] = True                                        # carriageway east of x = 7.5 m
    items = [{"cat": "bench", "x": 2.0, "y": 5.0, "mount": "ground"},
             {"cat": "street_light", "x": 3.0, "y": 5.0, "mount": "wall", "wall_xy": [3.0, 6.0]}]
    fu.facing(items, road, from_origin(0, 10, 0.5, 0.5))
    assert abs(items[0]["face"]) < 0.2                         # bench fronts the street (east)
    assert abs(items[1]["face"] + np.pi / 2) < 1e-6            # wall lamp faces away from its wall (south)
    for mesh in tl.prototypes(0):                              # normalised: crown radius <= 1, height <= 1
        assert np.abs(mesh.verts[:, :2]).max() <= 1 + 1e-9 and mesh.verts[:, 2].max() <= 1 + 1e-9
    assert tl.form_of(10, 5) == 0 and tl.form_of(20, 4) == 2
