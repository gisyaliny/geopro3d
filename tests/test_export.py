"""preview(): recolours walls and roofs by building, keeps openings, greys the terrain, sets an aerial camera."""
from types import SimpleNamespace

import numpy as np
import trimesh

from geopro3d.export import preview, write_glb


def _leaf(lot, color, mat, dx=0.0):
    b = trimesh.creation.box((2, 2, 2))
    return SimpleNamespace(vertices=b.vertices + [dx, 0, 1], faces=b.faces, attrs={"lot": lot, "color": color, "mat": mat})


def test_preview_colours(tmp_path):
    glb = tmp_path / "t.glb"
    leaves = [_leaf("a", "#dcc3a0", "wall"), _leaf("a", "#2c3539", "glass"), _leaf("b/p1", "#c9a27e", "wall_stone", 5)]
    ground = (np.array([[-5, -5, 0], [10, -5, 0], [10, 5, 0], [-5, 5, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    write_glb(leaves, glb, np.zeros(3), extra_meshes=[("terrain", *ground, "#000000")])

    def colour(scene, name):
        return list(scene.geometry[name].visual.material.baseColorFactor[:3])

    s = preview(glb, {"a": "#ff0000"})
    assert colour(s, "a|#dcc3a0|wall") == [255, 0, 0]
    assert colour(s, "a|#2c3539|glass") == [0x2c, 0x35, 0x39]            # openings keep the rule colour
    assert colour(s, "b/p1|#c9a27e|wall_stone") == [0xe4, 0xe4, 0xe4]    # not in colors: light grey
    assert colour(s, "terrain") == [0x8c, 0x8c, 0x84]
    assert s.camera_transform[1, 3] > s.bounds[1, 1]                    # camera above the scene (Y-up)
    assert colour(preview(glb), "a|#dcc3a0|wall") == [0xdc, 0xc3, 0xa0]  # no colors: rule colours unchanged
