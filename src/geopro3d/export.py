"""Leaves -> GLB (appearance) and an element table (semantics), sharing ids."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from pyproj import Transformer

Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)   # glTF is Y-up


def _rgba(hex_color: str):
    h = hex_color.lstrip("#")
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [255]


def write_glb(leaves, path, origin, extra_meshes=()):
    """One node per (lot, colour, roughness, render material); node name "lot|colour|mat".

    ponytail: element identity lives in the element table, not per-triangle in the GLB;
    add EXT_mesh_features when the viewer needs to pick single windows.
    """
    groups = defaultdict(list)
    for lf in leaves:
        key = (lf.attrs.get("lot", "?"), lf.attrs.get("color", "#cccccc"), float(lf.attrs.get("rough", 0.85)),
               str(lf.attrs.get("mat", "wall")))
        groups[key].append(lf)
    scene = trimesh.Scene()
    for (lot, color, rough, mat), lfs in sorted(groups.items()):
        V, F, k = [], [], 0
        for lf in lfs:
            V.append(lf.vertices); F.append(lf.faces + k); k += len(lf.vertices)
        _add(scene, np.concatenate(V), np.concatenate(F), origin, color, rough, f"{lot}|{color}|{mat}")
    for name, V, F, color in extra_meshes:
        _add(scene, V, F, origin, color, 0.95, name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)


RECOLOUR = ("wall", "stone", "roof")      # materials a building colour replaces; glass, doors, shutters keep theirs


def preview(glb, colors: dict | None = None, ground: str = "#8c8c84", tilt: float = 45.0, turn: float = -30.0):
    """A built GLB as a trimesh.Scene for a quick look: `preview(path).show()` is an interactive three.js view
    in Jupyter and Google Colab (no textures; rule colours).

    colors: {building id: "#rrggbb"} paints that building's walls and roofs, e.g. by an analysis result;
    buildings not in the dict turn light grey so the coloured ones stand out. Node names are
    "lot|colour|material" (write_glb); a LiDAR part "id/..." counts as building "id".
    tilt, turn: camera angles in degrees (down from horizontal, around the vertical). The notebook viewer
    lights the scene from the camera, so a side view leaves the ground dark; the default is an oblique aerial.
    Each show() embeds the whole mesh in the notebook: fine for a block, slow for a district (> ~200k triangles).
    """
    scene = trimesh.load(glb, force="scene")
    for name, geom in scene.geometry.items():
        if name == "terrain":
            hexc = ground
        elif colors is not None and name.count("|") == 2 and name.split("|")[2].startswith(RECOLOUR):
            hexc = colors.get(name.split("|")[0].split("/")[0], "#e4e4e4")
        else:
            continue
        geom.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=_rgba(hexc), metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True))
    scene.set_camera(angles=(-np.radians(tilt), np.radians(turn), 0), distance=0.9 * float(np.linalg.norm(scene.extents)),
                     center=scene.bounds.mean(axis=0))
    return scene


def _add(scene, V, F, origin, color, rough, name):
    m = trimesh.Trimesh((V - origin) @ Z_UP_TO_Y_UP.T, F, process=True)
    m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=_rgba(color), metallicFactor=0.0, roughnessFactor=rough, doubleSided=True))
    scene.add_geometry(m, node_name=name, geom_name=name)


def element_table(leaves, crs: str, path=None) -> dict:
    """GeoJSON of labelled leaves: one feature per element, with facade-local extents.

    u is metres along the wall from its start vertex, v metres above the wall base.
    `source` is "procedural" unless a rule or override set it (e.g. "observed").
    """
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    feats = []
    for lf in leaves:
        label = lf.attrs.get("label")
        if label is None:
            continue
        c = lf.vertices.mean(axis=0)
        lon, lat = to_wgs.transform(c[0], c[1])
        props = {"id": f"{lf.attrs.get('lot')}/{'/'.join(lf.path)}", "lot": lf.attrs.get("lot"),
                 "facade": lf.attrs.get("facade"), "face": lf.attrs.get("face"), "label": label,
                 "source": lf.attrs.get("source", "procedural"), "evidence": lf.attrs.get("evidence"),
                 "z0": round(float(lf.vertices[:, 2].min()), 2), "z1": round(float(lf.vertices[:, 2].max()), 2),
                 **lf.attrs.get("report", {})}
        if "facade_frame" in lf.attrs:
            P, ex, ey = lf.attrs["facade_frame"]
            u, v = (lf.vertices - P) @ ex, (lf.vertices - P) @ ey
            props.update(u0=round(float(u.min()), 2), u1=round(float(u.max()), 2),
                         v0=round(float(v.min()), 2), v1=round(float(v.max()), 2))
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat, float(c[2])]},
                      "properties": props})
    fc = {"type": "FeatureCollection", "features": feats}
    if path:
        Path(path).write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    return fc
