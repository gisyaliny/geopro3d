"""Footprints -> Lots: projection, per-part ids, and wall tags (street / party / side)."""
from __future__ import annotations

import logging
from typing import Callable

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry.polygon import orient

from .rules import CLEAR_REACH, MIN_WIDTH, Lot, sound_footprint

log = logging.getLogger(__name__)


def load_lots(buildings, roads=None, *, id_field: str, attrs_fn: Callable[[dict], dict | None],
              crs: str = "EPSG:2154", street_dist: float = 12.0, party_gap: float = MIN_WIDTH) -> list[Lot]:
    """Read footprints (any OGR source) and return one Lot per polygon part.

    attrs_fn maps a feature's properties to rule attributes; it may return None to skip a
    building, and may include "base_z" (ground elevation of the lot).
    A wall is `party` when most of it is within `party_gap` m (default MIN_WIDTH) of another footprint,
    `street` when it faces a road centreline within `street_dist` m with no building in
    between, otherwise `side` (courtyard, back yard, open space).
    """
    b = gpd.read_file(buildings).to_crs(crs)
    ids, polys, props = [], [], []
    for _, row in b.iterrows():
        # physical constraint: spikes and slivers narrower than MIN_WIDTH are not building
        parts = [q for p in shapely.get_parts(shapely.force_2d(row.geometry)) for q in sound_footprint(p)]
        for k, p in enumerate(parts):
            ids.append(str(row[id_field]) if len(parts) == 1 else f"{row[id_field]}.{k}")
            polys.append(p)
            props.append({c: row[c] for c in b.columns if c != "geometry"})
    lots, skipped = [], 0
    for lid, poly, pr in zip(ids, polys, props):
        attrs = attrs_fn(pr)
        if attrs is None:
            skipped += 1
            continue
        known = "base_z" in attrs
        lots.append(Lot(lid, poly, float(attrs.pop("base_z", 0.0)), attrs, base_known=known))
    tag_lots(lots, read_roads(roads, crs) if roads is not None else None, street_dist, party_gap)
    log.info("%d lots, %d skipped by attrs_fn", len(lots), skipped)
    return lots


def read_roads(roads, crs: str):
    """Union of road centrelines in `crs`."""
    return shapely.union_all(shapely.force_2d(gpd.read_file(roads).to_crs(crs).geometry.values))


def tag_lots(lots: list[Lot], road=None, street_dist: float = 12.0, party_gap: float = MIN_WIDTH) -> None:
    """Set edge_tags on every lot (in place) from its neighbours among `lots` and the roads.

    Call again after lots are split or edited: tags depend on the neighbours.
    ponytail: buildings dropped by attrs_fn no longer count as neighbours.
    """
    polys = [orient(l.polygon, 1.0) for l in lots]
    tree = shapely.STRtree(polys)
    for i, lot in enumerate(lots):
        lot.polygon = polys[i]
        lot.edge_tags = _edge_tags(i, polys, tree, road, street_dist, party_gap)
        near = [polys[j] for j in tree.query(polys[i].buffer(CLEAR_REACH)) if j != i]
        lot.neighbours = shapely.union_all(near) if near else None    # for rules' clearance()


def _edge_tags(i, polys, tree, road, street_dist, party_gap):
    poly = polys[i]
    ring = np.asarray(poly.exterior.coords)[:, :2]
    others = [j for j in tree.query(poly.buffer(party_gap + 0.1)) if j != i]
    others_u = shapely.union_all([polys[j] for j in others]) if others else None
    near = [polys[j] for j in tree.query(poly.buffer(street_dist + 1)) if j != i]
    tags = []
    for p, q in zip(ring[:-1], ring[1:]):
        d = q - p
        L = float(np.hypot(*d))
        if L < 1e-6:
            tags.append("side")
            continue
        n = np.array([d[1], -d[0]]) / L          # outward normal of a CCW ring
        f = (np.arange(max(2, int(L / 0.5))) + 0.5) / max(2, int(L / 0.5))
        probe = p + f[:, None] * d + party_gap * n
        if others_u is not None and shapely.contains_xy(others_u, probe[:, 0], probe[:, 1]).mean() > 0.5:
            tags.append("party")
            continue
        tags.append("street" if road is not None and _faces_road(p + 0.5 * d + 0.3 * n, n, road, near, street_dist) else "side")
    return tags


def _faces_road(start, n, road, near, dist):
    line = shapely.shortest_line(shapely.Point(start), road)
    a, b = np.asarray(line.coords)
    if np.hypot(*(b - a)) > dist or np.dot(b - a, n) <= 0:
        return False
    return not any(line.intersects(p) for p in near)   # a building in between hides the road
