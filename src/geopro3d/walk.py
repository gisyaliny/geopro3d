"""Pedestrian access: slope-aware walking time from every building to the nearest bus stop.

    network     every way in data/lc_roads.json except motorways (OSM highway / BD TOPO nature): footways,
                paths, steps and streets (a street is assumed walkable along its sidewalk; OSM sidewalks
                drawn as separate ways are footways and join the network where they share nodes). Ways are
                cut at their shared vertices and densified every STEP_M m.
    slope       elevations from the LiDAR street DTM (site.street_dtm); edge time = length / Tobler speed,
                v = 6 exp(-3.5 |dz/dx + 0.05|) km/h (Tobler 1993), so uphill and downhill differ (directed graph).
                Steps: Tobler on the stair slope (no separate stair speed).
    access      a building's doors are unknown, so it is reached from the best network vertex within LINK_M of
                any point of its outline (sampled every STEP_M m), at the flat walking speed in a straight line.
    stops       bus stops from out/furniture/furniture.geojson (cat bus_stop), snapped to the network within LINK_M.
    route       multi-source Dijkstra from all stops on the reversed graph (scipy), so one run gives every
                vertex its time to the nearest stop and the path to it.

Outputs: out/walk/walk.json (per building minutes, metres, stop, route in site CRS with z), summary.json.
Not modelled: kerbs and crossing waits, sidewalk gaps along streets, building entrances, opening hours.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

STEP_M = 5.0
LINK_M = 60.0
NOT_WALKABLE = {"motorway", "motorway_link", "trunk", "trunk_link", "Type autoroutier", "Bretelle"}
FLAT_MS = 6.0 * np.exp(-3.5 * 0.05) / 3.6          # Tobler on the flat, 5.04 km/h


def tobler_ms(slope):
    """Tobler's hiking function, m/s, for slope dz/dx (signed: uphill > 0)."""
    return 6.0 * np.exp(-3.5 * np.abs(np.asarray(slope, float) + 0.05)) / 3.6


def network(lines, z_at):
    """Lines (shapely, site CRS) -> vertex xy (N, 2), z (N,), directed sparse time matrix, edge (i, j, metres)."""
    key, xy = {}, []

    def node(p):
        k = (round(p[0], 1), round(p[1], 1))          # shared OSM vertices -> one node
        if k not in key:
            key[k] = len(xy)
            xy.append(k)
        return key[k]
    edges = []
    for g in lines:
        for ln in shapely.get_parts(g):
            c = np.asarray(ln.coords)[:, :2]
            for a, b in zip(c[:-1], c[1:]):
                L = float(np.hypot(*(b - a)))
                if L < 0.05:
                    continue
                n = max(1, int(np.ceil(L / STEP_M)))
                pts = a + (b - a) * (np.arange(n + 1) / n)[:, None]
                ids = [node(p) for p in pts]
                edges += [(i, j, L / n) for i, j in zip(ids[:-1], ids[1:]) if i != j]
    xy = np.array(xy, float)
    z = z_at(xy)
    e = np.array(edges, float)
    i, j, L = e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2]
    dz = z[j] - z[i]
    t_ij, t_ji = L / tobler_ms(dz / L), L / tobler_ms(-dz / L)
    n = len(xy)
    # a segment drawn by two ways would add its time twice in a sparse sum: keep the fastest per (from, to)
    best = {}
    for a, b, t in zip(np.r_[i, j], np.r_[j, i], np.r_[t_ij, t_ji]):
        if t < best.get((a, b), np.inf):
            best[(a, b)] = t
    (r, c), t = np.array(list(best)).T, np.array(list(best.values()))
    G = coo_matrix((t, (r, c)), shape=(n, n)).tocsr()
    return xy, z, G, (i, j, L)


def build(site) -> dict:
    """Walking time from each building to the nearest bus stop -> out/walk/ (walk.json, summary.json)."""
    from . import site as S
    rd = gpd.read_file(site.data / "lc_roads.json").to_crs(site.crs)
    rd = rd[~rd["nature"].isin(NOT_WALKABLE)]
    with rasterio.open(S.street_dtm(site)) as r:
        dem, tr, nod = r.read(1).astype(float), r.transform, r.nodata

    def z_at(xy):
        rows, cols = rasterio.transform.rowcol(tr, xy[:, 0], xy[:, 1])
        rows = np.clip(rows, 0, dem.shape[0] - 1)
        cols = np.clip(cols, 0, dem.shape[1] - 1)
        z = dem[rows, cols]
        bad = (z == nod) | ~np.isfinite(z) if nod is not None else ~np.isfinite(z)
        z[bad] = np.nanmedian(dem[dem != nod]) if nod is not None else np.nanmedian(dem)
        return z
    xy, z, G, (ei, ej, eL) = network(shapely.force_2d(rd.geometry), z_at)
    tree = cKDTree(xy)

    fu = json.loads((site.out / "furniture" / "furniture.geojson").read_text(encoding="utf-8"))["features"]
    stops = [(f["properties"]["id"], f["properties"]["x"], f["properties"]["y"]) for f in fu
             if f["properties"]["cat"] == "bus_stop"]
    d, k = tree.query([(x, y) for _, x, y in stops])
    snapped = [(sid, int(n), float(dd)) for (sid, _, _), n, dd in zip(stops, k, d) if dd <= LINK_M]
    if not snapped:
        raise ValueError("no bus stop within LINK_M of the walking network")
    # several stops can snap to one vertex: keep the shortest link (Dijkstra sources start at 0; the link time
    # to the stop is added through a virtual source row)
    n = len(xy)
    src = n                                                       # virtual node: 'at a bus stop'
    rows = [src] * len(snapped)
    cols = [v for _, v, _ in snapped]
    w = [max(dd / FLAT_MS, 1e-3) for _, _, dd in snapped]
    Gt = G.T.tocoo()                                              # reversed: time from vertex TO a stop
    A = coo_matrix((np.r_[Gt.data, w], (np.r_[Gt.row, rows], np.r_[Gt.col, cols])), shape=(n + 1, n + 1)).tocsr()
    t, pred = dijkstra(A, indices=src, return_predecessors=True)
    comp_n, comp = connected_components(G, directed=False)
    stop_of = {}
    for sid, v, dd in snapped:                                    # which stop each snapped vertex is
        if v not in stop_of or dd < stop_of[v][1]:
            stop_of[v] = (sid, dd)

    b = gpd.read_file(site.data / "buildings.json").to_crs(site.crs)
    out = {}
    for _, row in b.iterrows():
        ring = max(shapely.get_parts(shapely.force_2d(row.geometry)), key=lambda g: g.area).exterior
        m = max(4, int(ring.length / STEP_M))
        pts = np.array([ring.interpolate(q / m, normalized=True).coords[0] for q in range(m)])
        cand = {v for p in pts for v in tree.query_ball_point(p, LINK_M)}
        best = None
        for v in cand:
            if not np.isfinite(t[v]):
                continue
            dl = float(np.min(np.hypot(*(pts - xy[v]).T)))
            tot = t[v] + dl / FLAT_MS
            if best is None or tot < best[0]:
                best = (tot, v, dl)
        if best is None:
            out[row[site.id_field]] = {"min": None, "reason": "no reachable network vertex within LINK_M"}
            continue
        tot, v, dl = best
        path = [v]
        while pred[path[-1]] != src and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        door = pts[int(np.argmin(np.hypot(*(pts - xy[v]).T)))]             # outline point the link starts at
        P = np.r_[[[*door, z_at(door[None])[0]]], np.c_[xy[path], z[path]]]
        metres = float(np.sum(np.hypot(*np.diff(P[:, :2], axis=0).T))) + stop_of[path[-1]][1]
        out[row[site.id_field]] = {"min": round(tot / 60, 2), "m": round(metres), "stop": stop_of[path[-1]][0],
                                   "climb_m": round(float(np.sum(np.clip(np.diff(P[:, 2]), 0, None))), 1),
                                   "route": np.round(P, 2).tolist()}
    mins = np.array([v["min"] for v in out.values() if v.get("min") is not None])
    summary = {"buildings": len(out), "reached": int(len(mins)), "bus_stops": len(stops), "stops_on_network": len(snapped),
               "network_vertices": n, "network_components": int(comp_n),
               "largest_component_share": round(float(np.bincount(comp).max() / n), 3),
               "minutes_median": round(float(np.median(mins)), 2) if len(mins) else None,
               "minutes_p90": round(float(np.percentile(mins, 90)), 2) if len(mins) else None,
               "minutes_max": round(float(mins.max()), 2) if len(mins) else None,
               "method": "Tobler 1993 hiking function on the LiDAR street DTM; multi-source Dijkstra from bus stops",
               "params": {"STEP_M": STEP_M, "LINK_M": LINK_M, "flat_kmh": round(FLAT_MS * 3.6, 2)},
               "not_modelled": __doc__.strip().splitlines()[-1].removeprefix("Not modelled: ")}
    d = site.out / "walk"
    d.mkdir(parents=True, exist_ok=True)
    (d / "walk.json").write_text(json.dumps({"summary": summary, "buildings": out}, separators=(",", ":")), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"summary": summary, "buildings": out}


if __name__ == "__main__":
    # self-check: Tobler peaks at a 5 % downhill and a 10 % climb takes longer than the same descent
    assert abs(tobler_ms(-0.05) * 3.6 - 6.0) < 1e-9
    assert tobler_ms(0.10) < tobler_ms(-0.10)
    # two-way line on a 10 m rise over 100 m: uphill slower than downhill
    xy, z, G, _ = network([shapely.LineString([(0, 0), (100, 0)])], lambda p: p[:, 0] * 0.1)
    a, b = int(np.argmin(xy[:, 0])), int(np.argmax(xy[:, 0]))
    up, down = dijkstra(G, indices=a)[b], dijkstra(G, indices=b)[a]
    assert up > down > 100 / FLAT_MS * 0.9, (up, down)
    print("ok", round(up, 1), round(down, 1))
