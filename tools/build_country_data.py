#!/usr/bin/env python3
"""
Builds MiLog's offline data for a neighbouring country (South Africa,
Botswana, Namibia, Eswatini) from OpenStreetMap, sized for phones.

  python tools/build_country_data.py <country.osm.pbf> <country.poly> <code> <out> [--streets]

Creates <out>/<code>_roads.bin (road network, version 2: with the road points
outside the country, where MiLog joins it to the neighbouring maps) and
<out>/<code>_places.json (towns, suburbs, hospitals, fuel, police, border
posts, airports, lodges...).

Roads: motorway down to unclassified roads (+ town streets with --streets).
Tracks, service roads and paths are left out. Road shapes are simplified
(points that only describe a gentle curve are dropped, at most 8 m off the
real road); junctions, road ends and true road lengths are kept.

Map data (c) OpenStreetMap contributors, ODbL.
"""
import json
import math
import os
import struct
import sys
from array import array

import numpy as np
import osmium

from build_lesotho_data import haversine, outside_nodes, write_trailer
from poly import read_poly

MAIN = {
    'motorway': 0, 'motorway_link': 0, 'trunk': 1, 'trunk_link': 1,
    'primary': 2, 'primary_link': 2, 'secondary': 3, 'secondary_link': 3,
    'tertiary': 4, 'tertiary_link': 4, 'unclassified': 5, 'road': 5,
}
STREETS = {'residential': 6, 'living_street': 6}
NO_ACCESS = {'no', 'private'}
TOLERANCE_M = 8.0

PLACE = {'city', 'town', 'village', 'hamlet', 'suburb', 'locality', 'neighbourhood', 'quarter'}
AMENITY = {'hospital': 'hospital', 'clinic': 'clinic', 'doctors': 'clinic', 'fuel': 'fuel', 'police': 'police',
           'university': 'school', 'college': 'school', 'townhall': 'government', 'courthouse': 'government',
           'marketplace': 'market', 'bus_station': 'bus stop', 'pharmacy': 'pharmacy'}
TOURISM = {'hotel': 'hotel', 'guest_house': 'lodge', 'chalet': 'lodge', 'hostel': 'lodge', 'motel': 'hotel',
           'camp_site': 'campsite', 'attraction': 'attraction'}
SHOP = {'mall': 'shopping centre', 'supermarket': 'supermarket'}
ROAD_PLACES = {'motorway', 'trunk', 'primary'}  # named / numbered main roads are searchable


def aliases(tags, name):
    al = []
    for k in ('name', 'name:en', 'alt_name', 'old_name', 'short_name', 'official_name'):
        for x in (tags.get(k) or '').split(';'):
            x = x.strip()
            if x and x != name and x not in al:
                al.append(x)
    return ';'.join(al)


def place_of(tags):
    name = tags.get('name:en') or tags.get('name')
    if not name:
        return None, None
    v = tags.get('place')
    if v in PLACE:
        return name, v
    for key, table in (('amenity', AMENITY), ('tourism', TOURISM), ('shop', SHOP)):
        v = tags.get(key)
        if v in table:
            return name, table[v]
    if tags.get('barrier') == 'border_control':
        return name, 'border post'
    if tags.get('aeroway') in ('aerodrome', 'airstrip'):
        return name, 'airstrip'
    return None, None


class Collector(osmium.SimpleHandler):
    def __init__(self, classes):
        super().__init__()
        self.classes = classes
        self.way_start = array('q', [0])     # node list of way i = ids[way_start[i]:way_start[i+1]]
        self.ids = array('q')
        self.lat = array('d')
        self.lng = array('d')
        self.cls = array('B')
        self.fwd = array('B')
        self.bwd = array('B')
        self.name = []
        self.places = []

    def node(self, n):
        name, typ = place_of(n.tags)
        if name and n.location.valid():
            self.places.append([name, typ, round(n.location.lat, 6), round(n.location.lon, 6), aliases(n.tags, name)])

    def way(self, w):
        tags = w.tags
        name, typ = place_of(tags)
        if name:
            pts = [(nd.location.lat, nd.location.lon) for nd in w.nodes if nd.location.valid()]
            if pts:
                self.places.append([name, typ, round(sum(p[0] for p in pts) / len(pts), 6),
                                    round(sum(p[1] for p in pts) / len(pts), 6), aliases(tags, name)])
        hw = tags.get('highway')
        if hw not in self.classes:
            return
        if tags.get('access') in NO_ACCESS or tags.get('motor_vehicle') in NO_ACCESS or tags.get('area') == 'yes':
            return
        rname = tags.get('name') or tags.get('ref')
        if rname and hw in ROAD_PLACES and len(w.nodes) > 1:
            mid = w.nodes[len(w.nodes) // 2]
            if mid.location.valid():
                self.places.append([rname, 'road', round(mid.location.lat, 6), round(mid.location.lon, 6),
                                    aliases(tags, rname)])
        oneway = tags.get('oneway')
        forward = backward = True
        if oneway in ('yes', '1', 'true') or tags.get('junction') in ('roundabout', 'circular') or hw == 'motorway':
            backward = False
        if oneway == '-1':
            forward, backward = False, True
        if oneway == 'no':
            forward = backward = True
        got = 0
        for nd in w.nodes:
            if not nd.location.valid():
                continue
            self.ids.append(nd.ref)
            self.lat.append(nd.location.lat)
            self.lng.append(nd.location.lon)
            got += 1
        if got < 2:
            del self.ids[len(self.ids) - got:]
            del self.lat[len(self.lat) - got:]
            del self.lng[len(self.lng) - got:]
            return
        self.way_start.append(len(self.ids))
        self.cls.append(self.classes[hw])
        self.fwd.append(1 if forward else 0)
        self.bwd.append(1 if backward else 0)
        self.name.append(rname)


def keep_points(lat, lng, forced):
    """Douglas-Peucker on one stretch between forced points (metres, local projection)."""
    n = len(lat)
    keep = forced.copy()
    k = math.cos(math.radians(lat[0])) * 111320.0
    x = [v * k for v in lng]
    y = [v * 110540.0 for v in lat]
    idx = [i for i in range(n) if forced[i]]
    stack = list(zip(idx, idx[1:]))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        ax, ay, bx, by = x[a], y[a], x[b], y[b]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        best, bi = -1.0, -1
        for i in range(a + 1, b):
            if L == 0:
                d = math.hypot(x[i] - ax, y[i] - ay)
            else:
                d = abs(dy * (x[i] - ax) - dx * (y[i] - ay)) / L
            if d > best:
                best, bi = d, i
        if best > TOLERANCE_M:
            keep[bi] = True
            stack.append((a, bi))
            stack.append((bi, b))
    return keep


def main():
    pbf, poly_path, code, out = sys.argv[1:5]
    streets = '--streets' in sys.argv
    os.makedirs(out, exist_ok=True)
    classes = dict(MAIN)
    if streets:
        classes.update(STREETS)
    shape = read_poly(poly_path)

    print('Reading', pbf, '(streets included)' if streets else '(main roads)')
    c = Collector(classes)
    c.apply_file(pbf, locations=True)
    ids = np.frombuffer(c.ids, dtype=np.int64)
    ws = np.frombuffer(c.way_start, dtype=np.int64)
    print(f'Ways: {len(ws) - 1:,}, road points before simplifying: {len(ids):,}')

    # junctions: a point used more than once (by two roads, or twice by one)
    uniq, counts = np.unique(ids, return_counts=True)
    shared = set(uniq[counts > 1].tolist())

    # simplify each way, keeping ends and junctions; edges keep the true road length
    node_index = {}
    lats, lngs = array('d'), array('d')
    edges = []  # (from, to, length, class, name)
    lat_all, lng_all = c.lat, c.lng
    for w in range(len(ws) - 1):
        s, e = int(ws[w]), int(ws[w + 1])
        wid = c.ids[s:e]
        wl = lat_all[s:e]
        wg = lng_all[s:e]
        forced = [i == 0 or i == len(wid) - 1 or wid[i] in shared for i in range(len(wid))]
        keep = keep_points(wl, wg, forced) if len(wid) > 2 else forced
        prev, acc = None, 0.0
        for i in range(len(wid)):
            if i > 0:
                acc += haversine(wl[i - 1], wg[i - 1], wl[i], wg[i])
            if not keep[i]:
                continue
            osm = wid[i]
            ni = node_index.get(osm)
            if ni is None:
                ni = node_index[osm] = len(lats)
                lats.append(wl[i])
                lngs.append(wg[i])
            if prev is not None and prev != ni:
                if c.fwd[w]:
                    edges.append((prev, ni, acc, c.cls[w], c.name[w]))
                if c.bwd[w]:
                    edges.append((ni, prev, acc, c.cls[w], c.name[w]))
            prev, acc = ni, 0.0
    print(f'After simplifying: {len(lats):,} points, {len(edges):,} road segments')

    # keep the biggest connected network (drops isolated bits)
    parent = list(range(len(lats)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b, *_ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = [find(v) for v in range(len(lats))]
    sizes = {}
    for r in roots:
        sizes[r] = sizes.get(r, 0) + 1
    best = max(sizes, key=sizes.get)
    old = [v for v in range(len(lats)) if roots[v] == best]
    remap = {v: i for i, v in enumerate(old)}
    edges = [(remap[a], remap[b], L, k, nm) for a, b, L, k, nm in edges if a in remap and b in remap]
    lat2 = [lats[v] for v in old]
    lng2 = [lngs[v] for v in old]
    n, ne = len(old), len(edges)

    names, name_idx = [], {}
    adj = [[] for _ in range(n)]
    for a, b, L, k, nm in edges:
        if nm is None:
            ni = 0xFFFFFFFF
        else:
            if nm not in name_idx:
                name_idx[nm] = len(names)
                names.append(nm)
            ni = name_idx[nm]
        adj[a].append((b, L, k, ni))
    border = outside_nodes(lat2, lng2, shape)
    path = os.path.join(out, f'{code}_roads.bin')
    with open(path, 'wb') as f:
        f.write(b'MLRG')
        f.write(struct.pack('<IIII', 2, n, ne, len(names)))
        f.write(struct.pack(f'<{n}i', *[round(v * 1e6) for v in lat2]))
        f.write(struct.pack(f'<{n}i', *[round(v * 1e6) for v in lng2]))
        offs, acc = [], 0
        for i in range(n):
            offs.append(acc)
            acc += len(adj[i])
        offs.append(acc)
        f.write(struct.pack(f'<{n + 1}I', *offs))
        flat = [x for lst in adj for x in lst]
        f.write(struct.pack(f'<{ne}I', *[x[0] for x in flat]))
        f.write(struct.pack(f'<{ne}f', *[x[1] for x in flat]))
        f.write(bytes(x[2] for x in flat))
        f.write(struct.pack(f'<{ne}I', *[x[3] for x in flat]))
        for nm in names:
            b = nm.encode('utf-8')[:65535]
            f.write(struct.pack('<H', len(b)))
            f.write(b)
        write_trailer(f, border)
    print(f'Roads: {n:,} points, {ne:,} segments, {len(names):,} names, '
          f'{len(border):,} points outside the country; {os.path.getsize(path) / 1e6:.1f} MB')

    seen, places = set(), []
    for p in c.places:
        grid = 30 if p[1] == 'road' else 100
        key = (p[0].lower(), p[1], round(p[2] * grid), round(p[3] * grid))
        if key not in seen:
            seen.add(key)
            places.append(p)
    with open(os.path.join(out, f'{code}_places.json'), 'w', encoding='utf-8') as f:
        json.dump(places, f, ensure_ascii=False, separators=(',', ':'))
    print(f'Places: {len(places):,}')


if __name__ == '__main__':
    main()
