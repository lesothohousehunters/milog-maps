#!/usr/bin/env python3
"""
Build MiLog's offline navigation data for Lesotho from OpenStreetMap.

Creates, in ./out/ :
  lesotho_roads.bin    road network for offline routing (format: lib/nav/road_graph.dart)
  lesotho_places.json  searchable places (towns, villages, clinics, schools, fuel, police...)
  lesotho.pmtiles      offline drawn map (only if the `pmtiles` command is installed)

Usage (on your computer, with internet):
  pip install osmium
  # 1. OpenStreetMap data for Lesotho (~25 MB):
  #    https://download.geofabrik.de/africa/lesotho-latest.osm.pbf
  python build_lesotho_data.py lesotho-latest.osm.pbf
  # 2. Upload the three files in ./out to your map storage (see tools/README.md)

Map data (c) OpenStreetMap contributors, ODbL. Show the attribution in the app (MiLog does).
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from collections import defaultdict

import osmium

# highway tag -> class code (must match RoadGraph.classNames / speedKmh in Dart)
CLASSES = {
    'motorway': 0, 'motorway_link': 0,
    'trunk': 1, 'trunk_link': 1,
    'primary': 2, 'primary_link': 2,
    'secondary': 3, 'secondary_link': 3,
    'tertiary': 4, 'tertiary_link': 4,
    'unclassified': 5, 'road': 5,
    'residential': 6, 'living_street': 6,
    'service': 7,
    'track': 8,
}
NO_ACCESS = {'no', 'private'}
PLACE_TYPES = {'city', 'town', 'village', 'hamlet', 'suburb', 'locality', 'neighbourhood'}
AMENITY_TYPES = {'hospital': 'hospital', 'clinic': 'clinic', 'doctors': 'clinic', 'school': 'school',
                 'college': 'school', 'university': 'school', 'fuel': 'fuel', 'police': 'police',
                 'pharmacy': 'pharmacy', 'bank': 'bank', 'marketplace': 'market', 'place_of_worship': 'church',
                 'townhall': 'government', 'courthouse': 'government', 'post_office': 'post office'}
TOURISM_TYPES = {'hotel': 'hotel', 'guest_house': 'lodge', 'chalet': 'lodge', 'hostel': 'lodge',
                 'attraction': 'attraction', 'viewpoint': 'viewpoint'}
LESOTHO_BBOX = (27.0, -30.7, 29.5, -28.5)  # west, south, east, north (for pmtiles)


def haversine(lat1, lng1, lat2, lng2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


class Collector(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.coords = {}          # osm node id -> (lat, lng)
        self.edges = []           # (osm_from, osm_to, class, name_or_None)
        self.places = []          # [name, type, lat, lng]

    def _place(self, tags):
        """Every named place worth searching for: towns, villages, services,
        businesses, schools, churches, clinics, landmarks, dams, peaks..."""
        name = tags.get('name:en') or tags.get('name')
        if not name:
            return None, None
        v = tags.get('place')
        if v:
            return name, v
        for key, table in (('amenity', AMENITY_TYPES), ('tourism', TOURISM_TYPES)):
            v = tags.get(key)
            if v:
                return name, table.get(v, v.replace('_', ' '))
        if tags.get('healthcare'):
            return name, 'clinic'
        if tags.get('shop'):
            return name, 'shop'
        if tags.get('office'):
            return name, 'office'
        if tags.get('craft'):
            return name, 'business'
        if tags.get('leisure'):
            return name, tags['leisure'].replace('_', ' ')
        if tags.get('historic'):
            return name, 'historic site'
        if tags.get('natural') in ('peak', 'water', 'waterfall', 'cave_entrance', 'spring', 'ridge', 'valley', 'saddle', 'cliff'):
            return name, tags['natural']
        if tags.get('waterway') in ('dam', 'waterfall', 'weir'):
            return name, tags['waterway']
        if tags.get('aeroway') in ('aerodrome', 'airstrip', 'helipad'):
            return name, 'airstrip'
        if tags.get('barrier') == 'border_control':
            return name, 'border post'
        if tags.get('highway') == 'bus_stop' or tags.get('public_transport') in ('station', 'stop_position', 'platform'):
            return name, 'bus stop'
        if tags.get('railway') in ('station', 'halt'):
            return name, 'station'
        if tags.get('mountain_pass') == 'yes':
            return name, 'mountain pass'
        if tags.get('landuse') or tags.get('building'):
            return name, 'area' if tags.get('landuse') else 'building'
        return None, None

    @staticmethod
    def _aliases(tags, name):
        al = []
        for k in ('name', 'name:st', 'name:en', 'alt_name', 'old_name', 'short_name', 'official_name', 'loc_name'):
            for x in (tags.get(k) or '').split(';'):
                x = x.strip()
                if x and x != name and x not in al:
                    al.append(x)
        return ';'.join(al)

    def node(self, n):
        name, typ = self._place(n.tags)
        if name and n.location.valid():
            self.places.append([name, typ, round(n.location.lat, 6), round(n.location.lon, 6),
                                self._aliases(n.tags, name)])

    def way(self, w):
        tags = w.tags
        name, typ = self._place(tags)
        if name:
            pts = [(nd.location.lat, nd.location.lon) for nd in w.nodes if nd.location.valid()]
            if pts:
                self.places.append([name, typ, round(sum(p[0] for p in pts) / len(pts), 6),
                                    round(sum(p[1] for p in pts) / len(pts), 6), self._aliases(tags, name)])
        hw = tags.get('highway')
        if hw not in CLASSES:
            return
        if tags.get('access') in NO_ACCESS or tags.get('motor_vehicle') in NO_ACCESS:
            return
        if tags.get('area') == 'yes':
            return
        cls = CLASSES[hw]
        rname = tags.get('name') or tags.get('ref')
        if rname and len(w.nodes) > 1:
            mid = w.nodes[len(w.nodes) // 2]
            if mid.location.valid():
                self.places.append([rname, 'road', round(mid.location.lat, 6), round(mid.location.lon, 6),
                                    self._aliases(tags, rname)])
        oneway = tags.get('oneway')
        forward = backward = True
        if oneway in ('yes', '1', 'true') or tags.get('junction') in ('roundabout', 'circular') or hw == 'motorway':
            backward = False
        if oneway == '-1':
            forward, backward = False, True
        if oneway == 'no':
            forward = backward = True
        ids = []
        for nd in w.nodes:
            if not nd.location.valid():
                continue
            self.coords[nd.ref] = (nd.location.lat, nd.location.lon)
            ids.append(nd.ref)
        for a, b in zip(ids, ids[1:]):
            if a == b:
                continue
            if forward:
                self.edges.append((a, b, cls, rname))
            if backward:
                self.edges.append((b, a, cls, rname))


def largest_component(nodes, edges):
    """Keep only the biggest connected road network (drops isolated bits)."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _, _ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    size = defaultdict(int)
    for n in nodes:
        size[find(n)] += 1
    best = max(size, key=size.get)
    keep = {n for n in nodes if find(n) == best}
    return keep, [e for e in edges if e[0] in keep and e[1] in keep]


def outside_nodes(lats, lngs, shape):
    """Indices of road points outside the country (the parts of roads that
    cross the border). The app joins neighbouring countries' maps there."""
    import numpy as np
    import shapely
    inside = shapely.contains_xy(shape, np.asarray(lngs, dtype=float), np.asarray(lats, dtype=float))
    return [int(i) for i in np.nonzero(~inside)[0]]


def write_trailer(f, border):
    """Version 2: after the names, u32 count + u32[count] road points outside the country."""
    f.write(struct.pack('<I', len(border)))
    f.write(struct.pack(f'<{len(border)}I', *border))


def write_graph(path, coords, edges, border_shape=None):
    nodes = sorted({e[0] for e in edges} | {e[1] for e in edges})
    nodes_set, edges = largest_component(nodes, edges)
    nodes = sorted(nodes_set)
    index = {osm: i for i, osm in enumerate(nodes)}
    names, name_idx = [], {}
    adj = defaultdict(list)
    for a, b, cls, nm in edges:
        ia, ib = index[a], index[b]
        la, lo = coords[a]
        lb, lob = coords[b]
        length = haversine(la, lo, lb, lob)
        if nm is None:
            ni = 0xFFFFFFFF
        else:
            if nm not in name_idx:
                name_idx[nm] = len(names)
                names.append(nm)
            ni = name_idx[nm]
        adj[ia].append((ib, length, cls, ni))
    n, e = len(nodes), sum(len(v) for v in adj.values())
    border = None
    if border_shape is not None:
        border = outside_nodes([coords[o][0] for o in nodes], [coords[o][1] for o in nodes], border_shape)
        print(f'Road points outside the country (joins to neighbouring maps): {len(border):,}')
    with open(path, 'wb') as f:
        f.write(b'MLRG')
        f.write(struct.pack('<IIII', 1 if border is None else 2, n, e, len(names)))
        f.write(struct.pack(f'<{n}i', *[round(coords[o][0] * 1e6) for o in nodes]))
        f.write(struct.pack(f'<{n}i', *[round(coords[o][1] * 1e6) for o in nodes]))
        offs, acc = [], 0
        for i in range(n):
            offs.append(acc)
            acc += len(adj[i])
        offs.append(acc)
        f.write(struct.pack(f'<{n + 1}I', *offs))
        flat = [edge for i in range(n) for edge in adj[i]]
        f.write(struct.pack(f'<{e}I', *[x[0] for x in flat]))
        f.write(struct.pack(f'<{e}f', *[x[1] for x in flat]))
        f.write(bytes(x[2] for x in flat))
        f.write(struct.pack(f'<{e}I', *[x[3] for x in flat]))
        for nm in names:
            b = nm.encode('utf-8')[:65535]
            f.write(struct.pack('<H', len(b)))
            f.write(b)
        if border is not None:
            write_trailer(f, border)
    return n, e, len(names)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'out'
    os.makedirs(out, exist_ok=True)

    print('Reading', src, '...')
    c = Collector()
    c.apply_file(src, locations=True)

    shape = None
    if os.environ.get('MILOG_BORDER_POLY'):
        from poly import read_poly
        shape = read_poly(os.environ['MILOG_BORDER_POLY'])
    n, e, s = write_graph(os.path.join(out, 'lesotho_roads.bin'), c.coords, c.edges, border_shape=shape)
    print(f'Roads: {n:,} points, {e:,} road segments, {s:,} road names')

    seen, places = set(), []
    for p in c.places:
        grid = 30 if p[1] == 'road' else 100
        key = (p[0].lower(), p[1], round(p[2] * grid), round(p[3] * grid))
        if key not in seen:
            seen.add(key)
            places.append(p)
    with open(os.path.join(out, 'lesotho_places.json'), 'w', encoding='utf-8') as f:
        json.dump(places, f, ensure_ascii=False, separators=(',', ':'))
    print(f'Places: {len(places):,}')

    pm = None if os.environ.get('MILOG_SKIP_PMTILES') else shutil.which('pmtiles')
    target = os.path.join(out, 'lesotho.pmtiles')
    if pm:
        w, s_, e_, n_ = LESOTHO_BBOX
        cmd = [pm, 'extract', 'https://build.protomaps.com/20251201.pmtiles', target,
               f'--bbox={w},{s_},{e_},{n_}', '--maxzoom=15']
        print('Extracting map:', ' '.join(cmd))
        print('(Use a recent build date from https://maps.protomaps.com/builds if this one is gone)')
        subprocess.run(cmd, check=False)
    else:
        print('\nMap file: install the pmtiles tool (https://github.com/protomaps/go-pmtiles/releases)\nthen run:')
        print(f'  pmtiles extract https://build.protomaps.com/<YYYYMMDD>.pmtiles {target} '
              f'--bbox={",".join(map(str, LESOTHO_BBOX))} --maxzoom=15')
    print('\nDone. Upload the files in', out, 'to your map storage.')


if __name__ == '__main__':
    main()
