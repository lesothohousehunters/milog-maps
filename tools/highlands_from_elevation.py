#!/usr/bin/env python3
"""
Trace MiLog's default HIGHLANDS area from real elevation data.

Rule (FAO / World Bank agro-ecological zones): Lesotho's lowlands lie below
about 1,800 m along the western and southern edge. Everything at or above the
1,800 m line at the foot of the Maloti mountains is highlands. Deep river
valleys inside the mountains (e.g. the Senqu valley) are filled in so a car
driving a mountain valley road does not flip between zones.

Input : Lesotho OpenStreetMap extract (for the national border)
        AWS Terrain Tiles (open data, terrarium encoding) for elevation
Output: out/lesotho_highlands.json  {"threshold_m": 1800, "points": [[lat, lng], ...]}
        out/lesotho_highlands.png   picture for checking
"""
import io
import json
import math
import sys
import urllib.request

import numpy as np
import osmium
import shapely.wkb
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon
from skimage import measure

THRESHOLD_M = 1800
Z = 10
WEST, SOUTH, EAST, NORTH = 26.95, -30.75, 29.55, -28.50
TILE_URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
CLOSE_KM = 0.0   # no valley filling outside the Senqu valley (keeps Roma, Butha-Buthe lowlands)
SENQU_CLOSE_KM = 6.0  # the Senqu (Orange) valley inside the southern mountains is filled
SENQU_AREA = dict(lat_max=-29.95, lng_min=27.78)  # only there (keeps Quthing town lowlands)
OPEN_KM = 2.0    # drop isolated hills in the lowlands
BORDER_BUFFER_DEG = 0.01  # ~1 km, so border passes are not cut off


def tile_x(lng): return (lng + 180) / 360 * (1 << Z)
def tile_y(lat):
    r = math.radians(lat)
    return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (1 << Z)
def px_to_lng(px): return px / 256 / (1 << Z) * 360 - 180
def px_to_lat(py):
    n = math.pi - 2 * math.pi * py / 256 / (1 << Z)
    return math.degrees(math.atan(math.sinh(n)))


class Border(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.geom = None
        self.wkb = osmium.geom.WKBFactory()

    def area(self, a):
        t = a.tags
        if t.get('admin_level') == '2' and t.get('boundary') == 'administrative' and (
                t.get('ISO3166-1') == 'LS' or t.get('name:en') == 'Lesotho'):
            g = shapely.wkb.loads(self.wkb.create_multipolygon(a), hex=True)
            if self.geom is None or g.area > self.geom.area:
                self.geom = g


def main():
    pbf = sys.argv[1]
    b = Border()
    b.apply_file(pbf, locations=True)
    if b.geom is None:
        sys.exit('Lesotho border not found in ' + pbf)
    border = b.geom.buffer(BORDER_BUFFER_DEG)
    print('border area (deg2):', round(b.geom.area, 4))

    # ---- elevation mosaic
    x0, x1 = int(tile_x(WEST)), int(tile_x(EAST))
    y0, y1 = int(tile_y(NORTH)), int(tile_y(SOUTH))
    H, W = (y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256
    elev = np.zeros((H, W), np.float32)
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            url = TILE_URL.format(z=Z, x=tx, y=ty)
            data = urllib.request.urlopen(url, timeout=60).read()
            rgb = np.asarray(Image.open(io.BytesIO(data)).convert('RGB')).astype(np.float32)
            e = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
            elev[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = e
    print('elevation grid', elev.shape, 'min/max', int(elev.min()), int(elev.max()))

    ox, oy = x0 * 256, y0 * 256  # global pixel offset
    def to_ll(r, c): return px_to_lat(oy + r), px_to_lng(ox + c)
    def to_px(lat, lng): return (tile_x(lng) * 256 - ox), (tile_y(lat) * 256 - oy)

    # ---- border mask
    mask_img = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(mask_img)
    polys = list(border.geoms) if isinstance(border, MultiPolygon) else [border]
    for p in polys:
        d.polygon([to_px(lat, lng) for lng, lat in p.exterior.coords], fill=1)
    inside = np.asarray(mask_img).astype(bool)

    # pixel size in km at Lesotho's latitude
    px_km = 40075.016 * math.cos(math.radians(-29.6)) / (256 * (1 << Z))
    high = (elev >= THRESHOLD_M) & inside

    # morphological closing then opening, done with distance transforms (fast)
    r_close, r_open = CLOSE_KM / px_km, OPEN_KM / px_km
    def closing(m, r):
        grown = ndimage.distance_transform_edt(~m) <= r
        return ndimage.distance_transform_edt(grown) > r
    rows = np.array([to_ll(r, 0)[0] for r in range(H)])[:, None]
    cols = np.array([to_ll(0, c)[1] for c in range(W)])[None, :]
    senqu = (rows <= SENQU_AREA['lat_max']) & (cols >= SENQU_AREA['lng_min'])
    closed = np.where(senqu, closing(high, SENQU_CLOSE_KM / px_km), (closing(high, r_close) if r_close > 0 else high))
    shrunk = ndimage.distance_transform_edt(closed) > r_open
    opened = ndimage.distance_transform_edt(~shrunk) <= r_open
    region = opened & inside
    lab, n = ndimage.label(region)
    sizes = ndimage.sum(region, lab, range(1, n + 1))
    main_region = ndimage.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))
    print('highlands share of Lesotho: %.1f%%' % (100 * main_region.sum() / inside.sum()))

    # ---- outline -> polygon -> simplified, clipped to the border
    contours = measure.find_contours(np.pad(main_region, 1).astype(float), 0.5)
    ring = max(contours, key=len) - 1
    poly = Polygon([(to_ll(r, c)[1], to_ll(r, c)[0]) for r, c in ring]).buffer(0)
    poly = poly.intersection(border)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    tol = 0.002
    simple = poly.simplify(tol, preserve_topology=True)
    while len(simple.exterior.coords) > 241:
        tol *= 1.25
        simple = poly.simplify(tol, preserve_topology=True)
    pts = [[round(lat, 5), round(lng, 5)] for lng, lat in list(simple.exterior.coords)[:-1]]
    print('points:', len(pts), 'simplify tolerance (deg):', round(tol, 4))

    json.dump({'threshold_m': THRESHOLD_M, 'source': 'AWS Terrain Tiles z%d; OSM border' % Z,
               'points': pts}, open('out/lesotho_highlands.json', 'w'), separators=(',', ':'))

    # ---- Lesotho border for the app's "Outside Lesotho" zone: about 300 m
    # outside the real border (GPS error at border posts), simplified so the
    # simplification never cuts inside the real border.
    outer = b.geom.buffer(0.003)
    if isinstance(outer, MultiPolygon):
        outer = max(outer.geoms, key=lambda g: g.area)
    btol = 0.0005
    bsimple = Polygon(outer.exterior).simplify(btol, preserve_topology=True)
    while len(bsimple.exterior.coords) > 400:
        btol *= 1.3
        bsimple = Polygon(outer.exterior).simplify(btol, preserve_topology=True)
    inner_ok = bsimple.buffer(0).contains(b.geom.buffer(-0.0005))
    bpts = [[round(y, 5), round(x, 5)] for x, y in list(bsimple.exterior.coords)[:-1]]
    json.dump({'source': 'OpenStreetMap Lesotho border, +300 m, simplified',
               'points': bpts}, open('out/lesotho_border.json', 'w'))
    print('border points:', len(bpts), 'tolerance:', round(btol, 5), 'covers real border:', inner_ok)

    # ---- picture for checking: elevation, border, highlands line, towns
    shade = np.clip((elev - 1400) / 1800, 0, 1)
    img = Image.fromarray((np.stack([shade * 200 + 40] * 3, -1)).astype(np.uint8)).convert('RGB')
    dr = ImageDraw.Draw(img)
    for p in polys:
        dr.line([to_px(lat, lng) for lng, lat in p.exterior.coords], fill=(60, 140, 255), width=3)
    dr.line([to_px(lat, lng) for lat, lng in pts + pts[:1]], fill=(139, 92, 246), width=5)
    towns = {'Maseru': (-29.31, 27.48), 'Leribe': (-28.87, 28.05), 'Butha-Buthe': (-28.77, 28.25),
             'Teyateyaneng': (-29.15, 27.75), 'Roma': (-29.45, 27.72), 'Mafeteng': (-29.82, 27.24),
             "Mohale's Hoek": (-30.15, 27.48), 'Quthing': (-30.40, 27.70), 'Semonkong': (-29.85, 28.05),
             'Thaba-Tseka': (-29.52, 28.61), 'Mokhotlong': (-29.29, 29.07), "Qacha's Nek": (-30.12, 28.69),
             'Katse': (-29.34, 28.51), 'Oxbow': (-28.76, 28.62), 'Mohale dam': (-29.45, 28.10),
             'Pitseng': (-29.01, 28.26), 'Nazareth': (-29.42, 27.83), 'Mount Moorosi': (-30.27, 27.87),
             'Ramabanta': (-29.68, 27.78), 'Morija': (-29.63, 27.52), 'Hlotse bridge': (-28.88, 28.06)}
    from matplotlib.path import Path as MPath
    path = MPath([(lng, lat) for lat, lng in pts])
    report = {}
    for name, (lat, lng) in towns.items():
        x, y = to_px(lat, lng)
        inside_h = path.contains_point((lng, lat))
        r = int(elev[int(y), int(x)])
        report[name] = ('HIGHLANDS' if inside_h else 'lowlands', r)
        dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(239, 68, 68) if inside_h else (245, 158, 11))
        dr.text((x + 9, y - 6), f'{name} {r} m', fill=(255, 255, 255))
    img.thumbnail((1400, 1400))
    img.save('out/lesotho_highlands.png')
    for k, v in report.items():
        print(f'{k:15s} {v[0]:10s} elevation {v[1]} m')


if __name__ == '__main__':
    main()
