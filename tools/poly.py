"""Reads a Geofabrik .poly boundary file into a shapely (Multi)Polygon."""
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


def read_poly(path):
    outers, holes = [], []
    ring, is_hole = None, False
    with open(path) as f:
        lines = [l.strip() for l in f]
    for s in lines[1:]:  # first line is the file name
        if not s:
            continue
        if ring is None:
            if s == 'END':
                break  # end of file
            ring, is_hole = [], s.startswith('!')
            continue
        if s == 'END':
            if len(ring) >= 3:
                (holes if is_hole else outers).append(ring)
            ring = None
            continue
        x, y = s.split()[:2]
        ring.append((float(x), float(y)))
    shape = unary_union([Polygon(r) for r in outers])
    for h in holes:
        shape = shape.difference(Polygon(h))
    return shape if isinstance(shape, (Polygon, MultiPolygon)) else unary_union(shape)


def to_geojson(shape):
    import shapely.geometry
    return shapely.geometry.mapping(shape)
