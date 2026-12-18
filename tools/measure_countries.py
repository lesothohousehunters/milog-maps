"""Counts roads by type and places in a country extract (sizing the map packs)."""
import sys
from collections import Counter
import osmium

class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.ways = Counter(); self.nodes = Counter(); self.places = Counter(); self.node_use = Counter()
    def node(self, n):
        t = n.tags
        if 'name' in t:
            for k in ('place', 'amenity', 'tourism', 'shop', 'barrier', 'aeroway'):
                if k in t: self.places[f'{k}={t[k]}' if k in ('place','barrier','aeroway') else k] += 1
    def way(self, w):
        hw = w.tags.get('highway')
        if not hw: return
        self.ways[hw] += 1
        self.nodes[hw] += len(w.nodes)

h = H()
h.apply_file(sys.argv[1])
print('ROADS (ways, nodes):')
for k, v in h.nodes.most_common(25): print(f'  {k:16} {h.ways[k]:>9,} {v:>11,}')
main = ['motorway','motorway_link','trunk','trunk_link','primary','primary_link','secondary','secondary_link','tertiary','tertiary_link','unclassified','road']
print('nodes main (to unclassified):', f"{sum(h.nodes[k] for k in main):,}")
print('nodes + residential:', f"{sum(h.nodes[k] for k in main + ['residential','living_street']):,}")
print('PLACES:')
for k, v in h.places.most_common(30): print(f'  {k:28} {v:>9,}')
