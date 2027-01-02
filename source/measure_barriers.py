"""Measure barrier heights from cached swissSURFACE3D, for source/barriers.py.

Run with nix develop .#data -c python3 source/measure_barriers.py after making the ground.
The measurements are checked in so a build can reuse them without downloading the scan again.
"""
from collections import defaultdict

import numpy as np
import shapely

import barriers
import osm
import wall_tops
from city_ground import Ground
from scan import GROUND, las_points, scan_item
from swissdata import MADE, TILES, fetch, write_rows

# LAS default class, or vegetation for hedges, or the ground for the survey's walls: a retaining wall's top often counts as
# ground. Exclude buildings and bridge decks.
OTHER, VEGETATION = 1, (3, 4, 5)
SURVEYED = 'surveyed'
LOWEST, HIGHEST = 0.05, 2.5   # m, a surveyed wall over the ground behind it


def measure(ground, candidates):
    footprints = [shape for _, shape, _, _ in candidates]
    tree = shapely.STRtree(footprints)
    samples, walls = defaultdict(list), {}
    for e, n in sorted(ground.squares):
        box = shapely.box(e * 1000, n * 1000, (e + 1) * 1000, (n + 1) * 1000)
        ids = tree.query(box, 'intersects')
        if not len(ids):
            continue
        item, url = scan_item((e, n))
        nearby = [footprints[i] for i in ids]
        search = shapely.STRtree(nearby)
        # Coarse mask keeps the point/footprint query small even on a dense square.
        occupied = np.zeros((1000, 1000), dtype=bool)
        for shape in nearby:
            lo_e, lo_n, hi_e, hi_n = np.floor(shape.bounds).astype(int) - np.array([e, n, e, n]) * 1000
            occupied[max(0, lo_n):min(1000, hi_n + 1), max(0, lo_e):min(1000, hi_e + 1)] = True
        for x, y, height, cls in las_points(fetch(url, f'{item}.las.zip')):
            i, j = np.floor(x - 1000 * e).astype(int), np.floor(y - 1000 * n).astype(int)
            inside = (i >= 0) & (i < 1000) & (j >= 0) & (j < 1000)
            take = inside & ((cls == OTHER) | np.isin(cls, (GROUND, *VEGETATION)))
            take[take] &= occupied[j[take], i[take]]
            xy = np.column_stack((x[take], y[take]))
            rows, match = search.query(shapely.points(xy), 'within')
            if not len(rows):
                continue
            group = ids[match]
            seen, kind = cls[take][rows], np.array([candidates[k][0] for k in group])
            supported = (seen == OTHER) | (kind == 'hedge') & np.isin(seen, VEGETATION) | (kind == SURVEYED) & (seen == GROUND)
            rows, group, wall = rows[supported], group[supported], kind[supported] == SURVEYED
            base = ground.heights(xy[rows])
            for k in np.unique(group[wall]):
                here = np.flatnonzero(group == k)
                if k not in walls:
                    walls[k] = barriers.Wall(candidates[k][1], ground.heights)
                base[here] = walls[k].heads[walls[k].tree.query(xy[rows][here])[1]]
            heights = height[take][rows] - base
            valid = np.isfinite(heights) & (heights < 4.5) & (wall | (heights > 0.14))
            for k, z in zip(group[valid], heights[valid]):
                samples[k].append(z)
        print(f'barrier heights: {e}-{n}', flush=True)

    for k, values in samples.items():
        kind, _, ident, length = candidates[k]
        if len(values) < max(5, length):
            continue
        lower, middle, upper = np.quantile(values, (0.25, 0.5, 0.8))
        if kind == SURVEYED:
            # what is well over the most of it grows there; what is below is the wall's face
            top = upper if upper - middle < 0.6 else middle
            if top <= HIGHEST:
                yield [ident, round(max(float(top), LOWEST), 2)]
            continue
        # Reject mixed returns from a slope or vegetation behind a thin wall.
        if kind != 'hedge' and (upper - lower > 0.6 or upper > middle * 1.65):
            continue
        yield [ident, round(float(upper), 2)]


def main():
    ground = Ground(MADE / 'ground')
    bounds = barriers.box_of(ground)
    mapped = barriers.mapped(bounds, osm.only('barriers', barriers.FILTER))
    candidates = [(kind, line.buffer(width / 2 + 0.15), barriers.mapped_key(line), line.length)
                  for kind, line, tags in mapped if kind != 'fence' and 'height' not in tags
                  for width, _ in (barriers.SIZES[kind],)]
    candidates += [(SURVEYED, poly, wall_tops.key(poly), poly.length / 2)
                   for poly, _ in barriers.surveyed(bounds) if 2 * poly.area / poly.length < barriers.WIDE]   # a wide one is a slope
    rows = list(measure(ground, candidates))
    path = TILES / 'barrier-heights.json'
    temporary = path.with_suffix('.tmp')
    write_rows(temporary, rows)
    temporary.replace(path)
    print(f'{len(rows)} barrier heights', flush=True)


if __name__ == '__main__':
    main()
