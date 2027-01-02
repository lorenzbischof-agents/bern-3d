"""The stairs that go down a slope under a roof of their own, such as the Nydeggtreppe: how high the ground is under it, into
tiles/covered-stairs.json, for source/swissground.py.

    nix develop -c python3 source/covered_stairs.py

The laser scan sees no ground under such a roof, or takes the roof for it, and what fills the hole lies between the terrace above
and the street below: the steps came out through the roof, with their handrails and lamps. But the roof runs down over the
stair as high over it all the way, landings with landings. So under one that leaves no HEADROOM over the ground as it is made
otherwise, the ground is the roof lowered by its height over the ground that the scan sees at the stair's foot, in front of its lowest edge.

A row for each such roof (of tiles/shelters): the triangles of the ground under it, nine numbers each, LV95 m and m above the sea."""
import json, sys

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pack import ROOF, unpack
from platforms import cells_in
from survey import SOURCE as SURVEY, objects
from swissdata import TILES, alti_items, municipality, write_index, write_rows

FILE = TILES / 'covered-stairs.json'
SLOPES = 2.0       # m that a roof falls along a stair at least: those over a landing or a platform are level
ALONG = 0.3        # of a roof's plan that is over a stair, at least: else it is a roof over more than that
HEADROOM = 1.9     # m that anybody needs
LACKS = 0.1        # of the stair under it that is lower than this: more than a corner
ROOM = 2.1, 5.0    # m that a roof is over its stair
FOOT = 0.6, 3.0    # m over a roof's lowest corner that its lowest edge is, and from it to the ground in front
MARGIN = 50        # m round a roof that its ground is made with


class Surface:
    """A roof's top, or the ground under it, from its `triangles` (n x 3 x 3)."""

    def __init__(self, triangles):
        self.triangles = triangles
        a, b, c = triangles.transpose(1, 0, 2)
        self.normal = np.cross(b - a, c - a)
        self.plan = shapely.polygons(triangles[..., :2])
        self.area = shapely.union_all(self.plan, grid_size=0.001)
        self.tree = shapely.STRtree(self.plan)

    def heights(self, points):
        """Its height at points (n x 2) on it or its edge, NaN at others."""
        out = np.full(len(points), np.nan)
        at, face = self.tree.query(shapely.points(points), 'dwithin', 0.02)
        away = points[at] - self.triangles[face, 0, :2]
        out[at] = self.triangles[face, 0, 2] - (away * self.normal[face, :2]).sum(1) / self.normal[face, 2]
        return out


def read(path=FILE):
    return [Surface(np.array(row).reshape(-1, 3, 3)) for row in json.loads(path.read_text())]


def roofs(top):
    """The parts of a shelter's top that hang together."""
    if not len(top):
        return []
    _, corner = np.unique(np.round(top.reshape(-1, 3) * 1000).astype(np.int64), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 3)
    a, b = np.concatenate([corner[:, :2], corner[:, 1:]]).T
    _, part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (corner.max() + 1,) * 2), directed=False)
    part = part[corner[:, 0]]
    return [top[part == k] for k in np.unique(part)]


def room_at_foot(roof, scan, stairs):
    """How high a roof is over the ground the `scan` sees in front of its lowest edge, on the way of the `stairs`, or None."""
    up, out = FOOT
    corners = roof.triangles.reshape(-1, 3)
    edge = corners[corners[:, 2] < corners[:, 2].min() + up]
    reach = shapely.intersection(shapely.MultiPoint(edge[:, :2]).convex_hull.buffer(out), stairs.buffer(1)) - roof.area
    if reach.is_empty:
        return None
    room = edge[:, 2].min() - scan(cells_in(reach))
    room = room[(room > ROOM[0]) & (room < ROOM[1])]
    return float(np.median(room)) if len(room) else None


def main():
    # these read the stairs of this file
    from bernshelters import SOURCES
    from swissground import STEPS, ground_of, land_cover
    from swissplatforms import Bare
    from under_bridges import areas_of
    import wall_tops

    if len(sys.argv) != 1:
        sys.exit(__doc__)
    corners = np.array(municipality(351)) * 1000
    box = (*corners.min(0).tolist(), *(corners.max(0) + 1000).tolist())
    stairs = shapely.STRtree(areas_of(objects(box, 'SOSF'), STEPS))
    items, scan, rows = alti_items((box[0] - MARGIN, box[1] - MARGIN, box[2] + MARGIN, box[3] + MARGIN)), Bare(), []
    alone, tops = wall_tops.read()
    for path in sorted((TILES / 'shelters').glob('*.bin')):
        for _, triangles, kinds in unpack(path):
            for top in roofs(triangles[kinds == ROOF]):
                roof = Surface(top)
                under = shapely.union_all(stairs.geometries[stairs.query(roof.area, 'intersects')])
                on = shapely.intersection(under, roof.area)
                if np.ptp(top[..., 2]) < SLOPES or on.area < ALONG * roof.area.area:
                    continue
                west, south, east, north = on.bounds
                x, y = np.meshgrid(np.arange(west, east, 0.5), np.arange(south, north, 0.5))
                points = np.column_stack([x.ravel(), y.ravel()])
                points = points[shapely.contains_xy(on, *points.T)]
                reach = [int(v) for v in (*np.floor(roof.area.bounds[:2]) - MARGIN, *np.ceil(roof.area.bounds[2:]) + MARGIN)]
                ground = ground_of(reach, land_cover(objects(reach, 'LCSF')), list(objects(reach, 'SOSF')), items, list(objects(reach, 'SOLI')),
                                   [(wall, top) for wall, top in alone if shapely.intersects(wall, shapely.box(*reach))], tops)[0]
                over = roof.heights(points)
                lacks = np.mean(over - ground.at_many(points) < HEADROOM)
                room = room_at_foot(roof, scan, under)
                needed = lacks > LACKS and room is not None
                e, n = roof.area.centroid.coords[0]
                print(f'{e:.0f} {n:.0f}: falls {np.ptp(over):.1f} m, {lacks:.0%} without headroom, '
                      f'{"no ground seen at its foot" if room is None else f"{room:.2f} m over its foot"}{"" if needed else ", left out"}', file=sys.stderr)
                if needed:
                    rows.append(np.round(top - (0, 0, room), 3).reshape(-1, 9).tolist())
    write_rows(FILE, rows)
    print(f'{len(rows)} covered stairs', file=sys.stderr)
    write_index('covered-stairs', {}, {'sources': {'Cadastral survey (stairs)': SURVEY, '3D-Stadtmodell der Stadt Bern, Unterstände': SOURCES['3D-Stadtmodell der Stadt Bern, Unterstände'],
                'swissSURFACE3D (the ground at their foot)': {
                    'url': 'https://www.swisstopo.admin.ch/en/height-model-swisssurface3d',
                    'licence': 'swisstopo open geodata, https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices'}},
                'file': FILE.name, 'about': 'roofs that run down over a stair: source/covered_stairs.py says what a row has'}, replace=True)


if __name__ == '__main__':
    main()
