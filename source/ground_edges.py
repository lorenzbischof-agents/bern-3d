"""Clean edges of paved ground, for swissground.py.

The survey has the edge of a street or a paved yard to a few cm, but the scan's cells there (1 m) mix the paving with
the bank or the wall behind it, differently from cell to cell: the paving climbs, and its edge is a wavy line.

walls(): some of these are walls that the survey doesn't have as such: the fronts of underground garages, loading docks, and
others that it leaves out. One is where the ground on the two sides of an edge, each carried on to it from the cells on its own
side, is a step apart and is up there within a cell of it, and goes on flatter: a bank does not. Cells of 1 m can't tell a wall from
a short steep bank, so measure_walls.py looks for its face in the scan's points, and the ground has only those where it finds one.

Paving: everywhere else the paving keeps its own level up to its edge, smoothed along it as a kerb is, and the bank
starts there."""
import math

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree
from shapely.ops import substring

import ground_cache
import osm
from ground_walls import THIN
from under_bridges import THROUGH

UNDER = 'unterirdisches_Gebaeude'
FILTER = 'w/barrier=wall,retaining_wall'
STREET, YARD = THROUGH[0], 'uebrige_befestigte'
# m from these covers the edge of a track or street has a steep cut of earth, which looks as a wall does in the scan
EARTH = {'geschlossener_Wald': 5, 'Acker_Wiese_Weide': 1}
ALONE, STEP = 1.0, 0.6   # m, the least height of a wall that only the scan shows, and of one that OpenStreetMap has too:
                         # a lower step looks the same in the scan whether it is a wall or a short bank
SHORTEST = 4        # m of it
UP = 0.75, 2        # times its height is between the FIRST cells on both sides: more is a hole beside it
FIRST, NEXT = 1.75, 2.75   # m from the edge to the middles of the first cells that it doesn't cut and of those behind them, at most
FLATTER = 0.4       # what these rise together on both sides, of what the first ones do over the edge: a bank goes on rising
CELLS = 0.75, 4.0   # m from it, those whose plane tells the ground's height at the edge
ASIDE = 2.0         # m along it to both sides
FEWEST, AROUND = 6, 70   # of them, and of cells as far from a point
LEVEL = 0.5         # m²: how much the plane is held level
APART = 1.0         # m from a wall or a house that is known, where there is no other
OFF = 2.0           # m that a wall in OpenStreetMap may be off: as far from another it is the same, and as far it is looked for
BLEND = 1.5         # m from the edge over which the heights go over into the scan's
SMOOTH = 2.0        # m along it, the Gaussian's
JUMP = 0.3          # m between two points EVERY m apart: a step, not smoothed
EVERY = 0.25        # m


def read(path):
    """The walls on the ground in OpenStreetMap (an extract by FILTER), as lines."""
    nodes, ways = osm.read(path)
    return [shapely.LineString(points) for tags, ids in ways if {tags.get(k, 'no') for k in ('bridge', 'tunnel', 'layer')} <= {'no', '0'}
            and len(points := [nodes[i][:2] for i in ids if i in nodes]) >= 2]


class Line:
    """Points on a line, `every` m or closer: the same ones on an edge in every square, but on the one piece of it that the box cuts."""

    def __init__(self, line, every):
        self.line = line
        corners = shapely.get_coordinates(shapely.segmentize(line, every))
        ways = np.diff(corners, axis=0)
        size = np.hypot(*ways.T)
        self.points = (corners[:-1] + corners[1:]) / 2
        self.left = np.column_stack([-ways[:, 1], ways[:, 0]]) / np.maximum(size, 1e-9)[:, None]
        self.ends = np.concatenate([[0], np.cumsum(size)])   # m along the line, of the piece round each point


def outlines(area, box):
    """An area's outlines within the box, the area on the left."""
    rings = shapely.get_parts(shapely.boundary(shapely.orient_polygons(shapely.get_parts(area))))
    return [line for line in shapely.get_parts(shapely.line_merge(shapely.clip_by_rect(rings, *box), directed=True)) if line.length > 0]


def middle(values, which):
    """The median of each row's values `which` are set, NaN where there are none."""
    some = np.sort(np.where(which, values, np.inf), 1)
    n = which.sum(1)
    row = np.arange(len(n))
    return np.where(n > 0, (some[row, np.maximum(n - 1, 0) // 2] + some[row, np.minimum(n // 2, some.shape[1] - 1)]) / 2, np.nan)


def side(tree, z, points, left):
    """The ground's height at points of an edge, carried on from the cells on its left, NaN where there are too few, and that of the
    first of these cells and of those behind them."""
    d, k = tree.query(points, AROUND, distance_upper_bound=math.hypot(CELLS[1], ASIDE))
    there = np.isfinite(d)
    k[~there] = 0
    way = tree.data[k] - points[:, None]
    off, by = (way * left[:, None]).sum(2), (way * np.column_stack([left[:, 1], -left[:, 0]])[:, None]).sum(2)
    near = there & (off >= CELLS[0]) & (off <= CELLS[1]) & (np.abs(by) <= ASIDE)
    h = z[k]
    first, after = middle(h, near & (off <= FIRST)), middle(h, near & (off > FIRST) & (off <= NEXT))
    a, w = np.stack([np.ones(off.shape), off, by], 2), near.astype(float)
    for _ in range(3):   # robust: a bush or a parked car is off the plane
        plane = np.linalg.solve(np.einsum('pc,pci,pcj->pij', w, a, a) + np.diag([1e-9, LEVEL, LEVEL]), np.einsum('pc,pci,pc->pi', w, a, h)[:, :, None])
        w = near / np.maximum(np.abs(h - (a @ plane)[:, :, 0]), 0.1)
    return np.where(near.sum(1) >= FEWEST, plane[:, 0, 0], np.nan), first, np.where(np.isfinite(after), after, first)   # the last where it sees them


def steps(tree, z, points, left, least):
    """How much higher the ground is on the right of the points of an edge where it has a wall there, of `least` m or more, 0 elsewhere."""
    (a, a1, a2), (b, b1, b2) = side(tree, z, points, left), side(tree, z, points, -left)
    jump = b - a
    rise = np.sign(jump) * (b1 - a1)
    with np.errstate(invalid='ignore'):
        return np.where((np.abs(jump) >= least) & (rise >= UP[0] * np.abs(jump)) & (rise <= UP[1] * np.abs(jump))
                       & (np.sign(jump) * (b2 - b1 + a1 - a2) <= FLATTER * rise), jump, 0)


def stretches(line, rise):
    """The parts of a Line with a step to the same side, without single points that have another; on a ring also over its start."""
    closed = line.line.is_closed
    for up in (rise > 0, rise < 0):
        on = median_filter(up, 5, mode='wrap' if closed else 'nearest') & np.isfinite(rise)
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]))).reshape(-1, 2)
        parts = [substring(line.line, line.ends[a], line.ends[b]) for a, b in edges]
        if closed and len(parts) > 1 and on[0] and on[-1]:
            parts[0] = shapely.LineString([*parts.pop().coords, *parts[0].coords[1:]])
        yield from (part for part in parts if part.length >= SHORTEST)


def walls(z, seen, centres, covers, under, mapped, known, box):
    """Where the scan's cells (`z`, those `seen`, at `centres`) may show a wall that no source has, as its middle lines: along the edges of the streets and
    of the paved yards among the `covers` ({kind: area}), of the underground buildings (`under`) and, which are off by a metre or two,
    along those in OpenStreetMap (`mapped`, lines). None near what is `known` (walls, houses, stairs, bridges)."""
    tree, z = cKDTree(centres[seen]), z[seen]
    found, known = [], shapely.STRtree(known)

    def rises(line, apart, closed_to, least, offs=(0,)):
        """steps() of a Line moved to its left by each of `offs`, NaN within `apart` of another wall and where it is `closed_to` one."""
        free = ~closed_to
        for those in (known, shapely.STRtree(found)):
            free[those.query(shapely.points(line.points), 'dwithin', distance=apart)[0]] = False
        rise = np.full((len(offs), len(free)), np.nan)
        if free.any():
            for row, off in zip(rise, offs):
                row[free] = steps(tree, z, line.points[free] + off * line.left[free], line.left[free], least)
        return rise

    def thin(line, rise, shift):
        # offset_curve() loses a part of a whole ring
        open_ = [half for part in stretches(line, rise) for half in ([substring(part, 0, 0.5, True), substring(part, 0.5, 1, True)] if part.is_closed else [part])]
        parts = [shapely.offset_curve(part, shift, join_style='mitre') for part in open_]
        return [p for p in shapely.get_parts(parts) if not p.is_empty]

    earth = {covers[k]: near for k, near in EARTH.items() if k in covers}
    shapely.prepare(list(earth))
    street = shapely.union_all([covers[k] for k in STREET if k in covers])
    for area, paved in ((street, True), (covers.get(YARD, shapely.Polygon()), True), (shapely.union_all(under), False)):
        for line in outlines(area, box):
            line = Line(line, 1)
            cut = np.zeros(len(line.points), bool)
            if paved:
                for cover, near in earth.items():
                    cut |= shapely.dwithin(cover, shapely.points(line.points), near)
            # its face on the edge: behind the paving, or the underground building's own
            found += thin(line, rises(line, APART, cut, ALONE)[0], -THIN / 2 if paved else THIN / 2)
    offs = np.arange(-OFF, OFF + 0.1, 0.5)
    for line in shapely.get_parts(shapely.clip_by_rect(list(mapped), *box)):
        if line.is_empty:
            continue
        line = Line(line, 1)
        rise = rises(line, OFF, np.zeros(len(line.points), bool), STEP, offs)
        many = (np.nan_to_num(rise) != 0).sum(1)
        best = np.flatnonzero(many >= 0.9 * many.max())   # where most of it has a step, the middle
        best = best[len(best) // 2]
        found += thin(line, rise[best], offs[best])
    return found


def levels(line, z, good, shut):
    """The values `z` at the points of a Line, known at the `good` ones, smoothed along it, and how far to trust them (0 to 1): less in a longer gap.
    Not past the points `shut`, nor past a step."""
    n, closed = len(z), line.line.is_closed
    level, trust = np.zeros(n), np.zeros(n)
    known = np.flatnonzero(good)
    if not len(known):
        return level, trust
    ends = shut.copy()
    after = np.roll(known, -1)
    ends[known] |= np.abs(z[after] - z[known]) > JUMP * np.maximum((after - known) % n, 1)
    ends[-1] |= not closed
    cuts = np.flatnonzero(ends)
    order = np.roll(np.arange(n), -(cuts[0] + 1)) if len(cuts) else np.arange(n)
    for part in np.split(order, np.flatnonzero(ends[order])[:-1] + 1):
        blur = lambda v: gaussian_filter1d(v, SMOOTH / EVERY, mode='nearest' if len(cuts) else 'wrap')
        weight, middle = blur(good[part].astype(float)), np.median(z[part][good[part]]) if good[part].any() else 0
        level[part] = middle + blur(np.where(good[part], z[part] - middle, 0)) / np.maximum(weight, 1e-6)
        trust[part] = np.clip(2 * weight, 0, 1)
    return level, trust


class Paving:
    """The heights near the edges of the paved ones of the `covers`, for a ground_walls.Walled; not within 0.5 m of what is `apart`."""

    def __init__(self, ground, covers, apart, box):
        self.area = shapely.union_all([covers[k] for k in (*STREET, YARD) if k in covers]).buffer(0.02).buffer(-0.02)   # without slits between two
        self.sides = ground.sides
        shapely.prepare(self.area)
        edges = outlines(self.area, box)
        lines = [Line(line, EVERY) for line in edges]
        inside = shapely.contains_xy(self.area, *ground.centres.T) & ~ground.within
        inside[shapely.STRtree(edges).query(shapely.points(ground.centres), 'dwithin', distance=0.6)[0]] = False   # those an edge cuts
        every, apart = ground.cells, shapely.STRtree(apart)
        ground.index(np.flatnonzero(inside))
        found = []
        for line in lines:
            eyes = line.points + 0.06 * line.left
            z, ok = ground.fit(line.points, eyes)
            ok &= np.isfinite(ground.tree.query(line.points, 5, distance_upper_bound=2.5)[0]).all(1)
            beside = np.zeros(len(ok), bool)
            beside[apart.query(shapely.points(line.points), 'dwithin', distance=0.5)[0]] = True
            level, trust = levels(line, z, ok & ~beside, beside | np.roll(beside, -1) | self.hidden(eyes, np.roll(eyes, -1, 0)))
            found.append((level, np.where(beside, 0, trust)))
        ground.index(every)
        # at each point of an edge its level and how far to trust it, and to the paving's side and to the other whether there is ground and its
        # height BLEND from there, the level where there is none
        heights = [np.zeros((0, 6))]
        for line, (z, trust) in zip(lines, found):
            columns = [z, trust]
            for way in (line.left, -line.left):
                far = line.points + BLEND * way
                free = (trust > 0) & (shapely.contains_xy(self.area, *far.T) == (way is line.left)) & ~self.hidden(line.points + 0.02 * way, far)
                h = ground.at_many(far)
                eyes = line.points + 0.06 * way
                h = levels(line, h, free, ~free | np.roll(~free, -1) | self.hidden(eyes, np.roll(eyes, -1, 0)))[0]
                columns += [free, np.where(free, h, z)]
            heights.append(np.column_stack(columns))
        self.edge, self.heights = np.vstack([np.zeros((0, 2)), *(line.points for line in lines)]), np.vstack(heights)
        self.made_from = self.area, self.edge, self.heights, ground_cache.made_with('ground_edges.py', 'Paving').encode()
        self.tree = cKDTree(self.edge)

    def hidden(self, points, ends):
        """Whether there is an outline between the points and the ends."""
        found = np.zeros(len(points), bool)
        found[self.sides.query(shapely.linestrings(np.stack([points, ends], 1)), 'intersects')[0]] = True
        return found

    def at(self, points, heights):
        """The `heights` at the points, near an edge that they see from its level to the terrain's BLEND from it."""
        d, q = self.tree.query(points, distance_upper_bound=BLEND)
        near = np.flatnonzero(np.isfinite(d))
        d, q, points = d[near], q[near], points[near]
        inside = shapely.contains_xy(self.area, *points.T)
        level, trust, free_in, far_in, free_out, far_out = self.heights[q].T
        free, far = np.where(inside, free_in, free_out) > 0, np.where(inside, far_in, far_out)
        free |= (d < 0.03) & ((free_in > 0) | (free_out > 0))   # on the edge itself
        # a wall's own face is on the edge: seen up to just before it
        back = points - self.edge[q]
        free &= (d < 0.05) | ~self.hidden(points, self.edge[q] + 0.04 * back / np.maximum(d, 1e-9)[:, None])
        t = d / BLEND
        heights = heights.copy()
        heights[near[free]] += (trust * (level * (1 - t) + far * t - heights[near]))[free]
        return heights
