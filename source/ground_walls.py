"""The ground on both sides of a wall, for swissground.py.

A cell of the terrain on which a retaining wall stands has a height between its foot and its top, and a height read
between two cells on its two sides has too. The street at its foot then climbs it, the garden on top falls off, and the
wall between them is a ragged bank. The cadastral survey has the walls' outlines to a few cm, and those of the
buildings, beside which the terrain is a guess at what lies under them.

So no height here comes from the other side: a point's is that of a plane through the cells round it that see it past
all outlines (the usual way to keep a fault or a wall in a gridded surface: interpolation with barriers), and so are the
cells anew that an outline cuts.

The ground draws no wall: the buildings' model or, where that has none, barriers.py does, so that each is there once. Below
a wall the ground goes on at the level of its foot, and it steps up out of sight, at the wall's upper edge (rises()): an
edge of the ground's triangles with two heights (ground_tin.py)."""
import math

import numpy as np
import shapely
from scipy.ndimage import label, median_filter
from scipy.spatial import cKDTree
from shapely.ops import substring

import ground_cache
from swissdata import Grid
from under_bridges import area

WALL = 'Mauer'
THIN = 0.25        # m, the width of a wall that the survey has as a line
WIDEST = 12        # m, how far the other side of a wall is looked for
CUT = 0.6          # m from an outline to the middle of a cell that it cuts
GAP = 2 * CUT      # m between two walls, with no whole cell in it: they are one for the ground
NEAR = 2.1         # m from an outline: the heights within are made from the cells that see them
REACH = 3.5        # m, from where these cells are taken
CELLS = 24         # of them, at most
SIGMA = 1.2        # m, of their Gaussian weights
UNSEEN = 0.05      # the weight of a cell that the scan doesn't see
LEVEL = 0.15       # m²: how much the plane is held level (at the edge of few cells it would tilt anyhow)
OUTLIER = 0.3      # m off the first plane: left out of the second
BEYOND = 0.5       # m that a plane goes on above or below the cells it is made from
ASIDE = 0.06       # m beside an outline that a point on it is looked at from
STEP = 0.3         # m between its two sides, over STEP_LENGTH m: a wall between two heights
STEP_LENGTH = 1.5
LEVELS = 4         # where walls meet, at most
AROUND = np.array([(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4])


def footprint(line, width):
    return line.buffer(width / 2, join_style='mitre', cap_style='flat')


def surveyed(areas, lines):
    """The survey's walls as (polygon, whether it has it as an area), from its objects (kind, rings) of both."""
    for kind, rings in areas:
        if kind == WALL and len(rings[0]) >= 4:
            yield from ((p, True) for p in shapely.get_parts(area(rings)))
    for kind, rings in lines:
        if kind == WALL and len(rings[0]) >= 2:
            yield from ((p, False) for p in shapely.get_parts(footprint(shapely.LineString(rings[0]), THIN)))


def sides_of(lines):
    """An index of the single sides of lines."""
    points, ring = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
    same = ring[1:] == ring[:-1]
    return shapely.STRtree(shapely.linestrings(np.stack([points[:-1][same], points[1:][same]], 1)))


def through(walls, points, ways, most):
    """How far it is from points on or in `walls` along the ways until they come out, inf where not within `most` m. A way
    that is out at once goes along the wall's own side, at a corner, and has none."""
    far, ways = np.full(len(points), np.inf), np.broadcast_to(ways, points.shape)
    on = np.flatnonzero(shapely.contains_xy(walls, *(points + ASIDE * ways).T))
    d = 2 * ASIDE
    while len(on) and d < most:
        free = ~shapely.contains_xy(walls, *(points[on] + d * ways[on]).T)
        far[on[free]] = d
        on = on[~free]
        d = 1.1 * d + 0.03
    return far


def runs(ring, high):
    """The parts of a ring where `high`, one for each of its equal pieces, is set, from STEP_LENGTH on."""
    if high.all():
        return [ring]
    turn = int(np.flatnonzero(~high)[0])   # a part may go on over the ring's start
    parts, number = label(np.roll(high, -turn))
    lines = []
    for k in range(1, number + 1):
        here = np.flatnonzero(parts == k)
        a, b = (here[0] + turn) / len(high), (here[-1] + 1 + turn) / len(high)
        if (b - a) * ring.length < STEP_LENGTH:
            continue
        if b <= 1 or a >= 1:
            lines.append(substring(ring, a % 1, b - (a >= 1), normalized=True))
        else:
            ends = substring(ring, a, 1, normalized=True), substring(ring, 0, b - 1, normalized=True)
            lines.append(shapely.LineString([*ends[0].coords, *ends[1].coords[1:]]))
    return lines


class Walled(Grid):
    """A swissdata.Grid whose heights keep to their side of the `walls` and `buildings` (polygons). `raw`: its heights
    before they were smoothed over the outlines; `seen`: its cells that the scan has; `tops`: the walls' (wall_tops.Tops), where measured:
    the ground behind one doesn't stand over it, but goes no lower than at its foot."""

    paving = None   # a ground_edges.Paving

    def __init__(self, grid, raw, seen, walls, buildings, tops=None):
        self.e0, self.n0, self.step, self.w, self.h = grid.e0, grid.n0, grid.step, grid.w, grid.h
        self.z = np.array(grid.z, float)
        # walls side by side are one: nothing tells the ground in a gap between them
        closed = shapely.union_all(walls).buffer(GAP / 2, join_style='mitre').buffer(-GAP / 2, join_style='mitre')
        self.walls, self.buildings = shapely.union_all([closed, *walls]), shapely.union_all(buildings)
        shapely.prepare(self.walls)
        shapely.prepare(self.buildings)
        self.sides = sides_of(shapely.boundary([g for g in (self.walls, self.buildings) if not g.is_empty]))
        # its code too: ground_tin.py's own doesn't name it
        self.made_from = self.walls, self.buildings, np.asarray(seen), ground_cache.made_with('ground_walls.py', 'Walled').encode()
        self.tops = tops
        if tops:
            self.made_from += tops.made_from
        jj, ii = np.mgrid[0:self.h, 0:self.w]
        self.centres = np.column_stack([self.e0 + ii.ravel() * self.step, self.n0 + jj.ravel() * self.step])
        off = self.off(self.centres, NEAR + REACH)
        self.z = np.where(off < NEAR, np.asarray(raw).ravel(), self.z)
        self.weight = np.where(np.asarray(seen).ravel(), 1, UNSEEN)
        walled, housed = (shapely.contains_xy(area, *self.centres.T) for area in (self.walls, self.buildings))
        # the cells that are whole, from which those near an outline are made anew
        usable = np.isfinite(off) & ~walled
        self.index(np.flatnonzero(usable & (off > CUT)))
        again = np.flatnonzero((off < NEAR) & ~housed & ~walled)
        z, found = self.fit(self.centres[again], self.centres[again])
        self.z[again[found]] = z[found]
        lost = np.zeros(len(self.z), bool)
        lost[again[~found]] = True
        self.index(np.flatnonzero(usable & (off > ASIDE) & ((off > CUT) | ~lost)))
        # the walls' cells are no ground, and under a building's edge it goes from its height outside to that inside as it comes
        self.within = walled | housed & (off < NEAR)

    def pave(self, paving):
        """Keeps the paving level up to its edges (a ground_edges.Paving made from this)."""
        at = ~self.within
        self.z[at] = paving.at(self.centres[at], self.z[at])
        self.paving = paving
        self.made_from += paving.made_from

    def index(self, cells):
        self.cells = cells
        self.tree = cKDTree(self.centres[self.cells])

    def off(self, points, most):
        """How far the points are from an outline, inf from `most` on."""
        found = np.full(len(points), np.inf)
        (i, _), d = self.sides.query_nearest(shapely.points(points), max_distance=most, return_distance=True, all_matches=False)
        found[i] = d
        return found

    def fit(self, points, eyes):
        """The heights at the points of planes through the cells that the `eyes` beside them see, and which have one."""
        d, k = self.tree.query(eyes, CELLS, distance_upper_bound=REACH)
        of, rank = np.nonzero(np.isfinite(d))
        cell = self.cells[k[of, rank]]
        rays = shapely.linestrings(np.stack([eyes[of], self.centres[cell]], 1))
        hidden = np.zeros(len(rays), bool)
        hidden[self.sides.query(rays, 'intersects')[0]] = True
        of, cell, d = of[~hidden], cell[~hidden], d[of, rank][~hidden]
        w = np.exp(-d * d / (2 * SIGMA * SIGMA)) * self.weight[cell]
        x, z = self.centres[cell] - points[of], self.z[cell]
        total = lambda v: np.bincount(of, v, len(points))
        found = np.bincount(of, minlength=len(points)) > 0
        middle = total(w * z) / np.maximum(total(w), 1e-9)
        for last in (False, True):
            s, r = total(w), z - middle[of]
            sx, sy = total(w * x[:, 0]), total(w * x[:, 1])
            m = np.stack([s, sx, sy, sx, total(w * x[:, 0] ** 2) + LEVEL * s, total(w * x[:, 0] * x[:, 1]),
                          sy, total(w * x[:, 0] * x[:, 1]), total(w * x[:, 1] ** 2) + LEVEL * s], 1).reshape(-1, 3, 3)
            m[~found] = np.eye(3)
            plane = np.linalg.solve(m, np.stack([total(w * r), total(w * x[:, 0] * r), total(w * x[:, 1] * r)], 1)[:, :, None])[:, :, 0]
            if not last:
                off = np.abs(r - plane[of, 0] - (plane[of, 1:] * x).sum(1))
                kept = w * (off <= np.maximum(OUTLIER, (total(w * off) / np.maximum(s, 1e-9))[of]))
                w = np.where((total(kept) > 0.2 * s)[of], kept, w)
        low, high = np.full(len(points), np.inf), np.full(len(points), -np.inf)
        np.minimum.at(low, of, z)
        np.maximum.at(high, of, z)
        return np.clip(middle + plane[:, 0], low - BEYOND, high + BEYOND), found

    def solid(self, points):
        """Whether the points are in a wall or a building."""
        return shapely.contains_xy(self.walls, *points.T) | shapely.contains_xy(self.buildings, *points.T)

    def eyes(self, points):
        """Where to look from at points on an outline: beside it, on the ground, and which have some: not between a wall and a building."""
        best, most = points.copy(), np.full(len(points), -1.0)
        for side in AROUND * ASIDE:
            p = points + side
            open_ = ~self.solid(p)
            free = np.full(len(p), -1.0)
            free[open_] = np.minimum(self.off(p[open_], ASIDE), ASIDE)
            better = free > most + 1e-3
            best[better], most[better] = p[better], free[better]
        return best, most > ASIDE / 2   # less is along the edge between the two

    def at_many(self, points):
        """As Grid's, but near an outline from what lies on the same side of it, on it from beside it, and in a wall from its foot."""
        points = np.asarray(points, float)
        heights = super().at_many(points)
        if not len(points):
            return heights
        off = self.off(points, NEAR)
        walled = shapely.contains_xy(self.walls, *points.T) & (off >= ASIDE)
        near = np.flatnonzero((off < NEAR) & ((off < ASIDE) | ~shapely.contains_xy(self.buildings, *points.T)) & ~walled)
        eyes = points[near].copy()
        on = off[near] < ASIDE
        eyes[on], free = self.eyes(eyes[on])
        z, found = self.fit(points[near], eyes)
        heights[near[found]] = z[found]
        inside = np.concatenate([np.flatnonzero(walled), near[on][~free]])
        foot = self.foot(points[inside])
        heights[inside] = np.where(np.isfinite(foot), foot, heights[inside])
        if self.paving:
            open_ = off >= ASIDE   # not on a wall's or a house's own edge
            heights[open_] = self.paving.at(points[open_], heights[open_])
        if self.tops:
            edge = np.flatnonzero(off < ASIDE)
            top = self.tops.at(points[edge])
            over = top < heights[edge]
            edge, top = edge[over], top[over]
            foot = self.foot(points[edge])   # none where a house is at the other side
            heights[edge] = np.where(np.isfinite(foot), np.maximum(top, np.minimum(heights[edge], foot)), top)
        return heights

    def foot(self, points):
        """The lowest ground beside the wall that the points are on or in, inf where there is none."""
        foot = np.full(len(points), np.inf)
        for way in AROUND:
            z, found = self.out(points, way)[:2]
            foot[found] = np.minimum(foot[found], z[found])
        return foot

    def out(self, points, ways):
        """The ground's height where the ways from points on or in a wall come out of it, which have one, and how far that is."""
        ways = np.broadcast_to(ways, points.shape)
        far = through(self.walls, points, ways, WIDEST)
        heights, found = np.zeros(len(points)), np.isfinite(far)
        eyes = points[found] + (far[found] + ASIDE)[:, None] * ways[found]
        at = np.flatnonzero(found)
        z, seen = self.fit(eyes, eyes)
        seen &= ~shapely.contains_xy(self.buildings, *eyes.T)
        heights[at], found[at] = z, seen
        return heights, found, far

    def across(self, points, way):
        """The ground's height at the other side of the wall from the points on its outline, with the wall on the left of the `way`
        there, which have one, where it is nearest, straight or aslant, and which have several there, where walls meet."""
        ahead = way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        left = np.column_stack([-ahead[:, 1], ahead[:, 0]])
        heights, found, nearest = np.zeros(len(points)), np.zeros(len(points), bool), np.full(len(points), np.inf)
        low, high = np.full(len(points), np.inf), np.full(len(points), -np.inf)
        for turn in np.radians((0, -45, 45, -70, 70)):
            z, seen, far = self.out(points, np.cos(turn) * left + np.sin(turn) * ahead)
            better = seen & (far < nearest - 0.1)
            heights[better], nearest[better], found[better] = z[better], far[better], True
            low[seen], high[seen] = np.minimum(low[seen], z[seen]), np.maximum(high[seen], z[seen])
        return heights, found, high - low > STEP

    def outlined(self, points):
        """Which of the points are on a wall's outline."""
        return shapely.dwithin(shapely.points(points), self.walls, 0.02) & (self.off(points, 0.02) < 0.02)

    def levels(self, points):
        """The heights of the ground round points where walls meet, STEP and more apart: the lowest first, LEVELS for each, NaN
        where there are no more."""
        ways = np.array([(np.cos(a), np.sin(a)) for a in np.arange(16) * np.pi / 8])
        z = np.stack([np.where(seen, h, np.nan) for way in ways for h, seen, _ in [self.out(points, way)]], 1)
        z = np.sort(z, 1)
        level = np.cumsum(np.diff(z, axis=1, prepend=z[:, :1]) > STEP, axis=1)
        with np.errstate(invalid='ignore'):   # no more: NaN
            return np.stack([np.where(here, z, 0).sum(1) / here.sum(1) for here in ((level == k) & np.isfinite(z) for k in range(LEVELS))], 1)

    def crossed(self, points, ends):
        """Whether there is a wall between the points and the ends."""
        return shapely.intersects(self.walls, shapely.linestrings(np.stack([points, ends], 1)))

    def rises(self):
        """The upper edges of the walls between two heights, STEP and more, as lines with the higher side on the left."""
        rings = [r for r in shapely.get_parts(shapely.boundary(shapely.orient_polygons(shapely.get_parts(self.walls)))) if r.length >= STEP_LENGTH]
        if not rings:
            return []
        count = [math.ceil(ring.length / 0.5) for ring in rings]
        t = np.concatenate([(np.arange(n) + 0.5) / n for n in count])
        of = np.repeat(np.array(rings, object), count)
        at = lambda t: shapely.get_coordinates(shapely.line_interpolate_point(of, t, normalized=True))
        p, way = at(t), at(t + 1e-4) - at(t - 1e-4)
        low, found, _ = self.across(p, way)
        # beside a building there is no ground to step up to
        out = np.column_stack([way[:, 1], -way[:, 0]]) / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        found &= ~shapely.contains_xy(self.buildings, *(p + ASIDE * out).T)
        rise = np.where(found, self.at_many(p) - low, 0)
        lines = []
        for ring, r in zip(rings, np.split(rise, np.cumsum(count)[:-1])):
            high = median_filter(r, min(5, len(r)), mode='wrap') > STEP   # single ones among others go with them
            lines += [line.reverse() for line in runs(ring, high)]
        return lines
