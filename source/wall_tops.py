"""The tops of the walls, as straight lines: a mason's wall is level, or rises evenly, and steps.

Over the ground's own height a top is as bumpy as the soil behind it, and sags and bulges along the wall. So it is measured in the laser
scan (measure_walls.py, into tiles/walls.json), and where that doesn't see it, it is the ground's with the bumps taken out (straight())."""
import hashlib, json, math

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import substring

import ground_cache
from ground_walls import ASIDE, THIN, footprint
from swissdata import TILES

FILE = TILES / 'walls.json'
EVERY = 0.5      # m along a wall's outline, where its top is looked at
BREAK = 0.15     # m²: what a bend or step has to take off the sum of the squares of what the top is off its lines
SHORT = 3.0      # m: a shorter line is a bush on the wall, or a place where the scan saw something else
OFF = 0.25       # m: what is further off than the samples beside it counts no more
LONGEST = 240    # samples in one straight line
STEP = 0.12      # m: a smaller step is none, its two lines meet in the middle
BESIDE = 0.02    # m along the wall from one side of a step to the other
LEAST = 1.0      # m of an outline that are a side of their own


def key(shape):
    return hashlib.sha256(shapely.normalize(shape).wkb).hexdigest()[:20]


def read():
    """What measure_walls.py found: the walls that only the scan shows, as thin areas, each with its top, and the tops of the cadastral
    survey's ({key: top}). A top is the lines of each of the wall's sides() or of parts of them, [(m along its outlines(), heights)], as from straight(), without
    heights (NaN) where the scan doesn't see enough of it."""
    alone, surveyed = [], {}
    for wall, top in json.loads(FILE.read_text()):
        top = [np.array(side, float).reshape(-1, 2).T for side in top]
        if isinstance(wall, str):
            surveyed[wall] = top
        else:
            alone.append((footprint(shapely.LineString(np.reshape(wall, (-1, 2))), THIN), top))
    return alone, surveyed


def sides(wall):
    """Where the top of a wall (an area) is looked at, as m along its outlines(): once for the two sides of it, so that it is level from one to
    the other. A list for each side that has no other."""
    s, at, of, lengths, start = [], [], [], [], 0
    for k, ring in enumerate(outlines(wall)):
        on = np.linspace(0, ring.length, max(4, round(ring.length / EVERY)) + 1)
        s.append(start + on)
        at.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, on)))
        of += [k] * len(on)
        lengths.append(ring.length)
        start += ring.length
    s, at, of = np.concatenate(s), np.concatenate(at), np.array(of)
    near = math.hypot(2.6 * wall.area / wall.length, 0.6 * EVERY)
    other = np.zeros(len(s), bool)
    for a, b in sorted(cKDTree(at).query_pairs(near)):
        if (of[a] != of[b] or min(s[b] - s[a], lengths[of[a]] - s[b] + s[a]) > 2.5 * near) and not other[a]:
            other[b] = True
    runs = [s[k] for k in np.split(np.arange(len(s)), np.flatnonzero((np.diff(other) != 0) | (np.diff(of) != 0)) + 1) if not other[k[0]]]
    long = [run for run in runs if run[-1] - run[0] >= LEAST]
    return long or [max(runs, key=len)] if max(map(len, runs)) > 1 else [s[of == 0]]


def outlines(wall):
    """Its outer outline and those of its holes, which begin at the same place for the same area."""
    wall = shapely.normalize(wall)
    return [wall.exterior, *wall.interiors]


def side_line(wall, s):
    """The part of a wall's outlines() from s[0] to s[-1]."""
    start = 0
    for ring in outlines(wall):
        if s[0] < start + ring.length - 0.01:   # the file has whole centimetres
            return substring(ring, s[0] - start, s[-1] - start)
        start += ring.length
    raise ValueError('not on its outline')


def points_on(line, s, by=0.005):
    """The points at so many m along a line, and its direction (of length 1) there, as `by` m ahead and back show it."""
    at, ahead, back = (shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(s + d, 0, line.length))) for d in (0, by, -by))
    return at, (ahead - back) / np.maximum(np.hypot(*(ahead - back).T), 1e-9)[:, None]


def cuts(line, s, reach):
    """Short lines across a line at so many m along it."""
    at, way = points_on(line, s)
    out = reach * np.column_stack([-way[:, 1], way[:, 0]])
    return shapely.linestrings(np.stack([at - out, at + out], 1))


class Top:
    """The top of a wall (an area): `lines` as read() gives them."""

    def __init__(self, wall, lines):
        self.wall, self.lines = wall, list(lines)
        self.parts = np.array([side_line(wall, s) for s, _ in lines])
        self.reach = 3 * wall.area / wall.length + 0.1

    def at(self, points):
        """Its height at points, NaN where not known."""
        points = shapely.points(points)
        nearest = shapely.distance(points[:, None], self.parts).argmin(1)
        z = np.empty(len(points))
        for k, (s, heights) in enumerate(self.lines):
            here = nearest == k
            z[here] = np.interp(s[0] + shapely.line_locate_point(self.parts[k], points[here]), s, heights)
        return z

    def raised(self, by):
        self.lines = [(s, z + by) for s, z in self.lines]

    def where_known(self, other):
        """This one, with what isn't known of it from another Top."""
        lines = []
        for k, (s, z) in enumerate(self.lines):
            if np.isnan(z).any():
                s = s[0] + np.linspace(0, s[-1] - s[0], max(2, round((s[-1] - s[0]) / EVERY)) + 1)
                s, z = straight(s, other.at(shapely.get_coordinates(shapely.line_interpolate_point(self.parts[k], s - s[0]))))
            lines.append((s, z))
        return Top(self.wall, lines)

    def bends(self):
        """Lines across the wall where its top bends or steps."""
        # one side can end over or under where the next begins, or itself: a corner on both
        ends = lambda part: [BESIDE / 2, part.length - BESIDE / 2] if len(self.parts) > 1 or part.is_closed else []
        return np.concatenate([cuts(part, np.concatenate([s[1:-1] - s[0], ends(part)]), self.reach)
                               for part, (s, _) in zip(self.parts, self.lines)])


class Tops:
    """The tops of walls: [(its area, its lines)]."""

    def __init__(self, walls):
        self.tops = [Top(wall, lines) for wall, lines in walls]
        self.tree = shapely.STRtree([wall.boundary for wall, _ in walls])
        # its code too: ground_walls.py's own doesn't name it
        self.made_from = (ground_cache.made_with('wall_tops.py', 'Tops').encode(),
                          *(part for wall, lines in walls for part in (wall, *(np.array(line) for line in lines))))

    def at(self, points):
        """The height of the top of the wall that the points are on the outline of, NaN where there is none."""
        z = np.full(len(points), np.nan)
        k, wall = self.tree.query_nearest(shapely.points(points), max_distance=ASIDE, all_matches=False)
        for i in np.unique(wall):
            z[k[wall == i]] = self.tops[i].at(points[k[wall == i]])
        return z


def straight(s, z):
    """The straight lines through() heights, and level from the first and last place where they are known to the ends. None without any height."""
    line = through(s, z)
    return line and level_to(s[0], s[-1], *line)


def level_to(start, end, s, z):
    """The lines with ends at `s` and heights `z`, going on level to a start and an end."""
    before, after = [start] * int(start < s[0]), [end] * int(end > s[-1])
    return np.array([*before, *s, *after]), np.array([z[0]] * len(before) + [*z] + [z[-1]] * len(after))


def through(s, z):
    """The straight lines through heights `z` (NaN where not known) at `s` m along a wall, as few as are close, from the first known one to the
    last: (their ends' `s`, heights), one under the other at a step. None without any."""
    known = np.isfinite(z)
    if known.sum() < 2:
        return None
    lines = fitted(s, z, known)
    while len(lines) > 1:
        # the shortest line goes, unless it is a long one, and what is beside it goes on there
        k = min(range(len(lines)), key=lambda k: lines[k][1] - lines[k][0])
        if lines[k][1] - lines[k][0] >= SHORT:
            break
        out = (s >= lines[k][0]) & (s <= lines[k][1])
        if not (known & ~out).sum() > 1:
            break
        known &= ~out
        lines = fitted(s, z, known)
    ends, heights = [lines[0][0]], [lines[0][2]]
    for (_, at, _, high), (_, _, low, _) in zip(lines, lines[1:]):
        if abs(high - low) < STEP:
            ends.append(at)
            heights.append((high + low) / 2)
        else:
            ends += [at - BESIDE / 2, at + BESIDE / 2]
            heights += [high, low]
    return np.array([*ends, lines[-1][1]]), np.array([*heights, lines[-1][3]])


def fitted(s, z, known):
    """The lines through the `known` heights, from the first to the last of them: [(from, to, height there, height there)]."""
    x, y = s[known], z[known]
    # single ones off the others tell nothing
    near = np.array([np.median(y[max(0, k - 2):k + 3]) for k in range(len(y))])
    y = np.where(np.abs(y - near) > OFF, near, y)
    n, level = len(x), np.median(y)
    y = y - level
    total = np.concatenate([np.zeros((1, 6)), np.cumsum(np.column_stack([np.ones(n), x, y, x * x, x * y, y * y]), 0)])

    def fit(a, b):
        """Of the lines through the samples from a to before b: height at 0, slope, and the sum of the squares."""
        m, sx, sy, sxx, sxy, syy = (total[b] - total[a]).T
        wide = m * sxx - sx * sx
        slope = np.where((m > 1) & (wide > 1e-9), (m * sxy - sx * sy) / np.where(wide > 1e-9, wide, 1), 0)
        rest = (sy - slope * sx) / m
        return rest, slope, np.maximum(syy - rest * sy - slope * sxy, 0)
    best, start = np.concatenate([[0], np.full(n, np.inf)]), np.zeros(n + 1, int)
    for b in range(1, n + 1):
        a = np.arange(max(0, b - LONGEST), b)
        cost = best[a] + fit(a, b)[2] + BREAK
        k = cost.argmin()
        best[b], start[b] = cost[k], a[k]
    breaks = [n]
    while breaks[-1]:
        breaks.append(start[breaks[-1]])
    breaks = np.array(breaks[::-1])
    rest, slope, _ = fit(breaks[:-1], breaks[1:])
    at = np.concatenate([[x[0]], (x[breaks[1:-1] - 1] + x[breaks[1:-1]]) / 2, [x[-1]]])
    low, high = (rest + slope * at[k] + level for k in (slice(None, -1), slice(1, None)))
    return list(zip(at[:-1], at[1:], low, high))
