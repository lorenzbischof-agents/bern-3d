"""What swissSURFACE3D's points show of the walls, into tiles/walls.json for swissground.py and barriers.py (wall_tops.py reads it): how
high their tops are, and which of those that no source has are walls at all. By hand, after making the ground:

    nix develop .#data -c python3 source/measure_walls.py

Each line is a wall, [what, tops]: the key of one in the cadastral survey (wall_tops.key()), or for one that only the scan shows its
middle line (east, north, ...; LV95). The tops, for each of wall_tops.sides() or parts of them, are
where along its outline their straight lines begin and end, each with its height (null where the scan doesn't tell).

ground_edges.walls() says where the ground's cells of 1 m have a step that no source explains. A wall is upright: the ground
on both sides, carried on to it, is a step apart. That on a bank meets. Where the points don't tell, nothing is drawn."""
import argparse, functools, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import repeat
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.ops import substring

import barriers, ground_edges, osm, wall_tops
from city_ground import Ground
from ground_walls import THIN, footprint, surveyed
from platforms import read as read_platforms
from scan import GROUND, las_points, scan_item
from swissdata import CACHE, MADE, alti_items, fetch, write_rows
from swissground import land_cover, maybe_walls, raised_in, reach_of, sheets_of, sources_of, surveyed_in

OTHER = 1          # the scan's class of what is neither ground nor a plant, as the top of a free wall
EVERY = 0.5        # m along a wall
# across a wall that only the scan shows
ALONG = 0.75       # m along it to both sides, the points that are looked at together
ACROSS = 2.5       # m from it
PLACES = np.arange(-0.8, 0.81, 0.2)   # m across, where its face is looked for
CLEAR = 0.15       # m on both sides of that place, where points can be the face's
SIDE = 1.5         # m, the ground that tells the height of a side
FEWEST = 4         # of its points
WIDE = 0.3         # m that they spread over
ROUGH = 0.15       # m off it, at most, for half of them
GAP = 1.2          # m between the two sides, without ground: more, under a bush, could be a bank
LEAST = 0.5        # m, the height of the step
BETWEEN = 0.35     # of its height, up and down from its middle: the points there are its face's
UPRIGHT = 0.2, 0.3 # m across, and of its height, in which most of these lie: more, from some 60 degrees down, is a bank
SHORTEST = 3       # m of a wall
BEYOND = 5         # m that one is looked for beyond its square, so that it doesn't end at the edge
NEAR = 3           # m round the walls, the points that are kept
# its top
ROUND = 0.75       # m from a place on the outline, the points that tell it there
ON = 0.1           # m that they may be beside the wall
BEHIND = 0.4       # m, the same of a wall that only the scan shows: it stands somewhere behind the edge that it was found at
APART = 0.6        # m between the ground on its two sides, from which only its upper half is looked at
THICK = 0.2        # m, the heights of a top's points
FEW = 3            # of them
OVER = 2.5         # m over the ground behind the wall, at most: more is a tree
MOST = 0.5         # of those there, at least
SEEN = 0.4         # of a side, else its top is not known


def side_of(u, h):
    """The height at which the ground `h` at `u` m from a place comes to it, and from how far; None where it doesn't tell."""
    here = (u > CLEAR) & (u < SIDE)
    u, h = u[here], h[here]
    if len(u) < FEWEST or u.min() > GAP or np.ptp(u) < WIDE:
        return None
    du, dh = u[:, None] - u, h[:, None] - h
    far = du > WIDE / 2
    slope = np.median(dh[far] / du[far])   # Theil and Sen's: a few points of the face don't tilt it
    level = np.median(h - slope * u)
    return None if np.median(np.abs(h - level - slope * u)) > ROUGH else (level, u.min())


def halfway(x, z):
    """The height in the middle of the step that the ground has somewhere across, from its points at `x` m across; None without one. Each
    side goes on to it as it comes, so that a slope has no step, and what lies between is a face, not a bank."""
    most, middle, place = LEAST, None, 0
    for at in PLACES:
        left, right = side_of(x - at, z), side_of(at - x, z)
        if left and right and left[1] + right[1] < GAP and abs(left[0] - right[0]) >= most:
            most, middle, place = abs(left[0] - right[0]), (left[0] + right[0]) / 2, at
    if middle is None:
        return None
    between = x[(np.abs(z - middle) < BETWEEN * most) & (np.abs(x - place) < GAP)]
    return None if len(between) >= FEWEST and np.ptp(np.quantile(between, (0.1, 0.9))) > max(UPRIGHT[0], UPRIGHT[1] * most) else middle


def upright(line, points, tree):
    """Where a line has a wall: at EVERY m along it, NaN where not and else the height halfway up it."""
    s = np.arange(0, line.length + EVERY / 2, EVERY)
    at, way = wall_tops.points_on(line, s, 0.2)
    half = np.full(len(s), np.nan)
    for k, near in enumerate(tree.query_ball_point(at, np.hypot(ALONG, ACROSS))):
        off = points[near, :2] - at[k]
        here = np.abs(off @ way[k]) < ALONG
        found = halfway(off[here] @ (-way[k][1], way[k][0]), points[near, 2][here])
        if found is not None:
            half[k] = found
    return s, half


def real(line, points, tree):
    """The parts of a line that are walls, and how high the lower half of each goes."""
    s, half = upright(line, points, tree)
    on = median_filter(np.isfinite(half), 5, mode='nearest')
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]))).reshape(-1, 2)
    for a, b in edges:
        part = substring(line, max(s[a] - EVERY / 2, 0), min(s[b - 1] + EVERY / 2, line.length))
        if part.length >= SHORTEST:
            yield part, np.nanmedian(half[a:b])


def top(wall, points, tree, foot, head, on=ON):
    """The top of a wall (an area) from the points up to `on` m beside it, as wall_tops.read() gives it, or None. `foot` and `head`: the height
    of the ground on its two sides at points on its outline."""
    lines = []
    shapely.prepare(wall)
    for s in wall_tops.sides(wall):
        at, _ = wall_tops.points_on(wall_tops.side_line(wall, s), s - s[0])
        found = np.full(len(s), np.nan)
        for k, (near, low, high) in enumerate(zip(tree.query_ball_point(at, ROUND), foot(at), head(at))):
            near = points[near]
            h = np.sort(near[shapely.dwithin(wall, shapely.points(near[:, :2]), on), 2])
            # what holds ground goes up to it, also where only its foot is seen; one between two gardens can be open
            h = h[(h > ((low + high) / 2 if high - low > APART else low - THICK)) & (h < high + OVER)]
            if (up := h[h > high + THICK]).size >= FEW:
                h = up
            if len(h) >= FEW:
                count = np.searchsorted(h, h + THICK, 'right') - np.arange(len(h))
                best = np.flatnonzero(count >= 0.8 * count.max())[-1]
                if count[best] >= max(FEW, MOST * len(h)):
                    found[k] = np.median(h[best:best + count[best]])
        line = wall_tops.through(s, found) if np.isfinite(found).mean() >= SEEN else None
        unseen = [(s[0], s[-1])]
        if line:
            # an end that isn't seen is not known: the ground can rise there
            a, b = (end if abs(seen - end) < wall_tops.LEAST else seen for end, seen in ((s[0], line[0][0]), (s[-1], line[0][-1])))
            lines.append(wall_tops.level_to(a, b, *line))
            unseen = [(c, d) for c, d in ((s[0], a), (b, s[-1])) if c < d]
        lines += [(np.array(ends), np.full(2, np.nan)) for ends in unseen]
    return lines if any(np.isfinite(z).all() for _, z in lines) else None


def row(what, lines):
    return [what, [[None if np.isnan(v) else round(float(v), 2) for pair in zip(*side) for v in pair] for side in lines]]


@functools.cache
def ground():
    return Ground(MADE / 'ground')


def found_in(square, items, mapped, platforms):
    """Of a square where a wall may be that only the scan shows (lines, also a little beyond its edges), and the survey's walls, the whole of
    each in the square where most of it is."""
    box, reach = shapely.box(*box_of(square)), reach_of(square)
    found = surveyed_in(reach)
    bare, covers, _ = sources_of(reach, land_cover(found['LCSF']), items)
    maybe = [part for line in maybe_walls(reach, covers, found['SOSF'], found['SOLI'], bare, mapped, raised_in(platforms, reach))
             for part in shapely.get_parts(shapely.intersection(line, box.buffer(BEYOND, join_style='mitre'))) if part.geom_type == 'LineString' and part.length]
    return maybe, [wall for wall, _ in surveyed(found['SOSF'], found['SOLI'])
                   if box.contains(wall.representative_point()) and 2 * wall.area / wall.length < barriers.WIDE]


def box_of(square):
    e, n = square
    return e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000


def points_near(sheet, shapes, folder):
    """Keeps the points of a sheet of the scan that are near shapes, [(east, north, height, class)], in a file of the folder."""
    west, south, *_ = box_of(sheet)
    near, grid = shapely.STRtree(shapes), np.zeros((1000, 1000), bool)
    for shape in shapes:   # most are left out while it is read
        a, b, c, d = (np.array(shape.bounds) - (west, south, west, south)).astype(int)
        grid[max(0, b - 3):max(0, d + 4), max(0, a - 3):max(0, c + 4)] = True
    kept = [np.empty((0, 4))]
    item, url = scan_item(sheet)
    for x, y, z, kind in las_points(fetch(url, f'{item}.las.zip')):
        i, j = np.floor(x - west).astype(int), np.floor(y - south).astype(int)
        take = (i >= 0) & (i < 1000) & (j >= 0) & (j < 1000) & ((kind == GROUND) | (kind == OTHER))
        take[take] &= grid[j[take], i[take]]
        kept.append(np.column_stack([x[take], y[take], z[take], kind[take]]))
    points = np.concatenate(kept)
    np.save(Path(folder) / '{}-{}.npy'.format(*sheet), points[np.unique(near.query(shapely.points(points[:, :2]), 'dwithin', distance=NEAR)[0])])


def measure(square, maybe, walls, sheets, folder):
    """The rows of a square from what was found_in() it and the points of the sheets round it; the metres of walls that may be and that are."""
    points = np.concatenate([np.empty((0, 4)), *(np.load(Path(folder) / '{}-{}.npy'.format(*sheet)) for sheet in sheets)])
    points = points[np.unique(shapely.STRtree([*maybe, *walls]).query(shapely.points(points[:, :2]), 'dwithin', distance=NEAR)[0])]
    bare = points[points[:, 3] == GROUND]
    tree, bare_tree = cKDTree(points[:, :2]), cKDTree(bare[:, :2])
    box, made, length = shapely.box(*box_of(square)), [], 0
    for line in maybe:
        for whole, half in real(line, bare, bare_tree):
            for part in shapely.get_parts(shapely.intersection(whole, box)):
                if part.length < EVERY:
                    continue
                part = shapely.set_precision(part, 0.01, mode='pointwise')   # as it is written, so that its outline begins where it will
                middle, wall = part.interpolate(0.5, normalized=True), footprint(part, THIN)
                # one along the edge of two squares is the eastern's or northern's
                if (middle.x // 1000, middle.y // 1000) != square or wall.geom_type != 'Polygon':
                    continue
                level = lambda at: np.full(len(at), half)
                if lines := top(wall, points, tree, level, level, BEHIND):
                    length += part.length
                    made.append(row([round(v, 2) for v in shapely.get_coordinates(part).ravel().tolist()], lines))
    for wall in walls:
        on = barriers.Wall(wall, ground().heights)
        if lines := top(wall, points, tree, on.lowest, on.highest):
            made.append(row(wall_tops.key(wall), lines))
    return made, (sum(line.intersection(box).length for line in maybe), length, len(walls))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('squares', nargs='*', help='E-N, to try: says what it finds and writes their walls alone to --out')
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--out', type=Path, default=wall_tops.FILE)
    args = parser.parse_args()
    if args.squares and args.out == wall_tops.FILE:
        parser.error('some squares only need an --out of their own')
    city = sorted(ground().squares)
    squares = [tuple(map(int, name.split('-'))) for name in args.squares] or city
    sheets = np.array([sheet for square in squares for sheet in sheets_of(reach_of(square))]) * 1000
    items = alti_items((*sheets.min(0).tolist(), *(sheets.max(0) + 1000).tolist()))
    mapped = ground_edges.read(osm.only('walls', ground_edges.FILTER))
    with ProcessPoolExecutor(args.jobs) as pool, tempfile.TemporaryDirectory(dir=CACHE) as folder:
        found = list(pool.map(partial(found_in, items=items, mapped=mapped, platforms=read_platforms()[0]), squares))
        print('looked for them', file=sys.stderr, flush=True)
        # a wall goes on over the edge of its square, and so do its points
        shapes = [shapely.STRtree([*maybe, *walls]) for maybe, walls in found]
        near = {sheet: [tree.geometries[tree.query(shapely.box(*box_of(sheet)), 'dwithin', distance=NEAR)] for tree in shapes] for sheet in city}
        near = {sheet: those for sheet, those in near.items() if any(map(len, those))}
        list(pool.map(points_near, near, map(np.concatenate, near.values()), repeat(folder)))
        print('read the scan', file=sys.stderr, flush=True)
        made = list(pool.map(measure, squares, *zip(*found), [[sheet for sheet, those in near.items() if len(those[k])] for k in range(len(squares))], repeat(folder)))
    rows, counts = [row for those, _ in made for row in those], np.sum([count for _, count in made], 0)
    tops = sum(isinstance(what, str) for what, _ in rows)
    print(f'only in the scan: {counts[1]:.0f} m of walls of {counts[0]:.0f} m where the cells have a step; tops of {tops} of {counts[2]:.0f} surveyed walls')
    write_rows(args.out, rows)


if __name__ == '__main__':
    main()
