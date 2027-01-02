"""Garden walls, retaining walls, fences and hedges in the cadastral survey and OpenStreetMap, and the motorway's barriers
(guard_rails.py).

Generate the layer with source/make.py. Each footprint is resolved before it is assigned to a
square. The layer uses the building mesh format so it travels with the city tiles and is
simplified by the same build.
"""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import bridges
import doubled_walls
import osm
import survey
import wall_tops
from city_ground import Ground
from ground_tin import areas_only
from ground_edges import OFF
from ground_walls import AROUND, ASIDE, STEP, footprint, surveyed as survey_walls, through
from pack import pack, unpack
from swissdata import MADE, TILES, write_index
from under_bridges import area

MIN_LENGTH = 0.5
LEVEL = 3.0      # m: a bridge's deck, its parapets and its girders are this near in height; what is further off is an arch or a roof
HOUSE = 14        # m: a surface that doesn't reach further isn't a bridge's deck but a roof on it, or a part of a parapet
RAILED = 2.5     # m from a barrier mapped on a bridge to the model's railing or parapet that it is: the Kornhausbrücke's is mapped 2.2 m inside it
DECK = 1.5, 3.0  # m from a surface to another one over it: a deck's thickness, more than a parapet's height and less than what a road passes under
ON_DECK = 0.5    # m over the ground, from which it is on the bridge and not beside it
ON_RAILING = 0.8, 1.0   # m in plan and height between a mapped fence and the bridge railing (bridges.py) that it is
OPENING = 5.0    # m: a gap in a bridge's railings up to this is where a path leaves, and a fence mapped across it isn't there
ON_WALL = 0.10   # m from a wall to a fence that stands on it
SMOOTH = 0.9     # m that what a fence stands on can rise or fall in 2 m along it: more is a jump to another surface
# Width and fallback height in metres. Thin fences are drawn as posts and two rails.
SIZES = {'wall': (0.25, 1.0), 'retaining_wall': (0.25, 0.8), 'fence': (0.07, 1.1), 'hedge': (0.75, 1.6)}
WIDE = 2.0       # m: a surveyed wall as thick is a slope
DEEP = 0.35      # m from a surveyed wall to a model's face along it that is the same wall
ALONG = 0.35     # the cosine between that face's normal and the wall's side, at most
TO_FOOT = 0.6    # m over the wall's foot: a model's wall that begins higher has only the upper part of it
ON_STEP = 0.15   # m: a surveyed wall between two heights, over the higher one, where the scan doesn't tell: half of those it sees have no parapet
OFF_ROAD = 4.0   # m from the road's height in the scan to what a barrier stands on: decks of the model are up to 3.6 m off
SAME = 0.65      # m between a mapped wall and the survey's that it is
LOWEST = 0.1     # m: a wall no higher than this over its foot is none there
BUMP = 0.5       # m: so far a mapped wall's straight top goes from its height over the ground
MODELLED = 0.1   # of a wide wall's area at faces of a model: that has it, and what sticks out is no wall of its own
COLOURS = {'wall': (148, 143, 131), 'retaining_wall': (140, 134, 122), 'fence': (91, 87, 77), 'hedge': (77, 98, 55),
           'guard_rail': (150, 154, 156), 'jersey_barrier': (160, 157, 149)}
# The motorway's barriers, as in the federal guideline ASTRA 11005: a steel rail's beam (profile A) and how far apart its posts are, and
# a concrete one's cross-section: half its width at each height, the last below its top
BEAM, POST, POSTS = (0.12, 0.31), 0.1, 2.0
CONCRETE = (0.3, -0.08), (0.3, 0.08), (0.18, 0.33)
CONCRETE_TOP = 0.1
FILTER = 'w/barrier=' + ','.join(SIZES)
SOURCES = {
    'Cadastral survey (walls)': survey.SOURCE,
    'swissSURFACE3D (barrier heights and the motorway rails)': {'url': 'https://www.swisstopo.admin.ch/en/height-model-swisssurface3d', 'licence': '© swisstopo, open geodata'},
    'OpenStreetMap (barriers)': {'url': 'https://www.openstreetmap.org/copyright', 'licence': '© OpenStreetMap contributors, ODbL'},
}


def mapped(bounds, extract):
    nodes, ways = osm.read(extract)
    city = shapely.box(*bounds)
    for tags, ids in ways:
        kind = tags.get('barrier')
        if kind not in SIZES or len(ids) < 2 or any(i not in nodes for i in ids):
            continue
        line = shapely.LineString([nodes[i][:2] for i in ids])
        if line.length < MIN_LENGTH or not city.intersects(line):
            continue
        if kind != 'fence' and tags.get('area') == 'yes' and line.is_closed and len(line.coords) >= 4:
            yield from ((kind, poly, tags) for poly in shapely.get_parts(areas_only(area([list(line.coords)]))))
        else:
            yield kind, line, tags


def without(barriers, rails, measured):
    """What is mapped, without what is a motorway's barrier. What is left of one keeps its `measured` height."""
    tree = shapely.STRtree(rails)
    for kind, shape, tags in barriers:
        near = [rails[i].buffer(bridges.SAME) for i in tree.query(shape, 'dwithin', bridges.SAME)] if shape.geom_type == 'LineString' else []
        near = [area for area in near if shape.intersection(area).length > 4 * bridges.SAME]   # not what crosses it, as on a bridge
        if near and (height := measured.get(mapped_key(shape))):
            tags = {'height': str(height)} | tags
        yield from ((kind, part, tags) for part in (cut_lines(shape, near) if near else [shape]))


class Railings:
    """The bridges' measured railings, which streetfurniture.py draws: a fence or wall mapped along one is the same thing."""

    def __init__(self, rows):
        self.lines = [bridges.Line(row['rail']) for row in rows if 'rail' in row]
        self.tree = shapely.STRtree([shapely.LineString(line.corners[:, :2]) for line in self.lines])

    def along(self, segment, base, top):
        """The areas along those at the height of a segment of a fence from `base` to `top`."""
        near, over = ON_RAILING
        middle = segment.interpolate(0.5, normalized=True)
        for i in self.tree.query(segment, 'dwithin', near):
            plan, line = self.tree.geometries[i], self.lines[i]
            if base - over < line(plan.project(middle))[2] < top + over:
                yield plan.buffer(near)


def openings(line, areas):
    """The short gaps between the parts of a fence or wall that are railings (their `areas`)."""
    for gap in shapely.get_parts(line.difference(shapely.union_all(areas))) if areas else ():
        if gap.length < OPENING and not gap.intersects(line.boundary):
            yield gap.buffer(0.01)


def tagged_bridge(tags):
    return tags.get('bridge', 'no') != 'no' or bool(re.fullmatch(r'\+?0*[1-9][0-9]*', tags.get('layer', '')))


def on_deck(terrain, level, joined):
    """Whether a barrier without bridge tags runs onto a bridge: from the ground, or from a barrier mapped on the bridge (`joined`, for
    both ends), without a jump to a deck that crosses over it. `terrain` and `level`: the height of what it stands on every 2 m, without
    and with the deck."""
    rise = level - terrain
    lifted = rise > 0.05
    there = lifted[1:] | lifted[:-1]
    # beside an abutment the ground falls away under a level railing, on a ramp both rise
    return (rise.max() > 0.55 and all(j or r < 0.5 for j, r in zip(joined, (rise[0], rise[-1])))
            and min(np.abs(np.diff(z))[there].max() for z in (rise, level)) < SMOOTH)


def surveyed(bounds):
    return survey_walls(survey.objects(bounds, 'SOSF'), survey.objects(bounds, 'SOLI'))


class Wall:
    """A wall of the survey on the ground: from its foot up to its top, in straight lines (cover()). `heights`: the ground's."""

    def __init__(self, shape, heights):
        self.shape, self.heights = shape, heights
        self.thickness = 2 * shape.area / shape.length
        self.wide = self.thickness > WIDE   # a slope from its foot to its upper edge
        shapely.prepare(shape)
        self.points = shapely.get_coordinates(shapely.segmentize(shape.boundary, 1))
        self.feet, self.heads = self.foot(self.points), self.head(self.points)
        self.tree = cKDTree(self.points)
        self.steps = np.median(self.heads - self.feet) > STEP

    def around(self, pts):
        return self.heights((pts[:, None] + 0.08 * np.vstack([(0, 0), AROUND])).reshape(-1, 2)).reshape(len(pts), -1)

    def foot(self, pts):
        return self.around(pts).min(1)

    def head(self, pts):
        """The ground's height on top of the wall at points on its outline or in it: on a thin one the higher side's."""
        top = self.around(pts).max(1)
        if not self.wide:
            for way in AROUND:
                far = through(self.shape, pts, way, 1.6 * self.thickness + 0.1)
                out = np.flatnonzero(np.isfinite(far))
                top[out] = np.maximum(top[out], self.heights(pts[out] + (far[out] + ASIDE)[:, None] * way))
        return top

    def lowest(self, pts):
        """The ground's height on the lower side of the wall at points on its outline."""
        return self.feet[self.beside(pts)].min(1)

    def highest(self, pts):
        """The same on the higher side."""
        return self.heads[self.beside(pts)].max(1)

    def beside(self, pts):
        """The places looked at that are nearest to points, on both sides of the wall."""
        d, k = self.tree.query(pts, 6, distance_upper_bound=1.6 * min(self.thickness, WIDE) + 0.3)
        return np.where(np.isfinite(d), k, self.tree.query(pts)[1][:, None])

    def cover(self, over, measured=None):
        """Gives it its top: the `measured` one (wall_tops.Top), and where that isn't known straight lines so many m `over` the ground beside
        it. A wide one's follows the ground."""
        self.over, self.top = over, measured
        if measured or not self.wide:
            at = lambda s: wall_tops.points_on(wall_tops.side_line(self.shape, s), s - s[0])[0]
            guess = wall_tops.Top(self.shape, [wall_tops.straight(s, self.highest(at(s)) + over) for s in wall_tops.sides(self.shape)])
            # the ground's bumps stay behind it
            guess.raised(np.clip((self.heads - guess.at(self.points)).max(), 0, wall_tops.OFF))
            self.top = measured.where_known(guess) if measured else guess
        self.crowns = self.crown(self.points)

    def crown(self, pts):
        """The height of its top at points on its outline or in it."""
        return self.top.at(pts) if self.top else self.head(pts) + self.over

    def solid(self, piece, most=math.inf):
        """The wall on a piece of its area, up to `most` m above the sea. Where its top is at the ground it is open there, and it stays below."""
        foot = lambda pts: self.foot(pts) - 0.08

        def crown(pts):
            top, low = np.minimum(self.crown(pts), most), self.foot(pts)
            return np.where(top < low + LOWEST, low - 0.05, top)
        return solid(with_corners(piece, self.top.bends() if self.top else ()), foot, (0, 0), head=crown)

    def modelled(self, model):
        """The areas of the wall that the walls of a model (Surfaces) stand for: those along it, over its whole thickness, others
        only where they are. And those of which it has only the upper part, with where that begins (m above the sea)."""
        near = model.tree.query(self.shape, 'dwithin', DEEP)
        if not len(near):
            return [], []
        middle = model.triangles[near, :, :2].mean(1)
        _, at = self.tree.query(middle)
        z = model.triangles[near, :, 2]
        same = (z.max(1) > self.feet[at] + 0.25) & (z.min(1) < self.crowns[at] - 0.08)
        near, low, whole = near[same], z.min(1)[same], (z.min(1) < self.feet[at] + TO_FOOT)[same]
        if not len(near):
            return [], []
        middle, normal = model.triangles[near, :, :2].mean(1), model.normals[near, :2]
        corners = shapely.get_coordinates(self.shape.exterior)
        ways = np.diff(corners, axis=0)
        long = np.hypot(*ways.T) > min(0.5, 0.9 * np.hypot(*ways.T).max())
        sides = shapely.STRtree(shapely.linestrings(np.stack([corners[:-1][long], corners[1:][long]], 1)))
        way = ways[long][sides.nearest(shapely.points(middle))]
        along = np.abs((normal * way).sum(1)) < ALONG * np.hypot(*normal.T) * np.hypot(*way.T)
        close = shapely.dwithin(model.plan[near], self.shape, 0.18)
        areas = [shape.buffer(self.thickness + DEEP, cap_style='flat') if a else shape.buffer(0.18) for shape, a in zip(model.plan[near], along)]
        return ([area for area, a, c, w in zip(areas, along, close, whole) if w and (a or c)],
                [(area, z) for area, a, w, z in zip(areas, along, whole, low) if a and not w])


def mapped_key(shape):
    # Preserve the measurement of the original OSM way when drawing its closed area.
    return wall_tops.key(shapely.LineString(shape.exterior.coords) if shape.geom_type == 'Polygon' else shape)


def metres(text, fallback):
    try:
        text = text.strip()
        imperial = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:ft|')(?:\s*(\d+(?:\.\d+)?)\s*(?:in|\"))?", text)
        if imperial:
            value = float(imperial[1]) * 0.3048 + float(imperial[2] or 0) * 0.0254
        else:
            value = float(text.removesuffix('m'))
    except (AttributeError, ValueError):
        return fallback
    return value if 0.05 <= value <= 12 else fallback


def box_of(ground):
    squares = np.array(list(ground.squares)) * 1000
    return (*squares.min(0), *(squares.max(0) + 1000))


def lengths(triangles, flat):
    """How far the surface goes on in plan that each of the `flat` triangles is part of, m; 0 for the others."""
    out = np.zeros(len(triangles))
    if not flat.any():
        return out
    corners = triangles[flat].reshape(-1, 3)
    _, ids = np.unique(np.round(corners * 1000).astype(np.int64), axis=0, return_inverse=True)
    a, b, c = ids.reshape(-1, 3).T
    count, part = connected_components(coo_matrix((np.ones(2 * len(a)), (np.r_[a, a], np.r_[b, c])), (ids.max() + 1,) * 2), directed=False)
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, part[ids], corners[:, :2])
    np.maximum.at(high, part[ids], corners[:, :2])
    out[flat] = np.hypot(*(high - low).T)[part[a]]
    return out


class Surfaces:
    """Plan index of the drawn triangles. Elevations decide which overlapping shapes are relevant."""

    def __init__(self, triangles, walls_only=False):
        triangles = np.asarray(triangles).reshape(-1, 3, 3)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        steep = np.abs(normals[:, 2]) < 0.5 * norm
        keep = steep if walls_only else norm > 0
        self.triangles = triangles[keep]
        self.normals = normals[keep]
        self.flat = self.normals[:, 2] > 0.5 * norm[keep]
        self.steep = steep[keep]
        self.long = lengths(self.triangles, self.flat)
        self.plan = shapely.convex_hull(shapely.multipoints(self.triangles[:, :, :2]))
        self.tree = shapely.STRtree(self.plan)

    def level(self, pts):
        """The flat surfaces at points: (which point, which triangle, its height there), interpolated up to its edge."""
        points = shapely.points(pts)
        samples, ids = self.tree.query(points, 'dwithin', 0.65)
        use = self.flat[ids]
        samples, ids = samples[use], ids[use]
        closest = shapely.get_coordinates(shapely.shortest_line(self.plan[ids], points[samples]))[::2]
        normal, origin = self.normals[ids], self.triangles[ids, 0]
        return samples, ids, origin[:, 2] - np.sum((closest - origin[:, :2]) * normal[:, :2], axis=1) / normal[:, 2]

    def nearest(self, pts, ground, heights):
        """Of the `ground` and the flat surfaces at points the one nearest to the `heights` there, but none inside a deck: some models have
        its underside's face turned up."""
        samples, _, z = self.level(pts)
        at, z = np.r_[np.arange(len(pts)), samples], np.r_[ground, z]
        inside = np.array([((DECK[0] < (over := z[at == k] - up)) & (over < DECK[1])).any() for k, up in zip(at, z)])
        at, z = at[~inside], z[~inside]
        order = np.lexsort((np.abs(z - heights[at]), at))
        return z[order[np.unique(at[order], return_index=True)[1]]]

    def deck(self, pts, ground, marked, most=math.inf):
        """Seat barriers on a deck, interpolating its actual surface up to its edge: those `marked` as on a bridge on what
        reaches furthest there, which is the deck, not an arch under it or the roof of a house on it, and no higher than `most`."""
        samples, ids, z = self.level(pts)
        # A barrier at street level under an overpass sees only decks meeting that level.
        same = (z >= ground[samples] - 0.15) & (marked | (z <= ground[samples] + 0.45))
        same &= z <= most
        if marked:
            order = np.flatnonzero(same)[np.argsort(self.long[ids[same]], kind='stable')]
            level = np.full(len(pts), np.nan)
            level[samples[order]] = z[order]   # the longest comes last
            same &= np.abs(z - level[samples]) <= LEVEL
        lowest = np.full(len(pts), np.inf)
        np.minimum.at(lowest, samples[same], z[same])
        return np.where(np.isfinite(lowest), np.maximum(lowest, ground), ground)

    def highest(self, pts, ground):
        """How high a barrier marked as on a bridge can stand: where only the roof of a house is under a part of it, not on that."""
        at, ids = self.tree.query(shapely.points(pts), 'dwithin', 0.65)
        on = np.unique(at[self.long[ids] > HOUSE])
        return self.deck(pts[on], ground[on], True).max() + LEVEL if len(on) else math.inf

    def overlaps(self, geom, base, top, distance, over=0.25):
        near = self.tree.query(geom, 'dwithin', distance)
        z = self.triangles[near, :, 2]
        # A parapet overlaps the height `over` its deck. The deck itself and a wall below don't.
        hit = self.steep[near] & (z.max(1) > base + over) & (z.min(1) < top - 0.08)
        return [shape.buffer(distance) for shape in self.plan[near[hit]]]


def ground_steps(ground, targets):
    """The TIN's upright faces at sidewalks and walls that a wall of the `targets` follows: they are drawn as its own."""
    tree = shapely.STRtree(shapely.buffer(targets, 0.65))
    faces, masks = {}, []
    for (e, n), (corners, indices, _) in ground.squares.items():
        name = f'{e}-{n}'
        triangles = corners[indices]
        a = triangles[:, 1, :2] - triangles[:, 0, :2]
        b = triangles[:, 2, :2] - triangles[:, 0, :2]
        vertical = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 1e-8
        candidates = np.flatnonzero(vertical & (np.ptp(triangles[:, :, 2], axis=1) > 0.38))
        gs = triangles[candidates]
        plan = shapely.convex_hull(shapely.multipoints(gs[:, :, :2] + (e * 1000, n * 1000)))
        i, j = tree.query(plan, 'intersects')
        identified = set()
        for k, t in zip(i, j):
            edge = plan[k]
            if edge.length >= 0.08 and edge.intersection(tree.geometries[t]).length >= edge.length * 0.8:
                identified.add(k)
        if identified:
            ids = sorted(identified)
            faces[name] = candidates[ids].tolist()
            masks.extend(shapely.buffer(plan[ids], 0.65))
    return faces, shapely.STRtree(masks)


def meshes(folder):
    for path in sorted(folder.glob('*.bin')):
        for _, triangles, _ in unpack(path):
            yield triangles


def cut_lines(line, blockers):
    """Remove just the part covered by a higher-priority source, including tiny remainders. On a grid of 1 mm, as
    GEOS can fail on outlines that nearly touch."""
    for part in shapely.get_parts(line.difference(shapely.union_all(blockers, grid_size=0.001))):
        if part.geom_type == 'LineString' and part.length >= MIN_LENGTH:
            yield part


def straight_over(line, heights, over, width):
    """The top of a wall along a line, `over` what it stands on and straight where that is no more than uneven, as a function of points, and
    lines across it where it bends."""
    s = np.linspace(0, line.length, max(2, round(line.length / wall_tops.EVERY)) + 1)
    on, way = wall_tops.points_on(line, s)
    foot, *sides = (heights(on + k * width / 2 * np.column_stack([-way[:, 1], way[:, 0]])) for k in (0, -1, 1))
    ends, z = wall_tops.straight(s, foot + over)
    at = np.unique(np.concatenate([s, ends]))
    even, foot, ground = np.interp(at, ends, z), np.interp(at, s, foot), np.interp(at, s, np.maximum(foot, np.maximum(*sides)))
    z = np.maximum(np.clip(even, foot + over - BUMP, foot + over + BUMP), ground + LOWEST)   # also over its higher side
    off = np.abs(z - even) > 1e-6
    bends = np.isin(at, ends) | off | np.append(off[1:], False) | np.append(False, off[:-1])
    return lambda pts: np.interp(shapely.line_locate_point(line, shapely.points(pts)), at, z), wall_tops.cuts(line, at[bends][1:-1], width)


def with_corners(poly, lines):
    """An area with corners where the lines cross its outline."""
    def ring(line):
        corners = shapely.get_coordinates(line)[:-1]
        bends = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(shapely.intersection(line, lines))))
        s = np.sort(np.concatenate([[0], np.cumsum(np.hypot(*np.diff(corners, axis=0).T)), bends]))
        return shapely.line_interpolate_point(line, s[np.diff(s, prepend=-1) > 1e-3])
    return shapely.Polygon(ring(poly.exterior), [ring(hole) for hole in poly.interiors]) if len(lines) else poly


def solid(poly, heights, *bands, head=None):
    """Extrude the footprint, sampling the surface at the edges as well as at the corners; the tops over `head`, if given."""
    poly = shapely.orient_polygons(shapely.segmentize(poly, 2))
    rings = [np.asarray(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)]
    xy = np.concatenate(rings)
    foot = heights(xy)
    crown = foot if head is None else head(xy)
    faces = []
    ceiling = [list(tri.exterior.coords)[:3]
               for tri in shapely.get_parts(shapely.orient_polygons(shapely.constrained_delaunay_triangles(poly)))]
    for base, top in bands:
        low = dict(zip(map(tuple, xy), foot + base))
        high = dict(zip(map(tuple, xy), crown + top))
        for ring in rings:
            for a, b in zip(map(tuple, ring), map(tuple, np.roll(ring, -1, axis=0))):
                faces.append(('RoofSurface', [(*a, low[a]), (*b, low[b]), (*b, high[b]), (*a, high[a])]))
        faces.extend(('RoofSurface', [(*p, high[p]) for p in tri]) for tri in ceiling)
        if base > 0:
            faces.extend(('RoofSurface', [(*p, low[p]) for p in reversed(tri)]) for tri in ceiling)
    return faces


def fence(line, heights, width, top):
    faces = [face for poly in shapely.get_parts(footprint(line, width))
             for face in solid(poly, heights, (top - 0.07, top), (top * 0.48, top * 0.48 + 0.06))]
    for along in np.linspace(0, line.length, math.ceil(line.length / 2) + 1):
        ends = [line.interpolate(value).coords[0] for value in (max(0, along - 0.04), min(line.length, along + 0.04))]
        for poly in shapely.get_parts(footprint(shapely.LineString(ends), width * 1.25)):
            faces.extend(solid(poly, heights, (0, top)))
    return faces


def swept(line, heights, outline):
    """The sides, ends and top of a cross-section along a line: `outline`: [(half its width, height)] upwards."""
    p = shapely.get_coordinates(shapely.segmentize(line, 2))
    way = np.gradient(p, axis=0)
    left = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
    half, up = np.array([*outline, *((-w, z) for w, z in outline[::-1])]).T
    # [point of the line][corner of the cross-section]: clockwise looking along the line
    corners = np.concatenate([p[:, None] + left[:, None] * half[:, None], (heights(p)[:, None] + up)[..., None]], axis=2)
    quads = np.stack([corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]], axis=2).reshape(-1, 4, 3)
    pairs = [(i, i + 1, -i - 2, -i - 1) for i in range(len(outline) - 1)]
    ends = [face for i in pairs for face in (corners[0][list(i)][::-1], corners[-1][list(i)])]
    return [('RoofSurface', [tuple(c) for c in face]) for face in [*quads, *ends]]


def guard_rail(line, heights, top):
    """A steel rail on its posts."""
    p = shapely.get_coordinates(shapely.segmentize(line, 2))
    rail = bridges.Line(np.c_[p, heights(p) + top])
    faces = rail.along(BEAM[1] / 2, *BEAM)
    for s in rail.steps(POSTS):
        faces += bridges.bar(rail(s, top + 0.08), rail(s, 0.02), POST, POST)
    return faces


def jersey_barrier(line, heights, top):
    """One of concrete."""
    return swept(line, heights, [*CONCRETE, (CONCRETE_TOP, top)])


def fence_runs(line, walls):
    """Cut at changes of support so every cross-section rests on one surface."""
    left = line
    for i in sorted(walls.query(line, 'dwithin', ON_WALL)):
        support = walls.geometries[i].buffer(ON_WALL)
        spans = [p for p in shapely.get_parts(left.intersection(support))
                 if p.geom_type == 'LineString' and p.length >= MIN_LENGTH]
        for span in spans:
            yield span, i
        if spans:
            left = left.difference(shapely.union_all(spans))
    for p in shapely.get_parts(left):
        if p.geom_type == 'LineString' and p.length >= MIN_LENGTH:
            yield p, None


def main():
    ground = Ground(MADE / 'ground')
    if not ground.squares:
        raise SystemExit('make the ground before the barriers')
    bounds = box_of(ground)
    measured = dict(json.loads((TILES / 'barrier-heights.json').read_text()))
    rails = bridges.guard_rails()
    barriers = list(without(mapped(bounds, osm.only('barriers', FILTER)), [shapely.LineString(row['line']) for row in rails], measured))
    alone, tops = wall_tops.read()
    # each with whether the survey has it as an area, its top and how far from it a mapped one is the same
    survey_shapes = [(wall, is_area, tops.get(wall_tops.key(wall)), SAME) for wall, is_area in surveyed(bounds)] + [(wall, False, top, OFF) for wall, top in alone]
    print(f'barriers: {len(survey_shapes) - len(alone)} survey footprints, {len(alone)} only in the scan and {dict(Counter(kind for kind, _, _ in barriers))} mapped objects', flush=True)
    retaining = [line for kind, line, _ in barriers if kind == 'retaining_wall']
    steps, step_faces = ground_steps(ground, retaining + [shape for shape, *_ in survey_shapes])
    print(f'barriers: {sum(map(len, steps.values()))} ground triangles at walls', flush=True)
    built = list(meshes(MADE / 'buildings')) + list(meshes(TILES / 'shelters'))
    model_walls = Surfaces(np.concatenate(built) if built else [], walls_only=True)
    del built
    structures = list(meshes(MADE / 'structures'))
    decks = Surfaces(np.concatenate(structures) if structures else [])
    railings = Railings(bridges.drawn())
    coverage = shapely.union_all([shapely.box(e * 1000, n * 1000, (e + 1) * 1000, (n + 1) * 1000)
                                  for e, n in ground.squares])
    rows = defaultdict(list)
    counts = Counter()

    def heights(pts):
        # Sample just inside the coverage at its outer edge. Interior square boundaries use the same ground.
        z = ground.heights(pts)
        missing = ~np.isfinite(z)
        if missing.any():
            edge = shapely.get_coordinates(shapely.shortest_line(shapely.points(pts[missing]), coverage))[1::2]
            for offset in ((-0.002, 0), (0, -0.002), (0.002, 0), (0, 0.002),
                           (-0.002, -0.002), (-0.002, 0.002), (0.002, -0.002), (0.002, 0.002)):
                samples = ground.heights(edge + offset)
                pick = ~np.isfinite(z[missing])
                z[np.flatnonzero(missing)[pick]] = samples[pick]
            missing = ~np.isfinite(z)
        if missing.any():
            raise ValueError(f'no ground at {pts[missing][0]}')
        return z

    def blockers(shape, base, top, on_bridge=False):
        # not the side of a sloping deck, from as far as RAILED
        return model_walls.overlaps(shape, base, top, 0.18) + decks.overlaps(shape, base, top, *((RAILED, 0.5) if on_bridge else (0.28,)))

    def add(kind, at, faces):
        square = math.floor(at.x / 1000), math.floor(at.y / 1000)
        if square in ground.squares and faces:
            rows[square].append((0, faces, COLOURS[kind]))
            counts[kind] += 1

    def step_overlap(shape):
        return [step_faces.geometries[i] for i in step_faces.query(shape, 'intersects')]

    retained, crowns, reached = [], [], []   # walls, and the height of their tops, as a function, and how far from them a mapped wall is the same

    def retain(shape, crown, reach=SAME):
        retained.append(shape)
        reached.append(reach)
        crowns.append(crown)

    def reaches(i, at, base):
        """Whether a retained wall goes up past `base` at a point."""
        return crowns[i](np.array([at]))[0] > base + 0.05

    def wall_top(i, pts):
        """The height of a retained wall's top nearest to points."""
        nearest = shapely.get_coordinates(shapely.shortest_line(shapely.points(pts), walls.geometries[i]))[1::2]
        return crowns[i](nearest)

    def on_walls(pts, z):
        """The ground's heights `z` at points, or the top of the wall that a fence stands on there."""
        for at, i in zip(*walls.query(shapely.points(pts), 'dwithin', ON_WALL)):
            z[at] = max(z[at], wall_top(i, pts[[at]])[0])
        return z

    surveyed_areas = shapely.STRtree([poly for poly, is_area, *_ in survey_shapes if is_area])
    tagged = [(line, metres(tags.get('height'), 0)) for kind, line, tags in barriers
              if kind in ('wall', 'retaining_wall') and 'height' in tags]
    tags_tree = shapely.STRtree([line for line, _ in tagged])
    for poly, is_area, lines, same in survey_shapes:
        shape = poly.intersection(coverage)
        if not is_area:
            i = surveyed_areas.query(shape, 'intersects')
            shape = shape.difference(shapely.union_all(surveyed_areas.geometries[i]))
        for part in shapely.get_parts(areas_only(shape)):
            wall = Wall(part, heights)
            top = ON_STEP if wall.wide else measured.get(wall_tops.key(poly)) or (ON_STEP if wall.steps else SIZES['wall'][1])
            aliases = tags_tree.query(part, 'dwithin', SAME)
            if len(aliases):
                reach = part.buffer(SAME)
                spans = [(line.intersection(reach).length, height) for i in aliases for line, height in [tagged[i]]]
                length, height = max(spans)
                if height and length > max(MIN_LENGTH, part.length * 0.25):
                    top = height
            wall.cover(top, wall_tops.Top(poly, lines) if lines else None)
            middle = part.representative_point()
            z = heights(np.array([[middle.x, middle.y]]))[0]
            whole, upper = wall.modelled(model_walls)
            blocked = shapely.union_all(whole + decks.overlaps(part, z, np.median(wall.crowns), 0.28))
            there = areas_only(part.intersection(blocked))
            if wall.wide and there.area > MODELLED * part.area:
                there = shapely.MultiPolygon([part])
            # what the model has stands for the map's walls and carries its fences as well
            for piece in shapely.get_parts(there):
                retain(piece, wall.crown, same)
            left = part
            if not there.is_empty:   # without slivers along what is cut off
                left = part.difference(there).buffer(-0.02, join_style='mitre').buffer(0.02, join_style='mitre')
            over = shapely.union_all([area for area, _ in upper])
            for below, those in ((False, left.difference(over)), (True, left.intersection(over))):
                for piece in shapely.get_parts(areas_only(those)):
                    a, b, c, d = piece.bounds
                    if piece.area >= 0.005 and math.hypot(c - a, d - b) >= MIN_LENGTH:
                        most = min(z for area, z in upper if area.intersects(piece)) if below else math.inf
                        add('wall', piece.representative_point(), wall.solid(piece, most))
                        retain(piece, wall.crown, same)
    survey_index = shapely.STRtree(retained)
    walls = None
    bridge_ends = {line.coords[k] for _, line, tags in barriers if line.geom_type == 'LineString' and tagged_bridge(tags) for k in (0, -1)}
    for kind, line, tags in sorted(barriers, key=lambda barrier: barrier[0] == 'fence'):
        if kind == 'fence' and walls is None:
            walls = shapely.STRtree(retained)
        width, default = SIZES[kind]
        width, top = metres(tags.get('width'), width), metres(tags.get('height'), measured.get(mapped_key(line), default))
        mapped_bridge = tagged_bridge(tags)
        marked, most = mapped_bridge, math.inf
        if marked:
            along = shapely.get_coordinates(shapely.segmentize(line.intersection(coverage), 2))
            most = decks.highest(along, heights(along)) if len(along) else most

        def seat(pts):
            z = heights(pts)
            if kind in ('fence', 'wall') and tags.get('tunnel', 'no') == 'no':
                z = decks.deck(pts, z, marked, most)
            return z

        overlap = step_overlap(line) if kind == 'retaining_wall' else []
        if line.geom_type == 'Polygon':
            for part in shapely.get_parts(areas_only(line.intersection(coverage))):
                at = part.representative_point()
                xy = np.array([[at.x, at.y]])
                base = seat(xy)[0]
                masks = overlap + blockers(part, base, base + top, marked and base > heights(xy)[0] + ON_DECK)
                if kind in ('wall', 'retaining_wall'):
                    masks.extend(retained[i].buffer(reached[i]) for i in survey_index.query(part, 'dwithin', OFF)
                                 if reaches(i, xy[0], base))
                for poly in shapely.get_parts(areas_only(part.difference(shapely.union_all(masks)))):
                    add(kind, poly.representative_point(), solid(poly, seat, (-0.08, top)))
                    if kind in ('wall', 'retaining_wall') and not marked:
                        retain(poly, lambda pts, top=top: heights(pts) + top)
            continue
        # Check model overlap locally so a bridge approach and the land below get their own elevations.
        pieces = [p for p in shapely.get_parts(line.intersection(coverage)) if p.geom_type == 'LineString' and p.length >= MIN_LENGTH]
        for piece in pieces:
            marked = mapped_bridge
            xy = shapely.get_coordinates(shapely.segmentize(piece, 2))
            if kind in ('fence', 'wall') and not marked and 'layer' not in tags and tags.get('tunnel', 'no') == 'no':
                terrain = heights(xy)
                if kind == 'fence' and len(decks.tree.query(piece, 'dwithin', 0.65)):   # only there does it matter
                    terrain = on_walls(xy, terrain)
                marked = on_deck(terrain, decks.deck(xy, terrain, True), [tuple(xy[k]) in bridge_ends for k in (0, -1)])
            middle = (xy[:-1] + xy[1:]) / 2
            bases = seat(middle)
            terrain = heights(middle)
            cuts, railed = list(overlap), []
            for a, b, base, grade in zip(xy, xy[1:], bases, terrain):
                segment = shapely.LineString([a, b])
                limit = footprint(segment, 1.5)
                cuts.extend(mask.intersection(limit) for mask in blockers(segment, base, base + top, marked and base > grade + ON_DECK))
                if kind in ('fence', 'wall'):
                    railed.extend(mask.intersection(limit) for mask in railings.along(segment, base, base + top))
                if kind in ('wall', 'retaining_wall'):
                    for i in survey_index.query(segment, 'dwithin', OFF):
                        if grade < base + top and reaches(i, (a + b) / 2, base):
                            # Limit a blocker to the stretch evaluated at this elevation. What comes up to it, not along it, goes up to it.
                            far = shapely.distance(retained[i], shapely.points([a, b]))
                            same = reached[i] if abs(far[0] - far[1]) < 0.5 * segment.length and not retained[i].intersects(segment) else SAME
                            cuts.append(retained[i].buffer(same).intersection(limit))
            for run in cut_lines(piece, [*cuts, *railed, *openings(piece, railed)]):
                if kind == 'fence':
                    for span, support in fence_runs(run, walls):
                        def foot(pts):
                            along = shapely.line_locate_point(span, shapely.points(pts))
                            center = shapely.get_coordinates(shapely.line_interpolate_point(span, along))
                            if support is None:
                                return seat(center)
                            return np.maximum(seat(center), wall_top(support, center))
                        add(kind, span.interpolate(0.5, normalized=True), fence(span, foot, width, top))
                    continue
                crown, bends = (lambda pts: seat(pts) + top, ()) if kind == 'hedge' else straight_over(run, seat, top, width)
                for poly in shapely.get_parts(areas_only(footprint(run, width).intersection(coverage))):
                    poly = with_corners(poly, bends)
                    add(kind, poly.representative_point(), solid(poly, lambda pts: seat(pts) - 0.08, (0, 0), head=crown))
                    if kind in ('wall', 'retaining_wall') and not marked:
                        retain(poly, crown)

    walls = shapely.STRtree(retained)
    for row in rails:
        line, top = shapely.LineString(row['line']), row['height']

        def road(pts):
            return shapely.get_z(shapely.line_interpolate_point(line, shapely.line_locate_point(line, shapely.points(pts))))

        def stand(pts):
            return decks.nearest(pts, heights(pts), road(pts))

        kind, draw = ('jersey_barrier', jersey_barrier) if row['solid'] else ('guard_rail', guard_rail)
        for e, n in ground.squares:
            for piece in shapely.get_parts(line.intersection(shapely.box(e * 1000, n * 1000, (e + 1) * 1000, (n + 1) * 1000))):
                if piece.length < MIN_LENGTH:
                    continue
                xy = shapely.get_coordinates(shapely.segmentize(piece, 2))
                middle = (xy[:-1] + xy[1:]) / 2
                cuts = []
                for a, b, at, base, grade, level in zip(xy, xy[1:], middle, stand(middle), heights(middle), road(middle)):
                    segment = shapely.LineString([a, b])
                    if abs(base - level) > OFF_ROAD:   # in a tunnel's mouth
                        cuts.append(footprint(segment, 1.5))
                        continue
                    there = blockers(segment, base, base + top, base > grade + ON_DECK) + list(railings.along(segment, base, base + top))
                    there += [retained[i].buffer(SAME) for i in walls.query(segment, 'dwithin', SAME) if grade < base + top and reaches(i, at, base)]
                    limit = footprint(segment, 1.5)
                    cuts.extend(mask.intersection(limit) for mask in there)
                for run in cut_lines(piece, cuts):
                    add(kind, run.interpolate(0.5, normalized=True), draw(run, stand, top))

    folder = MADE / 'barriers'
    folder.mkdir(exist_ok=True)
    index = {}
    for (e, n), objects in sorted(rows.items()):
        data = pack(objects, (e * 1000, n * 1000))
        name = f'{e}-{n}'
        path = folder / f'{name}.bin'
        temp = path.with_suffix('.tmp')
        temp.write_bytes(data)
        temp.replace(path)
        index[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'count': len(objects)}
    for name, faces in steps.items():
        if name not in index:
            data = pack([], (0, 0))
            (folder / f'{name}.bin').write_bytes(data)
            index[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'count': 0}
        index[name]['steps'] = faces
    for old in folder.glob('*.bin'):
        if old.stem not in index:
            old.unlink()
    write_index('barriers', index, {'sources': SOURCES}, replace=True, folder=MADE)
    print(f'barriers: {dict(counts)} in {len(index)} squares', flush=True)
    doubled_walls.check(ground)


if __name__ == '__main__':
    main()
