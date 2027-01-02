"""The ground of squares of 1 km on the LV95 grid, into tiles/: one file for each square (written by
`pack`) with the ground's heights as triangles and what covers each (street, sidewalk,
garden, water, wood...), and its line in tiles/index.json.

    nix develop -c python3 source/swissground.py --bfs 351
    nix develop -c python3 source/swissground.py 2600-1200 2601-1201

As swissbuildings.py: the first builds every square that touches the municipality with that BFS
number (351 is Bern) and removes the others, the second the squares from the first to the second
and leaves the others. Squares are built side by side on the cores (--jobs). Downloads are kept in
~/.cache/bern-3d/downloads.

The heights are those of swissSURFACE3D's ground points (its classified laser scan, 2023), the
median of each square metre's (scan_ground in scan.py). swissALTI3D, the 2 m terrain model made from
the same scan, is bare earth: it agrees with them within a few cm on streets, but leaves out
what people and traffic stand on that is built (a bridge's abutments, a deck over tracks, a ramp
over a garage), and its 2 m smooth every wall over 2 to 4 m. It fills in where the scan sees no
ground (under buildings and on water; under_bridges.py says what is done under bridges), and where it is two years newer than the scan and
the ground has been raised since (RAISED). The heights are smoothed on the streets
(ground_streets.py); the triangles follow the edges of every kind of cover in the cadastral survey, and the sidewalks stand
on kerbs above the street (ground_tin.py). Each square is triangulated from the data of a margin
round it too, so that two squares agree where they meet. The zebra crossings' stripes
(tiles/crossings, from swisscrossings.py) and the other paint on the street, the lines of the
parking spaces and between the lanes (tiles/markings, from bernmarkings.py: build both first), are
edges of the triangles too, and the street's triangles inside them are painted. Where a photo scan
(tiles/sculptures, from sculptures.py) has a ground of its own, its heights win, and its feet (a
wall's foot, a basin's) are edges, so that the ground steps there instead of the slope its 1 m cells
make reaching out through them. What the ground is made of where OpenStreetMap says so (ground_surfaces.py) is a number
of each triangle beside its cover, and those areas' outlines are edges as well. The sports pitches' lines (pitch_markings.py) are paint too,
on whatever cover the pitch is. The railway platforms (tiles/platforms.json, from swissplatforms.py) stand over their tracks with an
upright edge (platforms.py), with their white line. Under the roofs of covered stairs (tiles/covered-stairs.json, from covered_stairs.py), where the
scan sees nothing, the ground runs down as they do.

A square is made again only when what it is made from has changed: the code that packed_square() uses (digests.py), the pinned
packages, or what inputs() reads near it. A digest of these is kept with it in tiles/made/index.json (`from`)."""
import argparse, hashlib, json, os, struct, sys, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import repeat

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, label, median_filter
from scipy.spatial import cKDTree

from scan import BRIDGE, GROUND, STEP, scan_ground, scan_item
from survey import FOLDER, SOURCE as SURVEY, objects as survey_objects
from swissdata import CACHE, MADE, TILES, Grid, alti_items, fetch, read_index, squares_asked, union, write_index
from street_paint import PAINTS, PAVED, read_crossings, read_markings
from ground_streets import smooth_streets
from ground_surfaces import MATERIALS, read_surfaces
from ground_stairs import build_stairs_mesh, collect_stairs, read_osm_steps, read_tlm_stairs
from pitch_markings import lines, read_fields
from platforms import Raised, read as read_platforms
from covered_stairs import Surface, read as read_covered
from ground_walls import WALL, Walled, surveyed
import ground_edges
from ground_tin import KERB_DOWN, Tin, areas_only
from sculpture_file import read_ground as scanned_ground
import ground_cache
import osm
import under_bridges
import wall_tops

MARGIN = 40    # m of data round a square
OWN_REACH = 0.25   # m from a cell of a scan's own ground (sculpture_file.py) that its height holds
RAISED = 3     # m: swissALTI3D this far over the scan's ground, flat (FLAT) and on RAISED_AREA m² at
RAISED_AREA = 40   # least, is ground raised since the scan (a building pit filled)
FLAT = 0.2     # m/m
# The cover of a triangle, as the file has it: the cadastral survey's kinds of land cover
# (Bodenbedeckung, its `Art`), and after them what this script adds. 0: none known. Only ever
# appended to, so that a number keeps its meaning.
KINDS = ['', 'Gebaeude', 'Strasse_Weg', 'Trottoir', 'Verkehrsinsel', 'Bahn', 'Flugplatz', 'Wasserbecken',
         'uebrige_befestigte', 'Acker_Wiese_Weide', 'Reben', 'uebrige_Intensivkultur', 'Gartenanlage',
         'Hoch_Flachmoor', 'uebrige_humusierte', 'Gewaesser_stehendes', 'Gewaesser_fliessendes',
         'Schilfguertel', 'geschlossener_Wald', 'uebrige_bestockte', 'Fels', 'Gletscher_Firn',
         'Geroell_Sand', 'Abbau_Deponie', 'uebrige_vegetationslose',
         # the survey's single objects (Einzelobjekte): outdoor steps, over the land cover
         'Treppe',
         # the face of a kerb, where a sidewalk meets what is next to it
         'Randstein',
         'Stufenkante',
         # the stripes of a zebra crossing (swisscrossings.py), on the street
         'Fussgaengerstreifen',
         # the other paint on the street (bernmarkings.py): white, blue, yellow and red
         'Markierung_weiss', 'Markierung_blau', 'Markierung_gelb', 'Markierung_rot',
         # a railway platform (platforms.py)
         'Bahnsteig']
MARKING = dict(zip(PAINTS, ('Markierung_weiss', 'Markierung_blau', 'Markierung_gelb', 'Markierung_rot')))
BUILDING = 'Gebaeude'
# what the cover is for the ground's shape: streets (smoothed) and sidewalks (raised on kerbs)
STREET, SIDEWALK = ('Strasse_Weg',), ('Trottoir', 'Verkehrsinsel')
SHAPED_COVER = {*STREET, *SIDEWALK}
# what has a colour of its own whatever it lies on
OWN_COLOUR = ('Treppe', 'Randstein', 'Stufenkante', *MARKING.values())
SOURCES = {
    'swissALTI3D': {
        'url': 'https://www.swisstopo.admin.ch/en/height-model-swissalti3d',
        'licence': 'swisstopo open geodata, https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices'},
    'Zebra crossings': {'url': 'tiles/crossings (source/swisscrossings.py)',
                        'licence': 'from OpenStreetMap (ODbL) and swisstopo SWISSIMAGE, see the crossings layer'},
    'Street markings': {'url': 'tiles/markings (source/bernmarkings.py)',
                        'licence': "from the city of Bern's parking register (Stadt Bern), OpenStreetMap (ODbL) "
                                   'and the cadastral survey, see the markings layer'},
    'swissSURFACE3D': {
        'url': 'https://www.swisstopo.admin.ch/en/height-model-swisssurface3d',
        'licence': 'swisstopo open geodata, https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices'},
    'Cadastral survey, land cover and single objects (amtliche Vermessung)': SURVEY,
    'OpenStreetMap (outdoor stairs, surfaces, walls through tiles/walls.json)': {
        'url': osm.URL,
        'licence': '© OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright'},
    'swissTLM3D, OpenStreetMap (sports fields)': {
        'url': 'tiles/sports.json (source/swisssports.py)',
        'licence': 'swisstopo open geodata, https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices; © OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright'},
    'Cadastral survey, swissTLM3D (railway platforms)': {
        'url': 'tiles/platforms.json (source/swissplatforms.py)',
        'licence': "the cadastral survey's and swisstopo's terms, see the platforms layer"},
    "3D-Stadtmodell der Stadt Bern, Unterstände (the ground under stairs' roofs)": {
        'url': 'tiles/covered-stairs.json (source/covered_stairs.py)',
        'licence': 'Geodaten Stadt Bern: Freie Nutzung. Quellenangabe ist Pflicht (free use, the source must be named)'},
    'swissTLM3D (outdoor stairs)': {
        'url': 'tiles/stairs.json (source/swissstairs.py)',
        'licence': 'swisstopo open geodata, https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices'},
}
MAGIC, VERSION = b'CGND', 2


# what is read of the survey, by its layer: the land cover, all of it, and of the single objects these kinds
STEPS = 'wichtige_Treppe'
SURVEYED = {'LCSF': None, 'SOSF': (STEPS, WALL, ground_edges.UNDER, under_bridges.BRIDGE, under_bridges.TUNNEL), 'SOLI': (STEPS, WALL)}


def reach_of(square):
    e, n = square
    return e * 1000 - MARGIN, n * 1000 - MARGIN, e * 1000 + 1000 + MARGIN, n * 1000 + 1000 + MARGIN


def sheets_of(reach):
    """The sheets of 1 km that a box meets."""
    return [(e, n) for e in range(reach[0] // 1000, (reach[2] - 1) // 1000 + 1)
            for n in range(reach[1] // 1000, (reach[3] - 1) // 1000 + 1)]


def surveyed_in(reach):
    """What is read of the survey in a box: {layer: [(kind, rings)]}."""
    return {layer: [(kind, rings) for kind, rings in survey_objects(reach, layer) if kinds is None or kind in kinds]
            for layer, kinds in SURVEYED.items()}


def inputs(square, osm_steps=(), tlm_stairs=(), surfaces=None, pitch_lines=(), platforms=((), ()), covered=(), alone=(), tops={}):
    """All that a square is made from but for the elevation: `survey` {layer: [(kind, rings)]}, `stripes` and `marks`
    ({paint: areas}) of the paint, the photo scans' own ground (`cells`, `feet`), the stairs near it of all
    the `osm_steps` and `tlm_stairs`, and what of the `surfaces` ({material: area}) and
    the `pitch_lines` (areas), the `platforms` (their areas, and the paint's on them), the `covered` stairs (covered_stairs.Surface) and the walls that are `alone` in the scan and the `tops`
    of the survey's (wall_tops.read()) is near. build_square() must read
    nothing else in the repository, as made_from() wouldn't know that it has changed."""
    e, n = square
    reach = reach_of(square)
    box = shapely.box(*reach)
    near = lambda areas: [p for p in areas if shapely.intersects(p, box)]
    stairs = lambda all_of_them: [s for s in all_of_them if shapely.intersects(shapely.LineString(s['line']), box)]
    survey = surveyed_in(reach)
    around = [f'{e + de}-{n + dn}' for de in (-1, 0, 1) for dn in (-1, 0, 1)]
    marks = [read_markings(name) for name in around]
    cells, feet = scanned_ground(reach)
    return {'survey': survey, 'stripes': near(s for name in around for s in read_crossings(name)),
            'marks': {paint: near(p for m in marks for p in m[paint]) for paint in PAINTS}, 'cells': cells, 'feet': feet,
            'osm_steps': stairs(osm_steps), 'tlm_stairs': stairs(tlm_stairs),
            'pitch_lines': near(pitch_lines), 'platforms': [[p for p in platforms[0] if shapely.intersects(p.area, box)], near(platforms[1])],
            'alone': [(wall, top) for wall, top in alone if shapely.intersects(wall, box)],
            'tops': {key: tops[key] for wall, _ in surveyed(survey['SOSF'], survey['SOLI']) if (key := wall_tops.key(wall)) in tops},
            'covered': [stair.triangles for stair in covered if shapely.intersects(stair.area, box)],
            'surfaces': {m: near for m, area in (surfaces or {}).items() if not (near := areas_only(shapely.intersection(area, box))).is_empty}}


def made_from(square, given, items):
    """The digest of all that a square is made from."""
    sheets = sheets_of(reach_of(square))
    parts = [ground_cache.made_with('swissground.py', 'packed_square'), [items[f'{e}-{n}'][0] for e, n in sheets], [scan_item(sheet)[0] for sheet in sheets], given]
    plain = lambda v: hashlib.sha256(v.tobytes()).hexdigest() if isinstance(v, np.ndarray) else shapely.to_wkb(v, hex=True)
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=plain).encode()).hexdigest()


def scan_kept(sheet, kind):
    """Whether scan_ground() has its extract of a sheet."""
    return (CACHE / f'{scan_item(sheet)[0]}-class{kind}-{STEP}m.npy').exists()


def terrain(bare, reach, covers, objects, platforms=None):
    """The heights of STEP cells over the box `reach` (rows north, columns east): the scan's, and where it
    sees none swissALTI3D (`bare`) moved by how far the scan is off it round there (so that a hole in a deck
    the scan calls ground isn't a pit down to the bare earth under it), on the
    `platforms` (platforms.Raised) without their stairwells, and under bridges by the `covers` ({kind: area})
    that go through (under_bridges.py: `objects` are the survey's, (kind, rings)); which of them the scan sees, their middles, and
    the scan's items used."""
    e0, n0, e1, n1 = reach
    w, h = round((e1 - e0) / STEP), round((n1 - n0) / STEP)

    def scanned(kind):
        z, items = np.full((h, w), np.nan), []
        for se, sn in sheets_of(reach):
            item, sheet = scan_ground((se, sn), kind)
            items.append(item)
            # the sheet's cells within the box, and where they go in it
            i0, j0 = round((se * 1000 - e0) / STEP), round((sn * 1000 - n0) / STEP)
            a, b = max(i0, 0), min(i0 + sheet.shape[1], w)
            c, d = max(j0, 0), min(j0 + sheet.shape[0], h)
            z[c:d, a:b] = sheet[c - j0:d - j0, a - i0:b - i0]
        return z, items
    z, items = scanned(GROUND)
    jj, ii = np.mgrid[0:h, 0:w]
    centres = np.stack([e0 + (ii.ravel() + 0.5) * STEP, n0 + (jj.ravel() + 0.5) * STEP], 1)
    alti = bare.at_many(centres).reshape(h, w)
    # swissALTI3D is two years newer: where it is flat and well over the scan's ground on an area,
    # the ground has been raised since (bare earth is never over the ground, and its smoothed walls
    # and banks aren't flat), and the scan's is left out there
    gy, gx = np.gradient(alti, STEP)
    raised, _ = label(np.isfinite(z) & (alti - z > RAISED) & (np.hypot(gx, gy) < FLAT), np.ones((3, 3)))
    size = np.bincount(raised.ravel()) * STEP ** 2
    z[(raised > 0) & (size[raised] >= RAISED_AREA)] = np.nan
    if platforms:
        z = platforms.over(z, centres)
    # the scan's offset from swissALTI3D carried into the holes, from ever further round them (a
    # hole wider than some 100 m keeps swissALTI3D's own heights); nothing from beyond the box, so
    # that two squares side by side agree
    known = np.isfinite(z)
    seen = np.where(known, z - alti, 0.0)
    off, filled, weights = seen.copy(), known.copy(), known.astype(float)
    for sigma in (1, 2, 4, 8, 16, 32):
        if filled.all():
            break
        weight = gaussian_filter(weights, sigma / STEP, mode='constant')
        new = ~filled & (weight > 0.05)
        if new.any():
            off[new] = gaussian_filter(seen, sigma / STEP, mode='constant')[new] / weight[new]
            filled |= new
    z = alti + off
    if bridges := under_bridges.areas_of(objects, under_bridges.BRIDGE):
        z, _ = under_bridges.fill(z, known, scanned(BRIDGE)[0], centres.reshape(h, w, 2), covers, bridges,
                                  under_bridges.areas_of(objects, under_bridges.TUNNEL))
    return z, known, centres, items


def built(covers, objects, lines):
    """The survey's walls, its houses, and its stairs, bridges and tunnels, as lists of areas."""
    walls = [wall for wall, _ in surveyed(objects, lines)]
    houses = [covers[BUILDING]] if BUILDING in covers else []
    others = [p for kind in (STEPS, under_bridges.BRIDGE, under_bridges.TUNNEL) for p in under_bridges.areas_of(objects, kind)]
    return walls, houses, others


def maybe_walls(reach, covers, objects, lines, bare, mapped, platforms=None):
    """Where the scan's cells may show a wall that the survey doesn't have, `mapped` or not (ground_edges.walls()), for measure_walls.py."""
    z, known, centres, _ = terrain(bare, reach, covers, objects, platforms)
    walls, houses, others = built(covers, objects, lines)
    return ground_edges.walls(z.ravel(), known.ravel(), centres, covers, under_bridges.areas_of(objects, ground_edges.UNDER), mapped,
                              [*walls, *shapely.get_parts(houses), *others], reach)


def ground_grid(bare, reach, covers, objects, lines, alone, tops, platforms=None):
    """The terrain() as a swissdata.Grid, each side of a wall by itself (ground_walls.py), also of those that are `alone` in the scan, no
    higher than the walls' `tops` beside them, and the paving level up to its edges (ground_edges.py); the scan's items used."""
    z, known, _, items = terrain(bare, reach, covers, objects, platforms)
    walls, houses, others = built(covers, objects, lines)
    measured = wall_tops.Tops([*alone, *((wall, tops[key]) for wall in walls if (key := wall_tops.key(wall)) in tops)])
    ground = Walled(Grid.of(reach[0] + STEP / 2, reach[1] + STEP / 2, STEP, median_filter(z, 3)), z, known, walls + [wall for wall, _ in alone], houses, measured)
    ground.pave(ground_edges.Paving(ground, covers, others, reach))
    return ground, items


def land_cover(objects):
    """The cadastral survey's land cover as {kind: [polygon of rings of (east, north)]}."""
    areas = {}
    for kind, rings in objects:
        areas.setdefault(kind, []).append(rings)
    return areas


def surfaces_in(box):
    """read_surfaces() of the box, from the cache if the land cover and OpenStreetMap's extract are the same."""
    survey = [f'{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}' for path in sorted(FOLDER.glob('*.LCSF.txt'))]
    found = ground_cache.kept('ground_surfaces.py', 'read_surfaces', [box, survey, hashlib.sha256(osm.extract().read_bytes()).hexdigest()],
                              lambda: {str(m): np.frombuffer(shapely.to_wkb(area), np.uint8) for m, area in read_surfaces(box).items()})
    return {int(m): shapely.from_wkb(area.tobytes()) for m, area in found.items()}


def own_ground(cells, covered=()):
    """The heights at points of the ground known better than from the terrain, NaN elsewhere; None where there is none: on the `covered` stairs
    (covered_stairs.Surface) theirs, and the photo scans' own (east, north, height cells), the median of the cells within OWN_REACH."""
    if not len(cells) and not covered:
        return None
    tree = cKDTree(cells[:, :2]) if len(cells) else None

    def own(points):
        heights = scanned(points) if tree else np.full(len(points), np.nan)
        for stair in covered:
            under = stair.heights(points)
            heights = np.where(np.isnan(under), heights, under)
        return heights

    def scanned(points):
        d, k = tree.query(points, 4, distance_upper_bound=OWN_REACH)
        h = np.where(np.isfinite(d), cells[np.minimum(k, len(cells) - 1), 2], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # a point with no cell near: NaN
            return np.nanmedian(h, axis=1)
    own.made_from = cells, *(stair.triangles for stair in covered), ground_cache.made_with('swissground.py', 'own_ground').encode()
    return own


def raised_in(platforms, reach):
    """The `platforms` (platforms.Platform) in a box, as platforms.Raised; None without one."""
    near = [p._replace(area=area) for p in platforms if not (area := areas_only(shapely.intersection(p.area, shapely.box(*reach)))).is_empty]
    return Raised(near) if near else None


def sources_of(reach, survey, items):
    """Of a box, from the survey's land cover there and swissALTI3D's `items`: its heights, the covers the ground goes by ({kind: area}) and the names of the sheets."""
    tiles = [items[f'{te}-{tn}'] for te, tn in sheets_of(reach)]
    bare = Grid([fetch(url, f'{name}.xyz.zip') for name, url in tiles], reach, 2)
    if not np.isfinite(bare.z).all():
        raise ValueError(f'{reach}: gaps in the elevation grid')
    through = {k: union(survey[k]) for kinds in (*under_bridges.THROUGH, (ground_edges.YARD, *ground_edges.EARTH, BUILDING)) for k in kinds if k in survey}
    return bare, through, [name for name, _ in tiles]


def ground_of(reach, survey, objects, items, lines, alone=(), tops={}, platforms=None):
    """ground_grid() of a box, from the survey's land cover, objects and lines there and swissALTI3D's `items`; the names of the sheets and scans used."""
    bare, through, tiles = sources_of(reach, survey, items)
    ground, scans = ground_grid(bare, reach, through, objects, lines, alone, tops, platforms)
    return ground, tiles, scans


def build_square(square, given, items):
    """The ground of a square (E, N in km) from its inputs(): (corners as (east, north, height) in mm from its
    south-west corner and above the sea, triangles, the cover of each, its material, the walls that only the scan shows, the sources used)."""
    e, n = square
    box = (e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000)
    reach = reach_of(square)
    survey, objects = land_cover(given['survey']['LCSF']), given['survey']['SOSF']
    platforms, platform_lines = given['platforms']
    platforms = raised_in(platforms, reach)
    ground, tiles, scans = ground_of(reach, survey, objects, items, given['survey']['SOLI'], given['alone'], given['tops'], platforms)
    steps = [rings for kind, rings in objects if kind == STEPS]
    treads = [line for kind, lines in given['survey']['SOLI'] if kind == STEPS for line in lines if len(line) >= 2]
    stair_specs = collect_stairs(reach, steps, treads, survey, given['osm_steps'], given['tlm_stairs'],
                                 [*given['stripes'], *(p for marks in given['marks'].values() for p in marks)])
    # the landings between the survey's flights of the stairs that go down in a platform
    flights = shapely.union_all([s['poly'] for s in stair_specs])
    stair_specs += [{'poly': p, 'soli': [], 'osm_line': None, 'step_count': None, 'width': None, 'source': 'survey'}
                    for stairs, _ in (platforms.stairs if platforms else ()) for p in shapely.get_parts(areas_only(shapely.difference(stairs.area, flights))) if p.area > 1]
    areas = {'street': [p for k in STREET for p in survey.get(k, [])],
             'sidewalk': [p for k in SIDEWALK for p in survey.get(k, [])]}
    planes, changed, kept = smooth_streets(ground, areas['street'])
    # every other kind's outline is a breakline too, so that each triangle has one cover. The
    # buildings' too: without, triangles under a building reach out into the garden round it and
    # take the cover of the nearest one, which shows as spikes where swissBUILDINGS3D has no
    # building on the survey's outline (houses built since its edition)
    covers = {k: union(v) for k, v in survey.items() if k in KINDS and k not in SHAPED_COVER}
    # Outer footprints of all stairs (survey + OSM + TLM) as breaklines; individual 3D steps are
    # built cleanly inside each stair polygon by ground_stairs.py after the TIN conforms.
    covers['Treppe'] = shapely.union_all([s['poly'] for s in stair_specs]) if stair_specs else shapely.Polygon()
    # the crossings of the square and those round it that reach into the margin
    covers['Fussgaengerstreifen'] = shapely.intersection(shapely.union_all(given['stripes']), shapely.box(*reach))
    # the other paint, of the square and those round it, under the crossings where they meet
    for paint, kind in MARKING.items():
        covers[kind] = shapely.difference(shapely.intersection(shapely.union_all(given['marks'][paint]),
                                                               shapely.box(*reach)), covers['Fussgaengerstreifen'])
    cells, feet, surfaces = given['cells'], given['feet'], given['surfaces']
    covered = [Surface(triangles) for triangles in given['covered']]
    white = shapely.union_all([*given['pitch_lines'], *platform_lines])
    tin = Tin(ground, areas, box, planes, reach, outlines=[covers[k] for k in sorted(covers)] + [*surfaces.values(), white] + ([feet] if not feet.is_empty else []) + [stair.area for stair in covered],
              own=own_ground(cells, covered), platforms=platforms, walls=ground.rises())
    kinds_map = {k: KINDS.index(k) for k in ('Treppe', 'Stufenkante', 'Randstein')}
    replaced, stair_corners, stair_tris, stair_cover = build_stairs_mesh(stair_specs, tin, box, kinds_map, KERB_DOWN)
    corners, triangles, n_top = tin.mesh(skip=replaced)
    # the cover of each triangle: by its middle (the breaklines keep each in one); kerbs are the
    # triangles mesh() adds after the ground's own
    middles = corners[triangles].mean(1)[:, :2]
    cover = np.zeros(len(triangles), np.uint8)
    kerb = np.zeros(len(triangles), bool)
    kerb[n_top:] = True
    for kind in [k for k in KINDS if k in survey]:
        area = covers[kind] if kind in covers else union(survey[kind])
        inside = shapely.contains_xy(area, middles[:, 0], middles[:, 1])
        cover[inside] = KINDS.index(kind)
    # where the survey has nothing: the nearest triangle's land cover, before the steps go on top,
    # so that a step's cover doesn't spread
    known, missing = (cover > 0) & ~kerb, (cover == 0) & ~kerb
    if known.any() and missing.any():
        _, nearest = cKDTree(middles[known]).query(middles[missing])
        cover[missing] = cover[known][nearest]
    if platforms:
        cover[shapely.contains_xy(platforms.area, middles[:, 0], middles[:, 1])] = KINDS.index('Bahnsteig')
        cover[shapely.contains_xy(platforms.ramp_area, middles[:, 0], middles[:, 1])] = KINDS.index('uebrige_befestigte')
    # the surveyed stairs too flat for steps; one from a map alone that is too flat stays the ground it lies on
    surveyed = shapely.union_all([s['poly'] for s in stair_specs if s['source'] == 'survey'])
    if platforms:   # it goes on under those that go up to a bridge
        surveyed = shapely.difference(surveyed, platforms.area)
    cover[shapely.contains_xy(surveyed, middles[:, 0], middles[:, 1])] = KINDS.index('Treppe')
    street = cover == KINDS.index('Strasse_Weg')
    paved = np.isin(cover, [KINDS.index(k) for k in PAVED])
    # red surfaces under white, blue and yellow lines where they meet
    for kind in ('Markierung_rot', 'Markierung_weiss', 'Markierung_blau', 'Markierung_gelb'):
        cover[paved & shapely.contains_xy(covers[kind], middles[:, 0], middles[:, 1])] = KINDS.index(kind)
    cover[street & shapely.contains_xy(covers['Fussgaengerstreifen'], middles[:, 0], middles[:, 1])] = KINDS.index('Fussgaengerstreifen')
    cover[shapely.contains_xy(white, middles[:, 0], middles[:, 1])] = KINDS.index('Markierung_weiss')
    cover[kerb] = KINDS.index('Randstein')
    surface = np.zeros(len(triangles), np.uint8)
    plain = ~np.isin(cover, [KINDS.index(k) for k in OWN_COLOUR])
    for m, area in surfaces.items():
        surface[plain & shapely.contains_xy(area, middles[:, 0], middles[:, 1])] = m
    if len(stair_tris):
        stair_tris = stair_tris + len(corners)
        corners = np.vstack((corners, stair_corners))
        triangles = np.vstack((triangles, stair_tris))
        cover = np.concatenate((cover, stair_cover))
        surface = np.concatenate((surface, np.zeros(len(stair_tris), np.uint8)))
    mm = np.round((corners - (box[0], box[1], 0)) * 1000).astype(np.int64)
    print(f'{e}-{n}: {len(corners)} corners, {len(triangles)} triangles ({int(kerb.sum())} kerb, {len(stair_tris)} stair) in {tin.rounds} rounds; '
          f'{changed} street heights smoothed, {kept} kept; {tin.given_up} breakline pieces not kept', file=sys.stderr)
    walls = areas_only([shapely.intersection(wall, shapely.box(*box)) for wall, _ in given['alone']])
    return mm, triangles, cover, surface, walls, {'swissALTI3D': tiles, 'swissSURFACE3D': scans}


def pack(corners, triangles, cover, surface, walls):
    """The file of a square, in a fixed order: corners by where they are (east, then north, then
    height), triangles by their first corner, each starting at its lowest. After them the `walls` that only the
    scan shows (ground_edges.py), areas in LV95 as WKB."""
    order = np.lexsort((corners[:, 2], corners[:, 1], corners[:, 0]))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    tris = rank[triangles]
    # each triangle from its lowest corner, keeping its turn
    first = tris.argmin(1)
    tris = np.stack([tris[np.arange(len(tris)), (first + k) % 3] for k in range(3)], 1)
    sort = np.lexsort((tris[:, 2], tris[:, 1], tris[:, 0]))
    return b''.join([MAGIC, struct.pack('<III', VERSION, len(corners), len(tris)),
                     corners[order].astype('<i4').tobytes(), tris[sort].astype('<u4').tobytes(),
                     cover[sort].astype(np.uint8).tobytes(), surface[sort].astype(np.uint8).tobytes(), shapely.to_wkb(walls)])


def write_square(square, items, osm_steps, tlm_stairs, surfaces, pitch_lines, platforms, covered, alone, tops, last):
    """A square's file; its name and its entry in the index: the `last` one where nothing has changed."""
    name = '{}-{}'.format(*square)
    path = MADE / 'ground' / f'{name}.bin'
    given = inputs(square, osm_steps, tlm_stairs, surfaces, pitch_lines, platforms, covered, alone, tops)
    made = made_from(square, given, items)
    if last.get('from') == made and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == last['sha256']:
        return name, last
    kept = ground_cache.kept('swissground.py', 'packed_square', [made], lambda: packed_square(square, given, items))
    data, about = kept['data'].tobytes(), json.loads(str(kept['about']))
    path.write_bytes(data)
    return name, about | {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'from': made}


def packed_square(square, given, items):
    """A square's file and, as JSON, what the index says about it."""
    corners, triangles, cover, surface, walls, sources = build_square(square, given, items)
    named = lambda numbers, names: {names[k]: int(c) for k, c in enumerate(np.bincount(numbers)) if c and k}
    about = {'corners': len(corners), 'triangles': len(triangles), 'cover': named(cover, KINDS), 'surface': named(surface, MATERIALS),
             'sources': sources | {'land cover': 'source/survey'}}
    return {'data': np.frombuffer(pack(corners, triangles, cover, surface, walls), np.uint8), 'about': np.array(json.dumps(about))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--part', help='K/N: of the squares only those of part K (from 0) of N, for as many machines at once: another run finds them in the cache (ground_cache.py)')
    args, chosen, whole = squares_asked(parser)
    box = (min(e for e, _ in chosen) * 1000 - MARGIN, min(n for _, n in chosen) * 1000 - MARGIN,
           (max(e for e, _ in chosen) + 1) * 1000 + MARGIN, (max(n for _, n in chosen) + 1) * 1000 + MARGIN)
    for layer, what, script in (('crossings', 'their stripes', 'swisscrossings.py'), ('markings', 'their paint', 'bernmarkings.py')):
        have = {p.stem for p in (TILES / layer).glob('*.json')}
        if lacking := [f'{e}-{n}' for e, n in chosen if f'{e}-{n}' not in have]:
            print(f'warning: no {layer} for {len(lacking)} of the squares ({", ".join(lacking[:5])}): the ground is '
                  f'built without {what}; make them first with source/{script} (docs/updating-data.md)', file=sys.stderr)
    items = alti_items(box)
    (MADE / 'ground').mkdir(parents=True, exist_ok=True)
    # the scan's sheets first, each once (every square reads up to nine)
    sheets = {sheet for square in chosen for sheet in sheets_of(reach_of(square))}
    if missing := {f'{e}-{n}' for e, n in sheets} - items.keys():
        sys.exit(f'elevation sheets missing from the catalogue: {", ".join(sorted(missing))}')
    part, parts = map(int, args.part.split('/')) if args.part else (0, 1)
    if args.part:
        chosen, whole = sorted(chosen)[part::parts], False
        # each part would download the same ones
        if not (osm.FILE.exists() and all((CACHE / f'{items[f'{e}-{n}'][0]}.xyz.zip').exists() for e, n in sheets)
                and all(scan_kept(sheet, kind) for sheet in sheets for kind in (GROUND, BRIDGE))):
            print('not all downloads are here: no squares made; source/make.py makes both', file=sys.stderr)
            return
    with ProcessPoolExecutor(args.jobs) as pool:
        for kind in (GROUND, BRIDGE):
            list(pool.map(scan_ground, sorted(sheet for sheet in sheets if not scan_kept(sheet, kind)), repeat(kind)))
    if whole:
        for old in (MADE / 'ground').glob('*.bin'):
            if tuple(map(int, old.stem.split('-'))) not in chosen:
                old.unlink()
    osm_steps = read_osm_steps(osm.only('stairs', 'w/highway=steps'))
    tlm_stairs = read_tlm_stairs(TILES / 'stairs.json')
    surfaces, pitch_lines = surfaces_in(box), [lines(field) for field in read_fields()]
    platforms, covered, (alone, tops) = read_platforms(), read_covered(), wall_tops.read()
    last = read_index().get('ground', {}).get('squares', {})
    done = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        near = lambda square: {m: shapely.make_valid(shapely.clip_by_rect(area, *reach_of(square))) for m, area in surfaces.items()}
        pending = [pool.submit(write_square, square, items, osm_steps, tlm_stairs, near(square), pitch_lines, platforms, covered, alone, tops, last.get('{}-{}'.format(*square), {}))
                   for square in sorted(chosen)]
        for job in as_completed(pending):
            name, entry = job.result()
            done[name] = entry
            if entry != last.get(name):
                print(f'{name}: {entry["triangles"]} triangles, {entry["bytes"] // 1024} KB', file=sys.stderr)
    ground_cache.prune(ground_cache.KEEP_BYTES / parts)   # each part has a cache of its own (.github/workflows/pages.yml)
    same = sum(entry == last.get(name) for name, entry in done.items())
    print(f'{same} of {len(chosen)} squares unchanged', file=sys.stderr)
    write_index('ground', done, {'sources': SOURCES, 'kinds': KINDS, 'materials': MATERIALS}, replace=whole, folder=MADE)


if __name__ == '__main__':
    main()
