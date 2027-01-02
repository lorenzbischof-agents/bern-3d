"""Makes the buildings, the ground and what stands on them (LAYERS), which aren't in the repository: they are most of
the data and change often. Each only when what it is made from has changed.

    python3 source/make.py                 what has changed, and the newest timetable
    python3 source/make.py --remake        all of it, from the downloads there are
    python3 source/make.py --stale         says what it would make, and makes nothing

What a layer is made from: the code of its script and what it uses of the modules here (digests.py), the layers it
stands on (of the ground only its shape, as city_ground.py reads it) and the files it reads. A digest of these is kept with the layer in
tiles/made/index.json. Newer data at a source isn't noticed, but for the timetable, whose terms ask for the newest
(--same-timetable keeps the last one). Nor does --remake look for it: what was downloaded is used again. For newer data
delete its files in ~/.cache/bern-3d/downloads (OpenStreetMap's in ~/.cache/bern-3d/osm) first. On GitHub the
downloads are kept too, and the workflow's `remake` starts without them, but for the laser scan's extracts.

Of the ground only the squares are made whose own data has changed (swissground.py). Layers that don't stand on each
other are made at the same time.

It needs numpy, scipy, shapely, embreex and osmium. On GitHub, .github/workflows/pages.yml runs it and keeps the layers in
the cache; there --drop-scan deletes each laser scan once its extracts are made, as the disk is smaller than all
of them."""
import argparse, hashlib, json, os, shutil, struct, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from digests import code

ROOT = Path(__file__).resolve().parent.parent
SOURCE, MADE = ROOT / 'source', ROOT / 'tiles' / 'made'
INDEX = MADE / 'index.json'
# those a layer stands on come before it: the script with its arguments, the layers it stands on, the files it reads in the
# repository, and what it writes in tiles/made/
LAYERS = {
    'buildings': (('swissbuildings.py', '--bfs', '351'), (), ('source/roofs.txt', 'tiles/shelters'), ('buildings',)),
    'ground': (('swissground.py', '--bfs', '351'), (), ('source/survey', 'tiles/crossings', 'tiles/markings', 'tiles/sculptures', 'tiles/platforms.json', 'tiles/covered-stairs.json', 'tiles/sports.json', 'tiles/stairs.json', 'tiles/walls.json'), ('ground',)),
    'transit-network': (('transit_network.py',), (), ('source/survey',), ('transit-network.npz',)),
    'structures': (('bernstructures.py',), ('ground', 'transit-network'), ('source/survey', 'tiles/bridges.json'), ('structures',)),
    'rails': (('swissrails.py',), ('ground', 'structures', 'transit-network'), (), ('rails.bin',)),
    'furniture': (('streetfurniture.py',), ('buildings', 'ground', 'structures'), ('source/survey', 'tiles/bridges.json', 'tiles/guard-rails.json', 'tiles/sculptures', 'tiles/shelters', 'tiles/sports.json', 'tiles/street-items.json', 'tiles/street-lamps.json'), ('furniture', 'lamps.bin')),
    'signals': (('signals.py',), ('ground', 'structures'), ('tiles/signals.json',), ('signals.bin',)),
    'masts': (('masts.py',), ('buildings', 'ground', 'structures'), ('tiles/masts.json',), ('masts.bin',)),
    'doors': (('swissdoors.py',), ('buildings', 'ground'), ('tiles/arcades.json',), ('doors',)),
    'barriers': (('barriers.py',), ('buildings', 'ground', 'structures'), ('source/survey', 'tiles/bridges.json', 'tiles/shelters', 'tiles/barrier-heights.json', 'tiles/guard-rails.json', 'tiles/walls.json'), ('barriers',)),
    'facades': (('facades.py',), ('buildings',), (), ('facades',)),
    'transit': (('transit.py',), ('ground', 'structures', 'transit-network'), (), ('transit.bin',)),
}
SCANNED = {'ground', 'structures', 'furniture'}   # made from the laser scan


def shape(data):
    """A file, but of a square of the ground not what covers its triangles."""
    if data[:4] != b'CGND':
        return data
    corners, triangles = struct.unpack_from('<II', data, 8)
    end = 16 + 12 * (corners + triangles)
    return data[:end] + data[end + 2 * triangles:]


def file_digests(paths):
    """The digests of files, and of all in folders."""
    result = {}
    for path in paths:
        for file in path.iterdir() if path.is_dir() else [path]:
            if file.is_file():
                result[str(file.relative_to(ROOT))] = hashlib.sha256(shape(file.read_bytes())).hexdigest()
    return result


def made_from(name):
    command, below, reads, _ = LAYERS[name]
    inputs = (MADE / file for layer in below for file in LAYERS[layer][3])
    parts = [code(command[0]), command, (ROOT / "flake.lock").read_text(),
             file_digests(inputs), file_digests(ROOT / path for path in reads)]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def newest_timetable():
    """Its file name, or None when its server is down."""
    import transit_gtfs
    try:
        return transit_gtfs.newest()
    except SystemExit as e:
        print(f'::warning::{e}: keeping the last one', file=sys.stderr)


def output(name, value):
    """Tells the workflow, on GitHub."""
    if path := os.environ.get('GITHUB_OUTPUT'):
        with open(path, 'a') as out:
            print(f'{name}={value}', file=out)


def downloads():
    """What is kept of the sources, by the cache of the workflow's that has it."""
    from osm import FILE
    from swissdata import CACHE
    kept = {'scanned': set(CACHE.glob('swisssurface3d*.npy')), 'timetable': set(CACHE.glob('gtfs_fp*.zip'))}
    files = {f for f in CACHE.glob('[!.]*') if not f.name.endswith('.las.zip')} | {f for f in [FILE] if f.exists()}
    return kept | {'downloaded': files - kept['scanned'] - kept['timetable']}


def extract(sheet, drop):
    """A sheet's extracts of the laser scan."""
    import scan
    from swissdata import CACHE
    item, _ = scan.scan_ground(sheet)
    scan.scan_ground(sheet, scan.BRIDGE)
    if drop:
        (CACHE / f'{item}.las.zip').unlink(missing_ok=True)


def extract_scan(drop):
    from swissdata import municipality
    # the ground reads a margin round each square
    sheets = sorted({(e + i, n + j) for e, n in municipality(351) for i in (-1, 0, 1) for j in (-1, 0, 1)})
    with ProcessPoolExecutor() as pool:
        for job in [pool.submit(extract, sheet, drop) for sheet in sheets]:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--remake', action='store_true', help='make all of it, though nothing here has changed')
    parser.add_argument('--stale', action='store_true', help='only say what there is to make')
    parser.add_argument('--same-timetable', action='store_true', help='keep the last timetable, if its download is still here')
    parser.add_argument('--drop-scan', action='store_true', help='delete each laser scan once its extracts are made')
    args = parser.parse_args()
    from swissdata import CACHE, locked
    index = lambda: json.loads(INDEX.read_text()) if INDEX.exists() else {}
    feed = None if args.same_timetable else newest_timetable()

    def complete(name):
        entries = index()
        for path in LAYERS[name][3]:
            ending = '.json' if path == 'facades' else '.bin'   # as build/build.mjs checks them
            squares = entries.get(Path(path).stem, {}).get('squares', {})
            if not squares or ('all' not in squares and len(list((MADE / path).glob(f'*{ending}'))) != len(squares)):
                return False
            for square, info in squares.items():
                file = MADE / path if square == 'all' else MADE / path / f'{square}{ending}'
                if not file.is_file() or file.stat().st_size != info['bytes']:
                    return False
        return True

    def stale(name):
        entry = index().get(name, {})
        return args.remake or entry.get('from') != made_from(name) or not complete(name) or (
            name == 'transit' and feed and entry.get('feed') != feed)

    if args.stale:
        names = []
        for name, (_, below, _, _) in LAYERS.items():
            if stale(name) or set(names) & set(below):
                names.append(name)
        print(' '.join(names) or 'nothing to make')
        output('stale', ' '.join(names))
        return

    @locked('index')
    def mark(name, forget=False, **about):
        """Notes what a layer was made from, or that it isn't made; with `forget` its squares neither."""
        entries = index()
        if not about and name not in entries:
            return
        entry = {k: v for k, v in entries.get(name, {}).items() if k != 'from'}
        if forget:
            entry['squares'] = {square: {k: v for k, v in info.items() if k != 'from'} for square, info in entry['squares'].items()}
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        temporary = INDEX.with_suffix('.tmp')
        temporary.write_text(json.dumps(entries | {name: entry | about}, indent=1, ensure_ascii=False) + '\n')
        temporary.replace(INDEX)

    # not made until its script is done, so that a run that is stopped, or fails, is gone on with
    if args.remake:
        import ground_cache
        shutil.rmtree(ground_cache.KEPT, ignore_errors=True)
        for name in LAYERS:
            mark(name, forget=True)
    had = downloads()

    def keep():
        """Says what there is to keep. As it goes: a run that is cancelled gets no chance to at its end."""
        for kind, files in downloads().items():
            if files - had[kind]:
                output(kind, 'true')

    scanned = False

    def make(name):
        nonlocal scanned
        command, below, *_ = LAYERS[name]
        for layer in below:
            jobs[layer].result()   # waits for it, and fails with it
        if not stale(name):
            return
        if not args.remake:
            mark(name)
        start = time.time()
        # those that need the scan stand on each other, so only one comes here at a time
        if name in SCANNED and not scanned:
            extract_scan(args.drop_scan)
            scanned = True
            keep()
            print(f'the laser scan: {time.time() - start:.0f} s', file=sys.stderr, flush=True)
        of = feed
        if name == 'transit' and not of:
            # the timetable it had, if it is still here
            of = index().get(name, {}).get('feed')
            if of and (CACHE / of).exists():
                command += ('--gtfs', CACHE / of)
            else:
                of = newest_timetable()
        subprocess.run([sys.executable, SOURCE / command[0], *command[1:]], cwd=ROOT, check=True)
        if not complete(name):
            sys.exit(f'{name}: missing or incomplete output in {MADE}')
        mark(name, **{'from': made_from(name)} | ({'feed': of} if name == 'transit' and of else {}))
        output('made', 'true')   # after each, so that a run that fails later keeps this one
        keep()
        print(f'{name}: made in {time.time() - start:.0f} s', file=sys.stderr, flush=True)

    jobs = {}
    try:
        # each as soon as those it stands on are made
        with ThreadPoolExecutor(len(LAYERS)) as pool:
            for name in LAYERS:
                jobs[name] = pool.submit(make, name)
        for job in jobs.values():
            job.result()
    finally:
        keep()


if __name__ == '__main__':
    main()
