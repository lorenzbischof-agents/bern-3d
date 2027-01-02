# Updating the data

Two kinds of data make the city:

- **`tiles/made/`, not in git**: the buildings, the ground, the bridges, the rails, street furniture, lamps and traffic signals, power lines and masts, the doors, what is
  known about the buildings' fronts and the timetable. GitHub makes them when their scripts change ([Deployment](development.md#deployment)). To make them here,
  what has changed and only that:

  ```sh
  nix develop -c python3 source/make.py
  ```

  Of the ground only the squares are made again whose own data has changed, unless its code has.
  Every download is kept and used again, also with `--remake`, but for the timetable. For newer data at a source,
  delete its files in `~/.cache/bern-3d/downloads` first, then run it with `--remake`.
  The first time takes an hour or more and downloads the laser scan, some 19 GB, kept in `~/.cache/bern-3d/`
  (with `--drop-scan` only its extracts, some 1 GB). To try a change to the ground, make a square or two with
  `source/swissground.py` as below.
- **The rest of `tiles/`, committed**: it changes only when a script here is run, to be committed on its own. The
  crossings and the bus stops among the markings take aerial photos, gigabytes for the city. So do the roofs'
  colours, which are committed in `source/roofs.txt`.
  A line or a file changes only where the data does, so look at the diff.

A layer is committed, unless it is big and changes often, or has to match one that does: then GitHub makes it, if its
runners reach the sources reliably.

The scripts need Python 3 with numpy, scipy, shapely and embreex (`nix develop` includes these and osmium),
and some:

| Tool | For |
|---|---|
| [osmium-tool](https://osmcode.org/osmium-tool/) (`osmium`) | the scripts that read OpenStreetMap: `swissground.py`, `swisscrossings.py`, `bernmarkings.py`, `swisswater.py`, `bernsignals.py`, `streetfurniture.py`, `scanitems.py`, `scanbridges.py`, `swissfountains.py`, `swisssports.py`, `transit_network.py`, `arcades.py`, `swissmasts.py` |
| [GDAL](https://gdal.org/) (`gdal_translate`, `ogr2ogr`) | `swissregion.py`, `swissforest.py`, `swisstunnels.py`, `swissstairs.py`, `swisssports.py`, `mountain_relief.py`, `survey.py`, `swissplatforms.py`, `swissmasts.py` |
| Node.js, the npm modules and Chromium | `tree_models.mjs` |

The default flake shell supplies these tools on Linux. On macOS set `CHROME` to a local browser.
The layer cache includes `flake.lock`, so updating nixpkgs triggers a full regeneration.

```sh
nix develop -c python3 source/swisscrossings.py --bfs 351
nix develop -c python3 source/transit_network.py
nix develop -c python3 source/bernmarkings.py --bfs 351
nix develop -c python3 source/swissregion.py --bfs 351
nix develop -c python3 source/bernshelters.py
nix develop -c python3 source/bernsignals.py
nix develop -c python3 source/scanitems.py
nix develop -c python3 source/scanlamps.py
nix develop -c python3 source/swissmasts.py
nix develop -c python3 source/scanbridges.py
nix develop -c python3 source/swissfountains.py --bfs 351
nix develop -c python3 source/swisswater.py
nix develop -c python3 source/swisstunnels.py
nix develop -c python3 source/tunnel_outlines.py
nix develop -c python3 source/swissstairs.py
nix develop -c python3 source/swisssports.py
nix develop -c python3 source/swissplatforms.py   # after source/make.py, see "Railway platforms"
nix develop -c python3 source/covered_stairs.py
nix develop -c python3 source/swisstrees.py --bfs 351
nix develop -c python3 source/swissforest.py --bfs 351
nix develop -c python3 source/mountain_relief.py
```

To try the ground on some squares: `nix develop -c python3 source/swissground.py 2600-1200 2601-1201`.

The sculptures (`tiles/sculptures/`) are photo scans placed in the city, made by hand as they need MeshLab and
xatlas: `nix develop .#sculptures -c python3 source/sculptures.py`, some 15 s each. The ground takes over the ground
they were scanned on, so make it again for their squares afterwards. `source/sculptures.py` says how they are placed
and made light, and what a new one needs.

The trees' models (`tiles/tree-models/`) are made once and change only with the trees' look:
`nix develop -c node source/tree_models.mjs` grows them in headless Chrome
(`$CHROME` names the browser, by default `chromium`).

`--bfs 351` selects the municipality of Bern, with the squares of `BESIDE` in `area.py` (the Gurten). `swissbuildings.py` and `swissground.py` also take a
range of squares (`E-N E-N`) to rebuild only those, and `swissground.py` takes `--jobs`, how many to make at once.
The ground takes a few minutes per square. It reads swissSURFACE3D's point cloud, 120 to 220 MB
per km² (`scan.py`), and paints the zebra crossings
from `tiles/crossings` and the other street markings from `tiles/markings`, so make those first
(the rules they are placed by are in `swisscrossings.py`'s and `bernmarkings.py`'s docstrings;
the markings keep clear of the crossings, so those come first). What the ground is made of it takes from
OpenStreetMap's `surface` tags (`ground_surfaces.py`); a material's colour is in `build/ground.mjs`, measured by
`cover_colours.py`. `bernmarkings.py` keeps the lane
lines off the rails in `transit_network.py`'s file, so run that first. For the motorway's paint (`motorway.py`) and the lanes on
bridges (`bridge_lanes.py`) it reads the laser scan too, whose reflection shows paint (`road_scan.py`). It finds the bus
stops' zigzags at the timetable's platforms: the newest, which it downloads as `transit.py` does, or
`--gtfs`. `bernstructures.py` reads the scan too, for
the squares of the ground, so it runs after the ground.

`swissbuildings.py` takes the buildings of the city's 3D model (`citybuildings.py`, some 750 requests and 100 MB the first time)
and adds those of swissBUILDINGS3D that neither it nor the city's shelters (`bernshelters.py`, which comes first) have. The model's address names its
year: for a new edition look for its layer on [the city's server](https://gisapp.bern.ch/server/rest/services/Hosted) and
change `LAYER`, there and in `bernshelters.py`. `source/roofs.txt` stays, as it goes by EGID.

The tracks (`swissrails.py`) and the trains (`transit.py`) both take a train track's heights from
`rail_heights.py`: one smooth line along each track, fitted to the ground, so that the trains stay
on the rails.
The scripts that read OpenStreetMap take it from `osm.py`: Geofabrik's extract of Switzerland (some 500 MB), cut to
Bern and kept in `~/.cache/bern-3d/osm`; delete it there for a newer one. `transit_network.py` keeps what the
rails and the timetable need of it, and the survey's kerbs and tram tracks, in `tiles/made/transit-network.npz`.
`transit.py` then needs nothing but the newest GTFS timetable, which it downloads from
opentransportdata.swiss (about 130 MB).
`streetfurniture.py` reads the same extract and downloads ewb's street lamps (`bernlamps.py`, 3 MB). A lamp under a roof is
fixed to it, so it runs after `swissbuildings.py` and `bernshelters.py` too.
`bernsignals.py` finds the traffic signals' masts: it reads the crossings, the ground and the scan's unclassified
points in the squares with signals, so it runs after both; `signals.py` then puts them on the ground.
`scanitems.py` measures small street furniture in the same points, for `streetfurniture.py`,
`scanlamps.py` the street lamps' heads, and `swissmasts.py` the power lines' towers and wires, for `masts.py`.
`scanbridges.py` measures the railings and chains of the bridges that the city's model lacks there too, for
`streetfurniture.py`, and takes what their paths are paved with from the extract, for `bernstructures.py`.
`swissdoors.py` downloads the official building address directory (about 140 MB) and puts the
doors on the walls of `tiles/made/buildings`, so it runs after `swissbuildings.py`.
`facades.py` downloads the federal register of buildings and dwellings for the canton (about 120 MB) and keeps,
for each building of `tiles/made/buildings`, its storeys, period and use, in `tiles/made/facades`: the build draws
the windows from them (`build/facades.mjs`).

The old town's arcades and the doors over its cellars' stairs are in `tiles/arcades.json`: their outlines and pillars from the survey, the
heights of their arches and floors from the laser scan. The build puts them into the houses (`build/arcades.mjs`). After a new survey or scan:

```sh
nix develop -c python3 source/arcades.py
```

The passages through houses are in the same file. One that the scan shows too little of is as high as most.
That all of them are open, and not closed by a gate, isn't checked.

The balconies and canopies at the houses are in `tiles/balconies.json`: their outlines from the survey, and from the laser scan which of them are
balconies, on which floors. Run it after `swissbuildings.py`, as it reads `tiles/made/buildings`, and after a new survey or scan:

```sh
nix develop -c python3 source/balconies.py
```

`barriers.py` uses the survey's wall footprints and OpenStreetMap's walls, retaining walls, fences
and hedges. It checks what the buildings and structures already draw, sits barriers on the ground
or bridge deck, and colors the ground's upright faces along walls.

Each wall is drawn once: by the buildings' model where that has it, else by `barriers.py`, from its foot to the higher ground
behind it. The ground draws none: it steps up behind the survey's walls, out of sight (`ground_walls.py`).
Walls that the survey lacks are looked for in the ground's cells (`ground_edges.py`). `measure_walls.py` keeps those whose upright face the laser scan's points
show, as the rest are banks, and measures how high these and the survey's walls go, in straight lines: both are in `tiles/walls.json`. Paving is level up to its edges. `barriers.py` ends
with a check for walls that two sources draw just in front of each other, and stops when there are too many; it lists the
places with most. `nix develop .#data -c python3 source/doubled_walls.py 2600-1199` runs it for some squares.

The barriers between a motorway's carriageways are in `tiles/guard-rails.json`, from the laser scan, and calculated where that
doesn't show them. They follow the lines of `motorway.py`, so after changing those rules, or for a new scan or extract of
OpenStreetMap, run `nix develop .#data -c python3 source/guard_rails.py` (about 3 minutes) and check the file into git.

For a new scan or survey, empty `tiles/walls.json` (`[]`) and make the ground, so that it shows nothing of the old walls. Then run `nix develop .#data -c python3 source/measure_walls.py` and
`nix develop .#data -c python3 source/measure_barriers.py`, and check the resulting `tiles/walls.json` and `tiles/barrier-heights.json` into git. A wall's
top is that of `walls.json`, else a mapped height, else that of `barrier-heights.json`, else a typical one.

After updating the crossings or the markings, run `source/make.py` again before the build: the ground is
painted with them. When it says that buildings have no roof colour yet, look those up in the aerial photo
and commit `source/roofs.txt`:

```sh
nix develop -c python3 source/swissbuildings.py --bfs 351 --photo
```

Roofs that lie in the shade in the current photo have their colour from an older one. When swisstopo publishes a new photo, look at the
years and their order in `OLDER_YEARS`. To look a roof up again, take its line out of `source/roofs.txt` first.

Then build the site again ([development.md](development.md#building)): with its cache, the build
makes again only the tiles of the squares that changed.

## More squares

Which squares there are besides the municipality's own is `BESIDE` in `source/area.py`. The layers in `tiles/made/` follow
it by themselves, and of the ground only the new squares are made. The others in `tiles/` don't: add the squares, then

```sh
python3 source/area_test.py
```

prints the scripts to run, in their order. Each notes in `tiles/index.json` which squares it was made for (`beside`), and
the test fails, also on GitHub, until all of them have been run. Don't write `beside` by hand. A script run for a range of
squares leaves it as it is, so finish with `--bfs 351`.

Then look at what no test can tell:

- whether the sources have the new squares at all: the tree register, the shelters, the lamps, the parking spaces and the
  bridges' model are the city of Bern's and end at its border. Beyond it say so, or find the neighbour's;
- `source/roofs.txt`: `source/make.py` says how many roofs have no colour (`swissbuildings.py --photo` looks them up);
- the new squares in the viewer, by day and at night, and the edges where they meet the old ones.

## The survey

The streets, sidewalks, gardens, steps, fountains, tracks, the arcades' and passages' outlines and pillars and those of the balconies are the canton's cadastral survey, in `source/survey/`. It is in
the repository because the canton's server doesn't answer GitHub's runners. For a newer one, now and then:

```sh
nix develop -c python3 source/survey.py
```

It downloads 780 MB (delete `~/.cache/bern-3d/downloads/mopube.gpkg.zip` first if it is there from an earlier
time, or it is read again), cuts out the city and writes a line for each object, so that the diff shows which changed.

## Sports pitches

Run `swisssports.py` before the ground and the street furniture. It finds the fields whose lines, goals and nets are drawn; its
`RULES` are the sports and the sizes their fields may have.

## Railway platforms

`swissplatforms.py` reads the made ground, bridges and tracks (`ground`, `structures` and `rails.bin` in `tiles/made/`). Run it once they are there, look at what it
prints for each platform (its step over the track, the depth of the stairs and ramps in it), and make the ground again with what it finds.
Don't run it again on its own result: under roofs the ground beside the platforms is filled in from them, the tracks are fitted to that
ground, and the platforms to the tracks. A second run moved some platforms by up to half a metre, at the Hauptbahnhof and in Worblaufen away from the
scan. If new data calls for it, compare the heights with the scan's before committing them.

## Covered stairs

Run `covered_stairs.py` after `bernshelters.py` and before the ground.

## Outdoor stairs

Run `swissstairs.py` before the ground, which reads what it writes. For the city's squares it
extracts the stair lines from [swissTLM3D](https://www.swisstopo.admin.ch/dam/de/sd-web/A3kQ2dAgenqG/2026-02%20swissTLM3D%202.4%20OK-DE.pdf)
(`TLM_STRASSE.KUNSTBAUTE`). The ground skips
bridges and underpasses and gives the cadastral survey and OpenStreetMap priority.
The survey often has the individual step edges. Elsewhere the build estimates the
treads from the slope and any mapped step count.

For small surveyed stairs at the Aare, the furniture build assumes a red rail on one
side. It uses an explicit OpenStreetMap side or absence where mapped and otherwise
estimates the side from the bank and terrain. Rail heights are guesses, 30 cm by
default and 92 cm beside the mapped swimming baths (OSM Wikidata Q1515399).
Where a flight ends at open water, extra treads descend below the estimated river
level. The [Aare maps linked by the city](https://www.bern.ch/themen/sicherheit/pravention/aare-you-safe/tipps-aareschwimmen/aarekarte)
can help check entry and exit locations. The model is unsuitable for finding a safe exit.
