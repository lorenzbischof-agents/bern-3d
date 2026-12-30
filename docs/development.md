# Development

How to build the site, look at a change and measure it. All of it needs the buildings and the ground in
`tiles/made/`, which isn't in git: get it as below, or make it ([updating-data.md](updating-data.md)).

## Folders

| Path | |
|---|---|
| `source/` | Python scripts that download the open data and write `tiles/` |
| `tiles/` | the processed data, one file per square kilometre and layer; in `tiles/made/` (not in git) the buildings, the ground and what stands on it |
| `build/` | turns `tiles/` into [3D Tiles](https://www.ogc.org/standard/3dtiles/) |
| `viewer/` | the web page, using three.js |
| `tools/` | screenshots, tests and measurements in headless Chrome |

## Building

Run `nix develop` in a fresh checkout to get Node, Python with the geodata packages, osmium,
GDAL and (on Linux) Chromium. The shell links the npm modules from `package-lock.json` into
`node_modules/`. If you already installed them with npm, move that directory aside first.
On macOS set `CHROME` to the path to Chrome or Chromium.

CI uses the same flake with smaller shells. `nix develop .#viewer` provides Node and the npm
modules, and `nix develop .#data` provides Python and osmium to generate the layers.
Dependabot checks npm and GitHub Actions weekly and the flake inputs monthly.

On Intel Macs or outside Nix, build with Node.js 22 or newer and `npm ci`. The browser checks also need Chrome or
Chromium. Omit the `nix develop -c` prefix from the commands below.

Download the [generated layers](https://lorenzbischof.github.io/bern-3d/made.tar.gz) from the published site
or [make them locally](updating-data.md). The download matches the last successful deployment.
Extract into an empty directory so removed squares cannot survive an update.

```sh
mkdir tiles/made && curl -fL https://lorenzbischof.github.io/bern-3d/made.tar.gz | tar -xz -C tiles/made
```

To only look at the city, `nix run` in the checkout builds [two square kilometres](local-preview.md)
and serves them on port 8000 without `npm ci`. Use `nix run . -- --all` for the whole city, or give
a port number. It reads `tiles/made/` from the working directory and the rest from files Git tracks,
including local edits. It removes the site when stopped.

To build the site yourself:

```sh
node build/build.mjs tiles public
sh build/page.sh public local
```

The first command replaces what is in `public`, and refuses a folder that has anything but an earlier build in it.
The whole city takes about ten minutes the first time and 5 GB of memory. To try something out, build
[a small part of it](local-preview.md) in about a minute.

The last command makes the page as the published site has it. Pass a fresh version in place of
`local` for a deployed build. The page loads one local ES module built by esbuild from
`viewer/main.js`, including three.js and 3DTilesRendererJS. The same directory keeps the
individual modules for [embedding the city](embedding.md) in another viewer, along with the dependency
licences. To rebuild the standalone bundle as you edit JavaScript, run this after the build
(use `public-area` in place of `public` for the small preview), then reload the page.
Run `sh build/page.sh public local` again for changes to HTML, textures, the tree worker or embedded modules.

```sh
node_modules/.bin/esbuild viewer/main.js --bundle --format=esm --outfile=public/local/app.js --watch
```

The build keeps the tiles it makes in `~/.cache/bern-3d/tiles` (`BERN3D_TILE_CACHE`, up to some
2.5 GB) and takes a tile from there when neither what is in its square nor the code that makes its content has changed
(`build/reuse.mjs`): after a change to a few squares it makes only their tiles, while a change to
`build/content.mjs` or a module it imports makes them all again. `--jobs=2` makes them in two processes, of 5 GB each. The tiles in the output are hard links to the cache's, so don't edit
them in place. `--no-cache` builds without it; `--cache-only-used` (CI's) leaves only this
build's tiles in it.

To look at it locally, serve `public/` with any static file server, for example
`python3 -m http.server -d public`.

## The console and tests

`window.bern3d` is there for the browser's console and for tests: the renderer, camera, controls,
city, transit (null with `transit=off`) and rain, and `loading`, true until every tile the view needs is in.

## Looking at a change

`tools/shots.mjs` takes a picture of each view it is given, once its tiles have loaded, in
headless Chrome. It draws in software unless given `--gpu`, so it works on a machine
without a GPU, such as a CI runner:

```sh
nix develop -c node tools/shots.mjs --serve=public before                 # the views in its VIEWS
# make the change and build again, then
nix develop -c node tools/shots.mjs --serve=public after --compare=before   # and what differs, in red on grey
nix develop -c node tools/shots.mjs --serve=public out \
  street='cam=1330,60,290,1140,10,345&time=12:00&weather=none&transit=off'
```

In software a view at `--size=800x500` takes half a minute to a minute, a larger one longer. Nothing is
drawn while the tiles come. For comparisons the default shots hold the sun and the water still and
leave out the vehicles. Add `&hold` to a custom shot for the same clock. It exits with an error, after
taking all the pictures, when a view didn't finish loading or the page logged errors.
Outside Nix, `$CHROME` names the browser.

On Linux the Nix shell draws with Mesa's lavapipe. Elsewhere Chrome's own SwiftShader draws, unless
`$BERN3D_LAVAPIPE` names the driver file of an installed Mesa (such as
`/usr/share/vulkan/icd.d/lvp_icd.json`). Edges and clouds differ between the two, so compare only
pictures drawn by the same one.

`tools/smoke.mjs` checks, in about a minute in software, that the built site comes up (its head
says what it checks); CI runs it after each build:

```sh
nix develop -c node tools/smoke.mjs public
```

To test motion after a shot, add `--frames=90`. Each of five runs draws that many frames at
normal browser pacing, standing still, panning sideways, turning 90 degrees, then zooming in eightfold and out again
(within the controls' limits). Damping stays on and tiles stream throughout. The report includes
draws and triangles across all passes, mean, 95th percentile and worst frame interval in ms, and
how many frames spent loading. In software it counts work over at most three frames per run and
skips timing. Add `--replay` to repeat all five motions on the same page from the original
camera position. Compare the first pan, turn and zoom with the repeat to isolate first-use costs.
Check the loading counts on both passes, since tiles can still arrive or leave the cache.
On a phone, open one fresh tab in the foreground, pass its URL and `--cdp=http://localhost:9222`
(with `adb forward tcp:9222 localabstract:chrome_devtools_remote`), and close the tab when done
rather than reloading in place (see "Power and heat on a phone" below). On Linux, headless Chrome
can cap `requestAnimationFrame` at 30 Hz (33.3 ms), so use `tools/gpu-check.mjs` (GPU timer
queries + JS time) for desktop GPU timing.

```sh
nix develop -c node tools/shots.mjs --serve=public out --gpu --frames=90 'live=time=12:00&weather=none'
```

How long the start takes, and what someone waits through meanwhile: `tools/startup.mjs` loads a
page cold a few times and says when the tileset came, the first tile was drawn and the view was
in, what was downloaded and how long the main thread was blocked (`--profile=PATH` says by what);
`tools/filmstrip.mjs` takes pictures at given seconds of a load, and `tools/stages.mjs` one of a view at
each error target (coarsest first), for judging what changes as the finer squares come. `startup.mjs` and `filmstrip.mjs` take `--throttle=4g` or `3g`,
and `--cdp=` for a phone's browser (their heads say how):

```sh
nix develop -c node tools/startup.mjs 'http://localhost:8000/#time=12:00&weather=none' --gpu --runs=3
nix develop -c node tools/filmstrip.mjs 'http://localhost:8000/#time=12:00&transit=off' film --at=3,6,10,20 --throttle=4g --gpu
```

### Power and heat on a phone

A phone that gets hot lowers its clocks: on a Pixel 9a the same frame took 20 to 30% longer after some minutes.
`tools/power.mjs` reads the phone's own meters for the CPU, the GPU and the memory over USB, without root
(a Pixel has them), and compares variants of the page by turns in one load:

```sh
nix-shell -p android-tools --run 'node tools/power.mjs --serve=public --hash="time=12:00&weather=rain" \
  "no drops=(() => { const { rain } = bern3d, draw = rain.draw; rain.draw = () => {}; return () => { rain.draw = draw; }; })()"'
```

A variant is JavaScript that changes the page and returns a function that changes it back. So what an idea could
save at most is known before it is built: leave the thing out and look. `--redraw` draws the city in every
frame, as while the view moves; without it the numbers are for a view held still. `--browser=app.vanadium.browser` is for
GrapheneOS. Start with a cool phone and keep runs short, with the variants in question only: once it is warm, everything
takes less power, for fewer frames. Compare `mJ/picture` too, and with the spread of the `as is` lines.

On somebody's own phone, never load the map again and again in a tab: the browser keeps each page for its back
button, some 360 MB, and Android then closes the other apps. The tool loads it once, in a tab of its own, and stops
when memory gets low.

Each picture in the README links to its view on the map, and is made from that link, with the clock
stopped and the page's buttons and texts hidden:

```sh
nix develop -c node tools/shots.mjs --serve=public --readme           # all of them, into docs/images/
nix develop -c node tools/shots.mjs --serve=public --readme tram      # or only some
```

The links fix the date, so that the sun and the trams are in the same place each time; with a new year's timetable,
look whether the tram is still there. To change a view, move there on the map, use **Copy view link** and put the link in the README.

## Before pushing, on a GPU

CI draws in software, so it can't tell how fast a change is. On a machine with a GPU, run

```sh
node tools/gpu-check.mjs
```

It builds the working tree and the commit it left `origin/main` at, both with `tiles/made/` as it is here
(so it doesn't show what a change to `source/` does), and runs the smoke test,
takes pictures before and after with what differs in red, and measures by turns the time per
frame of the GPU and of JavaScript, a flight and a pan with tiles arriving, the pan again with
them in, and the cold start. Three laps round the same places show whether what the page holds goes on growing. It fails on
errors and on what is more than 25% slower beyond the spread of its runs, and warns from 10%.
Pictures that differ never fail: look at them and say whether the change is meant.

It takes about 5 minutes, 8 when something looks slower and is measured again, and 8 more for
each state of `tiles/` and `build/` it hasn't built yet (kept in `~/.cache/bern-3d/gpu-check`,
four of them, some 260 MB each). `--only=shots` or `--only=smoke,speed` runs a part, `--base=REF`
compares with another commit, and `--out=DIR` says where the pictures go. It refuses to run without a GPU
(an agent's sandbox may hide it: start it outside). Leave the GPU alone meanwhile.

## Checks

On GitHub, every pull request is built and checked by GitHub Actions ([`pages.yml`](../.github/workflows/pages.yml)),
without a GPU. It fails when

- the build fails or the site is too large for Pages,
- the page doesn't come up, a layer doesn't load or anything logs an error (`tools/smoke.mjs`),
- a view or the start needs far more than on the published site, or most of a layer is gone
  (`tools/budget.mjs`, which has the limits; the table is in the run's summary).

What went over one of the budget's limits, those that only warn included, is also said in a comment on the pull request, which later
runs update ([`budget-comment.yml`](../.github/workflows/budget-comment.yml)). That workflow always runs as it is
on `main`, so a pull request that changes it doesn't show the change.

A change to `build/`, `tools/`, viewer JavaScript, the scripts in `source/` or the packages runs the unit tests separately
([`tests.yml`](../.github/workflows/tests.yml); here: `node --test tools/*.test.mjs` and
`python3 -m unittest discover -s source -p '*_test.py'`).

Pictures aren't compared, so a change to how something looks fails nothing, and new detail that
costs a little more is only listed as a warning. A large increase can still be worth it: a pull
request can be merged with this check red, and is what the next ones are compared with.

`tools/budget.mjs` counts draw calls, triangles, geometry, shaders, textures and downloads in some
20 s on any machine, as nothing is drawn. To compare two builds:

```sh
nix develop -c node tools/budget.mjs public --out=before.json
# make the change and build again, then
nix develop -c node tools/budget.mjs public --out=after.json
nix develop -c node tools/budget.mjs --compare before.json after.json
```

Frame times need a real GPU (`tools/gpu-check.mjs`, above).

## Deployment

The site includes the generated layers and `data-version.txt`, which names the commit and the data cache
it was built from. A scheduled run that finds no new data compares both with its own and publishes again
when either differs, so a failed deployment is retried the next morning, of a code change too. A commit
that starts no run of its own, such as one to the docs, is published then as well.
A lost cache costs a full regeneration. The results can differ as upstream data changes.

On a push to `main` that changes what the site is made from, [`pages.yml`](../.github/workflows/pages.yml)
builds and checks it ("Checks", above) and publishes it on GitHub Pages. Any static host will do: the
result is the folder `public/`.

The buildings, ground, bridges, rails, street furniture, lamps, traffic signals, doors and the timetable (`tiles/made/`) are kept in GitHub's cache between
runs. `source/make.py` compares what each is made from (the functions and constants its script uses, `source/digests.py`; pinned Python packages, files and layers it reads,
of the ground only the shape) with what it was
made from last, and makes only what differs: nothing for a change to the viewer, some minutes for the buildings. Of the ground it makes only the
squares whose own data has changed (`source/swissground.py`), and all of them when the code that makes one has. Most of the work on a square is its
triangulation, which is kept apart (`source/ground_cache.py`) and taken again unless its outlines or heights, or the code that triangulates,
have changed. So a change to the ground's colours or stairs doesn't triangulate, and a run that was stopped is gone on with. Four
jobs make a quarter of the squares each, and the one that makes the other layers takes them from the cache. A pull
request makes its own too, and `main` makes them once more after the merge, as GitHub gives it none of the pull request's caches.

They all have to be there first. `main`'s first run makes them with an empty cache, some two hours with 19 GB of downloads;
until it is done, pull requests stop at once and say so, and can then be run again. In a fork the workflow
runs only when started by hand from the Actions tab.

- **New data at a source** isn't noticed: run the workflow by hand from the Actions tab with `remake`.
  It downloads all but the laser scan's extracts again. Any other run takes the downloads there are from the cache, so
  that the sources aren't asked for the same file twice: OpenStreetMap and the rest stay as old as the last `remake`.
  Were the laser scan's extracts ever wrong, delete the `scan-` caches too.
- **The timetable** is: every morning and on every push to `main` the workflow looks for a new one at
  opentransportdata.swiss (about twice a week there is). When its server is down, the last one stays. A pull
  request keeps the last one made.
- **The cache** isn't kept for ever: GitHub deletes what nothing used for a week, which the daily run prevents,
  and those used longest ago above 10 GB. To keep room, each run on `main` deletes those that no run would restore: all but the
  newest of each kind for `main` and each open pull request. Without the cache, all of it is made again from the sources.

GitHub stops scheduled runs after 60 days without activity in the
repository and says so by e-mail; the Actions tab turns them on again.

A site may be at most 1 GB: `build.mjs` warns above 700 MB and the workflow fails above 950 MB.
The tiles are compressed with meshopt and named by their content hash.
