# Cartografia performance

The benchmark uses one synthetic compresa with 144 contiguous parcels,
128 vertices per outline, and one Ipso working drawing with 25,000 fixes.
It moves one vertex on a shared parcel boundary and one vertex in the walk.
The data are generated in an isolated SQLite test database.

From the Abies directory with the development dependencies and Node installed,
run the opt-in benchmark.

```sh
python -m pytest -qs test/bench_cartography.py
```

## What the measurements cover

- Django's authenticated test client measures warm requests from the application
  through SQLite. Each median uses five requests after a warm-up. The client
  advertises gzip. The table records the actual Django response body and a
  separate size estimate for gzip at compression level 6.
- Node uses the editor's geometry edit function to retain ten undo snapshots.
  The heap delta is measured after garbage collection against the starting
  drawing. The timings cover taking a snapshot and moving a vertex.
- These measurements exclude the browser's map rendering, the production proxy
  and network latency.

## Results

One run on 2026-12-10, on aarch64 with Python 3.14.4 and Node 22.22.1.

| Request | Median | JSON bytes | Django body bytes | Estimated gzip bytes |
| --- | ---: | ---: | ---: | ---: |
| Workspace GET without the walk | 4.3 ms | 8,659 | 1,030 | 988 |
| Workspace GET with the walk | 34.0 ms | 886,576 | 87,390 | 87,380 |
| Acquire fresh edit workspace POST | 57.5 ms | 1,270,426 | 130,911 | 130,876 |
| Published map GeoJSON GET | 28.0 ms | 344,909 | 41,194 | 41,191 |
| Parcel boundary workspace GET | 28.6 ms | 23,834 | 23,834 | 2,828 |
| Save one shared boundary vertex POST | 46.2 ms | 112 | 112 | — |
| Save one drawing vertex POST | 122.3 ms | 2 | 2 | — |

The workspace reload after any successful edit includes every working
drawing in the compresa. This walk adds 877,917 bytes even when saving a
parcel boundary. Workspace and fresh edit-entry responses use gzip when the
client accepts it. Acquiring ownership also returns authoritative published
geometry; renewing ownership sends no geometry. Saving a drawing vertex sends
the whole drawing, a 777,835-byte uncompressed request in this fixture. At a
symmetric 1 Mbit/s, that upload and the compressed workspace reload require
about seven seconds of transfer time before latency or browser work.

The boundary endpoint indexes all 144 outlines and returns the selected
parcel and its neighbors. After a boundary save, the editor also reloads the
published GeoJSON, which covers the installation. The published map request
is gzip-compressed.

Moving one vertex in the long drawing took a median 17.1 ms for the edit and
snapshot alone. Holding all ten snapshots retained an additional 44.6 MiB
of JavaScript heap. The original drawing and rendered map layers are outside
that heap delta.

## Browser working subsets

The desktop/portrait list fixture has fifty drawings: forty-nine lines with
2,000 vertices each and one separately selectable point. It verifies map-to-list
selection, filters, six-row scrolling, Tutti/Nessuno, group visibility and
reference-layer changes while editing. These are real Chromium/Leaflet Canvas
interactions against an isolated Django/SQLite instance.

```sh
ABIES_PLAYWRIGHT_MODULE=playwright python -m pytest -sq \
  test/test_cartography_browser.py -k large_sidebar
```

A local, unthrottled run on 2026-12-10 measured the following. These are browser
viewport simulations on the VM, rather than measurements on phone hardware or
a mobile network. Filtering includes the browser automation round trip;
restoration includes two animation frames so Canvas has repainted.

| Viewport width | Coordinates | Initial page load | Name filter | Restore four drawings |
| --- | ---: | ---: | ---: | ---: |
| 1,280 px | 98,001 | 2,752 ms | 14 ms | 73 ms |
| 390 px | 98,001 | 1,683 ms | 21 ms | 65 ms |
