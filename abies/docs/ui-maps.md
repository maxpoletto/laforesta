# Map architecture

Interactive maps in Abies share the Leaflet infrastructure described below.
Visual rules (chrome layout, basemap appearance, parcel style) live in
[`ui-design-patterns.md`](ui-design-patterns.md) under *Maps*; this doc covers
the **code** structure — including the parcel data source, the hover-tooltip and
view-persistence mechanisms, and how the layers fit together.

## Map dependencies

### Browser libraries

- **Leaflet** renders interactive basemaps and overlays and handles map
  controls and events.
- **GeographicLib Geodesic** computes distances, areas and bearings on the
  WGS84 ellipsoid. Abies and Ipso share its browser implementation. The
  server uses the Python version for distances and geographic offsets.
  [GeographicLib algorithms and API](https://geographiclib.sourceforge.io/JavaScript/doc/)

Abies serves both browser libraries from its own static assets.
`make check-vendor` verifies those files against the packages installed
from the npm lock. Ipso precaches both libraries and the shared geodesy
module for offline use. [Dependency locks and update process](dependencies.md)

### Server libraries

- **Shapely** exposes the **GEOS** planar geometry engine to Python. Abies
  uses it to check parcel boundaries, combine shapes, assemble water
  polygons and clip and simplify print vectors.
- **PyShp** reads Shapefile geometry from uploaded bytes. Rasterio and PROJ
  transform its source coordinates using the matching `.prj` or an explicit
  EPSG code. [PyShp documentation](https://github.com/GeospatialPython/pyshp)
- **Rasterio** uses **GDAL** for raster operations such as reading,
  merging, reprojecting and turning parcel outlines into masks. It uses
  **Affine** to relate pixel positions to map coordinates. GDAL uses
  **PROJ** for coordinate transformations, including the DXF and Shapefile importers'
  conversion to WGS84.
  [Rasterio documentation](https://rasterio.readthedocs.io/en/stable/)
- **NumPy** supplies the raster arrays for vegetation indices and hillshade
  calculations. **Pillow** encodes the hillshade as a transparent PNG.
- **ContourPy** traces lines of equal elevation from the elevation grid.
  [ContourPy API](https://contourpy.readthedocs.io/en/v1.4.0/api/contourpy/contour_generator.html)
- **Requests** makes HTTP calls for OSM vectors, Sentinel-2 imagery and
  TINITALY elevation.

### Map and terrain sources

- **OpenStreetMap, OpenTopoMap and Esri World Imagery** provide the
  interactive basemap tiles. **Overpass** is an API for querying
  OpenStreetMap features by location and tags. The print-map builder uses
  it to fetch the geometry of roads and waterways.
  [Overpass API manual](https://dev.overpass-api.de/overpass-doc/en/)
- **Copernicus Data Space** supplies Sentinel-2 imagery for Bosco's satellite
  layers. **Copernicus GLO-30** supplies fallback elevation for print contours in
  cloud-optimized GeoTIFFs (COGs). Its surface heights include vegetation
  and buildings. [Copernicus GLO-30 COGs](https://copernicus-dem-30m.s3.amazonaws.com/readme.html)
- **INGV TINITALY** provides a 10 m bare-earth elevation model through a
  Web Coverage Service (WCS). Imported DTMs, including MASE GeoTIFFs, use
  the same tile and contour pipeline.
  [Terrain models and sources](terrain-models.md)

## Layers

1. **`base/js/map-common.js` — the shim.**  A thin wrapper over Leaflet:
   `MapCommon.create(el, { basemap }) → wrapper`. It wires only the standard
   chrome every map shares — the basemap layer + switcher (top-right), the
   localized zoom control, a bottom-left metric scale, and an optional
   coordinate readout — and exposes
   `getLeafletMap() / getBasemap() / setBasemap() / syncBasemap()`, firing
   `basemapchange` for user-initiated cross-map sync and
   `basemapstylechange` for every actual layer change; pages round-trip the
   active basemap through the `mt=` URL param (`o`/`t`/`s`, or `h1m`, `h10m`
   for terrain resolutions). It also holds
   `BASEMAPS`. Bosco and Cartografia opt into `loadTerrain(regionId)` to add
   revision-pinned hillshade choices from the shared layer catalog. Nothing else: no measure, location, markers, or geometry.

   The shim creates one scale per map, including Ipso maps; consumers use that
   control rather than adding another. `map-basemaps.css` supplies its shared
   flat appearance with zero outer margins and no shadows.

2. **`base/js/map-tools.js` — opt-in tools.**  `attachMeasure(leaflet)`,
   `attachLocation(leaflet)`, `attachSidebarToggle(leaflet, { sidebarId,
   mapId })`, and `attachTopLeftControl(leaflet, element)` each add a control
   and return a `{ destroy() }` teardown handle. A tool that captures map clicks also exposes
   `capturesClicks()` (the measure tool subscribes to the map's `click` to drop
   points); a host that *also* listens for clicks (ParcelMap) suppresses its own
   click handling while any tool reports `capturesClicks()`. Plus the pure,
   locale-aware `formatDistance(m)`. The tools know nothing about ParcelMap and
   take a raw Leaflet map.

3. **`base/js/parcel-map.js` — `ParcelMap`, the general map abstraction.**  Built
   on the shim. Renders parcel polygons (shared `parcelStyle()` +
   `parcelTooltipContent` hover tooltips), frames the map (fit-to-parcels or a restored `initialView`)
   and reports view changes, exposes the unified click callback
   `onMapClick(latlng, feature|null)`, and opts into tools via `tools: { measure,
   location, sidebar, topLeft }` (all off by default). `topLeft` takes an
   existing element such as a help control, places it below the other tools,
   and restores it to its host when the map is destroyed. ParcelMap provides
   a sample-area marker layer with active-highlight for the maps that need it. It also
   updates parcel outlines and registered semantic marker layers when the
   basemap changes. Owns `FIT_PADDING`.

Composed maps use `ParcelMap.capturesClicks()` in listeners for additional
features and editing handles. While a tool owns clicks, these listeners pass
the geographic click to the map instead of selecting or editing the feature.
Layers with disabled event bubbling forward the click explicitly once.

Geographic paths use Canvas. `vectorOptions(map, kind)` in `map-common.js`
reuses one renderer for published parcels, roads and drawings, and a higher
renderer for editing previews. This prevents empty Canvas pixels from blocking
hits on another published layer. Cartografia enables pointer events on the
editing pane only while a draft is active, so its empty Canvas cannot block
selection after saving or canceling. Roads have six additional CSS pixels of
click tolerance without changing their visible stroke. Abies and Ipso use
these same options. The shim extends the vendored Polyline `_clickTolerance`
hook for paths with `abiesHitTolerance`; tests cover opt-in and ordinary paths.
Draggable handles remain Leaflet markers. The shared
ruler places its lines, points and labels together in the noninteractive
measurement pane above geographic paths, handles and tooltips.

```
map-common.js (shim) ─┐
map-tools.js  (tools) ─┴─► parcel-map.js (ParcelMap) ─► GriglieMap   (subclass)
geo.js  (geometry) ───────►                          ─► RilevamentiMap (subclass)
                                                     ─► GridPlanner  (composition)
```

## Using ParcelMap

Two patterns, picked by whether the thing *is* a map or *has* one:

- **Subclass** when your map is a parcel map with sample-area markers (Griglie,
  Rilevamenti). `class FooMap extends ParcelMap`; in the constructor call
  `super({ container, className, geojson, basemap, tools, initialView,
  onViewChange, onMapClick })`, adapting `onMapClick` to your page callbacks;
  override `setAreas(rows…)` to build markers via `_addAreaMarker(area, {
  fillColor, fillTone, fillOpacity, tooltip, onClick })`. Use `fillTone:
  'dark'|'light'` for green status markers that need the satellite contrast
  palette. The base owns marker
  bookkeeping, `setActiveAreaId` / active-highlight, `fitParcels`,
  `invalidateSize`, view persistence, the `.leaflet` / `.wrapper` handles used
  for basemap sync, and `destroy`.

- **Compose** when your component has a map but isn't one (GridPlanner). Create
  `new ParcelMap({ container, geojson, tools: {} })`, draw your own layers on
  `parcelMap.leaflet`, and call `parcelMap.destroy()` on teardown. You get the
  parcel surface + framing for free; the marker layer stays empty.

### Active-area selection (sample-area maps)

There are two write paths to `activeAreaId`, on purpose: a **marker click** sets
it directly and always re-fires the select callback (so re-clicking the active
marker still notifies the page), while the public **`setActiveAreaId(id)`** is
the page-driven path and is idempotent. Don't route the marker click through
`setActiveAreaId` — the early-out would swallow a repeat selection.

### Map colors and basemaps

`map-basemaps.css` defines the shared `--map-*` color variables and the
categorical `--chart-series-*` palette used for species markers and charts.
`map-palette.js` resolves those variables to concrete values for Leaflet's
Canvas renderer. Abies and Ipso use the same style functions for parcels,
roads, drawings, trees, observations, sample-area centers and GPS fixes.
Semantic markers keep their green tone on OSM and Topo and use dark yellow
or pale straw on Satellite. In a `ParcelMap`, register app-owned layer groups
with `registerSemanticMarkerLayer(layer)`. The built-in marker layer is
already registered. HTML `DivIcon` markers can use the CSS variables directly
and use the `mc-basemap-satellite` class for Satellite styling.

The palette update runs only on `basemapstylechange`. With the default Canvas
renderer, Leaflet coalesces the markers' `setStyle` calls into one redraw, so a
basemap switch updates visible parcel outlines and semantic point layers in
place. Categorical colors (species, forest type, and data scales) and explicit
selection colors remain stable.

## Adding a new map

1. Decide subclass vs. compose (above).
2. Pass a parcel `geojson` sorted with `sortFeaturesByArea` (see *Parcel
   polygons*, below).
3. Enable only the tools you need. `tools` is opt-in: measure + location suit
   full field maps (Griglie, Rilevamenti, Bosco); a modal map like the grid
   planner passes `tools: {}`.
4. Persist/restore the view with `initialView` + `onViewChange` (see *View
   persistence across re-renders*, below).

## Parcel polygons

Source: the SQLite map exposed at `/api/geo/map.geojson`. Each linked feature carries
`properties.layer = "<Compresa>"` (e.g. `"Valverde"`) and
`properties.name = "<Compresa>-<particella>"` (e.g. `"Valverde-10a"`).
The server derives these labels and `properties.coppice` from the linked parcel
on read. Separate pieces of one parcel remain separate features. After fetching, sort with
`sortFeaturesByArea(geojson)` (`geo.js`) so smaller polygons render — and
tooltip — on top of the larger ones that contain them.

`parcelStyle(basemap)` applies a faint fill and chooses bright-yellow Satellite
outlines, red Topo outlines, or dark-green OSM outlines. Ipso and Bosco's
**Solo confini** characteristic use `parcelBoundaryStyle(basemap)` for transparent
interiors that still respond to hover and clicks. The palette refresh updates
only outlines that opt in through the shared style. Bosco's metric fills and
Cartografia's selected features set explicit styles.

`ParcelMap` applies the shared parcel style and binds the hover tooltip
automatically. `parcelLabel(feature)` (`geo.js`) stays pure and
returns `{title, type}` label data; `parcelTooltipContent(feature)`
(`parcel-map.js`) turns that data into the shared tooltip DOM. Raw features
render as `"<Compresa> <particella>"`; enriched features add a second line with
`Fustaia`/`Ceduo`. A standalone renderer that doesn't use `ParcelMap` can mount
the same tooltip with
`bindTooltip(parcelTooltipContent(f), { sticky: true, direction: 'top' })`.

## View persistence across re-renders

`ParcelMap` supports this via `initialView` + `onViewChange`: the page stashes
`savedView: { id, center, zoom }` on every `onViewChange` and passes it back as
`initialView` only when the id matches the current selection — so a data write
keeps the view, but switching grid/survey resets to `fitBounds`. See
`campionamenti.js` for the pattern.

## Tree-detail source updates and filters

`base/js/tree-detail.js` composes `TreePointsMap` with the shared dendrometry
charts. Pages own their `TableWrapper` and pass its filtered rows to
`TreeDetail.setRows(rows)` when a table filter changes. The default layout
places its tree map above its summary in one container. Consumers can provide a
separate `mapContainer`, allowing a table between map and summary, or set
`mapEnabled: false` to use the summary with a different map type. Neither
option changes the dendrometry calculations. Source changes remove and
recreate an external tree map correctly when the last/first tree is deleted or
added; teardown removes content from both hosts. Filtering does not
change the parcel choices derived from the complete source marking.

When records or digest metadata change, use
`setData(digest, {rows, geojson})`. The full digest updates column metadata,
diameter-class mode and the naturally ordered parcel choices; `rows` supplies
the current table-filter result. A still-available parcel selection is retained.
A removed selection resets to all parcels, and fewer than two source parcels
hide the control. The selection listener is installed once per component.

These updates reuse the existing map and chart instances. Tree maps frame the
geolocated filtered rows across all table pages, with the shared 20 px padding
and a maximum automatic zoom of 20. A changed tree extent refits the map;
sorting, recoloring and metadata changes that preserve those bounds retain its
current view. An empty filtered result clears the points without moving the
viewport. An empty
source removes the map and clears the summary; adding a first source row can
mount a map in its existing position above the summary. Geometry can arrive
asynchronously, and page controllers check that the owning view is still active
before applying it. Controllers dispose their table bindings and tree-detail
components together when changing context.

`TreeDetail` colors tree points using the full `speciesNames` catalog and shows
a **Colori per specie** footer caption. Marked-tree consumers enable
`groupColors`, adding group tooltips and a palette button that switches to
**Colori per gruppo**. Table swatches and map points share `palette-core.js`
with Ipso. Changing modes recolors existing markers without moving the map;
filtering, edits and basemap changes retain the selected mode and category
colors. Structured-survey maps continue to show sample areas.

Tree pages use persistent table checkboxes. `TreeDetail.setSelectedRows(rows)`
and `RilevamentiMap.setSelectedAreas(ids)` display orange halos using
`ParcelMap.setMarkerSelection(markers)`. Halos are noninteractive and retain
the underlying marker colors. Tree clicks toggle the same table selection;
they do not open an edit/detail modal. Tooltips use the table's shared display
metadata, omitting internal columns. Filter changes clear selection, while
selection changes do not affect filtering or the viewport. A structured
survey's active plot filter uses a separate blue outline and may coexist with
its orange selection halo.

Direct `TreePointsMap` consumers opt into categorical colors with
`speciesNames`; otherwise points use the basemap's semantic marker color.
`colorControls` adds the caption and, when `groupColors` is enabled, its toggle.
The caption observes footer dimensions to avoid overlapping scale and credits;
map teardown removes its controls and observers.

`ParcelMap` observes its own container dimensions, including changes caused by
late stylesheets or showing a hidden panel. Nonzero size changes invalidate
Leaflet's cached viewport. The first usable size calls `fitContent()` when no
saved view was supplied. ParcelMap frames parcels; tree and survey maps frame
their current points. Subsequent resizing preserves the current view. Hidden and
unchanged dimensions do no work. Map teardown disconnects the observer.

Ipso's orientation map also observes its container dimensions. Point recording
uses the visual viewport height so opening the note keyboard keeps Save/Cancel
visible; the map resizes as the recording controls change height. Its observer
disconnects on Leaflet unload.

### Survey maps and visible area filters

The `--tree-map-height` token gives marked-tree and survey maps the same 840px
frame. Campionamenti places its titled map above the tree table. Free surveys
use `TreeDetail`'s tree map in that external host, with points following the
text filter. Structured surveys use `RilevamentiMap` in the same position:
all grid areas remain on the map, colored by visit progress, while the shared
`TreeDetail` renders only the summary below the table. `setListedAreas(ids)`
frames the plot centers represented by the filtered rows without removing
other markers. An initial saved view is retained; later changes to the listed
plot extent reframe the existing map.

Reveal the free-survey map panel before constructing `TreeDetail` or calling
`setData()` with the first rows after an empty source. Leaflet caches the
container size during initialization; showing the panel afterward leaves its
viewport at zero until an explicit resize. Opening a collapsed section calls
`showMap()` after it becomes visible. Browser verification must compare
Leaflet's `getSize()` with its map container's client dimensions, rather than
checking only the outer map frame's height.

An area click writes full region/parcel/area terms to the ordinary table
filter, using the visible table labels (for example `area:72`). It replaces
earlier search terms and uses exact identifier matching;
there is no external area predicate silently narrowing the results. Matching
identity terms also supply the selected marker and manual tree-entry context,
including for an unvisited area with no measurement rows. Clearing them clears
that context. Table filters and summaries include all matching rows, across
pagination pages. Area markers continue to show full survey progress.

## Geometry and i18n

Pure geometry/label helpers live in `base/js/geo.js` with **no** Leaflet
dependency: `sortFeaturesByArea`, `geodesicArea`, `featureArea`,
`geoJSONFeatureArea`, `pointInPolygon`, `findContainingParcel`,
`planGridForTarget`, `parcelLabel`, …

All map control labels are `strings.js` constants (`MAP_ZOOM_IN`,
`MAP_MEASURE_TITLE`, `MAP_LOCATION_*`, …); every displayed number goes through
`format.js` (e.g. `formatDistance` → `fmtDecimal*`), never `.toFixed()`, so
distances localize with the active locale's decimal separator.

## Coordinates, rendering and measurements

GPX and Ipso's browser geolocation supply WGS84 latitude and longitude in
decimal degrees. GPX calls the attributes `lat` and `lon`. The browser
provides `latitude` and `longitude`. `build_geo` stores parcel geometry as
supplied, so GeoJSON in another CRS must be transformed to WGS84 before import.
For DXF, the operator supplies the source EPSG code and the importer transforms
the drawing to WGS84 longitude/latitude through Rasterio and PROJ.
Shapefile imports use the same conversion. Their `.prj` companion supplies
the source coordinate system; a manual EPSG code is required when it is absent.

1. **Stored in SQLite.** Parcel boundaries and road lines are stored as JSON
   in `MapFeature.geometry`, one shape per feature row. Each vertex starts
   with longitude, then latitude, in WGS84 decimal degrees. Point records
   such as trees, observations and sample areas store these coordinates in
   separate floating-point `lat` and `lon` columns.
2. **Served to clients.** The parcel and road endpoints assemble GeoJSON
   FeatureCollections from published rows on request. They keep each shape's
   coordinate values and longitude-first order, and add properties such as
   the parcel name or road type. Tabular digests carry point coordinates as
   separate numeric values.
3. **Rendered in the browser.** Leaflet reads GeoJSON in longitude-first
   order and uses latitude-first `LatLng` values in its API. Abies and Ipso
   use Leaflet's default EPSG:3857 (Web Mercator) to project those coordinates
   and position shapes and markers on screen. OpenStreetMap, OpenTopoMap
   and Esri imagery use the same projection. Click events expose geographic
   `LatLng` values again.

Web Mercator applies spherical Mercator formulas to geodetic longitude and
latitude using the WGS84 semi-major axis, 6378137 m. Local east–west scale is
exact at the equator. Local north–south scale is about 0.7% larger there. Both
scales grow with distance from the equator. In Calabria, Italy, at about 39° N, projected lengths
are about 1.28 times the corresponding ground lengths. Near Inverness,
Scotland, around 57° N, the factor is about 1.86. Alignment between layers depends on their
source datum, the boundary survey, imagery and GPS accuracy.
[PROJ's Web Mercator definition](https://proj.org/en/stable/operations/projections/webmerc.html)

The map ruler, parcel polygon areas and sample-area distance checks use
geographic coordinates directly on the **WGS84 ellipsoid**. GeographicLib's
Karney algorithms use semi-major axis `a = 6378137 m` and flattening
`f = 1 / 298.257223563`.
`base/js/geodesy.js` is the shared core for Abies ES modules and Ipso classic
scripts. It obtains the constants from GeographicLib's WGS84 instance.
The shared geodesy code has no spherical fallback. Ipso's built-in Leaflet
scale bar uses Leaflet's spherical distance. Cartography's interactive
snapping tolerance is in screen pixels.

`geo.distanceMeters()` returns the shortest ellipsoidal surface distance.
The ruler adds the distances between successive clicked locations.
Bosco road details use server-side GeographicLib for length and profile
chainage along the road's vertices. The profile's gradient denominator is
that horizontal ellipsoidal distance, while elevations come from the local
numerical DTM and retain its vertical reference.
Its points, lines and labels do not intercept later pointer events.
Polygon areas follow geodesic edges, ignore ring winding, subtract holes,
and sum MultiPolygon components. They are horizontal reference-ellipsoid
measurements, not terrain slope lengths/areas. Cadastral areas and stored
forestry sample areas (`pi * radius²`) retain their independent meanings.
`sortFeaturesByArea()` calculates each feature's `_areaM2` from its geometry
when loading parcel data, replacing any supplied cached area value. Bosco
sums component areas per parcel for geometric-area displays and per-hectare
values. The database's separately supplied parcel area is the cadastral-area
source, rather than a cache of this geometric calculation.

When Ipso prepares an upload for a tree from a structured survey, it keeps
the recorded sample-area ID even if the GPS fix falls outside the plot.
If the tree has no recorded sample-area ID, Ipso looks for plots in the
tree's parcel and compresa whose radius contains the GPS fix and assigns the
one with the nearest center.

Coordinate entry and display use five decimal places. Many record inputs,
including manual forms and Ipso tree and observation uploads, also round
before storage via `coord_float()`. At about 39° N, the rounding steps are
about 1.11 m north/south and 0.87 m east/west. Rounding error is at most half
a step on each axis. Imported parcel vertices and Ipso walk coordinates
retain their supplied precision. Measurement calculations use the available
coordinates directly, before any formatting for display.

Regression fixtures in `test/fixtures/wgs84-geodesy.json` come from the
GeographicLib Python implementation. Tests cover equatorial, mid-latitude and
high-latitude distances, coincidence, antipodes,
polar and date-line cases, ring winding, holes, MultiPolygons,
classic-script/module parity, the map ruler, and sample-radius
inclusion/exclusion. The DXF import test includes UTM eastings and northings
from Scotland and checks longitude/latitude order.
Shapefile tests use a Scottish point with ESRI WKT and a manual EPSG fallback.
They also check holes, disconnected parts, null records, extra dimensions and
malformed binary records. The browser workflow imports the same point with
its `.prj` and verifies that the pair creates one drawing.
The fixture generator `test/fixtures/generate_wgs84.py` records
direct/inverse and area references and independently minimizes geodesic segment
distances; it can be rerun with the locked Python dependencies.

### Local metric planes and sampling grids

`localProjection(lat, lng)` builds an ellipsoidal azimuthal-equidistant plane
around a chosen origin. A GeographicLib inverse calculation supplies each
point's distance and azimuth from the origin; these become east/north meter
coordinates. The inverse mapping uses GeographicLib's direct calculation.
Both directions use the same WGS84 ellipsoid as point distances and areas.
This is a computation plane; the map display uses Web Mercator.

`distanceToBoundaryMeters()` centers this plane at the query location and
finds the closest point on projected polygon segments, including hole and
MultiPolygon boundaries. Approximating a curved geodesic segment by a straight
segment in this local plane is tested within 1 cm of independently minimized
ellipsoidal segment distances over 5 km forestry extents. It is not a global
nearest-geodesic-segment solver.

Automatic sampling-grid construction places a cell-centered square lattice in
a plane centered on the selected parcels, then converts its points back to
WGS84 and checks their centers against the parcel geometry. This containment
check treats rings as straight-edged in longitude/latitude. Axes follow true
north/east at the origin. Grid spacing is expressed in meters and requires no
UTM-zone choice. The target-count search reuses one projection
and projected extent for all spacing trials. Tests verify 500 m neighbor
spacing within 1 mm across a 5 km square, point containment, parcel labels,
projection round trips, and the target-count contract.

### Satellite raster sizing

Server calculations use GeographicLib Python's `Geodesic.WGS84` through
`apps.base.geodesy`, with the same ellipsoid as the browser. New satellite
grids derive their nominal 10 m dimensions from ellipsoidal distances between
the endpoints of the bounding-box midlines. The rasters remain in WGS84
geographic coordinates, so the ground width of a pixel varies with latitude.
Every date and band in a published revision uses the same grid.
Precomputation verifies dimensions, CRS and transform before publishing a mask
or manifest. When coverage grows, the worker extends the existing pixel grid
while preserving alignment. See [satellite refresh and publication](satellite-refresh.md).

Geometry labels accept region properties in precedence order `layer`,
`compresa`, `Compresa`, and parcel properties `name`, `particella`, `Particella`.
The first hyphen separates the existing full-name prefix from the parcel label.
`parcelIdentity()` exposes internal `{regionName, parcelName}` strings; the
legacy `parcelNames()` result remains compatible. Leading zeros and suffixes
are preserved. Python `parcel_key()` follows the same alias policy.

## Printable parcel maps

`bosco/js/characteristic-print.js` creates a standalone vector layout from
parcel geometries and text labels at a requested `scaleDenominator` (default
10000). It projects WGS84 geometry into a local azimuthal-equidistant plane
centered on the printed parcels' geographic bounding box, using
`geo.localProjection()`.
Axes are true north/east at that origin. The tight axis-aligned bounding
rectangle stays north-up; parcel geometry is not rotated to reduce the extent.
The projection preserves distances from the center. Distances between other
points can differ slightly from their geodesic lengths even within a forestry
extent. The layout flips northing to make page Y increase downward and uses
`72 / 0.0254 / scaleDenominator` points per meter in the local plane.
Bounds use the minimum and maximum longitude directly and assume the parcels
do not straddle the antimeridian. The print layout rejects latitudes at or
beyond 85°.
The smallest suitable A4–A0 sheet and its orientation are chosen without
changing that factor, accounting for headers, margins and any callout columns.
`PDFDocument` accepts a `size` in points; other operational PDFs retain A4.
The printable map does not use Leaflet, tiles, or raster images. Optional local
road, water and contour vectors are described below.
The layout is shared by the SVG preview and `base/js/pdf.js` PDF renderer;
both use the PDF font metrics. An optional 8 pt legend is placed after the
subtitle and participates in header wrapping and map-space calculations.
The PDF retains vector paths and selectable
text, including when included in LaTeX with `graphicx`.

Labels use 9 pt parcel names and 8 pt values. Interior placement tests the
whole label rectangle against polygon boundaries and holes, and avoids other
labels. Narrow parcels use ordered margin callouts with leaders and marked
interior anchors. Separate components retain all their outlines but receive
one label per parcel. The renderer reports an error when its placement strategy
cannot produce a complete, readable layout on A0; it never silently drops
labels, shrinks the font, or changes the requested scale. Oversize errors
include the map's physical dimensions and suggest increasing the denominator.

The layout uses a custom deterministic greedy heuristic, combining standard
geometry and label-placement techniques:

1. **Find promising interior positions.** Sample a 16×16 grid within each
   polygon component's bounding box, plus points nudged inward from boundary
   edge midpoints to cover narrow polygons. Keep interior candidates and rank
   them by their distance from the nearest boundary, including holes.
2. **Fit the actual label rectangle.** Try the interior candidates per parcel,
   first with wide value lines, then with intermediate and callout-width wrapping.
   Require the whole rectangle to stay inside the parcel, avoid holes and
   boundary crossings, and leave a gap from already placed labels.
3. **Give constrained parcels first choice.** Process parcels with less
   maximum sampled interior clearance first, preserving their limited options.
4. **Place remaining labels in the margins.** Reserve no callout columns when
   all labels fit inside. Otherwise try a left, right, or both-side column
   allocation without shrinking the geometry. Prefer the side nearest the
   interior anchor, switching sides if needed for capacity. Sort each column
   by anchor height, then pack labels with forward and backward passes to
   maintain separation and keep them within the page. Connect them to their
   interior anchors with leaders.
5. **Compare sheets and orientations.** Try A4 through A0, attempting portrait
   and landscape for each. Keep the first sheet with a complete layout,
   preferring fewer callout columns and then the orientation with more spare
   space around the fixed-scale map.

The closest reference for the interior-point step is
[Mapbox's polylabel](https://github.com/mapbox/polylabel), which finds a polygon's
*pole of inaccessibility*: the interior point furthest from its boundary.
Polylabel uses adaptive subdivision and guarantees an optimum within a supplied
precision. Abies uses fixed sampling and retains multiple candidates for
rectangle fitting and collision avoidance; it does not depend on polylabel.
The complete layout has no global optimality guarantee and may fail to find a
feasible arrangement even when one exists.

`bosco-metric-print.js` prepares the content and availability of printable
maps. The print actions cover parcel boundaries, average age, forest type,
average altitude, average slope, historical harvests, forecast harvests and
the cutting calendar. Satellite and LiDAR layers have no print action.
Altitude is the mean of both altitude bounds, in whole meters; a missing bound
produces a missing value. Slope uses the stored parcel percentage, rounded to
a whole percent.
Values use the same calculation and localized formatting as map tooltips, via
`bosco-characteristics.js`; missing values become `-` and zero remains a value.
Age, forest type, altitude, slope and historical harvest maps need no selected
harvest plan. Forest type labels use the parcel digest's localized display
value. `bosco-print-ui.js` freezes a copy of the content, including geometry,
before opening the shared modal. Scale edits regenerate the layout from that
snapshot. The modal reports localized map dimensions in cm and the recommended
paper/orientation; a scale line is included in the SVG/PDF heading. Invalid
input or a failed layout clears the previous preview and disables downloading,
so a previous scale cannot be downloaded by mistake. Printing instructions
specify actual size / 100% on the recommended paper.

Historical harvest printing waits for the harvest digest, then uses the map's
per-parcel sums and optional per-hectare normalization. Totals use whole quintals;
normalized values use two decimal places and `q/ha`. The current `mapEntries`
carry `displayAreaHa` from the geometric/cadastral choice, so printouts share the
interactive map's denominator and fallback rules. Per-hectare legends name that
area source, and filenames include `_per_ettaro`. Missing/zero area yields `-`;
no recorded harvests yields zero.

Forecast maps use `futureHarvestByParcel()` through the same metric context as
the interactive map. Volumes use two decimal places (`m³` or `m³/ha`) and share
the historical map's area-source note and normalization. Both calendar and
forecast printing require a loaded selected plan. The forecast subtitle uses
the calendar's plan name and forest-type year ranges across all comprese, and
its filename includes the plan's full year range. Empty estimates yield zero.

`bosco-parcel-print.js` joins parcel names to database identities, merges split
GeoJSON features, and rejects unmatched or missing parcel geometries.
Labels append the localized forest-type marker from the parcel's `coppice`
flag. `bosco-calendar-print.js` supplies calendar labels and heading ranges.
Heading ranges group calendar years by that flag across all parcels in
the selected plan, independently of the printed compresa. Parcel ordering uses
the unadorned parcel name. The legend explains forest types and unscheduled
parcels below the heading; other maps explain missing data instead. The footer
contains the export date. GeoJSON feature IDs are not database parcel IDs.
Metric adapters supply text without changing the geometry or PDF renderer.

### Local vector context

The terrain worker prepares print context for the published parcels and
roads, including the same 500 m download margin as hillshade. It queries
Overpass for roads, tracks, waterways and water multipolygons, including
member geometries. Shapely joins water boundary segments into closed
outlines, preserves islands as holes, and clips and simplifies vectors.
Incomplete Overpass responses or unclosed water rings fail the build.
Matching road and water context is reused across DTM revisions.

Contours use the finest accepted DTM resolution, with explicit source
priority in overlapping areas. Processing uses bounded numerical windows;
ContourPy interpolates 20 m isolines from heights at pixel centers. Missing
elevations remain gaps. Reprojection changes horizontal coordinates while
labels retain the elevation model's vertical reference and meter units.

Hillshade resolutions and print context have independent publication IDs.
Print metadata references a separately cached numerical contour file, so
geometry and label edits do not copy or regenerate tiles and contours.
OSM roads and water likewise live in a shared immutable vector resource.
Contour settings and external vector processing versions are separate from
the hillshade pipeline version.
The small regional catalog has a content ETag; an unchanged catalog returns
304. A changed catalog replaces only the affected selected basemap, keeping
other tiles, map view and local edit state. Entry, return to a visible tab,
edit entry and printing revalidate at their respective use points. A tile
failure triggers a throttled catalog check. Expired products are replaced
in place; an unchanged broken product falls back to Topo with an explanation.
Network failures preserve already displayed terrain.

The print API checks schema, region and current
parcel geometry on the open file it streams with ETag/gzip. Missing or stale
context yields a plain parcel map. Errors preserve the complete preceding
revision and enter the terrain retry schedule.
[Terrain publication](terrain-models.md#accepted-terrain-storage)

The standalone `build_map_context` command accepts a GeoJSON file, `--dem`,
`--osm-file` and `--force`. Its legacy snapshots live under
`MAP_CONTEXT_DIR/<map_key>/context.json.gz`. Without a published terrain
revision, the API can serve a matching standalone snapshot. Its public
Copernicus GLO-30 fallback has one arc-second grid spacing and heights above
EGM2008. [Copernicus DEM handbook](https://dataspace.copernicus.eu/sites/default/files/media/files/2024-06/geo1988-copernicusdem-spe-002_producthandbook_i5.0.pdf)

`bosco-print-context.js` revalidates the catalog and source geometry before
printing, then loads print metadata and contours through the shared cache.
Geometry validators must agree with the catalog snapshot. An expired context
or a concurrent geometry change retries this preparation once. A continuing
mismatch leaves context unavailable rather than combining unrelated snapshots.
The module provides consistent styles and supplies projected vector paths and
index elevation labels to both renderers. `bosco-print-ui.js` freezes that
dataset once loaded. Print requests use their own revision independently of
the displayed hillshade. Switching checkboxes regenerates the same-scale layout;
credits describe only selected sources. Background vectors do not influence
the parcel extent or projection origin, but their source credits participate
in footer height and paper sizing. Nearby context can fill spare map space.
Paths are clipped to `layout.mapBox`, excluding the heading, footer and callout
columns. Water fills use even/odd winding in both SVG and PDF. Index elevation
labels avoid the parcel labels and page edges; parcel borders/labels draw last.

Standalone build and transfer commands are documented in the README.
Printed attribution follows [OSM](https://www.openstreetmap.org/copyright) and
the [Copernicus GLO-30 license](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf).

### Print test coverage

`make test-print-js-coverage` runs the three print suites with Node's built-in
V8 coverage. The suites share staged source paths during this command so
coverage merges across isolated processes; the staging directory is removed
after reporting. Ordinary individual tests retain their separate temporary
directories and clean them up themselves. No coverage package is required.

For the Python builder, publication helpers, management command and the local
context endpoint, run:

```sh
python -m pytest test/test_map_context.py --cov-branch \
  --cov=apps.bosco.map_context --cov=apps.bosco.map_context_data \
  --cov=apps.bosco.management.commands.build_map_context --cov-report=term-missing
```

These tests cover build reuse, atomic publication failures, malformed/partial
OSM results, water islands and split polygons, elevation windows/CRS/nodata,
contour interpolation, stale geometry, ETags, optional-layer failures, clipped
labels, multipart rendering and SVG/PDF parity. High-latitude fixtures test
both axes of the physical print scale, vector alignment and the merge of
elevation windows across a tile seam. The suites use local synthetic data
and mock remote responses. Printed output also depends on the quality of the
source geometry, OSM and elevation data, and on printing at actual size.
