# Terrain implementation plan

This temporary plan records approved terrain design and development work. It
can be committed during implementation. It stays in the repository until the
user explicitly approves its removal, including after implementation and
validation are complete. Permanent docs describe the running system. On
completion, `docs/terrain-models.md`, `docs/cartography.md`, `docs/ui-maps.md`
and the related page, refresh and backup references describe the implemented
state.

## Agreed functional design

All DTMs use the same processing and tile-serving path. The 1 m layers have
native tiles through zoom 20, generated from the numerical terrain data.
Coarser layers choose their native maximum from source spacing and latitude;
the pipeline accepts this limit as a parameter. Enlarging tiles beyond their
native limit uses the same rule for every layer. Canopy work is outside this
delivery.

### Cartografia controls

**Dati dei terreni…** opens a modal with two tabs: **Esporta perimetri** and
**Importa DTM LiDAR**. Writers and admins can use these controls. **Aggiorna
strati geografici** is the new label for **Aggiorna dati dei terreni**; it
queues a refresh of the selected compresa's satellite imagery, terrain products
and print context.

#### Esporta perimetri

The tab lists all comprese with published parcels or roads. The selected
compresa is checked initially. Each row gives its name and the southwest and
northeast corners of its request rectangle. Coordinates are explicitly
labeled as WGS84 latitude and longitude. An empty compresa has no rectangle
and explains why its export action is unavailable.

The rectangle covers the published parcels and roads, with a configurable
margin in meters. The default margin is 500 m. A zero margin is available
when only the mapped features are needed. Drawings do not enlarge this
extent. A request rectangle is a download area, not a compresa boundary in
the data model.

The neutral **GeoJSON** and **Testo** buttons download files for the selected
comprese. Each format describes the same request rectangles:

- GeoJSON contains one named rectangle per compresa, keeping distant forests
  in separate features. Coordinates use canonical longitude-first order.
- The UTF-8 text file has one labeled block per compresa, giving WGS84, the
  margin, both corners and a BBOX in west/south/east/north order. Its BBOX
  line uses dot decimals for pasting into GIS services, with the order and
  notation clearly stated.

The operator can load the exported geometry into services that accept vector
uploads. A link opens the MASE portal. Exporting an area does not send its
coordinates to that service.

#### Importa DTM LiDAR

The tab accepts multiple GeoTIFFs and provider ZIP archives containing DTMs.
The provider's filenames and accompanying metadata identify the product;
elevation values alone cannot establish that a file is a bare-earth model.
MASE archives include selection CSVs, tile-index Shapefiles and metadata XML.
These files supply provenance alongside the elevation rasters.

Abies reads each raster's CRS, extent, pixel spacing and NoData values.
A missing CRS needs an explicit correction; it is not guessed from the
compresa. The import review shows each filename, detected resolution, covered
comprese and any errors. A coverage preview helps identify a wrong CRS or a
missing tile. Exact duplicates are reused. Conflicting overlapping sources
are shown for an explicit source choice.

A raster can supply several comprese. Its spatial extent determines which
ones are affected, so the file picker needs no compresa assignment. A dataset
groups files with the same source and provenance; individual tiles retain
their own extents and survey metadata.

Original source files are stored once on disk. SQLite stores their metadata,
checksums and active dataset references, with history for accepted changes.
Backups include the source rasters and metadata. Display tiles are derived
files that can be rebuilt.

Uploads use binary file requests. Archives have limits on extracted size and
filenames, and only local supported raster files are processed. These checks
apply on the server as well as in the UI. Progress is visible, and reopening
an import reuses files already staged successfully. A failed import preserves
the active data.

### Processing and publication

#### Disk layout

`TERRAIN_DIR`, normally `data/terrain`, contains source files, prepared
numerical rasters and published products. The web service and terrain worker
share this directory. Staging and final destinations use the same filesystem.

```text
data/terrain/
    .staging/<job_uuid>/
        ...
    sources/<sha256>.tif
    datasets/<dataset_revision_uuid>/
        manifest.json
        metadata/<metadata_sha256>
    prepared/<preparation_hash>.tif
    regions/<region_map_uuid>/revisions/<terrain_revision_uuid>/
        manifest.json
        hillshade/<layer_key>/<z>/<x>/<y>.png
        print-context.json.gz
```

`sources` contains the accepted GeoTIFF bytes, unchanged and named by their
SHA-256 checksum. Identical files share one source object across datasets
and comprese. A dataset revision records its source checksums, ordering,
provenance and source-selection decisions. Its metadata directory retains
the provider's accompanying files. User filenames are recorded as metadata,
rather than used as storage paths.

`prepared` contains losslessly compressed numerical GeoTIFFs with internal
tiling and overviews. Full-resolution samples are preserved, with the validated
georeferencing and NoData interpretation. The preparation hash includes the
source checksum, those interpretation parameters and the pipeline version,
so a CRS correction cannot reuse an incompatible prepared file. These files
are shared processing caches and can be rebuilt from `sources`.

Each compresa has an immutable map UUID. A published terrain revision under
that UUID contains its hillshade tiles at every available resolution and its
print context, including contours. The manifest records the input fingerprint,
source dataset revisions, processing parameters, bounds, layer descriptors,
native zoom limits, coverage and attribution. A SQLite pointer identifies
the active terrain revision for that compresa.

Source objects, dataset revisions and published terrain revisions are
immutable. Accepted metadata or source-selection edits create a dataset
revision; changed geographic products create a terrain revision.

#### Raster processing

All DTMs pass through the same normalization, hillshade generation,
tile-pyramid creation, publication and serving code. Source CRS and spacing
are data inputs to that pipeline.

Accepted rasters queue the terrain worker for the comprese they intersect.
A DTM update invalidates its hillshade and printed contours independently of
satellite geometry and acquisition state. It does not trigger a Sentinel
image search or backfill.

Raster storage uses internal tiling and overviews. Processing uses bounded
windows with neighboring cells for slope and hillshade calculations, avoiding
artificial seams between source files and processing windows. Physical cell
spacing is computed in a suitable metric grid. Geographic degrees and Web
Mercator display distances do not supply that spacing.

The display products are Web Mercator tile pyramids. Their finest level
preserves the available source resolution; coarser overviews serve zoomed-out
views. The 1 m layers are rendered natively through zoom 20. This magnifies
the available elevation samples without adding measured terrain detail.
Coarser layers use a native maximum derived from source spacing and latitude;
closer views enlarge their finest tiles, up to display zoom 20. Both use the
same parameterized rendering pipeline.
[Leaflet native tile zoom and scaling](https://leafletjs.com/reference-1.9.4.html#gridlayer-maxnativezoom)

Coverage is measured from valid elevation pixels. A tile footprint alone
cannot establish usable coverage. Bosco and the settings modal identify the
source, resolution and whether coverage is complete or partial.

Source changes and edits to published parcels or roads update the required
extent and coverage status. Imported files covering that area are reused;
coverage information identifies additional data needed.

#### Atomic publication

Accepting an import and publishing its geographic products are separate
transactions. The import first makes its validated source objects and dataset
revision durable, then records them and queues the affected comprese in
SQLite. Their displayed products continue to use their active terrain
revisions while processing runs.

Publication is atomic per compresa. Its hillshade layers and print context
share one revision; satellite imagery has an independent revision. A dataset
covering several comprese can be processed for them at different times.

The worker publishes a compresa's terrain products in this order:

1. It captures the published geometry, requested extent, active dataset
   revisions and processing parameters as an input fingerprint.
2. It builds the complete candidate revision in `.staging`, including tiles,
   manifest and print context. All files are closed and validated. Input
   rasters are read and products are computed outside SQLite transactions.
3. It flushes the candidate files and directory entries with `fsync`, renames
   the complete directory to its unique final revision path, and syncs the
   destination parent directory, including newly created ancestor entries.
   Published paths are never overwritten.
4. In a short SQLite write transaction, it rechecks the input fingerprint.
   If it matches, it records the ready revision, advances the compresa's
   active pointer and records when the superseded revision became inactive.
   If it differs, the active pointer stays unchanged and follow-up work is
   queued.

The SQLite commit is the publication point. Renaming a directory alone does
not expose it: the catalog and tile endpoints serve only revisions recorded
as published. File durability precedes the database reference, so a committed
pointer cannot refer to an incomplete candidate.

A crash while building leaves staging files for recovery or cleanup. A crash
after the rename but before the database commit leaves an unreferenced
directory. A crash after commit leaves a complete published revision. Recovery
requeues interrupted jobs and removes abandoned staging and unreferenced
output after a 24-hour grace period, excluding active work.

Clients pin the revision from the catalog in all tile and print-context
requests. Superseded revisions are retained for at least 24 hours after they
become inactive; active revisions are not removed because of their age.
Requests for a purged revision reload the catalog and switch to a complete
published revision. This prevents a map or print from combining products
from different builds.

#### Backup and restore

Backups include SQLite, `sources` and `datasets`. They exclude `.staging`,
`prepared` and generated regional revisions. Source paths, sizes and checksums
are checked against the database during backup and restore.

Source and dataset publication, and source garbage collection, participate
in the shared runtime snapshot lock. Backup holds its exclusive side while
capturing SQLite and referenced source files, preserving one consistent
snapshot. A referenced source object is not garbage-collected.

After restore or mirroring, the worker rebuilds missing prepared rasters and
regional products from the retained sources. A layer is advertised as ready
only when its published files exist and validate.
[Backup protocol](backups.md)

### Hillshade in the map selector

Bosco and Cartografia offer OSM, Topo, Satellite and the ready hillshade layers
for the selected compresa. There is one hillshade choice per available
nominal resolution. Compatible source files form a mosaic at that resolution.

Each hillshade choice has a locally generated relief thumbnail and a clear
resolution badge, for example **10×10** or **1×1**. Its tooltip and accessible
name include the unit and source. When no hillshade is ready, the selector
shows OSM, Topo and Satellite. The expanded selector wraps on small screens
so that every choice and the map tools are reachable.

A hillshade choice is one composite basemap: Topo underneath and the selected
hillshade above it. The shaded area covers the prepared terrain rectangle,
including the 500 m margin, so it supports tracing roads beyond published
parcels. Topo is visible outside that rectangle and through NoData gaps.
Different hillshade resolutions are separate choices; gaps show Topo.

The Topo background enlarges its level-17 tiles when a hillshade view is
zoomed further in. Choosing Topo by itself has a maximum zoom of 17. Changing
the basemap preserves the center and zoom within the selected layer's limits.
Parcel boundaries, roads, drawings and editing controls appear above the
basemap. Hillshade uses one shared contrast palette in both pages,
independent of resolution.

Bosco's characteristic selection is independent of its basemap. Its
**Dati satellitari** group contains NDVI, NDMI and EVI. Hillshade is controlled
through the map selector.

### Shared map integration

`MapCommon` accepts the terrain-layer catalog for the selected compresa and
owns the selector and composite basemap in Bosco and Cartografia. The catalog
describes ready revisions, resolution, source, valid coverage, native maximum
zoom and tile URLs. Shared authenticated endpoints serve the tiles, with the
revision included in each URL.

The existing `mt` URL mechanism restores basemap selection in both pages.
A saved hillshade choice unavailable in the selected compresa falls back to
Topo. Published revisions are retained long enough for clients to finish
requests against one consistent revision.

## Implementation sequence

The following are intended commit boundaries, in dependency order. Each
commit includes the tests for its behavior and updates permanent references
only for functionality it implements. A boundary can be split further if it
grows too large to review; tests stay with the behavior they verify.

1. **Export compresa download areas.** Add the extent table, meter-based
   margin, GeoJSON/Text downloads and refresh-button rename. Reuse published
   map bounds and the existing metric buffer helper. Test empty comprese,
   outlying roads, coordinate order and both export formats.
2. **Store immutable terrain sources and dataset revisions.** Add the source,
   dataset and terrain revision records, separate from satellite revisions.
   Implement checksum storage, durable source acceptance and metadata
   references. Test deduplication, history and failed source publication.
3. **Publish complete terrain revisions atomically.** Add staging, manifest
   validation, durable directory promotion, active-pointer switching and
   recovery. Include revision-aware print-context storage and authenticated
   catalog/tile serving; tests can build small candidate fixtures before the
   raster pipeline exists. Cover stale builds, failures and retirement.
4. **Build hillshade tiles from numerical DTMs.** Implement prepared raster
   caching, bounded processing windows, slope calculation and tile pyramids.
   Test geographic and projected sources, georeferencing, NoData, seams,
   cache invalidation and native zoom selection with synthetic rasters.
5. **Generate INGV terrain through the common worker pipeline.** Retain
   numerical downloads, build and publish tiled products, and distinguish
   terrain invalidation from satellite work. Queue existing comprese for a
   build. Test interrupted jobs and updates that leave Sentinel data alone.
6. **Show hillshade basemaps in Bosco and Cartografia.** Add the shared
   MapCommon catalog and composite selector, thumbnails, resolution labels
   and contrast palette. Remove characteristic 11 and the single-image
   renderer and endpoint. Test both pages, mobile layout, gaps and zoom 20.
7. **Stage and inspect uploaded DTM files.** Add bounded binary uploads and
   worker-side GeoTIFF/ZIP inspection, metadata extraction and resumable
   staging. Test archive paths and size limits, malformed rasters, missing
   CRS, retry behavior and the supplied archive structure.
8. **Review and accept imported terrain datasets.** Add the import tab,
   coverage preview, CRS correction, duplicate reuse and explicit overlap
   choices. Acceptance queues affected comprese through the common pipeline.
   Test permissions, source choices and failures preserving active data.
9. **Generate printed contours from accepted DTMs.** Use the selected source
   data for contours and publish them with the hillshade revision. Reuse
   matching road/water context. Test missing coverage, source changes and
   print requests pinned to a revision during publication.
10. **Back up and restore accepted terrain sources.** Extend backup,
    mirroring and restore to source rasters and dataset metadata under the
    runtime snapshot lock. Rebuild derived products after restore. Test
    concurrent source acceptance, integrity checks and missing products.
11. **Verify the complete terrain workflow.** Add end-to-end coverage for
    import, publication, map selection and printing. Validate the supplied
    MASE data, run the full test target and review all permanent references
    against the implementation. Keep this plan for the user's final review.

Commits have a standalone, human-readable subject and a three- or four-line
description of the problem, resulting behavior and relevant validation. Every
subject and body line is at most 80 characters. Tests begin as failing cases
where practical and pass with their corresponding implementation commit.
The implementation uses Rasterio, NumPy, Pillow and the existing terrain
worker and map infrastructure.

## Integration and migration notes

The starting implementation retains a single hillshade PNG, serves it from a
Bosco-specific endpoint and selects it as characteristic 11. Its renderer
assumes a 10 m EPSG:32632 grid. These are implementation facts to remove,
not interfaces to preserve alongside the new path.

The rollout queues INGV numerical downloads and tile builds for existing
comprese. A PNG does not contain the source elevations needed by the common
pipeline. The single-image renderer and endpoint are removed. Availability
comes from completed terrain revisions.

Existing `q=11` links need no compatibility handling or translation to a
hillshade basemap. Characteristic 11 is removed. The Bosco Caratteristiche
group becomes **Dati satellitari** with NDVI, NDMI and EVI.

`MapCommon` currently has a fixed three-entry basemap table and `mt` token
maps. It needs an optional terrain catalog rather than page-specific copies
of the selector. The shared palette must handle hillshade as one appearance
category, independent of resolution. Other map clients, including offline
Ipso, can keep the standard catalog without fetching authenticated terrain.

Topo currently stops at zoom 17. Within a composite hillshade choice its
background uses a native maximum of 17 and a display maximum of 20. The
standalone Topo choice keeps its existing behavior. The expanded selector
needs wrapping at small viewport widths.

The existing terrain job's revision field refers to satellite imagery. The
terrain publication pointer must be separate, so new DTMs do not trigger a
Sentinel search or backfill. The input fingerprint includes dataset revisions,
geometry/extent and processing parameters.

Print context currently lives at `MAP_CONTEXT_DIR/<map_key>/context.json.gz`.
The live context moves into the complete terrain revision. The context
builder and API can retain their reusable vector-generation and validation
logic, with revision-aware storage and input fingerprints. Existing context
can supply reusable road/water vectors where its geometry and extent match.

## Storage and failure handling

The layout above defines source hashes, immutable dataset metadata,
prepared GeoTIFF caches and per-compresa revision directories. Final moves
stay on the terrain filesystem, not `/tmp`. A complete revision includes the
manifest, every advertised hillshade layer and print context.

File and directory syncing precedes the SQLite active-pointer commit. There
is no cross-filesystem/database transaction: ordering makes crashes leave
either the previous active revision or a complete new one. Unpublished
renamed directories are harmless orphans and are not served.

Upload staging and accepted-source publication are separate from derived
product publication. Large files use bounded binary requests and resumable
staging rather than base64 JSON. The upload implementation needs to respect
the proxy and Django request limits and avoid long web-worker raster work.
Only the terrain worker performs extraction, numerical preparation and tile
generation. Archive paths and expanded sizes are validated.

Backup and mirroring currently cover SQLite, observation media and Ipso inbox
state. Extend both to accepted terrain sources and dataset metadata, including
path/size/hash checks. Derived caches and terrain revisions are regenerated.
Source publication and garbage collection must use the runtime snapshot lock.

## Research and supplied-file notes

The MASE research on 2026-12-03 found a working public WFS tile index and no
documented public 1 m raster-download API. The national WCS catalog offered
20/40/75 m models; the Calabria LiDAR endpoint advertised no WCS coverage.
A small WMS TIFF request yielded a rendered three-band UInt8 image.
The PST manual is dated 2026-11-09. Browser inspection was blocked by the
portal firewall; direct requests for the manual and OGC services succeeded.
This does not prove that no undocumented backend endpoint exists.

A broad Calabria index request reached its 10,000-feature limit. Targeted
requests returned complete indexes for the three local comprese. The user
explicitly approved sending those forest bounds to MASE. API helpers must
detect incomplete responses and avoid treating truncated results as coverage.

The local guide and downloads are under
`data/lidar-download-guide/2026-12-03/`. The supplied directories contain six
ZIPs with all 79 expected DTM tiles: 24 Capistrano, 25 Fabrizia and 30 Serra.
There are no duplicate identifiers. Their footprints cover the exported
500 m rectangles. A full scan found no NoData or non-finite cells.

Every raster has a single Float32 band, 1,000×1,000 pixels, EPSG:4326,
0.00001° spacing and -9999 NoData. Physical spacing is approximately
0.87×1.11 m here. The files have `AREA_OR_POINT=Point`; GDAL's georeferencing
needs to be respected without adding another half-cell shift.

The archives also contain a selected-tile CSV, tile-index Shapefile and
metadata XML. These supply provenance, not additional cartography drawings.
The CSV product label `LIDAR_2014` is not a per-tile acquisition date.
The WFS records contain flight dates in 2011 and, for some tiles, 2014.

The native tile zoom is a per-layer parameter: 20 for the 1 m layers and a
spacing/latitude-derived value for coarser data. There is no separate 10 m
rendering branch. Topo's level-17 tiles are enlarged at closer display zooms.

## Separate follow-up ideas

The longer-term vegetation idea is to subtract a compatible DTM from DSM
First, aggregate canopy-height summaries over measured sample areas, and fit
and evaluate a wood-volume model on separate sets of sample areas. Survey
dates and vertical references need to match that analysis. This work is not
part of the DTM import and hillshade delivery.

A viabilità-specific print combines Abies-maintained roads and trails with
labeled DTM contours. The parcel-print context at the start of this work
contains OSM roads, so those two outputs should not be conflated in the docs.

## Validation and completion

- Begin with failing cases for source validation, coverage and publication.
- Verify a geographic grid and a projected grid produce physically consistent
  slopes and hillshade. Include point-versus-area georeferencing.
- Correct a source CRS or NoData interpretation and verify that an incompatible
  prepared-cache entry is not reused.
- Use a narrow synthetic feature to verify full source detail at close zoom.
- Check adjacent source files and processing windows for seams, including
  NoData at an edge.
- Inject failures during source promotion, revision rename and the SQLite
  commit. Restart recovery must leave a valid active revision and handle
  abandoned files.
- Change geometry or a dataset while a build runs. A stale candidate must not
  replace the active revision.
- Verify a tile/print request pins one complete revision while another is
  published, and that retirement starts at supersession rather than creation.
- Test backup, restore and mirroring while a source is accepted or collected.
- Exercise no hillshade, one resolution and multiple resolutions in both map
  pages, including narrow screens, zoom 20 and URL restoration.
- Run the supplied MASE archives through import, worker publication, tile
  display and printed contours. DTM-only changes must not fetch satellite data.
- Run the full test target and review permanent docs against the final code.

Completing these steps and the permanent documentation does not authorize
removal of this plan. It remains available for review until the user
explicitly approves its deletion; it is not part of the maintained user or
system reference.

## Implementation and verification record, 2026-12-03

The implementation sequence is complete. Separate commits cover extent
exports, immutable source storage, atomic publication, the shared numerical
pipeline, INGV integration, the map selector, staged import and review,
printed contours, backups and recovery. Migrations 0050–0052 introduce the
terrain records and distinguish terrain-only work from Sentinel updates.

Regression coverage includes geographic and projected rasters, point-grid
georeferencing, source priorities, NoData gaps, native zoom limits, CRS cache
invalidation and adjacent 1,000×1,000-pixel source files. The full-size fixture
exposed an internal NoData seam caused by resampling independently aligned
files. Sources now warp directly onto one shared grid, with bounded-window
composition and slope calculation.

Publication tests cover missing tiles, failed commits, stale inputs,
retirement, pinned print requests and regeneration of damaged products.
Import tests cover hostile archive paths, extraction limits, missing CRS,
private access, repeated chunks, uncommitted file tails, nonce replay and
overlap decisions that become stale while acceptance is queued. Backups and
mirrors verify original sources and provider metadata independently of
rebuildable products. The mirror subprocess fixture has its own terrain
directory, including a sentinel checked in the saved previous runtime.

### Supplied archives

Worker-side inspection and acceptance processed all six supplied ZIPs and
their 79 rasters in an isolated database. The source rasters and provider
metadata were retained unchanged. Complete regional builds used the exported
500 m download rectangles, represented by rectangular parcel fixtures.
They generated both 1 m and 10 m choices, native zoom-20 tiles for the 1 m
choice, and print context from the numerical DTM.

All three numerical mosaics had complete valid-cell coverage inside their
requested rectangles, without internal tile seams. Their published layer
coverage was 100%.

| Area | Source tiles | Generated XYZ tiles | Build seconds | Product bytes |
| --- | ---: | ---: | ---: | ---: |
| Capistrano | 24 | 25,614 | 315.01 | 511,423,564 |
| Fabrizia | 25 | 27,045 | 339.71 | 553,982,880 |
| Serra | 30 | 37,866 | 418.91 | 709,483,812 |

These are development verification timings with concurrent test jobs, not
production benchmarks. The numerical and tile builds ran on a temporary local
filesystem after metadata operations on the VM's shared mount proved slow.
The approximately 1.65 GiB total contains derived products for both resolutions.
Generated revisions were retired after verification to bound temporary disk
use. Accepted verification inputs remained available independently.

The coarse verification grids were derived locally from the supplied data
and explicitly labeled as verification sources. They were not INGV downloads.
The INGV request and response contract is exercised with controlled WCS
responses. Automatic approval review rejected live INGV/OSM requests because
the explicit permission covered MASE. Verification therefore disabled all
outbound requests and used an empty Overpass fixture. It does not establish
live provider availability.

The local report and sample images are in
`data/terrain-verification/20261203-08m4ml81/`. `verification-final.json`
records the final processing version, timings, coverage and product sizes;
each area has a preview and a sample native zoom-20 tile. These generated
artifacts are not checked in.

### Automated checks

The full `make test` target runs JavaScript checks and pytest with coverage.
The six opt-in Chromium cases cover field-walk editing, shared boundaries
and DTM import at desktop and portrait widths. The terrain flow exercises
extent download, upload, review, worker publication, both map pages, bounded
catalog requests and recovery from a temporary status-request failure.
An explicit saved center and zoom-20 URL also has to load an actual native
zoom-20 tile. Its regression test caught a premature clamp to Topo's level-17
limit while the optional terrain catalog was loading. The temporary Topo
background now allows the requested close view until the catalog resolves;
an unavailable hillshade restores the standalone Topo limit.
Schema consistency is checked against an isolated database configuration.

Final checks passed:

- `make test`: 2,511 passed, six optional browser cases skipped, 94% Python
  coverage. JavaScript suites are included in this target.
- All six Chromium cases passed when explicitly enabled. The strengthened
  native zoom-20 restoration cases also passed at both viewport widths.
- `make test-js` passed again after the zoom-restoration fix.
- `makemigrations --check --dry-run` reported no model changes against an
  isolated database configuration.
- `git diff --check` passed.
