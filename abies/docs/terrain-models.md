# Terrain models

## Accepted terrain storage

`ABIES_TERRAIN_DIR` selects the shared terrain directory, normally
`data/terrain`. Original accepted GeoTIFFs are immutable checksum-addressed
files in `sources/`. Immutable `datasets/<revision UUID>/manifest.json`
files describe their interpretation, source attribution and optional survey
date; SQLite records the corresponding dataset revisions and current references.

Published hillshade for each resolution lives in
`regions/<compresa map UUID>/layers/<product UUID>/`. Its manifest records the
prepared bounds and numerical source snapshot; tiles live in
`hillshade/<resolution>/<z>/<x>/<y>.png`, beside the thumbnail. Printable
metadata lives separately in `regions/<compresa map UUID>/revisions/<UUID>/`,
with `manifest.json` and `print-context.json.gz`. It references reusable
`contours/<numerical fingerprint>.json.gz` and
`vectors/<content fingerprint>.json.gz` files. A new print snapshot does
not copy hillshade tiles, contours or external vector coordinates.

Candidates are built in `.staging` on the same filesystem, validated, flushed
and renamed before a SQLite transaction advances their publication references.
The numerical publication check compares source interpretation and coverage;
the print check also compares editable map versions and presentation metadata.
A stale print candidate cannot replace the current context, even when its
numerical products remain valid. When stored inputs prove numerical
equivalence, complete older installations adopt their tiles using hard links
into separate resolution directories. This duplicates no raster bytes and
lets the older combined directory expire independently.

Superseded terrain products have a ten-minute grace period. The worker checks
cleanup every five minutes, including progress callbacks during a build.
Active layers, current print context and products referenced by retained print
snapshots remain available regardless of age. Unreferenced candidate output
expires after the same grace period. Accepted source rasters are retained.
Satellite imagery has a separate pointer and retains its 24-hour grace period.

Backups and runtime mirrors retain accepted source rasters and dataset
metadata. They omit upload staging and derived caches/products. The worker
rebuilds missing numerical caches, tiles and print context after restore.
Source acceptance and snapshot capture share the runtime filesystem lock.
[Backup verification](backups.md)

ZIP inspection validates the complete archive listing before decompressing
any member. Each archive must contain at least one `.tif` or `.tiff` file;
directory names do not count. Unsafe paths, unsupported entries and declared
size limits are checked before extraction. Raster contents are then checked
for usable elevations and georeferencing.

### Local reset for import testing

`make reset-terrain` stops the local server and worker and resets terrain data.
It removes accepted datasets at every resolution, dataset revisions, source
references, pending imports and published regional terrain data. Terrain
refresh jobs are queued only for terrain processing. Satellite publication
pointers, imagery and acquisition dates remain intact. Forestry records and
map geometry are preserved, as is existing audit history.

`bin/reset-terrain.py` retains a private `.terrain-reset-*` directory beside
the configured `ABIES_TERRAIN_DIR` (normally under `data/`). Its `db.sqlite3`
is a verified SQLite backup taken before the reset; `terrain/` contains the
previous terrain files, including upload staging and generated caches. The
snapshot is retained without automatic expiry. A reset can also clear metadata
whose terrain files have already been removed.

The operation requires `ABIES_INSTANCE=local`. It holds the worker and runtime
snapshot locks, and a file-move or database-commit failure restores the original
database state and terrain directory. The command is invoked explicitly and is
not a dependency of setup or startup. `make run-local` restarts the instance;
the worker downloads INGV 10 m sources again and rebuilds terrain products.
Manually supplied DTMs are imported again through **Dati dei terreni**.

## Numerical raster pipeline

The terrain worker retains numerical INGV downloads as accepted sources and
uses this pipeline for regional terrain products. A matching source window
is reused. Requested coverage includes published parcels and roads plus a
500 m margin; drawings do not enlarge it. Existing prepared coverage is kept
when the requested extent shrinks. Expansion retains the old rectangle and
adds the newly required coverage.
Hillshade preparation does not require Copernicus credentials.

Numerical fingerprints include source checksums, CRS, NoData interpretation,
spacing, source priority and processing settings. Names, feature versions,
attribution and parcel masks do not invalidate hillshade or contours. Known
NoData gaps remain transparent and do not cause repeated rebuilds. Parcel
mask/statistics and print metadata updates have separate dependencies.
Contour interval and processing version have their own dependencies; changing
them regenerates contours and print metadata while retaining hillshade.
External vector processing has a separate version and coverage check. The
settings live beside `TERRAIN_PIPELINE_VERSION` in `config/constants.py`.

`terrain_rasters.py` prepares tiled, losslessly compressed numerical caches
with overviews. Cache identities include the source checksum, CRS, NoData
interpretation and processing version. Source samples and georeferencing
remain intact. The same processing version participates in each regional
input fingerprint, so changed processing regenerates its products.

Mosaics use a local metric grid and process bounded windows with neighboring
cells for slopes. Hillshade uses northwest illumination at 45° altitude.
Adjacent sources are reprojected directly onto one aligned slope grid and
combined in bounded windows according to their accepted priority. Missing
elevations remain transparent. Each Web Mercator tile level is rendered on its
own output grid. One-metre layers have native tiles through zoom 20; this magnifies
the measured samples without adding elevation detail. Coarser layers choose
their finest level from physical source spacing and latitude.

Abies uses the INGV TINITALY terrain model for hillshade in Bosco. The terrain
worker also prepares elevation contours for printable maps. Abies does not
support canopy models.

## INGV terrain data

TINITALY is a 10 m bare-earth digital terrain model assembled from regional
elevation models. Its native CRS is WGS84 / UTM zone 32N (EPSG:32632).
The INGV Web Coverage Service supplies numerical GeoTIFF windows without
credentials.
[INGV dataset and license](https://tinitaly.pi.ingv.it/) ·
[WCS service](https://tinitaly.pi.ingv.it/wcs_service.html)

The terrain worker requests the extent around the published parcels and
roads. It aligns the request to the source grid and includes neighboring
cells for slope calculation. NumPy computes hillshade using physical cell
spacing and northwest illumination. Rasterio projects the result to Web
Mercator, and Pillow encodes the shaded image with transparency for missing
cells.

The worker checks the requested CRS, cell spacing, dimensions and usable
elevation coverage. A failed refresh preserves the published revision and
enters the terrain retry schedule.
[Terrain refresh](satellite-refresh.md#ingv-hillshade)

## Map display

Bosco and Cartografia share the map's basemap selector. Alongside OSM, Topo
and Satellite, it offers one hillshade choice per available resolution.
Locally generated thumbnails carry resolution badges such as **LiDAR 10x10**
or **LiDAR 1x1**. Each thumbnail frames the available shaded cells rather than
the surrounding NoData area, so partial coverage remains visible. Tooltips
identify the unit and source. No ready terrain layers means only the three
ordinary basemaps appear.

Each hillshade choice combines Topo with terrain tiles over the prepared
rectangle, including its 500 m margin. NoData gaps and areas outside that
rectangle show Topo. Resolutions remain separate choices. Topo enlarges its
level-17 tiles at closer zooms, through display zoom 20; standalone Topo stops
at 17. Parcel outlines, roads and drawings remain above both raster layers.

Authenticated catalogs and tile URLs identify an immutable terrain revision.
The `mt` parameter restores a resolution choice, for example `mt=h1m`.
Unavailable choices fall back to Topo. Bosco's **Dati satellitari** group
contains NDVI, NDMI and EVI independently of the basemap.

## Road elevation measurements

Bosco's road modal samples numerical DTMs from the compresa's published
terrain data. Sampling uses the immutable sources recorded in the published
product, independently of later map edits. An accepted source becomes usable for road
measurements after the worker publishes the corresponding terrain data.
When published elevations are missing, the modal still shows basic road
details. Existing published elevations remain usable while replacements build.

Profiles, gradients and elevation extrema are computed on the server for each
read request. Bosco retains the response in its shared in-memory client cache,
shows it immediately on reopening and revalidates by content ETag. An unchanged
response returns 304 without transferring its profile again. Open road modals
retain their result after this initial check. Reopening the modal performs
the next conditional request.

Newly published LiDAR data are used on the next request, even when the road's
geometry and edit version are unchanged. The browser replaces its cached
result if the elevations have changed. Numerical mosaic cache keys include
their source inputs, so an older mosaic cannot supply measurements for
replaced LiDAR data. Profiles are not stored as road metadata or precomputed
JSON files.

Sampling reuses a prepared numerical mosaic when present. Otherwise it reads
bounded samples directly from immutable accepted GeoTIFFs, using their
declared CRS, NoData interpretation and source priority. No web request builds
a mosaic or contacts an external service. Resolutions remain separate: missing
1 m samples are not replaced by 10 m elevations. Horizontal distances follow
the WGS84 ellipsoid; heights retain the DTM's vertical reference.
[Road profile behavior](page-bosco.md#road-details)

## Printed contours

The terrain worker publishes print context independently of hillshade.
Contours use the finest accepted DTM resolution covering the compresa,
respect source priority and leave missing elevations as gaps. Contour labels
retain the source model's elevation zero; horizontal reprojection does not
change its vertical reference. Heights are in meters. Source attribution and
processing parameters travel with the published context.
Contour polylines are simplified in the metric grid with a tolerance of half
a grid cell, capped at 0.5 m, to limit the print payload without discarding
the underlying elevation samples.

The standalone context builder accepts local `--dem` inputs and public
Copernicus GLO-30 windows. Its snapshots can supply reusable road and water
vectors during terrain preparation.
[Print-map context](ui-maps.md#local-vector-context)

## MASE elevation data

MASE distributes DTM GeoTIFFs through its [PST application](https://sim.mase.gov.it/pst/).
The [official distribution page](https://gn.mase.gov.it/portale/distribuzione-dati-pst)
states a 6 GB limit per request. Its [user manual](https://sim.mase.gov.it/documents/d/sim-portale-accesso/Manuale_Utente_PST2)
describes area selection, GeoJSON input, the product cart and ZIP downloads.

The public [WFS service](https://gn.mase.gov.it/portale/wfs) supplies tile
footprints, identifiers, survey dates and contracts. Its LiDAR endpoint is:

```text
http://wms.pcn.minambiente.it/ogc?map=/ms_ogc/wfs/QU_Lidar.map
```

The 1 m tile-index feature type is `EL.QUADRO.UNIONE.LIDAR.0101`.
`GetFeature` with WFS 1.0.0 and `srsName=EPSG:4326` uses longitude-first
coordinates. Large responses can be truncated, so complete tile coverage
requires bounded queries and checks for server limits.

The index contains metadata rather than elevation cells. No public 1 m
raster-download API is documented by these services as checked on 2026-12-03.
The [national WCS catalog](https://gn.mase.gov.it/portale/wcs) lists 20, 40 and
75 m terrain models. The Calabria LiDAR endpoint advertises no WCS coverages;
its WMS TIFF output contains rendered RGB pixels rather than DTM elevations.

Resolution labels describe nominal grid spacing. For example, MASE's
nominal **1×1 m** Calabria files use EPSG:4326 with 0.00001° pixels, measuring
approximately 0.87 m east/west and 1.11 m north/south at those latitudes.
A geographic CRS describes horizontal coordinates. Source metadata supplies
height units, survey dates and a vertical reference when declared.
