"""Printable metadata references contours independently of edited geography."""
import gzip
import json
import numpy as np
import rasterio
from django.conf import settings
from django.utils import timezone
from rasterio.warp import transform
from rasterio.windows import Window
from shapely.geometry import LineString, box, mapping

from apps.base.models import TerrainRefresh, TerrainRevision
from apps.bosco import map_context, terrain_rasters as rasters, terrain_storage as storage
from apps.bosco.map_context_data import MapContextError, context_path, published_region_geometry, read_context


def contours(items, bounds, interval=20, progress=lambda: None):
    path, spacing = rasters.mosaic(items, bounds)
    result = []
    extent = box(*bounds)
    with rasterio.open(path) as source:
        for row in range(0, source.height, rasters.BLOCK):
            for col in range(0, source.width, rasters.BLOCK):
                core = Window(col, row, min(rasters.BLOCK, source.width - col), min(rasters.BLOCK, source.height - row))
                window = Window(max(0, col - 1), max(0, row - 1),
                                min(source.width, col + core.width + 1) - max(0, col - 1),
                                min(source.height, row + core.height + 1) - max(0, row - 1))
                data = np.ma.masked_invalid(source.read(1, window=window))
                if data.count() < 4 or min(data.shape) < 2:
                    continue
                for feature in map_context.contour_features(data, source.window_transform(window), source.window_bounds(core), interval,
                                                            simplify_tolerance=min(spacing / 2, .5)):
                    points = feature['geometry']['coordinates']
                    lon, lat = transform(source.crs, 'EPSG:4326', [p[0] for p in points], [p[1] for p in points])
                    line = LineString(zip(lon, lat)).intersection(extent)
                    parts = [line] if line.geom_type == 'LineString' else getattr(line, 'geoms', [])
                    for part in parts:
                        if part.geom_type == 'LineString' and not part.is_empty:
                            result.append({'type': 'Feature', 'geometry': mapping(part), 'properties': feature['properties']})
                    if len(result) > 200000:
                        raise MapContextError('Terrain contours exceed the feature limit')
            progress()
    return result


def build(region, captured, groups, progress=lambda: None):
    previous = None
    job = TerrainRefresh.objects.filter(pk=region.pk).first()
    if job and job.terrain_revision_id:
        path = storage.revision_path(region.map_key, job.terrain_revision_id) / 'print-context.json.gz'
    else:
        path = context_path(settings.MAP_CONTEXT_DIR, region.map_key)
    try:
        previous = read_context(path)
    except (OSError, ValueError, MapContextError):
        pass
    bounds = captured.get('prepared_bounds', captured['bounds'])
    if previous:
        from apps.bosco.terrain_products import expanded_bounds
        bounds = expanded_bounds(previous.get('bbox'), bounds)
    if previous and previous.get('bbox') == bounds:
        vectors = [item for item in previous['features'] if item['properties']['layer'] in ('roads', 'water')]
        timestamp = previous.get('osm_timestamp')
    else:
        osm = map_context.fetch_osm(bounds, map_context.OVERPASS_URL)
        if not isinstance(osm.get('elements'), list) or osm.get('remark'):
            raise MapContextError('Incomplete OSM data')
        vectors = map_context.osm_features(osm, bounds)
        timestamp = osm.get('osm3s', {}).get('timestamp_osm_base')
    fingerprint, parcel_bounds = published_region_geometry(region)
    if groups:
        finest = min(groups.values(), key=lambda items: min(item['resolution'] for item in items))
        contour_key = rasters.cache_key(['contours', rasters.numerical_sources(finest), bounds, 20, rasters.PIPELINE])
        providers = sorted({item.get('metadata', {}).get('provider', '') for item in finest})
        attribution = sorted({' · '.join(filter(None, (item.get('metadata', {}).get('provider'),
                                                        item.get('metadata', {}).get('reference')))) for item in finest})
        dem_source = ', '.join(providers)
    else:
        contour_key = rasters.cache_key(['contours', 'copernicus-glo-30', bounds, 20, rasters.PIPELINE])
        dem_source, attribution = 'copernicus-glo-30', []
    contour_path = storage.contour_path(contour_key)
    from apps.bosco.terrain_products import contours_ready
    expected = TerrainRevision.objects.filter(manifest__contours=contour_key).values_list(
        'manifest__contour_sha256', flat=True).first()
    if not contours_ready(contour_key, expected):
        if captured.get('adopt_contours') and previous and previous.get('bbox') == bounds:
            lines = [feature for feature in previous['features'] if feature['properties']['layer'] == 'contours']
        elif groups:
            lines = contours(finest, bounds, progress=progress)
        else:
            data, transform_ = map_context.elevation_grid(bounds, None)
            lines = map_context.contour_features(data, transform_, bounds, 20)
        with storage.staging() as stage:
            with gzip.open(stage / 'contours.json.gz', 'wt') as stream:
                json.dump({'type': 'FeatureCollection', 'features': lines}, stream, allow_nan=False)
            storage.sync_tree(stage)
            contour_path.parent.mkdir(parents=True, exist_ok=True)
            (stage / 'contours.json.gz').replace(contour_path)
            storage.sync_parents(contour_path.parent)
    return {'type': 'FeatureCollection', 'available': True, 'schema_version': 1,
            'region': region.name, 'region_key': str(region.map_key), 'bbox': bounds, 'parcel_bbox': parcel_bounds,
            'built_at': timezone.now().isoformat(), 'osm_timestamp': timestamp, 'features': vectors,
            'build': {'geometry_hash': fingerprint, 'buffer_m': 500, 'contour_interval_m': 20,
                      'contour_product': contour_key,
                      'dem_source': dem_source, 'dem_attribution': ', '.join(attribution)}}
