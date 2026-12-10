"""Printable metadata references contours independently of edited geography."""
import gzip
import json
from io import TextIOWrapper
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
from config.constants import TERRAIN_CONTOUR_INTERVAL_M, TERRAIN_CONTOUR_VERSION, TERRAIN_VECTOR_VERSION


def _known_product(kind, key):
    from apps.bosco.terrain_products import context_ready
    if not key:
        return False
    expected = TerrainRevision.objects.filter(**{f'manifest__{kind}': key}).order_by('-created_at').values_list(
        f'manifest__{kind}_sha256', flat=True).first()
    return context_ready(kind, key, expected)


def _write_product(kind, key, payload):
    path = storage.context_product_path(kind, key)
    with storage.staging() as stage:
        candidate = stage / 'context.json.gz'
        with candidate.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as compressed:
            with TextIOWrapper(compressed, encoding='utf-8') as stream:
                json.dump(payload, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        storage.sync_tree(stage)
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate.replace(path)
        storage.sync_parents(path.parent)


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
    vector_version = captured.get('vector_version', TERRAIN_VECTOR_VERSION)
    old_build = previous.get('build', {}) if previous else {}
    vector_key = old_build.get('vector_product')
    reusable = previous and previous.get('bbox') == bounds and old_build.get('vector_version', 1) == vector_version
    if reusable and _known_product('vectors', vector_key):
        timestamp = previous.get('osm_timestamp')
    elif reusable and not vector_key:
        vectors = [item for item in previous['features'] if item['properties']['layer'] in ('roads', 'water')]
        timestamp = previous.get('osm_timestamp')
    else:
        osm = map_context.fetch_osm(bounds, map_context.OVERPASS_URL)
        if not isinstance(osm.get('elements'), list) or osm.get('remark'):
            raise MapContextError('Incomplete OSM data')
        vectors = map_context.osm_features(osm, bounds)
        timestamp = osm.get('osm3s', {}).get('timestamp_osm_base')
        vector_key = None
    if not vector_key:
        vector_payload = {'type': 'FeatureCollection', 'features': vectors, 'bbox': bounds,
                          'osm_timestamp': timestamp, 'version': vector_version}
        vector_key = rasters.cache_key(vector_payload)
        _write_product('vectors', vector_key, vector_payload)
    fingerprint, parcel_bounds = published_region_geometry(region)
    contour_settings = captured.get('contour_settings', {'interval': TERRAIN_CONTOUR_INTERVAL_M,
                                                        'version': TERRAIN_CONTOUR_VERSION})
    interval = contour_settings['interval']
    if groups:
        finest = min(groups.values(), key=lambda items: min(item['resolution'] for item in items))
        contour_key = rasters.cache_key(['contours', rasters.numerical_sources(finest), bounds, contour_settings, rasters.PIPELINE])
        providers = sorted({item.get('metadata', {}).get('provider', '') for item in finest})
        attribution = sorted({' · '.join(filter(None, (item.get('metadata', {}).get('provider'),
                                                        item.get('metadata', {}).get('reference')))) for item in finest})
        dem_source = ', '.join(providers)
    else:
        contour_key = rasters.cache_key(['contours', 'copernicus-glo-30', bounds, contour_settings, rasters.PIPELINE])
        dem_source, attribution = 'copernicus-glo-30', []
    if not _known_product('contours', contour_key):
        if (captured.get('adopt_contours') and previous and previous.get('bbox') == bounds
                and old_build.get('contour_interval_m', 20) == interval
                and old_build.get('contour_version', 1) == contour_settings['version']):
            lines = [feature for feature in previous['features'] if feature['properties']['layer'] == 'contours']
        elif groups:
            lines = contours(finest, bounds, interval=interval, progress=progress)
        else:
            data, transform_ = map_context.elevation_grid(bounds, None)
            lines = map_context.contour_features(data, transform_, bounds, interval)
        _write_product('contours', contour_key, {'type': 'FeatureCollection', 'features': lines})
    return {'type': 'FeatureCollection', 'available': True, 'schema_version': 1,
            'region': region.name, 'region_key': str(region.map_key), 'bbox': bounds, 'parcel_bbox': parcel_bounds,
            'built_at': timezone.now().isoformat(), 'osm_timestamp': timestamp, 'features': [],
            'build': {'geometry_hash': fingerprint, 'buffer_m': 500, 'contour_interval_m': interval,
                      'contour_version': contour_settings['version'],
                      'vector_product': vector_key, 'vector_version': vector_version,
                      'contour_product': contour_key,
                      'dem_source': dem_source, 'dem_attribution': ', '.join(attribution)}}
