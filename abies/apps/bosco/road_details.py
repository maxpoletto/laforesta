"""On-demand road measurements from published geography and local DTMs."""
import hashlib
import logging

import numpy as np
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.utils.cache import get_conditional_response
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET
from django.views.decorators.gzip import gzip_page
from rasterio.errors import RasterioError

from apps.base.models import MapFeature, TerrainLayer, TerrainRefresh
from apps.bosco import terrain_products as products, terrain_rasters as rasters

logger = logging.getLogger(__name__)
SAMPLE_STEP_M = 5
SEGMENT_LENGTH_M = 250
MAX_SAMPLES = 10000
MAX_SEGMENTS = 1000


def route_samples(geometry):
    """Keep source direction; sample distances and section edges on WGS84."""
    from geographiclib.geodesic import Geodesic

    coordinates = geometry['coordinates']
    lines, ends, length = [], [], 0.
    for first, last in zip(coordinates, coordinates[1:]):
        line = Geodesic.WGS84.InverseLine(first[1], first[0], last[1], last[0])
        if line.s13 > 0:
            lines.append(line)
            length += line.s13
            ends.append(length)
    if not lines:
        return 0., np.array([0.]), coordinates[:1], np.array([0.])
    edges = np.append(np.arange(0, length, max(SEGMENT_LENGTH_M, length / MAX_SEGMENTS)), length)
    distances = np.unique(np.concatenate((edges, np.arange(0, length, max(SAMPLE_STEP_M, length / MAX_SAMPLES)))))
    positions = []
    for distance in distances:
        index = min(int(np.searchsorted(ends, distance, side='right')), len(lines) - 1)
        point = lines[index].Position(distance - (ends[index - 1] if index else 0))
        positions.append((point['lon2'], point['lat2']))
    return length, distances, positions, edges


def elevation_details(road, distances, positions, edges):
    published = {}
    layers = list(TerrainLayer.objects.filter(region_id=road.region_id, active=True).select_related('region'))
    if layers:
        published = {product.key: {'rasters': product.manifest['sources'], 'bounds': product.manifest['layer']['bounds']}
                     for product in layers if product.manifest['layer']['coverage'] > 0 and products.layer_ready(product)}
    else:
        job = TerrainRefresh.objects.select_related('terrain_revision').filter(pk=road.region_id).first()
        revision = job.terrain_revision if job else None
        if products.ready(revision, road.region.map_key):
            items = revision.manifest.get('sources')
            if items is None and revision.fingerprint == products.inputs(road.region)['fingerprint']:
                items = products.inputs(road.region)['rasters']
            for descriptor in revision.manifest['layers']:
                published[descriptor['key']] = {'rasters': items or [], 'bounds': revision.manifest['bounds']}
    # Use the finest available resolution for both the range and the profile.
    for resolution in (1, 10):
        captured = published.get(f'{resolution}m')
        if not captured:
            continue
        items = [item for item in captured['rasters'] if max(1, round(item['resolution'])) == resolution]
        if not items:
            continue
        values = rasters.sample_elevations(items, captured['bounds'], positions)
        valid = np.isfinite(values)
        if not valid.any():
            continue
        altitude = {'min_m': round(float(values[valid].min()), 2), 'max_m': round(float(values[valid].max()), 2),
                    'resolution_m': resolution, 'complete': bool(valid.all())}
        if resolution != 1:
            return altitude, None
        segments = []
        for start, end in zip(edges, edges[1:]):
            first, last = np.searchsorted(distances, [start, end])
            gradient = (float(values[last] - values[first]) / (end - start) * 100
                        if valid[first:last + 1].all() else None)
            segments.append({'start_m': round(float(start), 2), 'end_m': round(float(end), 2),
                             'gradient_pct': round(gradient, 2) if gradient is not None else None})
        profile = {'resolution_m': 1, 'points': [[round(float(distance), 2), round(float(value), 2) if ok else None]
                                               for distance, value, ok in zip(distances, values, valid)],
                   'segments': segments}
        return altitude, profile
    return None, None


@login_required
@never_cache
@require_GET
@gzip_page
def detail(request, road_id):
    road = get_object_or_404(MapFeature.objects.select_related('region', 'road_type'), pk=road_id,
                             published=True, road_type__isnull=False)
    length, distances, positions, edges = route_samples(road.geometry)
    altitude = profile = None
    if length:
        try:
            altitude, profile = elevation_details(road, distances, positions, edges)
        except (OSError, RasterioError):
            logger.exception('Road %s: local terrain is unavailable', road.pk)
    response = JsonResponse({'id': road.pk, 'name': road.name, 'road_type': road.road_type.name,
                             'length_m': round(length, 2), 'altitude': altitude, 'profile': profile})
    etag = f'W/"{hashlib.sha256(response.content).hexdigest()}"'
    response['ETag'] = etag
    return get_conditional_response(request, etag=etag, response=response)
