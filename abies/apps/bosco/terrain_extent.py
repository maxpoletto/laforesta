"""Download rectangles for published geography, shared by exports and terrain."""
from collections import defaultdict

from shapely.geometry import shape

from apps.base.models import Region
from apps.base.geodesy import planar_polygon
from apps.bosco.map_context_data import MapContextError
from apps.bosco.terrain_queue import map_features


def area_catalog(margin=500):
    from apps.bosco.map_context import buffered_bounds

    if not 0 <= margin <= 10000:
        raise MapContextError('Invalid terrain margin')
    bounds = defaultdict(list)
    for parcel_region, road_region, geometry in map_features().values_list(
            'parcel__region_id', 'region_id', 'geometry'):
        bounds[parcel_region or road_region].append(shape(
            planar_polygon(geometry) if geometry['type'] in ('Polygon', 'MultiPolygon') else geometry).bounds)
    rows = []
    for region in Region.objects.order_by('name'):
        boxes = bounds[region.pk]
        extent = None
        if boxes:
            extent = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes)]
            if margin:
                extent = buffered_bounds(extent, margin)
        rows.append({'id': region.pk, 'name': region.name, 'bounds': extent})
    return rows
