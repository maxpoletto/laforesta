"""Printed contours use the numerical DTM and its published revision."""
import numpy as np
import pytest
from rasterio.transform import from_origin

from apps.bosco import terrain_context
from test.test_terrain_rasters import source

pytestmark = pytest.mark.django_db


@pytest.mark.parametrize('northing', [4250000, 6380000])
def test_contours_keep_elevation_and_clip_to_the_requested_rectangle(northing):
    data = np.tile(np.arange(32) * 5, (32, 1))
    item = source(data, from_origin(650000, northing, 1, 1), 'EPSG:32630')
    features = terrain_context.contours([item], item['bounds'])
    assert features
    assert {feature['properties']['elevation'] for feature in features} >= {20, 40, 60}
    w, s, e, n = item['bounds']
    for feature in features:
        for lon, lat in feature['geometry']['coordinates']:
            assert w - 1e-10 <= lon <= e + 1e-10
            assert s - 1e-10 <= lat <= n + 1e-10


def test_metric_contour_simplification_keeps_its_error_bound():
    from shapely import unary_union
    from shapely.geometry import shape
    from apps.bosco.map_context import contour_features

    row, col = np.indices((32, 32))
    elevation = np.hypot(row - 16, col - 16) * 5
    transform = from_origin(0, 32, 1, 1)
    raw = contour_features(elevation, transform, (0, 0, 32, 32), 20, simplify_tolerance=0)
    reduced = contour_features(elevation, transform, (0, 0, 32, 32), 20, simplify_tolerance=.5)
    assert sum(len(f['geometry']['coordinates']) for f in reduced) < sum(len(f['geometry']['coordinates']) for f in raw)
    assert unary_union([shape(f['geometry']) for f in raw]).hausdorff_distance(
        unary_union([shape(f['geometry']) for f in reduced])) <= .5


def test_print_context_retains_source_attribution_without_license_metadata(parcels, monkeypatch):
    from shapely.geometry import box, mapping
    from apps.base.models import MapFeature

    item = source(np.tile(np.arange(32) * 5, (32, 1)), from_origin(650000, 4250000, 1, 1), 'EPSG:32633')
    item['metadata'] = {'provider': 'MASE', 'reference': 'https://example.test/dtm', 'license': 'obsolete'}
    parcel = parcels[0]
    MapFeature.objects.create(parcel=parcel, geometry=mapping(box(*item['bounds'])))
    monkeypatch.setattr(terrain_context.map_context, 'fetch_osm', lambda *args: {'elements': []})
    context = terrain_context.build(parcel.region, {'bounds': item['bounds']}, {'1m': [item]})
    assert context['build']['dem_source'] == 'MASE'
    assert context['build']['dem_attribution'] == 'MASE · https://example.test/dtm'
