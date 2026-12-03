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
