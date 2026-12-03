"""Download rectangles describe published parcels and roads, never drawings."""
import json

import pytest
from shapely.geometry import box, mapping

from apps.base.geodesy import distance_m
from apps.base.models import MapDrawing, MapFeature, RoadType


pytestmark = pytest.mark.django_db
URL = '/api/impostazioni/terrain/areas/'


def test_extent_catalog_and_exports(client, writer_user, parcels, regions):
    client.force_login(writer_user)
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.01, 38.01)))
    road_type = RoadType.objects.first()
    MapFeature.objects.create(region=regions[0], road_type=road_type,
                             geometry={'type': 'LineString', 'coordinates': [[16, 38], [16.03, 38.02]]})
    MapFeature.objects.create(parcel=parcels[2], published=False,
                             geometry=mapping(box(10, 40, 11, 41)))
    MapDrawing.objects.create(region=regions[0], name='Outside', parts=[
        {'type': 'Point', 'coordinates': [10, 40]},
    ])
    result = client.get(URL, {'margin': '0'}).json()['regions']
    assert result[0]['bounds'] == [16, 38, 16.03, 38.02]
    assert result[1]['bounds'] is None
    assert result[2]['bounds'] is None
    padded = client.get(URL).json()['regions'][0]['bounds']
    assert distance_m(38, 16.015, padded[1], 16.015) == pytest.approx(500, abs=.01)
    query = {'margin': '0', 'regions': str(regions[0].pk), 'format': 'geojson'}
    response = client.get(URL, query)
    assert response['Content-Disposition'].endswith('"terrain-areas.geojson"')
    feature = json.loads(response.content)['features'][0]
    assert feature['properties']['name'] == regions[0].name
    assert feature['geometry']['coordinates'][0][0] == [16, 38]
    query['format'] = 'text'
    text = client.get(URL, query).content.decode()
    assert regions[0].name in text and 'WGS84' in text
    assert '16.000000,38.000000,16.030000,38.020000' in text


@pytest.mark.parametrize('query', [
    {'margin': 'nan'}, {'margin': '-1'}, {'margin': '10001'},
    {'regions': 'missing', 'format': 'text'}, {'regions': '999999', 'format': 'geojson'},
    {'format': 'csv'},
])
def test_invalid_exports_return_validation_errors(client, writer_user, query):
    client.force_login(writer_user)
    assert client.get(URL, query).status_code == 400


def test_export_requires_writer_and_nonempty_selected_regions(client, reader_user, writer_user, regions):
    client.force_login(reader_user)
    assert client.get(URL).status_code == 403
    client.force_login(writer_user)
    assert client.get(URL, {'regions': str(regions[0].pk), 'format': 'geojson'}).status_code == 400
