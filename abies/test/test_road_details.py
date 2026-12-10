"""Road measurements use ellipsoidal distances and published numerical DTMs."""
import math

import numpy as np
import pytest
from geographiclib.geodesic import Geodesic
from rasterio.transform import from_origin
from rasterio.warp import transform

from apps.base.models import MapFeature, RoadType, TerrainDataset
from apps.bosco import terrain_products as products, terrain_storage as storage
from test.test_terrain_publication import candidate
from test.test_terrain_rasters import source

pytestmark = pytest.mark.django_db


@pytest.fixture
def road(regions):
    kind = RoadType.objects.first()
    if kind is None:
        kind = RoadType.objects.create(name='Pista', sort_order=30)
    lon, lat = transform('EPSG:32633', 'EPSG:4326', [650010.5, 650610.5], [4250010.5] * 2)
    return MapFeature.objects.create(name='Strada del bosco', region=regions[0], road_type=kind,
                                    geometry={'type': 'LineString', 'coordinates': list(map(list, zip(lon, lat)))})


def url(road):
    return f'/api/bosco/roads/{road.pk}/detail/'


def publish(road, items):
    for resolution, item in items:
        storage.accept_dataset(f'DTM {resolution}', [item], {'provider': f'Source {resolution}'})
    with storage.staging() as stage:
        manifest = candidate(stage)
        template = manifest['layers'][0]
        layers = []
        resolutions = {max(1, round(item['resolution'])) for item in products.inputs(road.region)['rasters']}
        for resolution in sorted(resolutions):
            key = f'{resolution}m'
            if key != '1m':
                import shutil
                shutil.copytree(stage / 'hillshade' / '1m', stage / 'hillshade' / key, dirs_exist_ok=True)
                shutil.copy(stage / 'thumbnail-1m.png', stage / f'thumbnail-{key}.png')
            layers.append({**template, 'key': key, 'resolution': resolution})
        return products.publish(road.region, stage, products.inputs(road.region), {'layers': layers})


def ramp(resolution=1, *, missing=False):
    # A 10% eastward rise, including valid zero/negative elevations.
    data = np.tile((np.arange(700 // resolution) + .5) * resolution * .1 - 2,
                   (40 // resolution, 1))
    if missing:
        data[:, 200 // resolution:300 // resolution] = -9999
    return source(data, from_origin(650000, 4250040, resolution, resolution), 'EPSG:32633')


def test_reader_gets_road_metadata_without_terrain(client, reader_user, road):
    assert client.get(url(road)).status_code == 302
    client.force_login(reader_user)
    response = client.get(url(road))
    assert response.status_code == 200
    result = response.json()
    assert result['name'] == road.name and result['road_type'] == road.road_type.name
    first, last = road.geometry['coordinates']
    expected = Geodesic.WGS84.Inverse(first[1], first[0], last[1], last[0])['s12']
    assert result['length_m'] == pytest.approx(expected, abs=.01)
    assert result['altitude'] is None and result['profile'] is None
    assert 'no-store' in response['Cache-Control']


def test_coarse_dtm_adds_extrema_but_no_profile(client, reader_user, road):
    publish(road, [(10, ramp(10))])
    client.force_login(reader_user)
    data = client.get(url(road)).json()
    assert data['altitude']['min_m'] == pytest.approx(-.5, abs=1)
    assert data['altitude']['max_m'] == pytest.approx(59.5, abs=1)
    assert data['altitude']['resolution_m'] == 10
    assert data['profile'] is None


@pytest.mark.parametrize('encoding', ['', 'gzip'])
def test_unchanged_profiles_revalidate_without_transferring_a_body(client, reader_user, road, encoding):
    publish(road, [(1, ramp())])
    client.force_login(reader_user)
    first = client.get(url(road), HTTP_ACCEPT_ENCODING=encoding)
    assert first.status_code == 200
    cached = client.get(url(road), HTTP_IF_NONE_MATCH=first['ETag'], HTTP_ACCEPT_ENCODING=encoding)
    assert cached.status_code == 304 and cached.content == b''
    assert cached['ETag'] == first['ETag']
    assert 'no-store' in cached['Cache-Control']
    road.name = 'Nome corretto'
    road.version += 1
    road.save()
    changed = client.get(url(road), HTTP_IF_NONE_MATCH=first['ETag'])
    assert changed.status_code == 200 and changed.json()['name'] == road.name
    assert changed['ETag'] != first['ETag']


def test_fine_profile_has_signed_250m_gradients_and_preserves_direction(client, reader_user, road):
    publish(road, [(10, ramp(10)), (1, ramp())])
    client.force_login(reader_user)
    data = client.get(url(road)).json()
    profile = data['profile']
    assert profile['resolution_m'] == 1
    assert profile['points'][0][0] == 0
    assert profile['points'][-1][0] == pytest.approx(data['length_m'], abs=.01)
    assert len(profile['segments']) == 3
    for segment in profile['segments']:
        assert 0 < segment['end_m'] - segment['start_m'] <= 250.01
        assert segment['gradient_pct'] == pytest.approx(10, abs=.5)
    assert data['altitude']['resolution_m'] == 1
    assert data['altitude']['complete']
    road.geometry['coordinates'].reverse()
    road.version += 1
    road.save()
    publish(road, [])  # Publish the changed geography, retaining its accepted DTMs.
    reversed_profile = client.get(url(road)).json()['profile']
    assert reversed_profile['points'][0][1] == profile['points'][-1][1]
    assert all(segment['gradient_pct'] == pytest.approx(-10, abs=.5)
               for segment in reversed_profile['segments'])


def test_fine_nodata_is_a_gap_not_a_coarse_fallback(client, reader_user, road):
    publish(road, [(10, ramp(10)), (1, ramp(missing=True))])
    client.force_login(reader_user)
    data = client.get(url(road)).json()
    profile = data['profile']
    assert any(z is None for _, z in profile['points'])
    assert profile['segments'][0]['gradient_pct'] is None
    assert profile['segments'][1]['gradient_pct'] is None
    assert profile['segments'][2]['gradient_pct'] == pytest.approx(10, abs=.5)
    assert not data['altitude']['complete']


def test_unpublished_sources_do_not_replace_published_profile(client, reader_user, road):
    storage.accept_dataset('Awaiting worker', [ramp()], {})
    client.force_login(reader_user)
    assert client.get(url(road)).json()['profile'] is None
    publish(road, [(1, ramp())])
    original = client.get(url(road)).json()['profile']
    assert original
    storage.accept_dataset('New heights', [ramp()], {'priority': 99})
    assert client.get(url(road)).json()['profile'] == original


@pytest.mark.parametrize('prepare_new_mosaic', [False, True])
def test_replacing_lidar_recomputes_profile_and_extrema(client, reader_user, road, prepare_new_mosaic):
    from apps.bosco import terrain_rasters as rasters

    publish(road, [(1, ramp())])
    previous = products.inputs(road.region)
    old_mosaic, _ = rasters.mosaic(previous['rasters'], previous['bounds'])
    client.force_login(reader_user)
    original = client.get(url(road))
    before = original.json()
    assert before['profile']['segments'][0]['gradient_pct'] == pytest.approx(10, abs=.5)

    # Replace the same dataset at the same extent, changing both height and slope.
    # The road and its edit version remain unchanged; the old numerical cache stays.
    heights = np.tile(200 - (np.arange(700) + .5) * .2, (40, 1))
    replacement = source(heights, from_origin(650000, 4250040, 1, 1), 'EPSG:32633')
    dataset = TerrainDataset.objects.select_related('current_revision').get(name='DTM 1')
    storage.accept_dataset(dataset.name, [replacement], dataset.current_revision.metadata, dataset=dataset)
    assert client.get(url(road)).json()['profile'] == before['profile'], 'Measurements retain the published source snapshot'
    current = products.inputs(road.region)
    assert current['fingerprint'] != previous['fingerprint']
    assert rasters.mosaic_path(current['rasters'], current['bounds']) != old_mosaic
    if prepare_new_mosaic:
        rasters.mosaic(current['rasters'], current['bounds'])
    publish(road, [])

    updated = client.get(url(road), HTTP_IF_NONE_MATCH=original['ETag'])
    assert updated.status_code == 200 and updated['ETag'] != original['ETag']
    after = updated.json()
    assert old_mosaic.is_file(), 'Correctness does not depend on removing the old cache'
    assert after['length_m'] == before['length_m']
    assert after['altitude']['min_m'] == pytest.approx(77.9, abs=.4)
    assert after['altitude']['max_m'] == pytest.approx(197.9, abs=.4)
    assert after['profile']['points'] != before['profile']['points']
    assert all(segment['gradient_pct'] == pytest.approx(-20, abs=.5)
               for segment in after['profile']['segments'])
    assert MapFeature.objects.get(pk=road.pk).version == road.version
    assert client.get(url(road), HTTP_IF_NONE_MATCH=updated['ETag']).status_code == 304


def test_unpublished_parcels_and_deleted_roads_are_not_readable(client, reader_user, road, parcels):
    client.force_login(reader_user)
    road.published = False
    road.save()
    assert client.get(url(road)).status_code == 404
    parcel = MapFeature.objects.create(parcel=parcels[0], geometry={'type': 'Polygon', 'coordinates': [
        [[16, 38], [16.01, 38], [16.01, 38.01], [16, 38]],
    ]})
    assert client.get(url(parcel)).status_code == 404


def test_sampling_is_bounded_and_handles_duplicate_vertices():
    from apps.bosco.road_details import route_samples
    geometry = {'type': 'LineString', 'coordinates': [[-4, 57], [-4, 57], [-3, 57]]}
    length, distances, positions, edges = route_samples(geometry)
    assert length > 60000
    assert len(distances) <= 12002 and len(edges) <= 1002
    assert all(math.isfinite(n) for point in positions for n in point)
    assert distances[0] == 0 and distances[-1] == length
    assert set(edges) <= set(distances)


def test_degenerate_line_has_zero_length_and_no_profile(client, reader_user, road):
    road.geometry['coordinates'] = [[16, 38], [16, 38]]
    road.save()
    client.force_login(reader_user)
    result = client.get(url(road)).json()
    assert result['length_m'] == 0 and result['profile'] is None


def test_missing_terrain_file_keeps_basic_details(client, reader_user, road):
    item = ramp()
    publish(road, [(1, item)])
    client.force_login(reader_user)
    first = client.get(url(road))
    storage.source_path(item['source']).unlink()
    response = client.get(url(road), HTTP_IF_NONE_MATCH=first['ETag'])
    assert response.status_code == 200
    assert response['ETag'] != first['ETag']
    assert response.json()['length_m'] > 0 and response.json()['altitude'] is None


def test_a_bend_uses_path_length_not_endpoint_distance_or_height():
    from apps.bosco.road_details import route_samples
    points = [[-4.2, 57.4, 900], [-4.19, 57.4, -500], [-4.19, 57.41, 2000]]
    length, distances, positions, _ = route_samples({'type': 'LineString', 'coordinates': points})
    expected = sum(Geodesic.WGS84.Inverse(a[1], a[0], b[1], b[0])['s12'] for a, b in zip(points, points[1:]))
    assert length == pytest.approx(expected, abs=.001)
    assert positions[0] == pytest.approx(points[0][:2])
    assert positions[-1] == pytest.approx(points[-1][:2])
    assert np.all(np.diff(distances) > 0)


def test_numerical_sampling_uses_source_priority_and_cached_mosaic_equally():
    from apps.bosco import terrain_rasters as rasters
    old = source(np.full((30, 30), 100.), from_origin(650000, 4250030, 1, 1), 'EPSG:32633')
    new = source(np.full((30, 30), 200.), from_origin(650000, 4250030, 1, 1), 'EPSG:32633')
    new['metadata'] = {'priority': 10}
    lon, lat = transform('EPSG:32633', 'EPSG:4326', [650015.5, 650100.5], [4250015.5] * 2)
    positions = list(zip(lon, lat))
    values = rasters.sample_elevations([old, new], old['bounds'], positions)
    assert values[0] == 200 and math.isnan(values[1])
    rasters.mosaic([old, new], old['bounds'])
    cached = rasters.sample_elevations([old, new], old['bounds'], positions)
    assert np.allclose(values, cached, equal_nan=True)
