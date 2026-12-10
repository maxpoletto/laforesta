"""Opt-in Chromium run of the field-to-office workflow against the test DB."""
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest


@pytest.fixture
def road_editor_data(parcels):
    from shapely.geometry import box, mapping
    from apps.base.models import MapDrawing, MapFeature, RoadType

    parcel = parcels[0]
    MapFeature.objects.create(parcel=parcel, geometry=mapping(box(16, 38, 16.01, 38.01)), members={'type': 'Feature'})
    kind = RoadType.objects.create(name='Pista di prova', sort_order=30)
    roads = [MapFeature.objects.create(region=parcel.region, road_type=kind, name=name, members={'type': 'Feature'},
        geometry={'type': 'LineString', 'coordinates': coordinates}) for name, coordinates in [
            ('Prima strada', [[16.001, 38.002], [16.004, 38.003], [16.006, 38.002]]),
            ('Seconda strada', [[16.002, 38.008], [16.006, 38.008]]),
        ]]
    drawing = MapDrawing.objects.create(region=parcel.region, name='Punto di riferimento',
                                        parts=[{'type': 'Point', 'coordinates': [16.009, 38.005]}])
    return parcel, roads, drawing


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_whole_polygon_removal(live_server, client, writer_user, parcels, settings, width):
    from shapely.geometry import box, mapping
    from apps.base.models import HarvestPlan, HarvestPlanItem, MapDrawing, MapFeature

    parcel, neighbor = parcels[:2]
    main = mapping(box(16, 38, 16.004, 38.004).difference(box(16.0015, 38.0015, 16.0025, 38.0025)))
    extra = {'type': 'Polygon', 'coordinates': [[[16.0075, 38], [16.0095, 38], [16.0085, 38.002], [16.0075, 38]]]}
    outline = MapFeature.objects.create(parcel=parcel, members={'type': 'Feature'},
        geometry={'type': 'MultiPolygon', 'coordinates': [main['coordinates'], extra['coordinates']]})
    other = MapFeature.objects.create(parcel=neighbor, members={'type': 'Feature'},
                                      geometry=mapping(box(16.004, 38, 16.006, 38.004)))
    plan = HarvestPlan.objects.create(name='Piano di prova', year_start=2027, year_end=2030)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcel, year_planned=2028)
    drawing_polygon = mapping(box(16.001, 38.006, 16.004, 38.009).difference(box(16.002, 38.007, 16.003, 38.008)))
    point = {'type': 'Point', 'coordinates': [16.009, 38.009]}
    drawing = MapDrawing.objects.create(region=parcel.region, name='Disegno di prova', parts=[drawing_polygon, point])
    before_neighbor = json.loads(json.dumps(other.geometry))
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-polygon-delete.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(parcel.region_id), 'TEST_PARCEL': str(parcel.pk),
                                 'TEST_DRAWING': str(drawing.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=80)
    assert result.returncode == 0, result.stdout + result.stderr
    outline.refresh_from_db()
    other.refresh_from_db()
    drawing.refresh_from_db()
    assert outline.geometry == json.loads(json.dumps(main))
    assert other.geometry == before_neighbor
    assert parcel.map_features.count() == 1
    assert HarvestPlanItem.objects.filter(pk=item.pk, parcel=parcel).exists()
    assert drawing.parts == [point]


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_feature_selection_after_edit_exit(live_server, client, writer_user, road_editor_data, settings, width):
    parcel, roads, drawing = road_editor_data
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-edit-exit.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(parcel.region_id), 'TEST_PARCEL': str(parcel.pk),
                                 'TEST_ROADS': json.dumps([road.pk for road in roads]), 'TEST_DRAWING': str(drawing.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_invalid_road_save_uses_modal(live_server, client, writer_user, road_editor_data, settings, width):
    parcel, roads, drawing = road_editor_data
    road = roads[0]
    coordinates = [[16.001, 38.002], [16.0025, 38.0025], [16.004, 38.003],
                   [16.005, 38.0025], [16.006, 38.002]]
    road.geometry = {'type': 'LineString', 'coordinates': coordinates}
    road.save()
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-road-validation.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(parcel.region_id), 'TEST_ROAD': str(road.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
    road.refresh_from_db()
    assert road.geometry == {'type': 'LineString', 'coordinates': coordinates[-2:]}


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_two_editors_get_fresh_geometry(live_server, client, writer_user, parcels, settings, width):
    from django.test import Client
    from shapely.geometry import box, mapping
    from apps.base.models import MapFeature, RoadType, Role, User

    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], members={'type': 'Feature'},
                              geometry=mapping(box(16, 38, 16.01, 38.01)))
    kind = RoadType.objects.create(name='Pista di prova', sort_order=30)
    MapFeature.objects.create(region=region, road_type=kind, name='Strada', members={'type': 'Feature'},
                              geometry={'type': 'LineString', 'coordinates': [[16.002, 38.003], [16.004, 38.005], [16.007, 38.006]]})
    second_user = User.objects.create_user(username='second-editor', first_name='Secondo', last_name='operatore', role=Role.WRITER)
    second = Client()
    second.force_login(second_user)
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-leases.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(region.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value,
                                 'TEST_SECOND_SESSION': second.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_large_sidebar_lists(live_server, client, writer_user, parcels, settings, width):
    import math
    from shapely.geometry import box, mapping
    from apps.base.models import MapDrawing, MapFeature

    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], members={'type': 'Feature'},
                              geometry=mapping(box(15.999, 37.999, 16.011, 38.006)))
    MapDrawing.objects.bulk_create([
        MapDrawing(region=region, name=f'Traccia {i:02}', parts=[
            ({'type': 'Point', 'coordinates': [16.009, 38.004]} if i == 49 else
             {'type': 'LineString', 'coordinates': [
                 [16 + (i % 10) * .001 + j * .0000002,
                  38 + (i // 10) * .001 + math.sin(j / 50) * .0001] for j in range(2000)]}),
        ]) for i in range(50)
    ])
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-lists.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(region.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())
    assert not MapDrawing.objects.filter(region=region).exists()


@pytest.fixture
def live_server(transactional_db, tmp_path, monkeypatch, request):
    """Run this browser and its assertions on the same private WAL snapshot."""
    from django.db import connections
    from pytest_django.live_server_helper import LiveServer

    original = connections['default']
    original.ensure_connection()
    path = tmp_path / 'browser.sqlite3'
    with closing(sqlite3.connect(path)) as snapshot:
        original.connection.backup(snapshot)
    monkeypatch.setitem(connections.databases, 'default', {**original.settings_dict, 'NAME': str(path)})
    del connections['default']
    try:
        address = request.config.getoption('liveserver') or os.getenv('DJANGO_LIVE_TEST_SERVER_ADDRESS')
        server = LiveServer(address or 'localhost')
        try:
            yield server
        finally:
            server.stop()
    finally:
        connections['default'].close()
        connections['default'] = original


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_field_walk_in_browser(live_server, client, writer_user, settings, tmp_path, width):
    from apps.base.models import (
        Eclass, MapDrawing, MapFeature, MapPointSet, ObservationCategory, RoadType, Species,
    )

    Eclass.objects.get_or_create(name='B')
    Eclass.objects.get_or_create(name='A')
    RoadType.objects.get_or_create(name='Pista di prova', defaults={'sort_order': 30})
    category = ObservationCategory.objects.create(name='Controllo di prova')
    species = Species.objects.create(common_name='Pino di prova')
    settings.IPSO_SECRET = 'cartography-browser-test'
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-walk.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_CATEGORY': str(category.pk), 'TEST_SPECIES': str(species.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout + result.stderr
    road = MapFeature.objects.get(published=True, name='Via nord')
    source = MapPointSet.objects.get()
    original = [[row['lon'], row['lat']] for row in source.records if row['segment']]
    first, gate, second, side = MapDrawing.objects.get(source=source).parts
    assert first['coordinates'] + second['coordinates'] + side['coordinates'] == original
    assert gate['fixes'][0][1] == 'Cancello'
    assert len(road.geometry['coordinates']) == len(first['coordinates']) + len(second['coordinates']) + 1
    assert road.geometry['coordinates'][0] != first['coordinates'][0]
    point = MapDrawing.objects.get(name='Vertici.shp')
    assert point.parts[0]['coordinates'] == pytest.approx([-4.32, 57.48], abs=1e-8)


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_trace_boundary_through_shared_junction(live_server, client, writer_user, settings, width):
    from apps.base.models import Eclass, MapFeature, Parcel, Region

    region = Region.objects.create(name='Costa')
    eclass, _ = Eclass.objects.get_or_create(name='A')
    a, b, c = [16, 38], [15.9994, 38.001], [16, 38.002]
    sw = [15.997, 38]
    s, s1 = [16.0025, 37.999], [16.0008, 37.99965]
    en, es = [16.003, 38.002], [16.003, 38]
    outlines = {
        'Ovest': [a, b, c, [15.997, 38.002], sw, a],
        'Sud': [a, sw, [15.997, 37.999], s, s1, a],
        'Esterno': [es, [16.004, 38], [16.004, 38.002], en, es],
    }
    for name, ring in outlines.items():
        parcel = Parcel.objects.create(name=name, region=region, eclass=eclass)
        MapFeature.objects.create(parcel=parcel, members={'type': 'Feature'},
                                  geometry={'type': 'Polygon', 'coordinates': [ring]})

    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-boundaries.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(region.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    rings = {feature.parcel.name: feature.geometry['coordinates'][0]
             for feature in MapFeature.objects.filter(parcel__region=region).select_related('parcel')}
    moved = rings['Est'][0]
    assert moved != a
    assert rings['Est'] == [moved, b, c, en, es, s, s1, moved]
    assert rings['Ovest'] == [moved, *outlines['Ovest'][1:-1], moved]
    assert rings['Sud'] == [moved, *outlines['Sud'][1:-1], moved]
    assert rings['Esterno'] == outlines['Esterno']


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_ruler_captures_feature_clicks(live_server, client, writer_user, parcels, settings, width):
    from shapely.geometry import box, mapping
    from apps.base.models import MapDrawing, MapFeature, RoadType

    parcel = parcels[0]
    outline = box(16, 38, 16.01, 38.01).difference(box(16.004, 38.004, 16.006, 38.006))
    MapFeature.objects.create(parcel=parcel, geometry=mapping(outline), members={'type': 'Feature'})
    road_type = RoadType.objects.create(name='Road type', sort_order=30)
    MapFeature.objects.create(region=parcel.region, road_type=road_type, name='Road',
                              geometry={'type': 'LineString', 'coordinates': [[16.001, 38.002], [16.003, 38.002]]},
                              members={'type': 'Feature'})
    parts = [
        {'type': 'LineString', 'coordinates': [[16.006, 38.002], [16.008, 38.002]]},
        {'type': 'Point', 'coordinates': [16.002, 38.007], 'fixes': [[2, 'GPS point']]},
        mapping(box(16.006, 38.006, 16.008, 38.008)),
        {'type': 'Point', 'coordinates': [16.009, 38.009]},
    ]
    drawing = MapDrawing.objects.create(region=parcel.region, name='Drawing', parts=parts)
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'cartography-measure.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(parcel.region_id),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
    drawing.refresh_from_db()
    assert json.loads(json.dumps(parts)) == drawing.parts
