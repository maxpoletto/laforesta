"""Tests for the Abies-served Ipso PWA."""

import gzip
import hashlib
import importlib
import io
import json
import os
import shutil
import sqlite3
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta, timezone as dt_timezone
from decimal import Decimal
from pathlib import Path

import pytest
from django.apps import apps
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, OperationalError, connection, connections
from django.test import Client, RequestFactory, override_settings
from django.urls import reverse

from apps.base.models import (
    HYPSO_FUNC_LN, HarvestPlan, HarvestPlanItem, HarvestPlanItemState,
    HypsoParam, HypsoParamSet, HypsoParamSource, MapDrawing, MapFeature, Observation,
    ObservationCategory, ObservationPhoto, Parcel, Sample, SampleArea,
    RoadType, SampleGrid, Survey, Tree, TreeMark,
    TreeSample, UsedNonce, tree_mass_q,
)
from apps.base.tabacchi import tabacchi_volume_m3
from apps.ipso import staging as ipso_staging
from apps.ipso import upload_pages
from apps.ipso import views as ipso_views
from apps.ipso.models import IpsoPendingIdentifier, IpsoUpload, IpsoUploadPage, IpsoUploadState
from config import strings as S
from config.constants import (
    COLUMNS, DETAIL, DUPLICATE, ERROR, FIELD_ACC_M, FIELD_CATEGORIES,
    FIELD_CATEGORY_IDS, FIELD_CHECKSUM, FIELD_CLIENT_PHOTO_ID, FIELD_CLIENT_RECORD_ID,
    FIELD_COMPLETED_AT, FIELD_CONTENT_TYPE, FIELD_COPPICE, FIELD_CREATED_AT,
    FIELD_CSV_TEXT, FIELD_D_CM, FIELD_DAMAGED, FIELD_DATE, FIELD_DETAIL_URL, FIELD_ERRORS,
    FIELD_HARVEST_PLAN_ITEM_ID, FIELD_H_M, FIELD_ID,
    FIELD_H_MEASURED, FIELD_HEIGHT_PX, FIELD_MAX_BYTES,
    FIELD_HYPSO_PARAM_SET_ID, FIELD_KIND, FIELD_LABEL, FIELD_LAT, FIELD_LON,
    FIELD_MAPPED_TREE_COUNT, FIELD_MODE,
    FIELD_L10_MM, FIELD_MODE_LABEL, FIELD_NAME, FIELD_NONCE, FIELD_NOTE,
    FIELD_NUMBER, FIELD_OPERATOR, FIELD_ORIGINAL_FILENAME, FIELD_PARCEL,
    FIELD_PARCEL_ID, FIELD_PHOTO_COUNT, FIELD_PHOTOS, FIELD_PRESERVED,
    FIELD_PRESSLER_COEFF, FIELD_REASON, FIELD_RECORD_DATE,
    FIELD_REFERENCE_VERSION, FIELD_REGION_ID, FIELD_SAMPLE_AREA_ID,
    FIELD_SCHEMA_VERSION, FIELD_SIZE_BYTES, FIELD_STANDARD, FIELD_TAKEN_AT,
    FIELD_TEXT, FIELD_TREE_PRESERVED_ID, FIELD_WIDTH_PX,
    FIELD_SEQ, FIELD_SESSION_ID, FIELD_SHOOT, FIELD_SORT_ORDER, FIELD_SPECIES,
    FIELD_SPECIES_ID, FIELD_TREE_COUNT, FIELD_TREES, FIELD_YEAR,
    FIELD_SURVEY_ID, FIELD_WARNINGS, FIELD_WARNINGS_CONFIRMED,
    FIELD_WORK_PACKAGE_ID, FIELD_WORK_PACKAGE_LABEL, IMPORTED,
    IPSO_ERROR_CONFLICT, IPSO_ERROR_INVALID_PAYLOAD,
    IPSO_ERROR_RATE_LIMITED, IPSO_ERROR_TOO_LARGE, IPSO_MODE_FREE_SURVEY,
    IPSO_HISTORY_MARK, IPSO_HISTORY_SURVEY,
    IPSO_MODE_MARTELLATE, IPSO_MODE_OBSERVATIONS, IPSO_MODE_SAMPLES,
    IPSO_REF_HISTORY,
    IPSO_REF_OBSERVATION_CATEGORIES, IPSO_REF_UPLOAD, IPSO_TARGET_OBSERVATIONS,
    IPSO_UPLOAD_FILE_PHOTOS_DIR, IPSO_UPLOAD_FILE_READY, MESSAGE,
    PENDING_COUNT, RECORDS, ROWS, ROW_ID, SESSION, STATUS, STATUS_WARNING,
    UPLOAD,
)


from test.image_helpers import image_bytes

JPEG_BYTES = image_bytes((20, 10))


@override_settings(IPSO_SECRET='test-token')
def test_staging_preserves_oriented_wire_dimensions_for_retry_identity(db, parcels, settings, tmp_path):
    from PIL import Image
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.create(name='Orientation')
    exif = Image.Exif()
    exif[274] = 6
    content = image_bytes((40, 20), exif=exif)
    payload = _observation_payload(parcels[0], category, record_overrides={
        FIELD_PHOTOS: [{FIELD_CLIENT_PHOTO_ID: 'oriented', FIELD_WIDTH_PX: 20, FIELD_HEIGHT_PX: 40}],
    })

    def submit():
        return _post_multipart_upload(Client(), payload, {
            'photo:oriented': SimpleUploadedFile('rotated.jpg', content, 'image/jpeg'),
        })

    assert submit().status_code == 200
    upload = IpsoUpload.objects.get()
    staged = json.loads((Path(upload.inbox_path) / 'upload.json').read_text())
    photo = staged[RECORDS][0][FIELD_PHOTOS][0]
    assert (photo[FIELD_WIDTH_PX], photo[FIELD_HEIGHT_PX]) == (20, 40)
    retry = submit()
    assert retry.status_code == 200
    assert retry.json()[DUPLICATE] is True


@pytest.mark.parametrize('limit', ['file', 'pixels', 'count'])
def test_ipso_photo_limits_are_enforced_on_server(db, parcels, settings, tmp_path, limit):
    from test.image_helpers import image_bytes
    settings.IPSO_SECRET = 'test-token'
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.create(name='Photo limits')
    payload = _observation_payload(parcels[0], category, record_overrides={
        FIELD_PHOTOS: [{FIELD_CLIENT_PHOTO_ID: 'photo-1'}],
    })
    content = image_bytes()
    files = {'photo:photo-1': SimpleUploadedFile('photo.jpg', content, 'image/jpeg')}
    if limit == 'file':
        settings.OBSERVATION_PHOTO_MAX_BYTES = len(content) - 1
    elif limit == 'pixels':
        settings.OBSERVATION_PHOTO_MAX_PIXELS = 799
    else:
        settings.OBSERVATION_MAX_PHOTOS = 1
        payload[RECORDS][0][FIELD_PHOTOS].append({FIELD_CLIENT_PHOTO_ID: 'photo-2'})
        files['photo:photo-2'] = SimpleUploadedFile('second.jpg', content, 'image/jpeg')

    response = _post_multipart_upload(Client(), payload, files)

    assert response.status_code == 413, response.content[:200]
    assert response.json()[ERROR] == IPSO_ERROR_TOO_LARGE
    assert not IpsoUpload.objects.exists()


def _body(resp) -> bytes:
    return b''.join(resp.streaming_content)


def _read_gzip_json(resp):
    return json.loads(gzip.decompress(resp.getvalue()))


@pytest.fixture
def admin_client(admin_user):
    client = Client()
    client.force_login(admin_user)
    return client


@pytest.fixture
def writer_client(writer_user):
    client = Client()
    client.force_login(writer_user)
    return client


@pytest.fixture(autouse=True)
def clear_ipso_upload_rate_limit():
    ipso_views._UPLOAD_ATTEMPTS.clear()
    yield
    ipso_views._UPLOAD_ATTEMPTS.clear()


@pytest.fixture
def reader_client(reader_user):
    client = Client()
    client.force_login(reader_user)
    return client


def test_index_is_public_and_uses_relative_assets(db):
    resp = Client().get('/ipso/')

    assert resp.status_code == 200
    body = _body(resp).decode()
    assert '<title>Ipso' in body
    assert 'name="apple-mobile-web-app-title" content="Ipso"' in body
    assert 'href="style.css"' in body
    assert 'href="/static/vendor/leaflet/leaflet.css"' in body
    assert 'href="/static/base/css/map-basemaps.css"' in body
    assert 'id="screen-mode"' in body
    assert 'id="btn-mode-samples" class="btn-secondary btn-big" type="button"' in body
    assert 'id="btn-mode-free-survey"' not in body
    assert 'id="btn-mode-points" class="btn-secondary btn-big" type="button"' in body
    assert 'src="point-recorder.js"' in body
    assert 'id="btn-mode-history" class="btn-secondary btn-big" type="button"' in body
    assert 'id="screen-history"' in body
    assert 'id="btn-mode-pai"' not in body
    assert 'id="screen-map"' in body
    assert 'src="modes.js"' in body
    assert 'src="strings_it.js"' in body
    assert 'src="strings.js"' not in body
    assert 'src="version.js"' in body
    assert 'src="/static/vendor/leaflet/leaflet.js"' in body
    assert 'src="map.js"' in body
    assert 'src="app.js"' in body
    assert 'upload-config.js' not in body


def test_service_worker_served_from_ipso_scope(db):
    resp = Client().get('/ipso/sw.js')

    assert resp.status_code == 200
    assert resp['Content-Type'].startswith('text/javascript')
    body = _body(resp)
    assert b'ipso service worker' in body
    assert b"importScripts('./version.js')" in body
    assert b'const CACHE = CACHE_PREFIX + APP_BUILD' in body
    assert b'IPSO_SHELL.map(' in body
    assert b'url.origin !== self.location.origin' in body
    assert b"new Request(url, { cache: 'no-cache' })" in body
    assert b"req.cache === 'no-store'" in body
    assert b"cacheControl.includes('no-store')" in body
    assert b'n.startsWith(CACHE_PREFIX) && n !== CACHE' in body


def _version_constants(response):
    assert response.status_code == 200
    assert response['Content-Type'].startswith('text/javascript')
    return {name: json.loads(value) for name, value in (
        line.removeprefix('const ').removesuffix(';').split(' = ', 1)
        for line in response.content.decode().splitlines() if line.startswith('const ')
    )}


def test_ipso_version_uses_abies_version_and_precaches_the_public_shell(db, settings):
    settings.ABIES_VERSION = '2.0.0'
    settings.ABIES_INSTANCE = 'dev'
    client = Client()
    response = client.get('/ipso/version.js')
    constants = _version_constants(response)

    assert constants['APP_VERSION'] == '2.0.0'
    assert constants['APP_INSTANCE'] == 'dev'
    assert 'no-cache' in response['Cache-Control']
    shell = set(constants['IPSO_SHELL'])
    assert {'./', './index.html', './version.js', './strings_it.js', './map-layers.js',
            './dendrometry.js', '/static/vendor/chartjs/chart.umd.js',
            '/static/base/css/dendrometry.css', '/static/base/js/dendrometry.js',
            '/static/base/js/charts.js', '/static/base/js/digests.js', '/static/base/js/volume.js',
            '/static/base/js/constants.js',
            './img/layers.webp', '/static/impostazioni/img/hide.webp', '/static/impostazioni/img/show.webp',
            '/static/base/js/map-common.js', '/static/base/js/map-tools.js',
            '/static/base/img/icons/pin.webp', './img/map.webp', './img/palette.png',
            '/static/base/css/map-basemaps.css',
            '/static/base/js/strings.js', '/static/base/js/strings_it.js',
            '/static/base/js/geodesy.js',
            '/static/vendor/geographiclib/geographiclib-geodesic.min.js'} <= shell
    assert {'./sw.js', './strings.js', './upload-config.js', './reference.json',
            './map.geojson', './terreni.geojson', './map-overlays.json'}.isdisjoint(shell)
    assert not ipso_views.finders.find('ipso/pwa/version.js')
    cached = client.get('/ipso/version.js', HTTP_IF_NONE_MATCH=response['ETag'])
    assert cached.status_code == 304
    assert cached['ETag'] == response['ETag']

    settings.ABIES_VERSION = '2.0.1'
    newer = _version_constants(client.get('/ipso/version.js', HTTP_IF_NONE_MATCH=response['ETag']))
    assert newer['APP_VERSION'] == '2.0.1'
    settings.ABIES_INSTANCE = 'prod'
    production = _version_constants(client.get('/ipso/version.js', HTTP_IF_NONE_MATCH=response['ETag']))
    assert production['APP_INSTANCE'] == 'prod'
    assert production['APP_BUILD'] != newer['APP_BUILD']
    assert newer['APP_BUILD'] != constants['APP_BUILD']


@pytest.mark.parametrize('asset', ['ipso/pwa/app.js', 'base/js/geo.js'])
def test_ipso_build_changes_with_shell_bytes_at_the_same_release(db, settings, monkeypatch, tmp_path, asset):
    settings.ABIES_VERSION = '2.0.0'
    filename = tmp_path / asset
    filename.parent.mkdir(parents=True)
    filename.write_text('/* original */')
    if asset.startswith('ipso/'):
        find = ipso_views.finders.find

        def find_asset(path, *args, **kwargs):
            return str(filename) if path == asset else find(path, *args, **kwargs)

        monkeypatch.setattr(ipso_views.finders, 'find', find_asset)
    else:
        settings.DEBUG = False
        settings.STATIC_ROOT = tmp_path

    client = Client()
    before = client.get('/ipso/version.js')
    stat = filename.stat()
    filename.write_text('/* modified */')
    os.utime(filename, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = client.get('/ipso/version.js', HTTP_IF_NONE_MATCH=before['ETag'])

    original = _version_constants(before)
    modified = _version_constants(after)
    assert original['APP_VERSION'] == modified['APP_VERSION'] == '2.0.0'
    assert original['APP_BUILD'] != modified['APP_BUILD']
    assert before['ETag'] != after['ETag']


def test_ipso_registers_service_worker_without_http_cache(db):
    resp = Client().get('/ipso/app.js')

    assert resp.status_code == 200
    assert resp['Content-Type'].startswith('text/javascript')
    body = _body(resp)
    assert b"updateViaCache: 'none'" in body
    assert b'registration.update()' in body


def test_ipso_formats_timestamps_in_local_timezone(db):
    value = datetime(2026, 1, 1, 12, 0, tzinfo=dt_timezone.utc)

    assert ipso_views._format_dt(value) == '2026-01-01 13:00'


@pytest.mark.parametrize(('path', 'needle'), [
    ('/ipso/map.js', b'createOrientationMap'),
    ('/ipso/modes.js', b'IpsoModes'),
    ('/ipso/strings_it.js', b"SPECIES_OTHER: 'Altro'"),
])
def test_referenced_static_helpers_are_served(db, path, needle):
    resp = Client().get(path)

    assert resp.status_code == 200
    assert resp['Content-Type'].startswith('text/javascript')
    assert needle in _body(resp)


@pytest.mark.parametrize('name', ['layers', 'map'])
def test_ipso_map_icons_are_served_as_webp(db, name):
    response = Client().get(f'/ipso/img/{name}.webp')
    assert response.status_code == 200
    assert response['Content-Type'] == 'image/webp'
    assert _body(response)[8:12] == b'WEBP'


def test_ipso_string_catalog_is_explicitly_localized(db):
    catalog = ipso_views._static_path('strings_it.js')
    assert catalog.is_file()
    assert not catalog.with_name('strings.js').exists()
    assert 'strings.js' not in ipso_views.ASSET_FILES
    assert Client().get('/ipso/strings.js').status_code == 404


def test_manifest_is_served(db):
    resp = Client().get('/ipso/manifest.webmanifest')

    assert resp.status_code == 200
    assert resp['Content-Type'] == 'application/manifest+json'
    manifest = json.loads(_body(resp))
    assert manifest['name'] == 'Ipso'
    assert manifest['short_name'] == 'Ipso'


@override_settings(IPSO_SECRET='test-token')
def test_ipso_data_downloads_require_bearer(db):
    client = Client()

    assert client.get('/ipso/reference.json').status_code == 401
    assert client.get('/ipso/terreni.geojson').status_code == 401
    assert client.get(
        '/ipso/reference.json', HTTP_AUTHORIZATION='Bearer wrong',
    ).status_code == 401
    assert client.get(
        '/ipso/terreni.geojson', HTTP_AUTHORIZATION='Bearer wrong',
    ).status_code == 401


@override_settings(IPSO_SECRET='old-shared-secret')
def test_ipso_data_download_accepts_preserved_shared_secret_after_upgrade(db):
    resp = Client().get(
        '/ipso/reference.json', HTTP_AUTHORIZATION='Bearer old-shared-secret',
    )

    assert resp.status_code == 200
    assert resp['Vary'] == 'Authorization'


@override_settings(IPSO_SECRET='test-token')
def test_reference_carries_local_chart_equations_and_diameter_classes(species):
    from apps.base.models import SiteSettings, Species, VolumeEquation

    client = Client()
    def reference():
        response = client.get('/ipso/reference.json', HTTP_AUTHORIZATION='Bearer test-token')
        assert response.status_code == 200
        return response.json()
    before = reference()
    retired = Species.objects.create(common_name='Aarchived', active=False)
    VolumeEquation.objects.create(species=retired, b0=1, b1=Decimal('.025'), b2=Decimal('.3'))
    VolumeEquation.objects.filter(species=species[0]).update(
        proxy_species=retired, b0=None, b1=None, b2=None,
    )
    equations = reference()
    assert equations['reference_version'] != before['reference_version']
    assert 'Aarchived' in equations['species_names']
    assert all(row['id'] != retired.id for row in equations['species'])
    fir = next(row for row in equations['species'] if row['id'] == species[0].id)
    assert fir['volume_coefficients'] == [1, .025, .3]
    config = SiteSettings.load()
    config.diameter_class_mode = 'shifted_up'
    config.save()
    shifted = reference()
    assert shifted['diameter_class_mode'] == 'shifted_up'
    assert shifted['reference_version'] != equations['reference_version']


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('region_flag', ['damaged', 'unhealthy'])
def test_reference_mark_context_requires_explicit_active_plan(db, parcels, eclasses, region_flag):
    plan = HarvestPlan.objects.create(name='Operational', year_start=2026, year_end=2030)
    other_plan = HarvestPlan.objects.create(name='Old', year_start=2020, year_end=2025)
    allowed = [HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=parcels[0], year_planned=2026,
        state=state, damaged=True,
    ) for state in HarvestPlanItemState if state != HarvestPlanItemState.CLOSED]
    region_item = HarvestPlanItem.objects.create(
        harvest_plan=plan, region=parcels[0].region, year_planned=2027,
        **{region_flag: True},
    )
    coppice = Parcel.objects.create(
        region=parcels[0].region, name='C', area_ha=1,
        eclass=next(e for e in eclasses if e.coppice),
        intervention_interval=18, standards_per_ha=75,
    )
    HarvestPlanItem.objects.create(harvest_plan=plan, parcel=coppice, year_planned=2026)
    HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=parcels[0], year_planned=2026,
        state=HarvestPlanItemState.CLOSED,
    )
    HarvestPlanItem.objects.create(harvest_plan=other_plan, parcel=parcels[0], year_planned=2021)

    def reference():
        response = Client().get('/ipso/reference.json', HTTP_AUTHORIZATION='Bearer test-token')
        assert response.status_code == 200
        return response.json()

    before = reference()
    assert before['harvest_plan'] is None
    plan.active = True
    plan.save()
    after = reference()
    assert after['reference_version'] != before['reference_version']
    assert after['harvest_plan']['id'] == plan.id
    assert after['harvest_plan']['name'] == plan.name
    choices = after['harvest_plan']['items']
    assert [row['id'] for row in choices] == [item.id for item in allowed] + [region_item.id]
    assert choices[0]['region_id'] == parcels[0].region_id
    assert choices[0]['region_name'] == parcels[0].region.name
    assert choices[0]['parcel_id'] == parcels[0].id
    assert choices[0]['parcel_name'] == parcels[0].name
    assert choices[0]['damaged'] is True
    assert choices[-1]['parcel_id'] is None
    assert choices[-1]['parcel_name'] == ''
    assert choices[-1]['damaged'] is (region_flag == 'damaged')
    for item in [*allowed, region_item]:
        item.state = HarvestPlanItemState.CLOSED
        item.save()
    closed = reference()
    assert closed['harvest_plan']['items'] == []
    assert closed['reference_version'] != after['reference_version']
    plan.active = False
    plan.save()
    assert reference()['harvest_plan'] is None


@override_settings(IPSO_SECRET='test-token')
def test_reference_mark_number_maxima_are_scoped_and_normalize_operators(db, parcels, species):
    plan = HarvestPlan.objects.create(name='Active', year_start=2026, year_end=2028, active=True)
    other_plan = HarvestPlan.objects.create(name='Other', year_start=2026, year_end=2028)
    first = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[0], year_planned=2026)
    second = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[1], year_planned=2027)
    other = HarvestPlanItem.objects.create(harvest_plan=other_plan, parcel=parcels[0], year_planned=2026)
    changed = None
    for item, operator, number in [(first, 'Mario', 3), (first, ' MARIO ', 20),
            (first, 'Luigi', 200), (first, 'Mario', None), (first, 'Anna', None), (first, '  ', 999),
            (second, 'Mario', 8), (other, 'Mario', 900)]:
        mark = TreeMark.objects.create(harvest_plan_item=item,
            tree=Tree.objects.create(species=species[0]), parcel=item.parcel,
            number=number, operator=operator, date=date(2026, 6, 1), d_cm=30, h_m=Decimal('20'))
        if number == 20:
            changed = mark
    client = Client(HTTP_AUTHORIZATION='Bearer test-token')
    before = client.get('/ipso/reference.json').json()
    items = {item['id']: item for item in before['harvest_plan']['items']}
    assert items[first.id]['operator_max_numbers'] == {'mario': 20, 'luigi': 200}
    assert items[second.id]['operator_max_numbers'] == {'mario': 8}
    assert other.id not in items
    TreeMark.objects.filter(pk=changed.pk).update(number=30)
    after = client.get('/ipso/reference.json').json()
    assert after['reference_version'] != before['reference_version']
    assert after['harvest_plan']['items'][0]['operator_max_numbers']['mario'] == 30


@override_settings(IPSO_SECRET='test-token')
def test_reference_json_comes_from_abies_data(db, regions, parcels, species):
    grid = SampleGrid.objects.create(name='Ipso grid')
    area = SampleArea.objects.create(
        sample_grid=grid, parcel=parcels[0], number='3',
        lat=38.51234, lon=16.12345, r_m=15,
    )
    survey = Survey.objects.create(
        name='Ipso survey', sample_grid=grid, active=True,
    )
    inactive_survey = Survey.objects.create(
        name='Ipso survey 2', sample_grid=grid, active=False,
    )
    unstructured_survey = Survey.objects.create(
        name='Ipso unstructured survey',
    )
    sample = Sample.objects.create(
        sample_area=area, survey=survey, date=date(2024, 9, 16),
    )
    sampled_tree = Tree.objects.create(
        species=species[0], coppice=False,
    )
    TreeSample.objects.create(
        sample=sample, tree=sampled_tree, parcel=parcels[0],
        number=8, d_cm=30, h_m=Decimal('18.00'),
    )
    preserved_tree = Tree.objects.create(
        species=species[0],
        coppice=False, estimated_birth_year=1920,
    )
    preserved = _preserved_sample(
        preserved_tree, parcels[0], number=7, sample_date=date(2024, 9, 15),
        d_cm=42, h_m=Decimal('18.50'), h_measured=True,
        lat=38.45678, lon=16.12345, acc_m=6, operator='Mario', note='nota',
    )
    active = HypsoParamSet.objects.create(source=HypsoParamSource.IMPORTED)
    HypsoParam.objects.create(
        param_set=active, region=regions[0], species=species[0],
        func=HYPSO_FUNC_LN, a=Decimal('7.0000'), b=Decimal('-4.0000'),
        r2=Decimal('0.5000'), n=12,
    )
    ObservationCategory.objects.create(
        name='archiviata', sort_order=40, active=False,
    )

    resp = Client().get(
        '/ipso/reference.json', HTTP_AUTHORIZATION='Bearer test-token',
    )

    assert resp.status_code == 200
    assert resp['Vary'] == 'Authorization'
    assert 'no-store' in resp['Cache-Control']
    data = resp.json()
    assert data['schema_version'] == 1
    assert data['reference_version']
    assert data[IPSO_REF_UPLOAD][FIELD_MAX_BYTES] == 30 * 1024 * 1024
    assert data[IPSO_REF_UPLOAD]['photo_limits']['max_per_observation'] == 20
    assert data[IPSO_REF_UPLOAD]['photo_limits']['max_photo_bytes'] == 12 * 1024 * 1024
    assert data['species'][0]['common'] == 'Abete'
    parcel = next(p for p in data['parcels']
                  if p['compresa'] == 'Capistrano' and p['particella'] == '1')
    assert parcel['region_id'] == regions[0].id
    assert parcel['parcel_id'] == parcels[0].id
    assert parcel[FIELD_COPPICE] is False
    assert data['ipsometrica']['Capistrano']['Abete'] == {
        'a': 7.0, 'b': -4.0, 'hypso_param_set_id': active.id,
    }
    assert data[IPSO_REF_OBSERVATION_CATEGORIES] == [
        {
            FIELD_ID: row.id,
            FIELD_NAME: row.name,
            FIELD_SORT_ORDER: row.sort_order,
        }
        for row in (
            ObservationCategory.objects
            .filter(active=True)
            .order_by('sort_order', 'name', 'id')
        )
    ]
    assert all(
        row[FIELD_NAME] != 'archiviata'
        for row in data[IPSO_REF_OBSERVATION_CATEGORIES]
    )
    assert data['work_packages'] == [
        {
            'id': f'sampling_survey:{survey.id}',
            'kind': 'sampling_survey',
            'label': 'Ipso survey',
            'survey_id': survey.id,
            'sample_grid_id': grid.id,
        },
        {
            'id': f'sampling_survey:{inactive_survey.id}',
            'kind': 'sampling_survey',
            'label': 'Ipso survey 2',
            'survey_id': inactive_survey.id,
            'sample_grid_id': grid.id,
        },
    ]
    assert data['sampling']['surveys'] == [
        {
            'survey_id': survey.id,
            'name': 'Ipso survey',
            'sample_grid_id': grid.id,
            'sample_grid_name': 'Ipso grid',
            'sample_area_max_numbers': {str(area.id): 8},
        },
        {
            'survey_id': inactive_survey.id,
            'name': 'Ipso survey 2',
            'sample_grid_id': grid.id,
            'sample_grid_name': 'Ipso grid',
            'sample_area_max_numbers': {},
        },
    ]
    assert all(
        s['survey_id'] != unstructured_survey.id
        for s in data['sampling']['surveys']
    )
    assert all(
        wp['survey_id'] != unstructured_survey.id
        for wp in data['work_packages']
        if wp['kind'] == 'sampling_survey'
    )
    assert data['sampling']['sample_areas'] == [{
        FIELD_SAMPLE_AREA_ID: area.id,
        'sample_grid_id': grid.id,
        'region_id': parcels[0].region_id,
        'parcel_id': parcels[0].id,
        'compresa': 'Capistrano',
        'particella': '1',
        FIELD_NUMBER: '3',
        'lat': 38.51234,
        'lon': 16.12345,
        'r_m': 15,
        FIELD_COPPICE: False,
    }]
    assert data['pai']['preserved_trees'] == [{
        FIELD_TREE_PRESERVED_ID: preserved.id,
        'tree_id': preserved_tree.id,
        'region_id': parcels[0].region_id,
        'parcel_id': parcels[0].id,
        'compresa': 'Capistrano',
        'particella': '1',
        FIELD_SPECIES_ID: species[0].id,
        FIELD_NUMBER: 7,
        'estimated_birth_year': 1920,
        'date': '2024-09-15',
        'd_cm': 42,
        'h_m': '18.50',
        'h_measured': True,
        'lat': 38.45678,
        'lon': 16.12345,
        'acc_m': 6,
        'operator': 'Mario',
        'note': 'nota',
        'coppice': False,
    }]


@override_settings(IPSO_SECRET='test-token')
def test_reference_history_is_lightweight_sorted_and_marks_win_year_ties(
        db, parcels, species):
    plan = HarvestPlan.objects.create(
        name='Piano storico', year_start=2024, year_end=2026,
    )
    recent_item = HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=parcels[0], year_planned=2026,
    )
    older_item = HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=parcels[1], year_planned=2025,
    )
    region_item = HarvestPlanItem.objects.create(
        harvest_plan=plan, region=parcels[0].region, year_planned=2024,
    )
    for item, parcel, number in (
        (recent_item, parcels[0], 1),
        (recent_item, parcels[0], 2),
        (older_item, parcels[1], 1),
        (region_item, parcels[0], 1),
    ):
        tree = Tree.objects.create(species=species[0])
        TreeMark.objects.create(
            harvest_plan_item=item, tree=tree, parcel=parcel, number=number,
            date=date(item.year_planned, 6, 1), d_cm=30,
            h_m=Decimal('18.00'), operator='Mario',
        )

    grid = SampleGrid.objects.create(name='Griglia storico')
    area = SampleArea.objects.create(
        sample_grid=grid, parcel=parcels[0], number='1', lat=38.5, lon=16.1,
    )
    survey = Survey.objects.create(name='Inventario 2026', sample_grid=grid)
    sample = Sample.objects.create(
        sample_area=area, survey=survey, date=date(2026, 5, 20),
    )
    TreeSample.objects.create(
        sample=sample, tree=Tree.objects.create(species=species[1]),
        parcel=parcels[0], number=1, d_cm=24, h_m=Decimal('15.00'),
    )
    Survey.objects.create(name='Rilevamento vuoto')

    data = Client().get(
        '/ipso/reference.json', HTTP_AUTHORIZATION='Bearer test-token',
    ).json()

    rows = data[IPSO_REF_HISTORY]
    assert [(row[FIELD_KIND], row[FIELD_YEAR]) for row in rows] == [
        (IPSO_HISTORY_MARK, 2026),
        (IPSO_HISTORY_SURVEY, 2026),
        (IPSO_HISTORY_MARK, 2025),
        (IPSO_HISTORY_MARK, 2024),
    ]
    assert rows[0] == {
        FIELD_KIND: IPSO_HISTORY_MARK,
        FIELD_ID: recent_item.id,
        FIELD_YEAR: 2026,
        FIELD_TREE_COUNT: 2,
        FIELD_LABEL: 'Martellata: Capistrano/1 2026 (2 alberi)',
        FIELD_DETAIL_URL: f'/api/ipso/history/mark/{recent_item.id}/',
    }
    assert rows[1][FIELD_LABEL] == 'Rilevamento: Inventario 2026 (1 albero)'
    assert rows[3][FIELD_LABEL] == (
        'Martellata: Capistrano 2024 (1 albero)'
    )
    assert all(FIELD_TREES not in row for row in rows)


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('region_wide', [False, True])
@pytest.mark.parametrize(('flags', 'suffix'), [
    ({}, ''),
    ({'damaged': True}, ' (catastrofate)'),
    ({'unhealthy': True}, ' (fitosanitario)'),
    ({'psr': True}, ' (psr)'),
    ({'damaged': True, 'unhealthy': True}, ' (catastrofate, fitosanitario)'),
    ({'damaged': True, 'psr': True}, ' (catastrofate, psr)'),
    ({'unhealthy': True, 'psr': True}, ' (fitosanitario, psr)'),
    ({'damaged': True, 'unhealthy': True, 'psr': True},
     ' (catastrofate, fitosanitario, psr)'),
])
def test_history_mark_labels_show_scope_and_flags_without_plan_name(
        db, parcels, species, region_wide, flags, suffix):
    plan = HarvestPlan.objects.create(
        name='Piano da omettere', year_start=2026, year_end=2026,
    )
    item = HarvestPlanItem.objects.create(
        harvest_plan=plan, year_planned=2026, **flags,
        **({'region': parcels[0].region} if region_wide else {'parcel': parcels[0]}),
    )
    TreeMark.objects.create(
        harvest_plan_item=item, tree=Tree.objects.create(species=species[0]),
        parcel=parcels[0], number=1, date=date(2026, 6, 1),
        d_cm=30, h_m=Decimal('18'), operator='Mario',
    )
    client = Client(HTTP_AUTHORIZATION='Bearer test-token')
    reference = client.get('/ipso/reference.json').json()
    row = reference[IPSO_REF_HISTORY][0]
    scope = 'Capistrano' if region_wide else 'Capistrano/1'
    expected = f'Martellata: {scope}{suffix} 2026 (1 albero)'
    assert row[FIELD_LABEL] == expected
    detail = client.get(row[FIELD_DETAIL_URL]).json()
    assert detail[FIELD_LABEL] == expected


@override_settings(IPSO_SECRET='test-token')
def test_history_detail_requires_bearer_and_returns_tree_fields(
        db, parcels, species):
    plan = HarvestPlan.objects.create(
        name='Piano mappa', year_start=2026, year_end=2026,
    )
    item = HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=parcels[0], year_planned=2026,
    )
    mapped_tree = Tree.objects.create(species=species[0])
    TreeMark.objects.create(
        harvest_plan_item=item, tree=mapped_tree, parcel=parcels[0], number=1,
        date=date(2026, 6, 1), d_cm=31, h_m=Decimal('18.25'),
        lat=38.51, lon=16.12, operator='Mario', volume_m3=Decimal('1.2345'),
    )
    TreeMark.objects.create(
        harvest_plan_item=item, tree=Tree.objects.create(species=species[1]),
        parcel=parcels[0], number=2, date=date(2026, 6, 1), d_cm=22,
        h_m=Decimal('14.00'), operator='Mario', volume_m3=Decimal('0'),
    )
    url = reverse('ipso-history-detail', args=[IPSO_HISTORY_MARK, item.id])

    assert Client().get(url).status_code == 401
    response = Client().get(url, HTTP_AUTHORIZATION='Bearer test-token')

    assert response.status_code == 200
    assert 'Authorization' in response['Vary']
    assert 'no-store' in response['Cache-Control']
    data = response.json()
    assert data[FIELD_TREE_COUNT] == 2
    assert data[FIELD_MAPPED_TREE_COUNT] == 1
    assert data[FIELD_TREES][0] == {
        FIELD_NUMBER: 1, FIELD_PARCEL: 'Capistrano/1', 'volume_m3': 1.2345, 'group': '',
        FIELD_SPECIES_ID: species[0].id,
        FIELD_SPECIES: 'Abete',
        FIELD_D_CM: 31,
        FIELD_H_M: '18.25',
        FIELD_LAT: 38.51,
        FIELD_LON: 16.12,
    }
    assert data[FIELD_TREES][1]['volume_m3'] == 0
    assert data['diameter_class_mode'] == 'centered'
    from apps.base.models import SiteSettings, VolumeEquation
    VolumeEquation.objects.filter(species=species[0]).update(b0=9999, b1=1, b2=None)
    config = SiteSettings.load()
    config.diameter_class_mode = 'shifted_up'
    config.save()
    changed = Client().get(url, HTTP_AUTHORIZATION='Bearer test-token').json()
    assert changed[FIELD_TREES][0]['volume_m3'] == 1.2345, 'history must not reevaluate stored volumes'
    assert changed['diameter_class_mode'] == 'shifted_up'


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('stored_volume', [None, Decimal('3.4567')])
def test_history_survey_detail_returns_all_survey_measurements(
        db, parcels, species, stored_volume):
    survey, area = _sample_survey(parcels[0], name='Rilievo storico')
    sample = Sample.objects.create(
        survey=survey, sample_area=area, date=date(2024, 9, 16),
    )
    TreeSample.objects.create(
        sample=sample, tree=Tree.objects.create(species=species[0]),
        parcel=parcels[0], number=1, d_cm=28, h_m=Decimal('17.50'),
        lat=38.52, lon=16.13, volume_m3=stored_volume,
    )
    url = reverse('ipso-history-detail', args=[IPSO_HISTORY_SURVEY, survey.id])

    data = Client().get(
        url, HTTP_AUTHORIZATION='Bearer test-token',
    ).json()

    assert data[FIELD_YEAR] == 2024
    assert data[FIELD_LABEL] == 'Rilevamento: Rilievo storico (1 albero)'
    assert data[FIELD_MAPPED_TREE_COUNT] == 1
    assert data[FIELD_TREES][0][FIELD_SPECIES] == 'Abete'
    assert data[FIELD_TREES][0]['volume_m3'] == (float(stored_volume) if stored_volume is not None else None)
    assert data[FIELD_TREES][0][FIELD_PARCEL] == 'Capistrano/1'


@override_settings(IPSO_SECRET='test-token')
def test_terreni_geojson_has_empty_fallback(db):
    resp = Client().get(
        '/ipso/terreni.geojson', HTTP_AUTHORIZATION='Bearer test-token',
    )

    assert resp.status_code == 200
    assert 'Authorization' in resp['Vary']
    assert 'no-store' in resp['Cache-Control']
    assert resp['Content-Type'] == 'application/geo+json'
    assert resp.json() == {'type': 'FeatureCollection', 'features': []}


@override_settings(IPSO_SECRET='test-token')
def test_map_overlays_share_display_geometry_with_provisioned_devices(regions):
    region = regions[0]
    road_type = RoadType.objects.create(name='Strada di prova', sort_order=15)
    line = {'type': 'LineString', 'coordinates': [[16, 38], [16.1, 38.1]]}
    road = MapFeature.objects.create(region=region, road_type=road_type, geometry=line)
    MapFeature.objects.create(region=region, road_type=road_type, geometry=line, published=False)
    drawing = MapDrawing.objects.create(region=region, name='Traccia', parts=[
        line, {'type': 'Point', 'coordinates': [16, 38], 'fixes': [[3, 'Private note']]},
    ])
    client = Client()
    url = '/ipso/map-overlays.json'
    assert client.get(url).status_code == 401
    auth = {'HTTP_AUTHORIZATION': 'Bearer test-token'}
    response = client.get(url, **auth)
    assert response.status_code == 200
    assert 'no-store' in response['Cache-Control']
    assert 'Authorization' in response['Vary']
    roads, = response.json()['roads']['features']
    assert roads['id'] == road.id
    assert roads['properties']['road_type_id'] == road_type.id
    draft, = response.json()['drawings']['features']
    assert draft == {
        'id': drawing.id, 'type': 'Feature',
        'properties': {'name': drawing.name, 'region_id': region.id},
        'geometry': {'type': 'GeometryCollection', 'geometries': [
            line, {'type': 'Point', 'coordinates': [16, 38]},
        ]},
    }
    assert client.get(url, HTTP_IF_NONE_MATCH=response['ETag'], **auth).status_code == 304
    drawing.delete()
    updated = client.get(url, HTTP_IF_NONE_MATCH=response['ETag'], **auth)
    assert updated.status_code == 200
    assert updated.json()['drawings']['features'] == []


def _upload_payload(
        parcels, species, *, mode=IPSO_MODE_MARTELLATE,
        session_id='11111111-1111-4111-8111-111111111111',
        session_overrides=None, record_overrides=None):
    parcel = parcels[0]
    sp = species[0]
    session = {
        FIELD_SESSION_ID: session_id,
        FIELD_MODE: mode,
        FIELD_SCHEMA_VERSION: 1,
        'reference_version': '',
        'work_package_id': '',
        FIELD_OPERATOR: 'Mario Rossi',
        'created_at': '2026-06-17T08:00:00Z',
        'completed_at': '2026-06-17T09:00:00Z',
        FIELD_DAMAGED: False,
        FIELD_REGION_ID: parcel.region_id,
    }
    record = {
        FIELD_CLIENT_RECORD_ID: '1',
        FIELD_DATE: '2026-06-17',
        FIELD_REGION_ID: parcel.region_id,
        FIELD_PARCEL_ID: parcel.id,
        FIELD_SPECIES_ID: sp.id,
        FIELD_NUMBER: 1,
        FIELD_D_CM: 42,
        FIELD_H_M: '22',
        FIELD_H_MEASURED: False,
        FIELD_HYPSO_PARAM_SET_ID: None,
        FIELD_LAT: 38.51234,
        FIELD_LON: 16.12345,
        FIELD_ACC_M: 5,
    }
    if session_overrides:
        session.update(session_overrides)
    if record_overrides:
        record.update(record_overrides)
    return {SESSION: session, RECORDS: [record], FIELD_CSV_TEXT: 'csv backup'}


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('species_index', [3, 4, 5])
def test_upload_keeps_legacy_other_and_accepts_new_catch_alls(
        db, parcels, species, settings, tmp_path, species_index):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species, record_overrides={
        FIELD_SPECIES_ID: species[species_index].id,
    })
    response = _post_upload(Client(), payload)
    assert response.status_code == 200, response.content
    assert IpsoUpload.objects.count() == 1


def _legacy_ipso_1_1_4_payload(
        parcels, species, *, mode=IPSO_MODE_MARTELLATE,
        session_id='44444444-1444-4444-8444-444444444401',
        work_package_id='', sample_area_id=None, number=1,
        record_overrides=None,
):
    """Payload shape emitted by abies-1.1.4 Ipso buildUploadPayload()."""
    parcel = parcels[0]
    sp = species[0]
    session = {
        FIELD_SESSION_ID: session_id,
        FIELD_MODE: mode,
        FIELD_SCHEMA_VERSION: 1,
        FIELD_REFERENCE_VERSION: 'abies-1.1.4-reference',
        FIELD_WORK_PACKAGE_ID: work_package_id,
        FIELD_OPERATOR: 'Mario Rossi',
        FIELD_CREATED_AT: '2026-06-17T08:00:00Z',
        FIELD_COMPLETED_AT: '2026-06-17T09:00:00Z',
        FIELD_DAMAGED: False,
        FIELD_REGION_ID: parcel.region_id,
    }
    record = {
        FIELD_CLIENT_RECORD_ID: '1',
        FIELD_DATE: '2026-06-17',
        FIELD_REGION_ID: parcel.region_id,
        FIELD_PARCEL_ID: parcel.id,
        FIELD_SPECIES_ID: sp.id,
        FIELD_NUMBER: number,
        FIELD_D_CM: 42,
        FIELD_H_M: '22',
        FIELD_H_MEASURED: False,
        FIELD_HYPSO_PARAM_SET_ID: None,
        FIELD_LAT: 38.51234,
        FIELD_LON: 16.12345,
        FIELD_ACC_M: 5,
    }
    if mode == IPSO_MODE_SAMPLES:
        record.update({
            FIELD_SAMPLE_AREA_ID: sample_area_id,
            FIELD_COPPICE: False,
            FIELD_SHOOT: 0,
            FIELD_STANDARD: False,
            FIELD_L10_MM: 0,
            FIELD_PRESSLER_COEFF: '2',
            FIELD_PRESERVED: False,
            # abies-1.1.4 did not include per-record operator/note for samples.
        })
    # Martellate records deliberately carry no per-record operator in the
    # 1.1.4 client; the session operator is the fallback.
    if record_overrides:
        record.update(record_overrides)
    return {
        SESSION: session, RECORDS: [record],
        FIELD_CSV_TEXT: 'csv backup 1.1.4',
    }



def _observation_payload(
        parcel, category, *, session_id='77777777-7777-4777-8777-777777777777',
        record_overrides=None,
):
    session = {
        FIELD_SESSION_ID: session_id,
        FIELD_MODE: IPSO_MODE_OBSERVATIONS,
        FIELD_SCHEMA_VERSION: 1,
        FIELD_REFERENCE_VERSION: '',
        FIELD_WORK_PACKAGE_ID: '',
        FIELD_OPERATOR: 'Mario Rossi',
        FIELD_CREATED_AT: '2026-06-17T08:00:00Z',
        FIELD_COMPLETED_AT: '2026-06-17T09:00:00Z',
        FIELD_DAMAGED: False,
        FIELD_REGION_ID: parcel.region_id,
    }
    record = {
        FIELD_CLIENT_RECORD_ID: 'obs-1',
        FIELD_DATE: '2026-06-17',
        FIELD_REGION_ID: parcel.region_id,
        FIELD_TEXT: 'sentiero danneggiato',
        FIELD_CATEGORY_IDS: [category.id],
        FIELD_LAT: 38.51234,
        FIELD_LON: 16.12345,
        FIELD_ACC_M: 5,
        FIELD_PHOTOS: [],
    }
    if record_overrides:
        record.update(record_overrides)
    return {SESSION: session, RECORDS: [record], FIELD_CSV_TEXT: 'csv backup'}


def _post_multipart_upload(client, payload, files, token='test-token', route='ipso-upload-session'):
    session = payload.get(SESSION, {}) if isinstance(payload, dict) else {}
    session_id = session.get(FIELD_SESSION_ID, '') if isinstance(session, dict) else ''
    data = {'payload': json.dumps(payload)}
    data.update(files)
    return client.post(
        reverse(route),
        data=data,
        HTTP_AUTHORIZATION=f'Bearer {token}',
        HTTP_X_IPSO_SESSION_ID=session_id,
    )

def _preserved_sample(
        tree, parcel, *, number=7, sample_date=date(2024, 9, 15),
        d_cm=42, h_m=Decimal('18.50'), h_measured=True, lat=38.45678,
        lon=16.12345, acc_m=6, operator='Mario', note='nota',
):
    survey = Survey.objects.create(name=f'Ipso PAI survey {tree.id}-{number}')
    sample = Sample.objects.create(
        sample_area=None, survey=survey, date=sample_date,
    )
    return TreeSample.objects.create(
        sample=sample, tree=tree, parcel=parcel, number=number,
        preserved_number=number, d_cm=d_cm, h_m=h_m,
        h_measured=h_measured, lat=lat, lon=lon, acc_m=acc_m,
        operator=operator, note=note,
    )


def _sample_survey(parcel, *, name='Ipso survey'):
    grid = SampleGrid.objects.create(name=f'{name} grid')
    area = SampleArea.objects.create(
        sample_grid=grid, parcel=parcel, number='3',
        lat=38.51234, lon=16.12345, r_m=15,
    )
    survey = Survey.objects.create(name=name, sample_grid=grid, active=True)
    return survey, area


def _harvest_item(parcels):
    plan = HarvestPlan.objects.create(
        name='Piano Ipso', year_start=2026, year_end=2026,
    )
    return HarvestPlanItem.objects.create(
        harvest_plan=plan,
        parcel=parcels[0],
        year_planned=2026,
        state=HarvestPlanItemState.PLANNED,
    )


def _post_upload(client, payload, token='test-token'):
    session = payload.get(SESSION, {}) if isinstance(payload, dict) else {}
    session_id = session.get(FIELD_SESSION_ID, '') if isinstance(session, dict) else ''
    return client.post(
        reverse('ipso-upload-session'),
        data=json.dumps(payload),
        content_type='application/json',
        HTTP_AUTHORIZATION=f'Bearer {token}',
        HTTP_X_IPSO_SESSION_ID=session_id,
    )


def _stage_upload_direct(settings, tmp_path, payload, csv_text='csv backup'):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    checksum = ipso_staging.payload_checksum(payload)
    inbox_path = ipso_staging.upload_inbox_path(payload[SESSION][FIELD_SESSION_ID])
    ipso_staging.write_upload_files(inbox_path, payload, checksum, csv_text)
    return IpsoUpload.objects.create(
        **ipso_staging.upload_model_fields(payload, checksum, inbox_path),
    )


def _assert_nonce_saved(user, nonce):
    used = UsedNonce.objects.get(user=user, nonce=nonce)
    assert used.response_json


@override_settings(IPSO_SECRET='configured-token')
def test_upload_rejects_bad_token(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    resp = _post_upload(Client(), _upload_payload(parcels, species), token='wrong')

    assert resp.status_code == 401
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='')
def test_upload_rejects_when_token_unconfigured(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'

    resp = _post_upload(Client(), _upload_payload(parcels, species))

    assert resp.status_code == 401
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_stages_json_and_metadata(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species,
        record_overrides={'lat': 38.512345, 'lon': 16.123455},
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body['ok'] is True
    assert body[DUPLICATE] is False
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.mode == IPSO_MODE_MARTELLATE
    assert upload.record_count == 1
    assert upload.record_date == '2026-06-17'
    assert Path(upload.inbox_path).is_dir()
    staged = json.loads((Path(upload.inbox_path) / 'upload.json').read_text())
    assert staged[RECORDS][0][FIELD_HYPSO_PARAM_SET_ID] is None
    assert staged[RECORDS][0][FIELD_LAT] == 38.51235
    assert staged[RECORDS][0][FIELD_LON] == 16.12346
    assert (Path(upload.inbox_path) / 'upload.sha256').is_file()
    assert (Path(upload.inbox_path) / IPSO_UPLOAD_FILE_READY).is_file()
    assert (Path(upload.inbox_path) / 'export.csv').read_text() == 'csv backup'


@override_settings(IPSO_SECRET='test-token')
def test_upload_stages_sample_mode(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    session_id = '22222222-2222-4222-8222-222222222222'
    survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_SAMPLES, session_id=session_id,
    )
    payload[SESSION]['work_package_id'] = f'sampling_survey:{survey.id}'
    payload[RECORDS][0][FIELD_SAMPLE_AREA_ID] = area.id

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 200
    upload = IpsoUpload.objects.get(session_id=session_id)
    assert upload.mode == IPSO_MODE_SAMPLES
    assert upload.state == IpsoUploadState.RECEIVED
    staged = json.loads((Path(upload.inbox_path) / 'upload.json').read_text())
    assert staged[SESSION][FIELD_MODE] == IPSO_MODE_SAMPLES
    assert staged[RECORDS][0][FIELD_HYPSO_PARAM_SET_ID] is None
    assert staged[RECORDS][0][FIELD_SAMPLE_AREA_ID] == area.id


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_standalone_pai_mode(
        db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species, mode='pai',
        session_id='33333333-3333-4333-8333-333333333333',
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == S.IPSO_ERR_MODE_UNSUPPORTED
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_stages_free_survey_with_number_and_hypso(
        db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    hypso_set = HypsoParamSet.objects.create(source=HypsoParamSource.IMPORTED)
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='55555555-5555-4555-8555-555555555555',
        record_overrides={
            FIELD_NUMBER: 1,
            FIELD_PRESERVED: False,
            FIELD_HYPSO_PARAM_SET_ID: hypso_set.id,
        },
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 200, resp.content
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    assert upload.mode == IPSO_MODE_FREE_SURVEY
    staged = json.loads((Path(upload.inbox_path) / 'upload.json').read_text())
    row = staged[RECORDS][0]
    assert row[FIELD_NUMBER] == 1
    assert row[FIELD_PRESERVED] is False
    assert row[FIELD_HYPSO_PARAM_SET_ID] == hypso_set.id


@override_settings(IPSO_SECRET='test-token')
def test_upload_stages_observation_photos(db, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_CONTENT_TYPE: '',
                FIELD_SIZE_BYTES: 0,
                FIELD_WIDTH_PX: 20,
                FIELD_HEIGHT_PX: 10,
                FIELD_ORIGINAL_FILENAME: 'sentiero.jpg',
                FIELD_LAT: 38.51235,
                FIELD_LON: 16.12346,
                FIELD_TAKEN_AT: '2026-07-31T10:15:30Z',
            }],
        },
    )

    resp = _post_multipart_upload(Client(), payload, {
        'photo:photo-1': SimpleUploadedFile(
            'sentiero.jpg', JPEG_BYTES, content_type='image/jpeg',
        ),
    })

    assert resp.status_code == 200, resp.content
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    assert upload.mode == IPSO_MODE_OBSERVATIONS
    assert upload.record_count == 1
    assert upload.category_ids == [category.pk]
    staged = json.loads((Path(upload.inbox_path) / 'upload.json').read_text())
    photo = staged[RECORDS][0][FIELD_PHOTOS][0]
    assert photo[FIELD_CHECKSUM] == hashlib.sha256(JPEG_BYTES).hexdigest()
    assert photo[FIELD_SIZE_BYTES] == len(JPEG_BYTES)
    assert photo[FIELD_WIDTH_PX] == 20
    assert photo[FIELD_HEIGHT_PX] == 10
    assert photo[FIELD_ORIGINAL_FILENAME] == 'sentiero.jpg'
    assert photo[FIELD_LAT] == 38.51235
    assert photo[FIELD_LON] == 16.12346
    assert photo[FIELD_TAKEN_AT] == '2026-07-31T10:15:30Z'
    staged_photo = (
        Path(upload.inbox_path) / IPSO_UPLOAD_FILE_PHOTOS_DIR / 'photo-1'
    )
    assert staged_photo.read_bytes() == JPEG_BYTES

@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_observation_without_category(
        db, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        session_id='73737373-7373-4737-8737-737373737373',
        record_overrides={FIELD_CATEGORY_IDS: []},
    )

    resp = _post_multipart_upload(Client(), payload, {})

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == S.IPSO_ERR_RECORD_CATEGORY_REQUIRED.format(1)
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_observation_missing_photo(
        db, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        session_id='78787878-7878-4787-8787-787878787878',
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_ORIGINAL_FILENAME: 'sentiero.jpg',
                FIELD_LAT: 38.51235,
                FIELD_LON: 16.12346,
                FIELD_TAKEN_AT: '2026-07-31T10:15:30Z',
            }],
        },
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == S.IPSO_ERR_UPLOAD_PHOTO_MISSING.format('photo-1')
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_observation_photo_with_naive_taken_at(
        db, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        session_id='79797979-7979-4797-8797-797979797979',
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_ORIGINAL_FILENAME: 'sentiero.jpg',
                FIELD_TAKEN_AT: '2026-07-31T10:15:30',
            }],
        },
    )

    resp = _post_multipart_upload(Client(), payload, {
        'photo:photo-1': SimpleUploadedFile(
            'sentiero.jpg', JPEG_BYTES, content_type='image/jpeg',
        ),
    })

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_observation_photo_with_unsafe_content_type(
        db, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        session_id='76767676-7676-4767-8767-767676767676',
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_ORIGINAL_FILENAME: 'payload.html',
            }],
        },
    )

    resp = _post_multipart_upload(Client(), payload, {
        'photo:photo-1': SimpleUploadedFile(
            'payload.html', b'<script>alert(1)</script>',
            content_type='text/html',
        ),
    })

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == (
        S.IPSO_ERR_UPLOAD_PHOTO_UNSUPPORTED.format('photo-1')
    )
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_import_observation_upload_creates_observations_and_photos(
        writer_client, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    settings.OBSERVATION_MEDIA_DIR = tmp_path / 'observation-media'
    category = ObservationCategory.objects.get(name='viabilità')
    source_image = image_bytes((2000, 1000))
    payload = _observation_payload(
        parcels[0], category,
        session_id='79797979-7979-4797-8797-797979797979',
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_CONTENT_TYPE: '',
                FIELD_SIZE_BYTES: 0,
                FIELD_WIDTH_PX: 20,
                FIELD_HEIGHT_PX: 10,
                FIELD_ORIGINAL_FILENAME: 'sentiero.jpg',
                FIELD_LAT: 38.51235,
                FIELD_LON: 16.12346,
                FIELD_TAKEN_AT: '2026-07-31T10:15:30Z',
            }],
        },
    )
    assert _post_multipart_upload(Client(), payload, {
        'photo:photo-1': SimpleUploadedFile(
            'sentiero.jpg', source_image, content_type='image/jpeg',
        ),
    }).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    staged_path = Path(upload.inbox_path) / 'upload.json'
    staged_bytes = staged_path.read_bytes()
    staged_record = json.loads(staged_bytes)[RECORDS][0]
    fingerprint = ipso_views._observation_import_fingerprint(upload.session_id, staged_record)

    resp = writer_client.post(
        reverse('ipso-upload-import-observations', args=[upload.id]),
        data=json.dumps({FIELD_NONCE: 'import-observation-nonce'}),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.content
    assert resp.json()[IMPORTED] == 1
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED
    assert upload.target_type == IPSO_TARGET_OBSERVATIONS
    assert upload.target_id is None
    observation = Observation.objects.get()
    assert observation.text == 'sentiero danneggiato'
    assert observation.region_id == parcels[0].region_id
    assert observation.operator == 'Mario Rossi'
    assert observation.created_by_id is not None
    assert list(observation.categories.values_list('name', flat=True)) == ['viabilità']
    photo = ObservationPhoto.objects.get(observation=observation)
    assert photo.content_type == 'image/jpeg'
    stored = (settings.OBSERVATION_MEDIA_DIR / photo.file_path).read_bytes()
    assert photo.size_bytes == len(stored)
    assert photo.checksum == hashlib.sha256(stored).hexdigest()
    assert photo.width_px == 1024
    assert photo.height_px == 512
    assert photo.original_filename == 'sentiero.jpg'
    assert photo.lat == 38.51235
    assert photo.lon == 16.12346
    assert photo.taken_at == datetime(2026, 7, 31, 10, 15, 30, tzinfo=dt_timezone.utc)
    assert staged_path.read_bytes() == staged_bytes
    assert observation.import_fingerprint == fingerprint
    assert (Path(upload.inbox_path) / IPSO_UPLOAD_FILE_PHOTOS_DIR / 'photo-1').read_bytes() == source_image


@override_settings(IPSO_SECRET='test-token')
def test_import_observation_upload_rejects_missing_region(
        writer_client, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(parcels[0], category)
    del payload[SESSION][FIELD_REGION_ID]
    del payload[RECORDS][0][FIELD_REGION_ID]
    assert _post_multipart_upload(Client(), payload, {}).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-observations', args=[upload.id]),
        data=json.dumps({FIELD_NONCE: 'import-observation-region-nonce'}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert resp.json()[MESSAGE] == (
        S.IPSO_ERR_IMPORT_RECORD_REGION_NOT_FOUND.format(1)
    )
    assert Observation.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.django_db(transaction=True)
def test_staged_observation_parsing_precedes_write_transaction(
        writer_client, parcels, settings, tmp_path, monkeypatch):
    from django.db import connection

    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    settings.OBSERVATION_MEDIA_DIR = tmp_path / 'observation-media'
    category = ObservationCategory.objects.create(name='Parse outside transaction')
    payload = _observation_payload(parcels[0], category)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    original = ipso_views._observation_import_rows

    def parse_rows(*args):
        assert not connection.in_atomic_block
        return original(*args)

    monkeypatch.setattr(ipso_views, '_observation_import_rows', parse_rows)
    response = writer_client.post(
        reverse('ipso-upload-import-observations', args=[upload.id]),
        data=json.dumps({FIELD_NONCE: 'parse-before-writing'}),
        content_type='application/json',
    )
    assert response.status_code == 200


@override_settings(IPSO_SECRET='test-token')
def test_import_observation_upload_rejects_without_partial_write(
        writer_client, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    settings.OBSERVATION_MEDIA_DIR = tmp_path / 'observation-media'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(
        parcels[0], category,
        session_id='71717171-7171-4717-8717-717171717171',
        record_overrides={
            FIELD_PHOTOS: [{
                FIELD_CLIENT_PHOTO_ID: 'photo-1',
                FIELD_CONTENT_TYPE: '',
                FIELD_SIZE_BYTES: 0,
                FIELD_ORIGINAL_FILENAME: 'sentiero.jpg',
            }],
        },
    )
    del payload[SESSION][FIELD_REGION_ID]
    invalid = dict(payload[RECORDS][0])
    invalid[FIELD_CLIENT_RECORD_ID] = 'obs-2'
    invalid[FIELD_TEXT] = 'osservazione senza compresa'
    invalid[FIELD_PHOTOS] = []
    del invalid[FIELD_REGION_ID]
    payload[RECORDS].append(invalid)
    assert _post_multipart_upload(Client(), payload, {
        'photo:photo-1': SimpleUploadedFile(
            'sentiero.jpg', JPEG_BYTES, content_type='image/jpeg',
        ),
    }).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-observations', args=[upload.id]),
        data=json.dumps({FIELD_NONCE: 'import-observation-no-partial-nonce'}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert resp.json()[MESSAGE] == (
        S.IPSO_ERR_IMPORT_RECORD_REGION_NOT_FOUND.format(2)
    )
    assert Observation.objects.count() == 0
    assert ObservationPhoto.objects.count() == 0
    assert not settings.OBSERVATION_MEDIA_DIR.exists()
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.error_summary == resp.json()[MESSAGE]


@override_settings(IPSO_SECRET='test-token')
def test_upload_detail_previews_observation_records(
        writer_client, parcels, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(parcels[0], category)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    data = resp.json()
    assert data[UPLOAD][FIELD_MODE] == IPSO_MODE_OBSERVATIONS
    assert data[UPLOAD][FIELD_MODE_LABEL] == S.IPSO_MODE_OBSERVATIONS_LABEL
    assert data[RECORDS][0][FIELD_TEXT] == 'sentiero danneggiato'
    assert data[RECORDS][0][FIELD_CATEGORIES] == 'viabilità'
    assert data[RECORDS][0][FIELD_PHOTO_COUNT] == 0


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('preserved', [False, True])
@pytest.mark.parametrize('number', [None, '', 0, -1])
def test_upload_rejects_free_survey_without_positive_number(
        db, parcels, species, settings, tmp_path, preserved, number):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='56565656-5656-4565-8565-565656565656',
        record_overrides={FIELD_NUMBER: number, FIELD_PRESERVED: preserved},
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    if number == '':
        expected = S.IPSO_ERR_FIELD_INTEGER_NULL.format(FIELD_NUMBER)
    else:
        message = (S.IPSO_ERR_RECORD_NUMBER_REQUIRED if number is None
                   else S.IPSO_ERR_RECORD_NUMBER_POSITIVE)
        expected = message.format(1)
    assert resp.json()[DETAIL] == expected
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_empty_records(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    payload[RECORDS] = []

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert RECORDS in resp.json()[DETAIL]
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token', IPSO_UPLOAD_MAX_BYTES=10)
def test_upload_rejects_body_over_cap(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'

    resp = _post_upload(Client(), _upload_payload(parcels, species))

    assert resp.status_code == 413
    assert resp.json()[ERROR] == IPSO_ERROR_TOO_LARGE
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token', IPSO_UPLOAD_MAX_RECORDS=1)
def test_upload_rejects_record_count_over_cap(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    second = dict(payload[RECORDS][0])
    second[FIELD_CLIENT_RECORD_ID] = '2'
    second[FIELD_NUMBER] = 2
    payload[RECORDS].append(second)

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert RECORDS in resp.json()[DETAIL]
    assert IpsoUpload.objects.count() == 0


@override_settings(
    IPSO_SECRET='test-token',
    IPSO_UPLOAD_RATE_LIMIT=1,
    IPSO_UPLOAD_RATE_WINDOW_S=60,
)
def test_upload_endpoint_is_rate_limited(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    ipso_views._UPLOAD_ATTEMPTS.clear()
    try:
        first = _post_upload(Client(), _upload_payload(parcels, species))
        payload = _upload_payload(
            parcels, species,
            session_id='22222222-2222-4222-8222-222222222222',
        )
        second = _post_upload(Client(), payload)
    finally:
        ipso_views._UPLOAD_ATTEMPTS.clear()

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()[ERROR] == IPSO_ERROR_RATE_LIMITED


@override_settings(IPSO_UPLOAD_TRUSTED_PROXIES=('172.16.0.0/12',))
def test_upload_rate_key_uses_forwarded_client_from_trusted_proxy(db):
    request = Client().post(
        '/api/ipso/uploads/',
        REMOTE_ADDR='172.18.0.1',
        HTTP_X_FORWARDED_FOR='203.0.113.10',
    ).wsgi_request

    assert ipso_views._upload_rate_key(request) == '203.0.113.10'


@override_settings(IPSO_UPLOAD_TRUSTED_PROXIES=('172.16.0.0/12',))
def test_upload_rate_key_ignores_forwarded_client_from_untrusted_peer(db):
    request = Client().post(
        '/api/ipso/uploads/',
        REMOTE_ADDR='198.51.100.20',
        HTTP_X_FORWARDED_FOR='203.0.113.10',
    ).wsgi_request

    assert ipso_views._upload_rate_key(request) == '198.51.100.20'


@override_settings(IPSO_UPLOAD_TRUSTED_PROXIES=('172.16.0.0/12',))
def test_upload_rate_key_ignores_invalid_forwarded_client(db):
    request = Client().post(
        '/api/ipso/uploads/',
        REMOTE_ADDR='172.18.0.1',
        HTTP_X_FORWARDED_FOR='not-an-ip',
    ).wsgi_request

    assert ipso_views._upload_rate_key(request) == '172.18.0.1'


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_standalone_pai_before_number_validation(
        db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species, mode='pai',
        session_id='33333333-3333-4333-8333-333333333339',
        record_overrides={FIELD_NUMBER: None},
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == S.IPSO_ERR_MODE_UNSUPPORTED
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_samples_without_number(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    _survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222229',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id, FIELD_NUMBER: None},
    )

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert 'numero obbligatorio' in resp.json()['detail']
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_unknown_mode(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species, mode='invalid')

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_duplicate_is_idempotent(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    first = _post_upload(Client(), payload)
    second = _post_upload(Client(), payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()[DUPLICATE] is True
    assert IpsoUpload.objects.count() == 1


@override_settings(IPSO_SECRET='test-token', IPSO_UPLOAD_RATE_LIMIT=0)
def test_upload_duplicate_repairs_staged_files(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    inbox_path = Path(upload.inbox_path)
    (inbox_path / 'upload.json').write_text('{"corrupted": true}\n', encoding='utf-8')
    (inbox_path / 'upload.sha256').unlink()
    (inbox_path / 'export.csv').unlink()
    (inbox_path / IPSO_UPLOAD_FILE_READY).unlink()

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 200
    assert resp.json()[DUPLICATE] is True
    staged = json.loads((inbox_path / 'upload.json').read_text(encoding='utf-8'))
    assert staged[SESSION][FIELD_SESSION_ID] == payload[SESSION][FIELD_SESSION_ID]
    assert staged[RECORDS][0][FIELD_NUMBER] == 1
    staged_checksum = (inbox_path / 'upload.sha256').read_text(encoding='utf-8').strip()
    assert staged_checksum == upload.checksum
    assert (inbox_path / 'export.csv').read_text(encoding='utf-8') == 'csv backup'
    ready_checksum = (
        inbox_path / IPSO_UPLOAD_FILE_READY
    ).read_text(encoding='utf-8').strip()
    assert ready_checksum == upload.checksum


@override_settings(IPSO_SECRET='test-token')
def test_upload_conflicts_on_same_session_different_payload(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    changed = _upload_payload(parcels, species)
    changed[RECORDS][0][FIELD_D_CM] = 43

    resp = _post_upload(Client(), changed)

    assert resp.status_code == 409
    assert resp.json()[ERROR] == IPSO_ERROR_CONFLICT
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    assert upload.state == IpsoUploadState.CONFLICT


@pytest.mark.parametrize('state', [
    IpsoUploadState.IMPORTED,
    IpsoUploadState.REJECTED,
])
@override_settings(IPSO_SECRET='test-token')
def test_upload_conflict_retry_preserves_terminal_state(
        db, parcels, species, settings, tmp_path, state):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    upload.state = state
    upload.error_summary = 'terminal state detail'
    upload.save(update_fields=['state', 'error_summary'])
    changed = _upload_payload(parcels, species)
    changed[RECORDS][0][FIELD_D_CM] = 43

    resp = _post_upload(Client(), changed)

    assert resp.status_code == 409
    assert resp.json()[ERROR] == IPSO_ERROR_CONFLICT
    upload.refresh_from_db()
    assert upload.state == state
    assert upload.error_summary == 'terminal state detail'


@override_settings(IPSO_SECRET='test-token')
def test_upload_integrity_error_does_not_write_files(
        db, parcels, species, settings, tmp_path, monkeypatch):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)

    def raise_integrity_error(**kwargs):
        raise IntegrityError

    def fail_write(*args, **kwargs):
        pytest.fail('upload files were written before the session row was claimed')

    monkeypatch.setattr(ipso_views.IpsoUpload.objects, 'create', raise_integrity_error)
    monkeypatch.setattr(ipso_views, '_write_upload_files', fail_write)

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 409
    assert resp.json()[ERROR] == IPSO_ERROR_CONFLICT
    assert not settings.IPSO_INBOX_DIR.exists()


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_unknown_species(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    payload[RECORDS][0]['species_id'] = 999999

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert IpsoUpload.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_null_parcel_id(db, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    payload[RECORDS][0]['parcel_id'] = None

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert 'parcel_id' in resp.json()['detail']
    assert IpsoUpload.objects.count() == 0


@pytest.mark.parametrize(('mutate', 'expected_detail'), [
    (lambda p: p.__setitem__(SESSION, []), S.IPSO_ERR_FIELD_OBJECT.format(SESSION)),
    (lambda p: p.__setitem__(RECORDS, {}), S.IPSO_ERR_FIELD_ARRAY.format(RECORDS)),
    (lambda p: p.__setitem__(FIELD_CSV_TEXT, 123), S.IPSO_ERR_CSV_TEXT_STRING),
    (
        lambda p: p[SESSION].__setitem__(FIELD_SCHEMA_VERSION, '1'),
        S.IPSO_ERR_FIELD_INTEGER.format(FIELD_SCHEMA_VERSION),
    ),
    (
        lambda p: p[SESSION].__setitem__(FIELD_DAMAGED, 'false'),
        S.IPSO_ERR_FIELD_BOOLEAN.format(FIELD_DAMAGED),
    ),
    (
        lambda p: p[RECORDS][0].__setitem__(FIELD_H_MEASURED, 'false'),
        S.IPSO_ERR_FIELD_BOOLEAN.format(FIELD_H_MEASURED),
    ),
    (
        lambda p: p[RECORDS][0].__setitem__(FIELD_LAT, '38.5'),
        S.IPSO_ERR_FIELD_NUMBER_NULL.format(FIELD_LAT),
    ),
])
@override_settings(IPSO_SECRET='test-token')
def test_upload_rejects_typed_payload_errors(
        db, parcels, species, settings, tmp_path, mutate, expected_detail):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    mutate(payload)

    resp = _post_upload(Client(), payload)

    assert resp.status_code == 422
    assert resp.json()[ERROR] == IPSO_ERROR_INVALID_PAYLOAD
    assert resp.json()[DETAIL] == expected_detail
    assert IpsoUpload.objects.count() == 0


def _record_with(base, **updates):
    row = dict(base)
    row.update(updates)
    return [row]


@pytest.mark.parametrize(('records_factory', 'expected_error'), [
    (lambda base, parcels, species: {}, S.IPSO_ERR_IMPORT_RECORDS_ARRAY),
    (
        lambda base, parcels, species: ['bad'],
        S.IPSO_ERR_IMPORT_RECORD_INVALID.format(1),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_PARCEL_ID: 999999}),
        S.IPSO_ERR_IMPORT_RECORD_PARCEL_NOT_FOUND.format(1),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_PARCEL_ID: parcels[1].id}),
        S.IPSO_ERR_IMPORT_RECORD_MARK_TARGET_MISMATCH.format(1),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_SPECIES_ID: 999999}),
        S.IPSO_ERR_IMPORT_RECORD_SPECIES_NOT_FOUND.format(1),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_D_CM: 0}),
        S.IPSO_ERR_IMPORT_MEASUREMENTS.format(1, S.IPSO_MEASUREMENT_DIAMETER_INVALID),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_NUMBER: 'abc'}),
        S.IPSO_ERR_RECORD_NUMBER_INVALID.format(1),
    ),
    (
        lambda base, parcels, species: _record_with(base, **{FIELD_NUMBER: 0}),
        S.IPSO_ERR_RECORD_NUMBER_POSITIVE.format(1),
    ),
])
def test_martellate_import_rows_reports_row_errors(
        db, parcels, species, records_factory, expected_error):
    item = _harvest_item(parcels)
    upload = IpsoUpload(session_id='row-error-session', mode=IPSO_MODE_MARTELLATE)
    payload = _upload_payload(parcels, species)
    base = payload[RECORDS][0]
    payload[RECORDS] = records_factory(base, parcels, species)

    rows, errors = ipso_views._martellate_import_rows(upload, payload, item)

    assert rows == []
    assert expected_error in errors


@override_settings(IPSO_SECRET='visible-token')
def test_upload_config_does_not_serve_configured_token(db):
    resp = Client().get('/ipso/upload-config.js')

    assert resp.status_code == 404
    assert b'visible-token' not in resp.content


@override_settings(IPSO_SECRET='test-token')
def test_shell_shows_importazione_dot_for_received_upload(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    assert _post_upload(Client(), _upload_payload(parcels, species)).status_code == 200

    resp = writer_client.get('/importazione')

    assert resp.status_code == 200
    body = resp.content.decode()
    assert 'data-tab="importazione"' in body
    assert 'data-ipso-pending-dot hidden' not in body


def test_shell_renders_ipso_upload_modes_from_constants(writer_client, db):
    resp = writer_client.get('/importazione')

    assert resp.status_code == 200
    body = resp.content.decode()
    assert f'name="{FIELD_MODE}"' in body
    assert f'value="{IPSO_MODE_MARTELLATE}"' in body
    assert f'value="{IPSO_MODE_SAMPLES}"' in body
    assert f'value="{IPSO_MODE_FREE_SURVEY}"' in body


@override_settings(IPSO_SECRET='test-token')
def test_inbox_data_lists_received_upload(
        writer_client, parcels, species, settings, tmp_path, monkeypatch):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200

    def fail_staged_payload_read(_upload):
        raise AssertionError('inbox_data must not read staged upload files')
    monkeypatch.setattr(ipso_views, '_read_staged_payload', fail_staged_payload_read)

    resp = writer_client.get(reverse('ipso-inbox-data'))

    assert resp.status_code == 200
    data = resp.json()
    assert data[PENDING_COUNT] == 1
    row = dict(zip(data['columns'], data['rows'][0]))
    assert data['columns'][0] == 'row_id'
    assert row['_ipso_state'] == IpsoUploadState.RECEIVED
    assert row[S.COL_DATE] == '2026-06-17'
    assert row[S.IPSO_COL_MODE] == S.IPSO_MODE_MARTELLATE_LABEL
    assert row[S.IPSO_COL_OPERATOR] == 'Mario Rossi'
    assert row[S.IPSO_COL_STATE] == S.IPSO_STATE_RECEIVED


def test_inbox_data_batches_work_package_and_target_labels(
        db, writer_user, parcels, django_assert_num_queries):
    item = _harvest_item(parcels)
    survey, _area = _sample_survey(parcels[0])
    IpsoUpload.objects.create(
        session_id='batch-harvest', mode=IPSO_MODE_MARTELLATE, schema_version=1,
        reference_version='', work_package_id=f'harvest:{item.id}',
        operator='Mario', record_count=1, record_date='2026-06-17',
        checksum='0' * 64, inbox_path='/tmp/ipso/batch-harvest',
        target_type='harvest_plan_item', target_id=item.id,
    )
    IpsoUpload.objects.create(
        session_id='batch-survey', mode='samples', schema_version=1,
        reference_version='', work_package_id=f'sampling_survey:{survey.id}',
        operator='Luisa', record_count=1, record_date='2026-06-18',
        checksum='1' * 64, inbox_path='/tmp/ipso/batch-survey',
        target_type='survey', target_id=survey.id,
    )
    request = RequestFactory().get(reverse('ipso-inbox-data'))
    request.user = writer_user

    with django_assert_num_queries(3):
        resp = ipso_views.inbox_data(request)

    assert resp.status_code == 200
    data = json.loads(resp.content)
    rows = [dict(zip(data['columns'], row)) for row in data['rows']]
    assert any(
        row[S.IPSO_COL_WORK_PACKAGE].startswith('Piano Ipso') for row in rows
    )
    assert any(
        row[S.IPSO_COL_WORK_PACKAGE] == 'Ipso survey - Ipso survey grid'
        for row in rows
    )
    assert all('harvest:' not in json.dumps(row) for row in rows)
    assert all('sampling_survey:' not in json.dumps(row) for row in rows)


@override_settings(IPSO_SECRET='test-token')
def test_upload_detail_previews_staged_records(writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species, record_overrides={'h_m': '22.5'})
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    data = resp.json()
    assert data[UPLOAD]['state'] == IpsoUploadState.RECEIVED
    assert data[UPLOAD][FIELD_MODE] == IPSO_MODE_MARTELLATE
    assert data[UPLOAD][FIELD_MODE_LABEL] == S.IPSO_MODE_MARTELLATE_LABEL
    assert data[UPLOAD][FIELD_RECORD_DATE] == '2026-06-17'
    assert data['record_count'] == 1
    assert data[RECORDS][0]['seq'] == 1
    assert data[RECORDS][0]['parcel'] == 'Capistrano 1'
    assert data[RECORDS][0]['species'] == 'Abete'
    assert data[RECORDS][0][FIELD_H_M] == 22.5
    assert data[RECORDS][0][FIELD_LON] == 16.12345


@override_settings(IPSO_SECRET='test-token')
def test_upload_detail_reports_staged_checksum_mismatch(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    upload = _stage_upload_direct(settings, tmp_path, payload)
    upload_json = Path(upload.inbox_path) / 'upload.json'
    staged = json.loads(upload_json.read_text(encoding='utf-8'))
    staged[RECORDS][0][FIELD_NUMBER] = 99
    upload_json.write_text(json.dumps(staged), encoding='utf-8')

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    assert resp.json()['file_error'] == S.IPSO_ERR_UPLOAD_CHECKSUM_MISMATCH
    assert resp.json()[RECORDS] == []


@pytest.mark.parametrize(('method', 'url_name', 'body'), [
    ('get', 'ipso-upload-detail', None),
    ('post', 'ipso-upload-reject', {}),
    ('get', 'ipso-upload-download', None),
    ('post', 'ipso-upload-delete', {}),
    ('post', 'ipso-upload-mode', {FIELD_MODE: IPSO_MODE_MARTELLATE}),
    ('post', 'ipso-upload-import-martellate', {FIELD_HARVEST_PLAN_ITEM_ID: 1}),
    ('post', 'ipso-upload-import-samples', {FIELD_SURVEY_ID: 1}),
    ('post', 'ipso-upload-import-free-survey', {FIELD_SURVEY_ID: 1}),
    ('post', 'ipso-upload-import-observations', {}),
])
def test_upload_id_endpoints_return_404_for_unknown_upload(
        admin_client, method, url_name, body):
    url = reverse(url_name, args=[999999])
    if method == 'get':
        resp = admin_client.get(url)
    else:
        resp = admin_client.post(
            url, data=json.dumps(body), content_type='application/json',
        )

    assert resp.status_code == 404


@override_settings(IPSO_SECRET='test-token')
def test_writer_can_reject_upload(
        writer_client, writer_user, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    nonce = 'ipso-reject-test-nonce'
    resp = writer_client.post(
        reverse('ipso-upload-reject', args=[upload.id]),
        data=json.dumps({FIELD_REASON: 'Duplicato', FIELD_NONCE: nonce}),
        content_type='application/json',
    )

    assert resp.status_code == 200
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.REJECTED
    assert upload.error_summary == 'Duplicato'
    _assert_nonce_saved(writer_user, nonce)
    assert writer_client.get(reverse('ipso-inbox-data')).json()[PENDING_COUNT] == 0


@pytest.mark.parametrize('state', [
    IpsoUploadState.IMPORTED,
    IpsoUploadState.REJECTED,
    IpsoUploadState.CONFLICT,
])
@override_settings(IPSO_SECRET='test-token')
def test_reject_rejects_non_received_upload_states(
        writer_client, parcels, species, settings, tmp_path, state):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    upload.state = state
    upload.error_summary = 'existing state detail'
    upload.save(update_fields=['state', 'error_summary'])

    resp = writer_client.post(
        reverse('ipso-upload-reject', args=[upload.id]),
        data=json.dumps({FIELD_REASON: 'new reject reason'}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    upload.refresh_from_db()
    assert upload.state == state
    assert upload.error_summary == 'existing state detail'


@override_settings(IPSO_SECRET='test-token')
def test_reader_cannot_reject_upload(reader_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = reader_client.post(
        reverse('ipso-upload-reject', args=[upload.id]),
        data=json.dumps({}),
        content_type='application/json',
    )

    assert resp.status_code == 403
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_admin_downloads_staged_upload_zip(
        admin_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = admin_client.get(reverse('ipso-upload-download', args=[upload.id]))

    assert resp.status_code == 200
    assert resp['Content-Type'] == 'application/zip'
    assert 'no-store' in resp['Cache-Control']
    assert f'ipso-upload-{upload.session_id}.zip' in resp['Content-Disposition']
    zf = zipfile.ZipFile(io.BytesIO(_body(resp)))
    assert sorted(zf.namelist()) == ['export.csv', 'upload.json', 'upload.sha256']
    assert json.loads(zf.read('upload.json'))[SESSION][FIELD_MODE] == IPSO_MODE_MARTELLATE
    assert zf.read('export.csv').decode() == 'csv backup'


@override_settings(IPSO_SECRET='test-token')
def test_writer_cannot_download_delete_or_edit_upload_mode(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    assert writer_client.get(
        reverse('ipso-upload-download', args=[upload.id]),
    ).status_code == 403
    assert writer_client.post(
        reverse('ipso-upload-delete', args=[upload.id]),
        data=json.dumps({}), content_type='application/json',
    ).status_code == 403
    assert writer_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: IPSO_MODE_SAMPLES}), content_type='application/json',
    ).status_code == 403
    upload.refresh_from_db()
    assert upload.mode == IPSO_MODE_MARTELLATE
    assert Path(upload.inbox_path).is_dir()


@override_settings(IPSO_SECRET='test-token')
def test_admin_updates_upload_mode_and_staged_payload(
        admin_client, admin_user, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='33333333-3333-4333-8333-333333333338',
        record_overrides={FIELD_NUMBER: 1, FIELD_PRESERVED: False},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    inbox_path = Path(upload.inbox_path)
    original_csv = (inbox_path / 'export.csv').read_text()

    nonce = 'ipso-mode-test-nonce'
    resp = admin_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: IPSO_MODE_MARTELLATE, FIELD_NONCE: nonce}),
        content_type='application/json',
    )

    assert resp.status_code == 200
    upload.refresh_from_db()
    assert upload.mode == IPSO_MODE_MARTELLATE
    staged = json.loads((inbox_path / 'upload.json').read_text())
    assert staged[SESSION][FIELD_MODE] == IPSO_MODE_MARTELLATE
    assert (inbox_path / 'upload.sha256').read_text().strip() == upload.checksum
    assert (inbox_path / 'export.csv').read_text() == original_csv
    assert resp.json()[UPLOAD][FIELD_MODE] == IPSO_MODE_MARTELLATE
    assert resp.json()[UPLOAD][FIELD_MODE_LABEL] == S.IPSO_MODE_MARTELLATE_LABEL
    _assert_nonce_saved(admin_user, nonce)


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('operation', ['mode', 'delete'])
def test_receipt_failure_preserves_staged_upload(
        operation, admin_client, parcels, species, settings, tmp_path, monkeypatch):
    """A failed web mutation must leave both the row and its staged files intact."""
    from apps.base import responses

    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    inbox_path = Path(upload.inbox_path)
    original_files = {p.name: p.read_bytes() for p in inbox_path.iterdir() if p.is_file()}
    original_mode, original_checksum = upload.mode, upload.checksum

    def fail_receipt(*args, **kwargs):
        raise RuntimeError('Injected receipt failure')

    monkeypatch.setattr(responses, 'save_nonce', fail_receipt)
    admin_client.raise_request_exception = False
    body = {FIELD_NONCE: 'failed-staged-upload'}
    if operation == 'mode':
        body[FIELD_MODE] = IPSO_MODE_FREE_SURVEY
    response = admin_client.post(
        reverse(f'ipso-upload-{operation}', args=[upload.id]),
        data=json.dumps(body), content_type='application/json',
    )

    assert response.status_code == 500
    upload.refresh_from_db()
    assert (upload.mode, upload.checksum) == (original_mode, original_checksum)
    assert inbox_path.is_dir()
    assert {p.name: p.read_bytes() for p in inbox_path.iterdir() if p.is_file()} == original_files


@override_settings(IPSO_SECRET='test-token')
def test_admin_updates_rejected_upload_mode_preserves_rejection_detail(
        admin_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='33333333-3333-4333-8333-333333333339',
        record_overrides={FIELD_NUMBER: 1, FIELD_PRESERVED: False},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    upload.state = IpsoUploadState.REJECTED
    upload.error_summary = 'operator rejected this upload'
    upload.save(update_fields=['state', 'error_summary'])
    original_updated_at = upload.updated_at

    resp = admin_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: IPSO_MODE_MARTELLATE}),
        content_type='application/json',
    )

    assert resp.status_code == 200
    upload.refresh_from_db()
    assert upload.mode == IPSO_MODE_MARTELLATE
    assert upload.error_summary == 'operator rejected this upload'
    assert upload.updated_at >= original_updated_at
    assert upload.history.filter(
        mode=IPSO_MODE_MARTELLATE,
        error_summary='operator rejected this upload',
    ).exists()


@override_settings(IPSO_SECRET='test-token')
def test_admin_rejects_unsupported_upload_mode(
        admin_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    original_mode = upload.mode
    original_checksum = upload.checksum

    resp = admin_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: 'unsupported'}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert resp.json()[MESSAGE] == S.IPSO_ERR_MODE_UNSUPPORTED
    upload.refresh_from_db()
    assert upload.mode == original_mode
    assert upload.checksum == original_checksum


@override_settings(IPSO_SECRET='test-token')
def test_admin_cannot_update_mode_with_corrupted_staged_payload(
        admin_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    original_mode = upload.mode
    original_checksum = upload.checksum
    upload_json = Path(upload.inbox_path) / 'upload.json'
    upload_json.write_text('{not-json', encoding='utf-8')

    resp = admin_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: IPSO_MODE_SAMPLES}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert resp.json()[MESSAGE] == S.IPSO_ERR_UPLOAD_JSON_INVALID
    upload.refresh_from_db()
    assert upload.mode == original_mode
    assert upload.checksum == original_checksum
    assert upload_json.read_text(encoding='utf-8') == '{not-json'


@override_settings(IPSO_SECRET='test-token')
def test_admin_cannot_update_mode_after_domain_import(
        admin_client, writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    assert writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    ).status_code == 200

    resp = admin_client.post(
        reverse('ipso-upload-mode', args=[upload.id]),
        data=json.dumps({FIELD_MODE: IPSO_MODE_SAMPLES}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_IMPORTED_CANNOT_EDIT_MODE in resp.json()[MESSAGE]
    upload.refresh_from_db()
    assert upload.mode == IPSO_MODE_MARTELLATE


@override_settings(IPSO_SECRET='test-token')
def test_admin_deletes_staged_upload_record_and_files(
        admin_client, admin_user, parcels, species, settings, tmp_path,
        django_capture_on_commit_callbacks):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    inbox_path = Path(upload.inbox_path)

    nonce = 'ipso-delete-test-nonce'
    with django_capture_on_commit_callbacks(execute=True):
        resp = admin_client.post(
            reverse('ipso-upload-delete', args=[upload.id]),
            data=json.dumps({FIELD_NONCE: nonce}),
            content_type='application/json',
        )

    assert resp.status_code == 200
    assert not IpsoUpload.objects.filter(id=upload.id).exists()
    assert IpsoUpload.history.filter(id=upload.id, history_type='-').exists()
    assert not inbox_path.exists()
    _assert_nonce_saved(admin_user, nonce)


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('hint', ['legacy', 'closed', 'deleted', 'valid'])
def test_mark_destination_hint_is_optional_and_overridable(
        writer_client, parcels, species, settings, tmp_path, hint):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    original = _harvest_item(parcels)
    destination_plan = HarvestPlan.objects.create(
        name='Different plan', year_start=2026, year_end=2030, active=True,
    )
    destination = HarvestPlanItem.objects.create(
        harvest_plan=destination_plan, parcel=parcels[0], year_planned=2027,
    )
    original_id = original.id
    if hint == 'closed':
        original.state = HarvestPlanItemState.CLOSED
        original.save()
    elif hint == 'deleted':
        original.delete()
    payload = _upload_payload(parcels, species, session_overrides={
        FIELD_WORK_PACKAGE_ID: '' if hint == 'legacy' else f'harvest:{original_id}',
    })
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get()
    detail = writer_client.get(reverse('ipso-upload-detail', args=[upload.id])).json()
    assert detail['suggested_target_id'] == (original_id if hint == 'valid' else None)
    assert destination.id in [row['id'] for row in detail['targets']]
    response = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({FIELD_HARVEST_PLAN_ITEM_ID: destination.id}),
        content_type='application/json',
    )
    assert response.status_code == 200, response.content
    assert TreeMark.objects.get().harvest_plan_item_id == destination.id


@override_settings(IPSO_SECRET='test-token')
def test_upload_detail_lists_martellate_targets(writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    item.note = 'Nota molto lunga per selettore destinazione'
    item.save(update_fields=['note'])
    payload = _upload_payload(parcels, species)
    payload[SESSION]['work_package_id'] = f'harvest:{item.id}'
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    data = resp.json()
    assert data['suggested_target_id'] == item.id
    assert data['targets'][0]['id'] == item.id
    label = data['targets'][0]['label']
    assert 'Piano Ipso' in label
    assert 'Capistrano 1' in label
    assert 'Nota molto lunga per…' in label
    assert 'selettore destinazione' not in label


@override_settings(IPSO_SECRET='test-token')
def test_upload_detail_lists_sample_targets(writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0])
    target = Survey.objects.create(
        name='Ipso inactive target', sample_grid=survey.sample_grid, active=False,
    )
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222222',
        session_overrides={'work_package_id': f'sampling_survey:{target.id}'},
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    data = resp.json()
    assert data['suggested_target_id'] == target.id
    assert any(t['id'] == target.id for t in data['targets'])
    assert any('Ipso inactive target' in t['label'] for t in data['targets'])
    assert data[UPLOAD][FIELD_WORK_PACKAGE_LABEL] == 'Ipso inactive target - Ipso survey grid'
    assert data[RECORDS][0][FIELD_SAMPLE_AREA_ID] == area.number
    inbox = writer_client.get(reverse('ipso-inbox-data')).json()
    row = dict(zip(inbox['columns'], inbox['rows'][0]))
    assert row[S.IPSO_COL_WORK_PACKAGE] == 'Ipso inactive target - Ipso survey grid'
    assert 'sampling_survey:' not in json.dumps(inbox)


@override_settings(IPSO_SECRET='test-token')
def test_import_rejects_upload_mode_mismatch(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    _, area = _sample_survey(parcels[0])
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222227',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_MODE_UNSUPPORTED in resp.json()[MESSAGE]
    assert TreeMark.objects.count() == 0
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.target_type == ''


@override_settings(IPSO_SECRET='test-token')
def test_martellate_upload_requires_height(parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    payload = _upload_payload(parcels, species, record_overrides={
        FIELD_H_M: None, FIELD_H_MEASURED: False,
    })
    response = _post_upload(Client(), payload)
    assert response.status_code == 422
    assert not IpsoUpload.objects.exists()


@override_settings(IPSO_SECRET='test-token')
def test_abies_1_1_4_martellate_payload_uploads_and_imports(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _legacy_ipso_1_1_4_payload(
        parcels, species,
        session_id='41414141-1414-4141-8141-414141414101',
    )
    assert FIELD_OPERATOR not in payload[RECORDS][0]

    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({FIELD_HARVEST_PLAN_ITEM_ID: item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.content
    mark = TreeMark.objects.select_related('tree', 'parcel').get()
    assert mark.parcel == parcels[0]
    assert mark.parcel == parcels[0]
    assert mark.operator == 'Mario Rossi'
    assert mark.d_cm == 42
    assert mark.h_m == Decimal('22.00')
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED


@override_settings(IPSO_SECRET='test-token')
def test_abies_1_1_4_samples_payload_uploads_and_imports(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0], name='Legacy Ipso samples')
    payload = _legacy_ipso_1_1_4_payload(
        parcels, species, mode=IPSO_MODE_SAMPLES,
        session_id='42424242-2424-4242-8242-424242424202',
        work_package_id=f'sampling_survey:{survey.id}',
        sample_area_id=area.id,
        record_overrides={FIELD_H_MEASURED: True},
    )
    assert FIELD_OPERATOR not in payload[RECORDS][0]
    assert FIELD_NOTE not in payload[RECORDS][0]

    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.content
    row = (TreeSample.objects
           .select_related('sample', 'tree', 'parcel')
           .get(sample__survey=survey))
    assert row.sample.sample_area == area
    assert row.parcel == parcels[0]
    assert row.parcel == parcels[0]
    assert row.h_measured is True
    assert row.operator == 'Mario Rossi'
    assert row.note == ''
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED


@override_settings(IPSO_SECRET='test-token')
def test_old_normalized_samples_upload_imports_after_release_1(
        writer_client, parcels, species, settings, tmp_path):
    """Inbox JSON written by abies-1.1.4 lacks sample operator/note fields."""
    survey, area = _sample_survey(parcels[0], name='Old staged samples')
    payload = _legacy_ipso_1_1_4_payload(
        parcels, species, mode=IPSO_MODE_SAMPLES,
        session_id='42424242-2424-4242-8242-424242424203',
        work_package_id=f'sampling_survey:{survey.id}',
        sample_area_id=area.id,
    )
    upload = _stage_upload_direct(settings, tmp_path, payload)

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.content
    row = TreeSample.objects.get(sample__survey=survey)
    assert row.operator == 'Mario Rossi'
    assert row.note == ''


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_rejects_coppice_target(
        writer_client, regions, eclasses, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    coppice_parcel = Parcel.objects.create(
        name='C-target', region=regions[0],
        eclass=next(e for e in eclasses if e.coppice),
        area_ha=Decimal('1.0'),
        intervention_interval=18, standards_per_ha=75,
    )
    item = _harvest_item([coppice_parcel])
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_INVALID_MARTELLATE_TARGET in resp.json()[MESSAGE]
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_rejects_rows_outside_parcel_target(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    target = parcels[0]
    other = Parcel.objects.create(
        name='other', region=target.region, eclass=target.eclass,
        area_ha=Decimal('1.0'),
    )
    item = _harvest_item([target])
    payload = _upload_payload(
        [other], species,
        session_id='11111111-1111-4111-8111-111111111131',
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert (S.IPSO_ERR_IMPORT_RECORD_MARK_TARGET_MISMATCH.format(1)
            in '\n'.join(resp.json()[FIELD_ERRORS]))
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_region_wide_target_accepts_coppice_parcel(
        writer_client, regions, eclasses, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    coppice_parcel = Parcel.objects.create(
        name='C-damaged', region=regions[0],
        eclass=next(e for e in eclasses if e.coppice),
        area_ha=Decimal('1.0'),
        intervention_interval=18, standards_per_ha=75,
    )
    plan = HarvestPlan.objects.create(
        name='Piano Ipso danni', year_start=2026, year_end=2026,
    )
    item = HarvestPlanItem.objects.create(
        harvest_plan=plan, region=regions[0], year_planned=2026,
        damaged=True, state=HarvestPlanItemState.PLANNED,
    )
    payload = _upload_payload([coppice_parcel], species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.json()
    mark = TreeMark.objects.get()
    assert mark.harvest_plan_item == item
    assert mark.parcel == coppice_parcel
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED


@pytest.mark.parametrize(('file_state', 'expected_error'), [
    ('missing_json', S.IPSO_ERR_UPLOAD_JSON_MISSING),
    ('invalid_json', S.IPSO_ERR_UPLOAD_JSON_INVALID),
    ('missing_sha', S.IPSO_ERR_UPLOAD_SHA_MISSING),
    ('invalid_sha', S.IPSO_ERR_UPLOAD_SHA_INVALID),
    ('json_checksum_mismatch', S.IPSO_ERR_UPLOAD_CHECKSUM_MISMATCH),
    ('db_checksum_mismatch', S.IPSO_ERR_UPLOAD_CHECKSUM_MISMATCH),
])
@override_settings(IPSO_SECRET='test-token')
def test_import_reports_staged_payload_file_errors(
        writer_client, parcels, species, settings, tmp_path, file_state,
        expected_error):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(parcels, species)
    upload = _stage_upload_direct(settings, tmp_path, payload)
    inbox_path = Path(upload.inbox_path)
    upload_json = inbox_path / 'upload.json'
    if file_state == 'missing_json':
        upload_json.unlink()
    elif file_state == 'invalid_json':
        upload_json.write_text('{not-json', encoding='utf-8')
    elif file_state == 'missing_sha':
        (inbox_path / 'upload.sha256').unlink()
    elif file_state == 'invalid_sha':
        (inbox_path / 'upload.sha256').write_text('not-a-sha\n', encoding='utf-8')
    elif file_state == 'json_checksum_mismatch':
        staged = json.loads(upload_json.read_text(encoding='utf-8'))
        staged[RECORDS][0][FIELD_NUMBER] = 99
        upload_json.write_text(json.dumps(staged), encoding='utf-8')
    elif file_state == 'db_checksum_mismatch':
        upload.checksum = '0' * 64
        upload.save(update_fields=['checksum'])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert expected_error in resp.json()[MESSAGE]
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.error_summary == expected_error


@pytest.mark.parametrize('state', [
    IpsoUploadState.REJECTED,
    IpsoUploadState.CONFLICT,
])
@override_settings(IPSO_SECRET='test-token')
def test_import_rejects_non_received_upload_states(
        writer_client, parcels, species, settings, tmp_path, state):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    upload.state = state
    upload.save(update_fields=['state'])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_UPLOAD_NOT_RECEIVED in resp.json()[MESSAGE]
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == state


@override_settings(IPSO_SECRET='test-token')
def test_writer_imports_upload_into_harvest_plan_item(
        writer_client, writer_user, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species,
        record_overrides={'h_m': '22.346', 'lat': 38.512345, 'lon': 16.123455},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    nonce = 'ipso-import-mark-test-nonce'
    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id, FIELD_NONCE: nonce}),
        content_type='application/json',
    )

    assert resp.status_code == 200
    assert resp.json()[IMPORTED] == 1
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED
    assert upload.imported_by == writer_user
    assert upload.target_type == 'harvest_plan_item'
    assert upload.target_id == item.id
    _assert_nonce_saved(writer_user, nonce)
    tm = TreeMark.objects.select_related('tree', 'tree__species').get()
    assert tm.harvest_plan_item == item
    assert tm.parcel == parcels[0]
    assert tm.tree.species == species[0]
    assert tm.number == 1
    assert tm.date == date(2026, 6, 17)
    assert tm.d_cm == 42
    assert tm.h_m == Decimal('22.35')
    assert tm.lat == 38.51235
    assert tm.lon == 16.12346
    assert tm.operator == 'Mario Rossi'
    item.refresh_from_db()
    assert item.state == HarvestPlanItemState.MARKED
    assert item.date_actual == date(2026, 6, 17)



@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_rejects_duplicate_mark_number(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    tree = Tree.objects.create(species=species[0])
    TreeMark.objects.create(
        harvest_plan_item=item, tree=tree, parcel=parcels[0], number=7,
        date=date(2026, 6, 16), d_cm=30, h_m=Decimal('18.00'),
        operator='Mario Rossi',
    )
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111121',
        record_overrides={FIELD_NUMBER: 7},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.ERR_MARK_NUMBER_DUPLICATE.format(7) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeMark.objects.count() == 1
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED

@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_rejects_edited_invalid_number(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111119',
    )
    payload[RECORDS][0][FIELD_NUMBER] = 'abc'
    upload = _stage_upload_direct(settings, tmp_path, payload)

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.IPSO_ERR_RECORD_NUMBER_INVALID.format(1) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeMark.objects.count() == 0

@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_rejects_edited_non_positive_number(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111120',
    )
    payload[RECORDS][0][FIELD_NUMBER] = 0
    upload = _stage_upload_direct(settings, tmp_path, payload)

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.IPSO_ERR_RECORD_NUMBER_POSITIVE.format(1) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeMark.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_preserves_blank_numbers_without_auto_numbering(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    for n in [1, 2, 3]:
        tree = Tree.objects.create(species=species[0])
        TreeMark.objects.create(
            harvest_plan_item=item, tree=tree, parcel=parcels[0], number=n,
            date=date(2026, 6, 16), d_cm=30, h_m=Decimal('18.00'),
            operator='Mario Rossi',
        )
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111118',
        record_overrides={FIELD_NUMBER: None, FIELD_CLIENT_RECORD_ID: 'd'},
    )
    base = payload[RECORDS][0]
    payload[RECORDS] = []
    for idx, number in enumerate([None, None, 4, 5, 6], start=1):
        row = dict(base)
        row[FIELD_CLIENT_RECORD_ID] = f'new-{idx}'
        row[FIELD_NUMBER] = number
        row[FIELD_D_CM] = 40 + idx
        payload[RECORDS].append(row)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 200
    assert resp.json()[IMPORTED] == 5
    assert list(
        TreeMark.objects.filter(harvest_plan_item=item)
        .order_by('id')
        .values_list('number', flat=True)
    ) == [1, 2, 3, None, None, 4, 5, 6]


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_allows_recovery_to_survey_with_same_grid(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    source_survey, area = _sample_survey(parcels[0], name='Source survey')
    target_survey = Survey.objects.create(
        name='Target survey', sample_grid=source_survey.sample_grid, active=True,
    )
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222231',
        session_overrides={
            'work_package_id': f'sampling_survey:{source_survey.id}',
        },
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: target_survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.json()
    assert Sample.objects.get().survey == target_survey
    assert TreeSample.objects.count() == 1


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_write_errors_do_not_claim_upload(
        writer_client, parcels, species, settings, tmp_path, monkeypatch):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111122',
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    class FailedMarkImport:
        imported = 0
        skipped_duplicates = 0
        errors = ['late mark validation error']

    monkeypatch.setattr(
        ipso_views, 'import_mark_rows',
        lambda _item, _rows: FailedMarkImport(),
    )

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert 'late mark validation error' in resp.json()[MESSAGE]
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.error_summary == 'late mark validation error'
    assert TreeMark.objects.count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_martellate_import_integrity_error_returns_validation(
        writer_client, parcels, species, settings, tmp_path, monkeypatch):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(
        parcels, species,
        session_id='11111111-1111-4111-8111-111111111123',
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    def raise_integrity_error(_item, _rows):
        raise IntegrityError

    monkeypatch.setattr(ipso_views, 'import_mark_rows', raise_integrity_error)

    resp = writer_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_IMPORT_MARK_CONFLICT in resp.json()[MESSAGE]
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert S.IPSO_ERR_IMPORT_MARK_CONFLICT in upload.error_summary


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_integrity_error_returns_validation(
        writer_client, parcels, species, settings, tmp_path, monkeypatch):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222225',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    def raise_integrity_error(_survey, _rows):
        raise IntegrityError

    monkeypatch.setattr(ipso_views.csv_trees, 'apply', raise_integrity_error)

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_IMPORT_SAMPLE_CONFLICT in resp.json()[MESSAGE]
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert S.IPSO_ERR_IMPORT_SAMPLE_CONFLICT in upload.error_summary


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_target_with_different_source_grid(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    source_survey, area = _sample_survey(parcels[0], name='Source survey')
    target_survey, _ = _sample_survey(parcels[0], name='Target survey')
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222232',
        session_overrides={
            'work_package_id': f'sampling_survey:{source_survey.id}',
        },
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: target_survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.IPSO_ERR_SAMPLES_TARGET_GRID_MISMATCH in resp.json()[MESSAGE]
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_area_outside_selected_survey_grid(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    source_survey, area = _sample_survey(parcels[0], name='Source survey')
    target_survey, _ = _sample_survey(parcels[0], name='Target survey')
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222228',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: target_survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert (S.IPSO_ERR_IMPORT_RECORD_AREA_OUT_OF_SURVEY.format(1)
            in '\n'.join(resp.json()[FIELD_ERRORS]))
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert upload.error_summary == S.IPSO_ERR_IMPORT_RECORD_AREA_OUT_OF_SURVEY.format(1)
    assert source_survey.sample_grid_id == area.sample_grid_id
    assert target_survey.sample_grid_id != area.sample_grid_id


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_warns_before_unmeasured_or_mismatched_rows(
        writer_client, parcels, species, settings, tmp_path,
        import_parcel_map):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0], name='Ipso warning survey')
    centers = import_parcel_map(parcels[0], parcels[1])
    gps = centers[parcels[1].id]
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_SAMPLES,
        session_id='22222222-2222-4222-8222-222222222240',
        record_overrides={
            FIELD_SAMPLE_AREA_ID: area.id,
            FIELD_H_MEASURED: False,
            FIELD_LAT: gps['lat'],
            FIELD_LON: gps['lon'],
        },
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({FIELD_SURVEY_ID: survey.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    body = resp.json()
    assert body[STATUS] == STATUS_WARNING
    assert body[FIELD_WARNINGS] == [
        S.WARN_IMPORT_H_NOT_MEASURED.format(1),
        S.WARN_IMPORT_PARCEL_MISMATCH.format(
            1, f'{parcels[1].region.name} / {parcels[1].name}',
            f'{parcels[0].region.name} / {parcels[0].name}',
        ),
    ]
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED

    confirmed = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert confirmed.status_code == 200, confirmed.content
    row = TreeSample.objects.get(sample__survey=survey)
    assert row.parcel == parcels[0]
    assert row.h_measured is False


@override_settings(IPSO_SECRET='test-token')
@pytest.mark.parametrize('species_index', [0, 4, 5])
def test_writer_imports_samples_upload_into_survey(
        writer_client, writer_user, parcels, species, settings, tmp_path, species_index):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    settings.DIGEST_DIR = tmp_path / 'digests'
    survey, area = _sample_survey(parcels[0])
    trees_url = f'/api/campionamenti/trees/{survey.id}/'
    assert _read_gzip_json(writer_client.get(trees_url))[ROWS] == []
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222222',
        record_overrides={
            FIELD_SPECIES_ID: species[species_index].id,
            FIELD_SAMPLE_AREA_ID: area.id,
            FIELD_H_MEASURED: True,
            FIELD_NOTE: 'nota rilevamento',
        },
    )
    payload[RECORDS].append({
        **payload[RECORDS][0],
        FIELD_CLIENT_RECORD_ID: '2',
        FIELD_NUMBER: 2,
        FIELD_H_MEASURED: False,
    })
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    nonce = 'ipso-import-samples-test-nonce'
    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id, FIELD_NONCE: nonce,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200
    assert resp.json()[IMPORTED] == 2
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED
    assert upload.imported_by == writer_user
    assert upload.target_type == 'survey'
    assert upload.target_id == survey.id
    _assert_nonce_saved(writer_user, nonce)
    sample = Sample.objects.get(survey=survey, sample_area=area)
    assert sample.date == date(2026, 6, 17)
    samples = list(
        TreeSample.objects
        .select_related('tree', 'tree__species', 'parcel')
        .filter(sample=sample)
        .order_by(FIELD_NUMBER)
    )
    assert [ts.h_measured for ts in samples] == [True, False]
    ts = samples[0]
    assert ts.parcel == parcels[0]
    assert ts.tree.species == species[species_index]
    assert ts.lat == 38.51234
    assert ts.lon == 16.12345
    assert ts.parcel == parcels[0]
    assert ts.lat == 38.51234
    assert ts.lon == 16.12345
    assert ts.acc_m == 5
    assert ts.operator == 'Mario Rossi'
    assert ts.note == 'nota rilevamento'
    assert ts.number == 1
    assert ts.d_cm == 42
    assert ts.h_m == Decimal('22.00')
    expected = tabacchi_volume_m3(42, 22, species[species_index].common_name)
    assert ts.volume_m3 == expected
    assert ts.mass_q == tree_mass_q(expected, species[species_index].density)
    trees = _read_gzip_json(writer_client.get(trees_url))
    assert len(trees[ROWS]) == 2
    assert trees[ROWS][0][trees[COLUMNS].index(ROW_ID)] == ts.id
    assert trees[ROWS][0][trees[COLUMNS].index(S.COL_TREE_NUM)] == 1


@override_settings(IPSO_SECRET='test-token')
def test_writer_rejects_samples_import_into_unstructured_survey(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    unstructured = Survey.objects.create(name='Ipso unstructured target')
    structured, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='23232323-2323-4323-8323-232323232323',
        session_overrides={'work_package_id': f'sampling_survey:{structured.id}'},
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: unstructured.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.ERR_SURVEY_STRUCTURED_REQUIRED in resp.json()[MESSAGE]
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED
    assert Sample.objects.filter(survey=unstructured).count() == 0


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_staged_missing_number(
        writer_client, parcels, species, settings, tmp_path):
    survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222230',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id, FIELD_NUMBER: None},
    )
    upload = _stage_upload_direct(settings, tmp_path, payload)

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.IPSO_ERR_RECORD_NUMBER_REQUIRED.format(1) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_records_highforest_in_coppice_parcels(
        writer_client, regions, eclasses, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    coppice_parcel = Parcel.objects.create(
        name='C1', region=regions[0], eclass=next(e for e in eclasses if e.coppice),
        area_ha=Decimal('1.0'),
        intervention_interval=18, standards_per_ha=75,
    )
    survey, area = _sample_survey(coppice_parcel, name='Ceduo survey')
    payload = _upload_payload(
        [coppice_parcel], species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222223',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id, FIELD_SPECIES_ID: species[1].id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200
    ts = TreeSample.objects.select_related('tree').get()
    assert ts.tree.coppice is False
    assert ts.shoot == 0
    assert ts.standard is False
    assert ts.volume_m3 is not None
    assert ts.mass_q is not None


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_supports_explicit_coppice_shoots_with_same_number(
        writer_client, regions, eclasses, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    coppice_parcel = Parcel.objects.create(
        name='C2', region=regions[0], eclass=next(e for e in eclasses if e.coppice),
        area_ha=Decimal('1.0'),
        intervention_interval=18, standards_per_ha=75,
    )
    survey, area = _sample_survey(coppice_parcel, name='Ceduo shoots survey')
    payload = _upload_payload(
        [coppice_parcel], species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222225',
        record_overrides={
            FIELD_SAMPLE_AREA_ID: area.id,
            FIELD_COPPICE: True,
            FIELD_SHOOT: 1,
        },
    )
    second = dict(payload[RECORDS][0])
    second[FIELD_CLIENT_RECORD_ID] = '2'
    second[FIELD_SHOOT] = 2
    payload[RECORDS].append(second)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200
    assert resp.json()[IMPORTED] == 2
    rows = list(TreeSample.objects.order_by('shoot'))
    assert [row.number for row in rows] == [1, 1]
    assert [row.shoot for row in rows] == [1, 2]
    assert {row.tree_id for row in rows} == {rows[0].tree_id}
    assert all(row.tree.coppice for row in rows)
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_existing_number_shoot(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0])
    sample = Sample.objects.create(survey=survey, sample_area=area, date=date(2026, 6, 17))
    tree = Tree.objects.create(species=species[0])
    TreeSample.objects.create(
        sample=sample, tree=tree, parcel=parcels[0],
        number=1, d_cm=30, h_m=Decimal('18.00'),
    )
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222226',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.IPSO_ERR_IMPORT_RECORD_SAMPLE_NUMBER_DUPLICATE.format(1) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeSample.objects.count() == 1
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED



@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_duplicate_number_shoot_in_upload(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222227',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id, FIELD_NUMBER: 9, FIELD_SHOOT: 0},
    )
    second = dict(payload[RECORDS][0])
    second[FIELD_CLIENT_RECORD_ID] = '2'
    second[FIELD_D_CM] = 43
    payload[RECORDS].append(second)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-samples', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert S.IPSO_ERR_IMPORT_RECORD_SAMPLE_NUMBER_DUPLICATE.format(2) in '\n'.join(resp.json()[FIELD_ERRORS])
    assert TreeSample.objects.count() == 0

@override_settings(IPSO_SECRET='test-token')
def test_import_rejects_second_submit_without_duplicate_marks(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    body = json.dumps({'harvest_plan_item_id': item.id})
    url = reverse('ipso-upload-import-martellate', args=[upload.id])

    first = writer_client.post(url, data=body, content_type='application/json')
    second = writer_client.post(url, data=body, content_type='application/json')

    assert first.status_code == 200
    assert first.json()[IMPORTED] == 1
    assert second.status_code == 400
    assert second.json()[MESSAGE] == S.IPSO_ERR_UPLOAD_NOT_RECEIVED
    assert TreeMark.objects.count() == 1
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED


@override_settings(IPSO_SECRET='test-token')
def test_samples_import_rejects_second_submit_without_duplicate_samples(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey, area = _sample_survey(parcels[0])
    payload = _upload_payload(
        parcels, species, mode='samples',
        session_id='22222222-2222-4222-8222-222222222224',
        record_overrides={FIELD_SAMPLE_AREA_ID: area.id},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    body = json.dumps({
        FIELD_SURVEY_ID: survey.id,
        FIELD_WARNINGS_CONFIRMED: True,
    })
    url = reverse('ipso-upload-import-samples', args=[upload.id])

    first = writer_client.post(url, data=body, content_type='application/json')
    second = writer_client.post(url, data=body, content_type='application/json')

    assert first.status_code == 200
    assert second.status_code == 400
    assert TreeSample.objects.count() == 1


@override_settings(IPSO_SECRET='test-token')
def test_free_survey_detail_lists_only_unstructured_targets(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    structured, _area = _sample_survey(parcels[0], name='Structured target')
    free = Survey.objects.create(name='Free target')
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='57575757-5757-4575-8575-575757575757',
        record_overrides={FIELD_NUMBER: 1, FIELD_PRESERVED: False},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.get(reverse('ipso-upload-detail', args=[upload.id]))

    assert resp.status_code == 200
    targets = resp.json()['targets']
    assert targets == [{'id': free.id, 'label': f'{free.name} - {S.NO_SAMPLE_GRID}'}]
    assert all(target['id'] != structured.id for target in targets)


@override_settings(IPSO_SECRET='test-token')
def test_free_survey_import_rejects_structured_survey(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    structured, _area = _sample_survey(parcels[0], name='Structured free target')
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='58585858-5858-4585-8585-585858585858',
        record_overrides={FIELD_NUMBER: 1, FIELD_PRESERVED: False},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-free-survey', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: structured.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 400
    assert S.ERR_SURVEY_UNSTRUCTURED_REQUIRED in resp.json()[MESSAGE]
    assert TreeSample.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@override_settings(IPSO_SECRET='test-token')
def test_free_survey_import_warns_before_parcel_mismatch(
        writer_client, parcels, species, settings, tmp_path,
        import_parcel_map):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey = Survey.objects.create(name='Ipso free warning target')
    centers = import_parcel_map(parcels[0], parcels[1])
    gps = centers[parcels[1].id]
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='59595959-5959-4595-8595-595959595960',
        record_overrides={
            FIELD_NUMBER: 1,
            FIELD_PRESERVED: False,
            FIELD_H_MEASURED: True,
            FIELD_LAT: gps['lat'],
            FIELD_LON: gps['lon'],
        },
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = writer_client.post(
        reverse('ipso-upload-import-free-survey', args=[upload.id]),
        data=json.dumps({FIELD_SURVEY_ID: survey.id}),
        content_type='application/json',
    )

    assert resp.status_code == 409
    assert resp.json()[FIELD_WARNINGS] == [
        S.WARN_IMPORT_PARCEL_MISMATCH.format(
            1, f'{parcels[1].region.name} / {parcels[1].name}',
            f'{parcels[0].region.name} / {parcels[0].name}',
        ),
    ]
    assert TreeSample.objects.filter(sample__survey=survey).count() == 0

    confirmed = writer_client.post(
        reverse('ipso-upload-import-free-survey', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert confirmed.status_code == 200, confirmed.content
    assert TreeSample.objects.get(sample__survey=survey).parcel == parcels[0]


@override_settings(IPSO_SECRET='test-token')
def test_writer_imports_free_survey_upload_into_unstructured_survey(
        writer_client, writer_user, parcels, regions, eclasses, species,
        settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey = Survey.objects.create(name='Ipso free import target')
    coppice_parcel = Parcel.objects.create(
        name='Ipso-C', region=regions[0],
        eclass=next(e for e in eclasses if e.coppice),
        area_ha=Decimal('1.0'), intervention_interval=18,
        standards_per_ha=75,
    )
    payload = _upload_payload(
        [coppice_parcel], species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='59595959-5959-4595-8595-595959595959',
        record_overrides={
            FIELD_NUMBER: 1,
            FIELD_PRESERVED: False,
            FIELD_H_MEASURED: False,
            FIELD_HYPSO_PARAM_SET_ID: None,
            FIELD_NOTE: 'nota libera',
        },
    )
    payload[RECORDS].append({
        **payload[RECORDS][0],
        FIELD_CLIENT_RECORD_ID: '2',
        FIELD_PARCEL_ID: parcels[1].id,
        FIELD_NUMBER: 7,
        FIELD_PRESERVED: True,
        FIELD_H_MEASURED: True,
        FIELD_LAT: 38.61234,
        FIELD_LON: 16.22345,
    })
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    nonce = 'ipso-import-free-survey-test-nonce'
    resp = writer_client.post(
        reverse('ipso-upload-import-free-survey', args=[upload.id]),
        data=json.dumps({
            FIELD_SURVEY_ID: survey.id, FIELD_NONCE: nonce,
            FIELD_WARNINGS_CONFIRMED: True,
        }),
        content_type='application/json',
    )

    assert resp.status_code == 200, resp.content
    assert resp.json()[IMPORTED] == 2
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED
    assert upload.imported_by == writer_user
    assert upload.target_type == 'survey'
    assert upload.target_id == survey.id
    _assert_nonce_saved(writer_user, nonce)
    sample = Sample.objects.get(survey=survey)
    assert sample.sample_area is None
    assert sample.date == date(2026, 6, 17)
    rows = list(
        TreeSample.objects
        .select_related('tree', 'tree__species', 'parcel')
        .filter(sample=sample)
        .order_by('id')
    )
    assert len(rows) == 2
    assert rows[0].number == 1
    assert rows[0].preserved_number is None
    assert rows[0].parcel == coppice_parcel
    assert rows[0].tree.species == species[0]
    assert rows[0].tree.coppice is False
    assert rows[0].h_measured is False
    assert rows[0].lat == 38.51234
    assert rows[0].lon == 16.12345
    assert rows[0].acc_m == 5
    assert rows[0].operator == 'Mario Rossi'
    assert rows[0].note == 'nota libera'
    assert rows[0].volume_m3 is not None
    assert rows[1].number == 2
    assert rows[1].preserved_number == 7
    assert rows[1].parcel == parcels[1]
    assert rows[1].tree.coppice is False
    assert rows[1].h_measured is True
    assert rows[1].lat == 38.61234
    assert rows[1].lon == 16.22345


@override_settings(IPSO_SECRET='test-token')
def test_free_survey_import_rejects_second_submit_without_duplicate_samples(
        writer_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    survey = Survey.objects.create(name='Ipso free idempotent target')
    payload = _upload_payload(
        parcels, species, mode=IPSO_MODE_FREE_SURVEY,
        session_id='60606060-6060-4606-8606-606060606060',
        record_overrides={FIELD_NUMBER: 1, FIELD_PRESERVED: False},
    )
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])
    body = json.dumps({
        FIELD_SURVEY_ID: survey.id,
        FIELD_WARNINGS_CONFIRMED: True,
    })
    url = reverse('ipso-upload-import-free-survey', args=[upload.id])

    first = writer_client.post(url, data=body, content_type='application/json')
    second = writer_client.post(url, data=body, content_type='application/json')

    assert first.status_code == 200
    assert second.status_code == 400
    assert second.json()[MESSAGE] == S.IPSO_ERR_UPLOAD_NOT_RECEIVED
    assert Sample.objects.filter(survey=survey).count() == 1
    assert TreeSample.objects.filter(sample__survey=survey).count() == 1


@override_settings(IPSO_SECRET='test-token')
def test_import_rejects_reader(reader_client, parcels, species, settings, tmp_path):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    item = _harvest_item(parcels)
    payload = _upload_payload(parcels, species)
    assert _post_upload(Client(), payload).status_code == 200
    upload = IpsoUpload.objects.get(session_id=payload[SESSION][FIELD_SESSION_ID])

    resp = reader_client.post(
        reverse('ipso-upload-import-martellate', args=[upload.id]),
        data=json.dumps({'harvest_plan_item_id': item.id}),
        content_type='application/json',
    )

    assert resp.status_code == 403
    assert TreeMark.objects.count() == 0
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.RECEIVED


@pytest.mark.django_db
@override_settings(IPSO_SECRET='test-token')
def test_paged_point_survey_replays_and_previews_contiguous_segments(settings, tmp_path, writer_client, regions):
    settings.IPSO_INBOX_DIR = tmp_path
    session_id = 'c766fb79-575d-471c-82d5-7bd7408ff9bf'
    session = {
        'session_id': session_id, 'mode': 'points', 'schema_version': 1,
        'damaged': False, 'name': 'Pista nord', 'region_id': regions[0].pk,
    }
    segments = [session_id] * 501 + [None, '10000000-0000-4000-8000-000000000002',
                                        None, '10000000-0000-4000-8000-000000000003']
    fixes = [{
        'client_record_id': str(i + 1), 'date': '2026-11-18', 'segment': segment,
        'lat': 38.123456789, 'lon': 16.987654321, 'acc_m': 3.012345,
        'taken_at': '2026-11-18T09:00:00.123Z', 'note': '' if segment else 'Cancello',
    } for i, segment in enumerate(segments)]

    def send(offset, rows, csv_text='', **changes):
        return writer_client.post(reverse('ipso-upload-page'), {
            'session': session, 'records': rows, 'csv_text': csv_text,
            'offset': offset, 'total': len(fixes), 'transfer': 'a' * 64, **changes,
        }, content_type='application/json', HTTP_AUTHORIZATION='Bearer test-token',
            HTTP_X_IPSO_SESSION_ID=session_id)

    assert send(0, fixes[:501]).status_code == 422
    assert send(500, fixes[500:]).status_code == 409
    assert not IpsoUploadPage.objects.exists()
    first = send(0, fixes[:500], 'prima parte')
    assert first.json()['next_offset'] == 500
    # The legacy endpoint cannot publish just the prefix of an in-flight session.
    assert _post_upload(Client(), {'session': session, 'records': fixes[:1]}).status_code == 409
    assert not IpsoUpload.objects.exists()
    assert send(0, fixes[:500], 'prima parte').json() == first.json()
    assert send(0, fixes[:500], 'conflitto').status_code == 409
    assert send(500, fixes[500:], transfer='b' * 64).status_code == 409
    invalid = [fixes[0], *fixes[501:]]
    assert send(500, invalid).status_code == 409
    assert send(500, fixes[500:], ' seconda parte').status_code == 200
    assert send(0, fixes[:500], 'prima parte').json()['next_offset'] == len(fixes)
    assert send(500, fixes[500:], ' seconda parte').json()['duplicate']
    upload = IpsoUpload.objects.get()
    assert upload.record_count == 5
    assert not IpsoUploadPage.objects.exclude(body=None).exists()
    payload, err = ipso_views._read_staged_payload(upload)
    assert not err
    assert payload['records'] == fixes
    assert (Path(upload.inbox_path) / 'export.csv').read_text() == 'prima parte seconda parte'
    detail = writer_client.get(reverse('ipso-upload-detail', args=[upload.id])).json()
    assert detail['record_count'] == 5
    assert detail['session']['name'] == 'Pista nord'
    assert [r['fix_count'] for r in detail['records']] == [501, 1, 1, 1, 1]
    assert [r['note'] for r in detail['records']] == ['', 'Cancello', '', 'Cancello', '']
    assert detail['targets'] == []


@pytest.mark.django_db
@override_settings(IPSO_SECRET='test-token', IPSO_UPLOAD_MAX_RECORDS=1)
def test_paged_tree_upload_preserves_ids_and_imports_once(settings, tmp_path, writer_client, parcels, species):
    settings.IPSO_INBOX_DIR = tmp_path
    payload = _upload_payload(parcels, species)
    record = payload['records'][0]
    for offset, original_id in enumerate(['7', '11']):
        page = dict(payload, offset=offset, total=2, transfer='e' * 64,
                    records=[dict(record, client_record_id=original_id, number=offset + 1)])
        response = writer_client.post(reverse('ipso-upload-page'), page,
                                      content_type='application/json', HTTP_AUTHORIZATION='Bearer test-token')
        assert response.status_code == 200, response.content
    upload = IpsoUpload.objects.get()
    staged, error = ipso_views._read_staged_payload(upload)
    assert not error
    assert [r['client_record_id'] for r in staged['records']] == ['7', '11']
    item = _harvest_item(parcels)
    body = {'harvest_plan_item_id': item.pk, 'nonce': 'page-import'}
    url = reverse('ipso-upload-import-martellate', args=[upload.pk])
    for _ in range(2):
        response = writer_client.post(url, body, content_type='application/json')
        assert response.status_code == 200, response.content
    assert TreeMark.objects.filter(harvest_plan_item=item).count() == 2


@override_settings(IPSO_SECRET='test-token', IPSO_UPLOAD_MAX_RECORDS=1)
def test_paged_observations_preserve_photos(settings, tmp_path, parcels, writer_client):
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    settings.OBSERVATION_MEDIA_DIR = tmp_path / 'media'
    category = ObservationCategory.objects.get(name='viabilità')
    payload = _observation_payload(parcels[0], category)
    for offset in range(2):
        photo_id = f'photo-{offset}'
        record = dict(payload[RECORDS][0], client_record_id=str(offset + 1),
                      photos=[{FIELD_CLIENT_PHOTO_ID: photo_id, FIELD_CHECKSUM: hashlib.sha256(JPEG_BYTES).hexdigest()}])
        page = dict(payload, records=[record], offset=offset, total=2, transfer='b' * 64)
        missing = _post_multipart_upload(Client(), page, {}, route='ipso-upload-page')
        assert missing.status_code == 422
        files = {'photo:' + photo_id: SimpleUploadedFile('campo.jpg', JPEG_BYTES, content_type='image/jpeg')}
        response = _post_multipart_upload(Client(), page, files, route='ipso-upload-page')
        assert response.status_code == 200, response.content
    upload = IpsoUpload.objects.get()
    for offset in range(2):
        assert (Path(upload.inbox_path) / 'photos' / f'photo-{offset}').read_bytes() == JPEG_BYTES
    response = writer_client.post(reverse('ipso-upload-import-observations', args=[upload.id]),
                                  {}, content_type='application/json')
    assert response.status_code == 200, response.content
    assert ObservationPhoto.objects.filter(observation__upload_session_id=upload.session_id).count() == 2


@pytest.fixture
def send_photo_page(parcels, settings, tmp_path):
    settings.IPSO_SECRET = 'test-token'
    settings.IPSO_INBOX_DIR = tmp_path / 'inbox'
    category = ObservationCategory.objects.create(name='Paged upload test')
    payload = _observation_payload(parcels[0], category)

    def send(offset, *, record_id=None, photo_id=None, session_id=None):
        photo_id = photo_id or f'photo-{offset}'
        record = dict(payload[RECORDS][0], client_record_id=record_id or str(offset),
                      photos=[{FIELD_CLIENT_PHOTO_ID: photo_id}])
        session = dict(payload[SESSION], session_id=session_id) if session_id else payload[SESSION]
        page = dict(payload, session=session, offset=offset, total=3, transfer='c' * 64,
                    records=[record], csv_text=f'{offset};viabilità\r\n')
        files = {'photo:' + photo_id: SimpleUploadedFile('campo.jpg', JPEG_BYTES, 'image/jpeg')}
        return _post_multipart_upload(Client(), page, files, route='ipso-upload-page')

    return send


def _assert_complete_photo_upload(upload):
    root = Path(upload.inbox_path)
    payload, error = ipso_staging.read_staged_payload(upload)
    assert not error
    assert [row[FIELD_CLIENT_RECORD_ID] for row in payload[RECORDS]] == ['0', '1', '2']
    assert (root / 'export.csv').read_bytes() == ''.join(f'{i};viabilità\r\n' for i in range(3)).encode()
    assert (root / IPSO_UPLOAD_FILE_READY).read_text().strip() == upload.checksum
    for i in range(3):
        assert (root / 'photos' / f'photo-{i}').read_bytes() == JPEG_BYTES


@pytest.mark.parametrize('legacy', [False, True])
def test_pending_categories_protected_from_delete_through_upload(send_photo_page, admin_client, legacy):
    category = ObservationCategory.objects.get(name='Paged upload test')
    url = '/api/impostazioni/observation-categories/'
    payload = {'row_id': category.pk, 'version': category.version}
    assert send_photo_page(0).status_code == 200
    if legacy:
        IpsoUploadPage.objects.update(category_ids=None)

    def check_protected(reason):
        response = admin_client.post(url + 'delete/', payload, content_type='application/json')
        assert response.status_code == 400 and response.json()['message'] == reason
        rows = admin_client.get(url + 'data/').json()['rows']
        assert next(row[-1] for row in rows if row[0] == category.pk) == reason

    check_protected(S.OBSERVATION_CATEGORY_PENDING)
    assert send_photo_page(1).status_code == send_photo_page(2).status_code == 200
    upload = IpsoUpload.objects.get()
    assert upload.category_ids == [category.pk]
    if legacy:
        IpsoUpload.objects.update(category_ids=None)
    check_protected(S.OBSERVATION_CATEGORY_PENDING)
    if legacy:
        (Path(upload.inbox_path) / 'upload.json').unlink()
        check_protected(S.OBSERVATION_CATEGORY_UNVERIFIED)
    assert admin_client.post(reverse('ipso-upload-reject', args=[upload.pk]),
                             {'reason': 'Prova'}, content_type='application/json').status_code == 200
    assert admin_client.post(url + 'delete/', payload, content_type='application/json').status_code == 200


def test_duplicate_identifiers_reject_the_intermediate_page_before_ack(send_photo_page):
    assert send_photo_page(0).json()['next_offset'] == 1
    for changes in ({'record_id': '0'}, {'photo_id': 'photo-0'}):
        assert send_photo_page(1, **changes).status_code == 409
        assert list(IpsoUploadPage.objects.values_list('offset', flat=True)) == [0]
        assert IpsoPendingIdentifier.objects.count() == 2
        assert send_photo_page(0).json()['next_offset'] == 1
    assert send_photo_page(1).json()['next_offset'] == 2
    assert send_photo_page(2).json()['next_offset'] == 3
    _assert_complete_photo_upload(IpsoUpload.objects.get())
    assert not IpsoPendingIdentifier.objects.exists()


@pytest.mark.parametrize('missing', ['upload.json', 'upload.sha256', 'upload.ready', 'export.csv',
                                     'photos/photo-1', 'whole directory', 'corrupt JSON', 'empty marker'])
def test_replay_repairs_files_and_preserves_review(send_photo_page, missing, admin_client):
    for i in range(3):
        assert send_photo_page(i).status_code == 200
    upload = IpsoUpload.objects.get()
    assert admin_client.post(reverse('ipso-upload-mode', args=[upload.pk]), {
        FIELD_MODE: IPSO_MODE_FREE_SURVEY,
    }, content_type='application/json').status_code == 200
    upload.refresh_from_db()
    original_state = IpsoUpload.objects.values().get()
    history_count = upload.history.count()
    root = Path(upload.inbox_path)
    if missing == 'whole directory':
        shutil.rmtree(root)
    elif missing == 'corrupt JSON':
        (root / 'upload.json').write_bytes(b'{}')
    elif missing == 'empty marker':
        (root / IPSO_UPLOAD_FILE_READY).write_bytes(b'')
    else:
        (root / missing).unlink()
    # A matching receipt already established that the references were valid.
    ObservationCategory.objects.get(name='Paged upload test').delete()
    for offset, expected in [(2, 0), (0, 1), (0, 1), (1, 3)]:
        response = send_photo_page(offset)
        assert response.status_code == 200, response.content
        assert response.json()['next_offset'] == expected
        if expected < 3:
            assert response.json()['recovering']
            assert 'duplicate' not in response.json()
    assert response.json()['duplicate']
    assert not IpsoUploadPage.objects.filter(body__isnull=False).exists()
    assert IpsoUpload.objects.values().get() == original_state
    assert upload.history.count() == history_count
    _assert_complete_photo_upload(upload)
    assert send_photo_page(0).json()['next_offset'] == 3


def test_repair_after_import_keeps_domain_rows_and_import_history(send_photo_page, writer_client, settings, tmp_path):
    settings.OBSERVATION_MEDIA_DIR = tmp_path / 'media'
    for offset in range(3):
        assert send_photo_page(offset).status_code == 200
    upload = IpsoUpload.objects.get()
    response = writer_client.post(reverse('ipso-upload-import-observations', args=[upload.pk]),
                                  {}, content_type='application/json')
    assert response.status_code == 200, response.content
    upload.refresh_from_db()
    assert upload.state == IpsoUploadState.IMPORTED
    history = upload.history.count()
    imported = list(Observation.objects.filter(upload_session_id=upload.session_id)
                    .order_by('pk').values_list('pk', flat=True))
    assert len(imported) == 3
    (Path(upload.inbox_path) / 'photos' / 'photo-2').unlink()
    for offset in range(3):
        assert send_photo_page(offset).json()['next_offset'] == offset + 1
    upload.refresh_from_db()
    _assert_complete_photo_upload(upload)
    assert upload.state == IpsoUploadState.IMPORTED
    assert upload.history.count() == history
    assert list(Observation.objects.filter(upload_session_id=upload.session_id)
                .order_by('pk').values_list('pk', flat=True)) == imported


@pytest.mark.django_db(transaction=True)
def test_final_commit_failure_after_rename_is_recoverable(send_photo_page, monkeypatch, settings):
    for i in range(2):
        assert send_photo_page(i).status_code == 200

    def fail_commit():
        assert list(settings.IPSO_INBOX_DIR.rglob(IPSO_UPLOAD_FILE_READY))
        raise OperationalError('final commit unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(connection, '_commit', fail_commit)
        with pytest.raises(OperationalError, match='final commit unavailable'):
            send_photo_page(2)
    assert not IpsoUpload.objects.exists()
    assert list(IpsoUploadPage.objects.order_by('offset').values_list('offset', flat=True)) == [0, 1]
    assert IpsoPendingIdentifier.objects.count() == 4
    assert send_photo_page(0).json()['next_offset'] == 2
    assert send_photo_page(2).json()['duplicate'] is False
    _assert_complete_photo_upload(IpsoUpload.objects.get())
    assert not IpsoPendingIdentifier.objects.exists()
    assert not IpsoUploadPage.objects.filter(body__isnull=False).exists()


@pytest.mark.django_db(transaction=True)
def test_two_overlapping_final_pages_publish_one_session(send_photo_page, tmp_path, monkeypatch):
    for offset in (0, 1):
        assert send_photo_page(offset).status_code == 200
    database = tmp_path / 'page-concurrency.sqlite3'
    with closing(sqlite3.connect(database)) as snapshot:
        connection.connection.backup(snapshot)
    monkeypatch.setitem(connections.databases, 'default', {**connection.settings_dict, 'NAME': str(database)})

    first_assembling = threading.Event()
    second_inserting = threading.Event()
    assemble = upload_pages._assemble

    def wait_for_retry(*args):
        first_assembling.set()
        assert second_inserting.wait(10)
        return assemble(*args)

    monkeypatch.setattr(upload_pages, '_assemble', wait_for_retry)

    def send_final(second=False):
        def observe(execute, sql, params, many, context):
            if second and sql.startswith('INSERT INTO "ipso_ipsouploadpage"'):
                second_inserting.set()
            return execute(sql, params, many, context)
        try:
            with connections['default'].execute_wrapper(observe):
                response = send_photo_page(2)
                assert response.status_code == 200, response.content
                upload = IpsoUpload.objects.get()
                _assert_complete_photo_upload(upload)
                assert upload.history.count() == 1
                assert IpsoUploadPage.objects.filter(upload=upload, body=None).count() == 3
                return response.json()
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(send_final)
        assert first_assembling.wait(10)
        second = pool.submit(send_final, True)
        created, replay = first.result(10), second.result(10)
    assert created['duplicate'] is False
    assert replay == {**created, 'duplicate': True}
    assert replay['next_offset'] == 3


def test_upgrade_reserves_ids_from_preexisting_page_bodies(send_photo_page):
    assert send_photo_page(0).status_code == 200
    IpsoPendingIdentifier.objects.all().delete()  # state before migration 0007
    migration = importlib.import_module('apps.ipso.migrations.0007_pending_identifiers')
    migration.index_pending_pages(apps, connection.schema_editor())
    assert set(IpsoPendingIdentifier.objects.values_list('kind', 'value')) == {
        ('record', '0'), ('photo', 'photo-0'),
    }
    assert send_photo_page(1, photo_id='photo-0').status_code == 409
    assert send_photo_page(1).json()['next_offset'] == 2


def test_expired_repair_and_incomplete_upload_release_temporary_data(send_photo_page):
    for i in range(3):
        assert send_photo_page(i).status_code == 200
    upload = IpsoUpload.objects.get()
    (Path(upload.inbox_path) / 'export.csv').unlink()
    assert send_photo_page(0).json()['recovering']
    abandoned = '90000000-0000-4000-8000-000000000001'
    active = '90000000-0000-4000-8000-000000000002'
    assert send_photo_page(0, session_id=abandoned).status_code == 200
    IpsoUploadPage.objects.all().update(received_at=datetime.now(dt_timezone.utc) - timedelta(days=31))
    assert send_photo_page(0, session_id=active).status_code == 200
    assert not IpsoUploadPage.objects.filter(session_id=abandoned).exists()
    assert not IpsoPendingIdentifier.objects.filter(session_id=abandoned).exists()
    assert IpsoUploadPage.objects.filter(upload=upload, body=None).count() == 3
    assert IpsoPendingIdentifier.objects.filter(session_id=active).count() == 2
    for i in range(3):
        assert send_photo_page(i).json()['next_offset'] == i + 1
    _assert_complete_photo_upload(upload)
