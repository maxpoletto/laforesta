"""Bounded private uploads, hostile archives and raster inspection."""
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from apps.base.models import TerrainImport
from apps.bosco import terrain_imports as imports

pytestmark = pytest.mark.django_db
API = '/api/impostazioni/terrain/imports/'


def dtm_bytes(crs='EPSG:4326'):
    with MemoryFile() as file:
        with file.open(driver='GTiff', count=1, dtype='float32', width=8, height=8,
                       crs=crs, transform=from_origin(16, 38, .00001, .00001), nodata=-9999) as output:
            output.write(np.arange(64, dtype='float32').reshape(8, 8), 1)
        return file.read()


def upload(client, user, raw, filename='terrain.tif'):
    client.force_login(user)
    key, file_id = str(uuid4()), str(uuid4())
    response = client.post(API, {'id': key, 'files': [{'id': file_id, 'name': filename, 'size': len(raw)}]},
                           content_type='application/json')
    assert response.status_code == 201
    url = f'{API}{key}/files/{file_id}/?offset=0'
    assert client.put(url, raw, content_type='application/octet-stream').status_code == 200
    return key, url


def test_chunk_retries_validate_bytes_and_uploads_are_private(client, writer_user, reader_user):
    raw = dtm_bytes()
    key, url = upload(client, writer_user, raw)
    assert client.put(url, raw, content_type='application/octet-stream').status_code == 200
    assert client.put(url, b'wrong', content_type='application/octet-stream').status_code == 400
    client.force_login(reader_user)
    assert client.get(f'{API}{key}/').status_code == 403
    assert client.put(url, raw, content_type='application/octet-stream').status_code == 403


@pytest.mark.parametrize('suffix', ['.tif', '.TIFF'])
def test_worker_inspects_zip_and_deduplicates_geometry(client, writer_user, suffix):
    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        archive.writestr('folder/metadata.xml', '<metadata><title>DTM</title></metadata>')
        archive.writestr('folder/model' + suffix, dtm_bytes())
    key, _ = upload(client, writer_user, raw.getvalue(), 'DTM.zip')
    assert client.post(f'{API}{key}/inspect/', {}, content_type='application/json').status_code == 202
    assert imports.process_pending()
    state = client.get(f'{API}{key}/').json()
    assert state['state'] == 'review'
    assert len(state['result']['rasters']) == 1
    assert state['result']['rasters'][0]['crs'] == 'EPSG:4326'
    assert state['result']['metadata_files']


@pytest.mark.parametrize('entries', [
    [],
    [('readme.txt', b'Not terrain'), ('metadata.xml', b'<metadata/>')],
    [('folder.tif/', b''), ('nested/metadata.xml', b'<metadata/>')],
    [('readme.txt', b'Not terrain'), ('application.php', b'Not a raster')],
    [('metadata.xml', b'<metadata/>'), ('../model.tif', b'Not safe')],
])
def test_invalid_zip_is_rejected_before_opening_any_member(client, writer_user, monkeypatch, entries):
    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        for name, content in entries:
            archive.writestr(name, content)
    key, _ = upload(client, writer_user, raw.getvalue(), 'invalid.zip')
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')

    def unexpected(*args, **kwargs):
        pytest.fail('ZIP members must not be decompressed before validating the file listing')

    monkeypatch.setattr(ZipFile, 'open', unexpected)
    assert imports.process_pending()
    assert TerrainImport.objects.get(pk=key).state == 'failed'
    assert not list((imports.directory(key) / 'inspection').iterdir())


def test_idle_worker_processes_new_import_within_two_seconds(client, writer_user, monkeypatch):
    from django.core.management import call_command
    from apps.bosco.management.commands import run_terrain_worker as worker

    key, _ = upload(client, writer_user, b'Not a ZIP', 'invalid.zip')
    waits = []

    class StopWorker(Exception):
        pass

    def idle(seconds):
        if waits:
            raise StopWorker
        waits.append(seconds)
        assert client.post(f'{API}{key}/inspect/', {}, content_type='application/json').status_code == 202

    monkeypatch.setattr(worker.time, 'sleep', idle)
    monkeypatch.setattr(worker.terrain_queue, 'schedule', lambda now: None)
    monkeypatch.setattr(worker.satellite_refresh, 'prune', lambda now: None)
    with pytest.raises(StopWorker):
        call_command('run_terrain_worker')
    assert TerrainImport.objects.get(pk=key).state == 'failed'
    assert sum(waits) <= 2, 'An idle worker must pick up the queued inspection promptly'


@pytest.mark.parametrize('name', ['../outside.tif', '/absolute.tif', 'a\\outside.tif'])
def test_archive_paths_are_rejected(client, writer_user, name):
    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        archive.writestr(name, dtm_bytes())
    key, _ = upload(client, writer_user, raw.getvalue(), 'bad.zip')
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    assert TerrainImport.objects.get(pk=key).state == 'failed'


def test_missing_crs_can_be_corrected_without_reupload(client, writer_user):
    key, _ = upload(client, writer_user, dtm_bytes(None))
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    assert TerrainImport.objects.get(pk=key).state == 'review'
    assert TerrainImport.objects.get(pk=key).result['errors']
    client.post(f'{API}{key}/inspect/', {'epsg': '4326'}, content_type='application/json')
    imports.process_pending()
    assert not TerrainImport.objects.get(pk=key).result['errors']


def test_corrupt_archive_and_expanded_limit_fail_cleanly(client, writer_user, monkeypatch):
    key, _ = upload(client, writer_user, b'not a zip', 'bad.zip')
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    assert TerrainImport.objects.get(pk=key).state == 'failed'

    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        archive.writestr('model.tif', dtm_bytes())
    key, _ = upload(client, writer_user, raw.getvalue(), 'large.zip')
    monkeypatch.setattr(imports, 'MAX_EXTRACT_BYTES', 10)
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    assert TerrainImport.objects.get(pk=key).state == 'failed'


def test_acceptance_reuses_sources_and_queues_only_intersecting_forests(client, writer_user, parcels):
    from shapely.geometry import box, mapping
    from apps.base.models import MapFeature, TerrainDataset, TerrainRefresh, TerrainSource

    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 37.999, 16.001, 38.001)))
    for name in ['First DTM', 'Same DTM']:
        key, _ = upload(client, writer_user, dtm_bytes())
        client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
        imports.process_pending()
        response = client.post(f'{API}{key}/accept/', {'name': name, 'provider': 'MASE'},
                               content_type='application/json')
        assert response.status_code == 202
        imports.process_pending()
        accepted = TerrainImport.objects.get(pk=key)
        assert accepted.state == 'accepted'
        assert not imports.directory(key).exists()
        assert client.post(f'{API}{key}/accept/', {}, content_type='application/json').status_code == 200
    assert TerrainSource.objects.count() == 1
    assert TerrainDataset.objects.count() == 2
    job = TerrainRefresh.objects.get()
    assert job.region_id == parcels[0].region_id and job.terrain_only


def test_review_retains_form_metadata_for_resuming_without_a_license_field(client, writer_user):
    from apps.base.models import TerrainDataset

    key, _ = upload(client, writer_user, dtm_bytes())
    metadata = {'name': 'My DTM', 'provider': 'MASE', 'acquired': '2026-12-01', 'epsg': '4326'}
    assert client.post(f'{API}{key}/inspect/', metadata, content_type='application/json').status_code == 202
    imports.process_pending()
    resumed = client.get(API).json()
    assert resumed['options'] == {'name': 'My DTM', 'provider': 'MASE', 'acquired': '2026-12-01', 'crs': 'EPSG:4326'}
    assert client.post(f'{API}{key}/accept/', {'license': 'obsolete field'},
                       content_type='application/json').status_code == 202
    imports.process_pending()
    accepted = TerrainDataset.objects.get().current_revision.metadata
    assert accepted['provider'] == 'MASE'
    assert accepted['acquired'] == '2026-12-01'
    assert 'license' not in accepted


@pytest.mark.parametrize('field', ['name', 'provider', 'acquired'])
def test_inspection_rejects_invalid_form_metadata(client, writer_user, field):
    key, _ = upload(client, writer_user, dtm_bytes())
    assert client.post(f'{API}{key}/inspect/', {field: ['invalid']},
                       content_type='application/json').status_code == 400


def test_overlapping_sources_require_an_explicit_choice(client, writer_user, parcels):
    key, _ = upload(client, writer_user, dtm_bytes())
    client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    row = TerrainImport.objects.get(pk=key)
    row.result['rasters'][0]['overlaps'] = ['Other terrain']
    row.save()
    assert client.post(f'{API}{key}/accept/', {'name': 'New'}, content_type='application/json').status_code == 400
    assert client.post(f'{API}{key}/accept/', {'name': 'New', 'preference': 'existing'},
                       content_type='application/json').status_code == 202


def test_terrain_only_job_never_starts_satellite_work(parcels, monkeypatch):
    from django.utils import timezone
    from shapely.geometry import box, mapping
    from apps.base.models import MapFeature
    from apps.bosco import satellite_refresh, terrain_builder, terrain_queue

    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    terrain_queue.enqueue(parcels[0].region_id, terrain_only=True)
    monkeypatch.setattr(terrain_builder, 'build', lambda *args: None)
    monkeypatch.setattr(satellite_refresh, 'load_credentials', lambda: None)
    def unexpected(*args):
        pytest.fail('A DTM-only refresh must not start satellite work')
    monkeypatch.setattr(satellite_refresh, 'build', unexpected)
    satellite_refresh.refresh(terrain_queue.claim(), timezone.now())


def test_inspection_actions_honor_nonce_replays(client, writer_user):
    from apps.base.models import UsedNonce

    key, _ = upload(client, writer_user, dtm_bytes())
    body = {'nonce': str(uuid4())}
    url = f'{API}{key}/inspect/'
    first = client.post(url, body, content_type='application/json')
    assert first.status_code == 202
    imports.process_pending()
    replay = client.post(url, body, content_type='application/json')
    assert replay.status_code == 200 and replay.json() == first.json()
    assert TerrainImport.objects.get(pk=key).state == 'review'
    assert UsedNonce.objects.filter(nonce=body['nonce']).exists()


def test_chunk_resume_ignores_uncommitted_file_tail(client, writer_user):
    raw = dtm_bytes()
    key, url = upload(client, writer_user, raw)
    row = TerrainImport.objects.get(pk=key)
    committed = len(raw) // 2
    row.files[0]['offset'] = committed
    row.save()
    assert client.put(url.replace('offset=0', f'offset={committed + 1}'), b'x',
                      content_type='application/octet-stream').status_code == 400
    assert client.put(url.replace('offset=0', f'offset={committed}'), raw[committed:committed + 5],
                      content_type='application/octet-stream').json()['offset'] == committed + 5
    file = imports.directory(key) / row.files[0]['id']
    assert file.read_bytes() == raw[:committed + 5]


def test_queued_import_rechecks_sources_accepted_after_its_review(client, writer_user):
    from apps.base.models import TerrainDataset

    keys = []
    for suffix in (b'', b'second source'):
        key, _ = upload(client, writer_user, dtm_bytes() + suffix)
        client.post(f'{API}{key}/inspect/', {}, content_type='application/json')
        imports.process_pending()
        keys.append(key)
    for index, key in enumerate(keys):
        response = client.post(f'{API}{key}/accept/', {'name': f'DTM {index}'}, content_type='application/json')
        assert response.status_code == 202
    imports.process_pending()
    imports.process_pending()
    assert TerrainDataset.objects.count() == 1
    second = TerrainImport.objects.get(pk=keys[1])
    assert second.state == 'review'
    assert second.result['errors']
    assert client.post(f'{API}{keys[1]}/accept/', {'name': 'DTM 1'},
                       content_type='application/json').status_code == 400
    client.post(f'{API}{keys[1]}/inspect/', {}, content_type='application/json')
    imports.process_pending()
    second.refresh_from_db()
    assert second.result['rasters'][0]['overlaps'] == ['DTM 0']
