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


def test_worker_inspects_zip_and_deduplicates_geometry(client, writer_user):
    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        archive.writestr('folder/model.tif', dtm_bytes())
        archive.writestr('folder/metadata.xml', '<metadata><title>DTM</title></metadata>')
    key, _ = upload(client, writer_user, raw.getvalue(), 'DTM.zip')
    assert client.post(f'{API}{key}/inspect/', {}, content_type='application/json').status_code == 202
    assert imports.process_pending()
    state = client.get(f'{API}{key}/').json()
    assert state['state'] == 'review'
    assert len(state['result']['rasters']) == 1
    assert state['result']['rasters'][0]['crs'] == 'EPSG:4326'
    assert state['result']['metadata_files']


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
