"""Accepted terrain sources are durable before SQLite references them."""
import hashlib
from io import BytesIO

import pytest

from apps.bosco import terrain_storage as storage


pytestmark = pytest.mark.django_db


def test_source_deduplication_and_dataset_history(settings, tmp_path, writer_user):
    settings.TERRAIN_DIR = tmp_path / 'terrain'
    raw = b'validated raster bytes'
    source = storage.store_source(BytesIO(raw))
    assert source.pk == hashlib.sha256(raw).hexdigest()
    assert storage.source_path(source.pk).read_bytes() == raw
    assert storage.store_source(BytesIO(raw)).pk == source.pk
    dataset = storage.accept_dataset('First terrain', [{'source': source.pk, 'filename': 'tile.tif',
                                                       'bounds': [16, 38, 17, 39], 'resolution': 1}],
                                     {'provider': 'MASE'}, writer_user)
    first = dataset.current_revision_id
    storage.accept_dataset('First terrain', [], {'provider': 'Corrected'}, writer_user, dataset=dataset)
    dataset.refresh_from_db()
    assert dataset.current_revision_id != first
    assert dataset.revisions.get(pk=first).rasters[0]['source'] == source.pk
    assert dataset.history.count() == 2
    assert storage.dataset_path(first).joinpath('manifest.json').is_file()


def test_sync_failure_never_commits_source(settings, tmp_path, monkeypatch):
    from apps.base.models import TerrainSource

    settings.TERRAIN_DIR = tmp_path / 'terrain'
    def fail(_):
        raise OSError('disk failure')
    monkeypatch.setattr(storage, 'sync_tree', fail)
    with pytest.raises(OSError):
        storage.store_source(BytesIO(b'new data'))
    assert not TerrainSource.objects.exists()


def test_paths_cannot_escape_terrain_store(settings, tmp_path):
    settings.TERRAIN_DIR = tmp_path / 'terrain'
    with pytest.raises(ValueError):
        storage.source_path('../db.sqlite3')
