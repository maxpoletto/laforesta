"""Terrain sources and provider metadata survive backup; tile caches do not."""
import hashlib
import json
import runpy
import sqlite3
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'bin' / 'backup'


def terrain_data(tmp_path):
    root = tmp_path / 'data'
    terrain = root / 'terrain'
    source = b'original elevation samples'
    checksum = hashlib.sha256(source).hexdigest()
    path = terrain / 'sources' / f'{checksum}.tif'
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    revision = str(uuid4())
    metadata_bytes = b'<metadata>DTM provider</metadata>'
    metadata_hash = hashlib.sha256(metadata_bytes).hexdigest()
    dataset = terrain / 'datasets' / revision
    (dataset / 'metadata').mkdir(parents=True)
    (dataset / 'metadata' / metadata_hash).write_bytes(metadata_bytes)
    rasters = [{'source': checksum}]
    metadata = {'files': [{'filename': 'provider.xml', 'checksum': metadata_hash}]}
    (dataset / 'manifest.json').write_text(json.dumps({'rasters': rasters, 'metadata': metadata}))
    (terrain / 'prepared').mkdir()
    (terrain / 'prepared' / 'cache.tif').write_bytes(b'derived')
    with sqlite3.connect(root / 'db.sqlite3') as db:
        db.execute('CREATE TABLE base_terrainsource (checksum TEXT, size INTEGER)')
        db.execute('CREATE TABLE base_terraindatasetrevision (id TEXT, rasters TEXT, metadata TEXT)')
        db.execute('INSERT INTO base_terrainsource VALUES (?,?)', (checksum, len(source)))
        db.execute('INSERT INTO base_terraindatasetrevision VALUES (?,?,?)', (revision.replace('-', ''), json.dumps(rasters), json.dumps(metadata)))
    return root, path


def test_terrain_backup_restore(tmp_path):
    backup = runpy.run_path(str(SCRIPT))
    data, source = terrain_data(tmp_path)
    directory = tmp_path / 'backups'
    directory.mkdir()
    archive = backup['create_backup'](data_dir=data, backup_dir=directory, instance='test', reason='test',
                                      now=datetime.now(timezone.utc), include_ipso_inbox=True)
    with tarfile.open(archive) as tar:
        assert f'terrain/sources/{source.name}' in tar.getnames()
        assert not any('/prepared/' in name for name in tar.getnames())
    restored = backup['restore_backup'](archive, tmp_path / 'restored')
    assert (restored / 'terrain' / 'sources' / source.name).read_bytes() == source.read_bytes()


@pytest.mark.parametrize('problem', ['missing', 'corrupt'])
def test_invalid_terrain_source_prevents_backup_publication(tmp_path, problem):
    backup = runpy.run_path(str(SCRIPT))
    data, source = terrain_data(tmp_path)
    if problem == 'missing':
        source.unlink()
    else:
        source.write_bytes(b'changed elevation samples!')
    directory = tmp_path / 'backups'
    directory.mkdir()
    with pytest.raises(SystemExit):
        backup['create_backup'](data_dir=data, backup_dir=directory, instance='test', reason='test',
                                 now=datetime.now(timezone.utc), include_ipso_inbox=True)
    assert not list(directory.glob('*.tar.gz'))
