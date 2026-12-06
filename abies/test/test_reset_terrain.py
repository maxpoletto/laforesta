"""Local terrain resets preserve domain data and retain a consistent backup."""
import fcntl
import runpy
import sqlite3
import subprocess
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pytest
from django.db import connection, connections, OperationalError

from apps.base.models import (
    DigestStatus, SatelliteRevision, SatelliteSeason, TerrainDataset,
    TerrainDatasetRevision, TerrainImport, TerrainRefresh, TerrainRevision, TerrainSource,
)
from apps.bosco import terrain_storage


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'bin' / 'reset-terrain.py'


@pytest.fixture
def reset_data(transactional_db, settings, tmp_path, parcels, writer_user, monkeypatch):
    # The command requires a real SQLite file so its backup includes WAL data.
    original = connections['default']
    database = tmp_path / 'db.sqlite3'
    connection.ensure_connection()
    with closing(sqlite3.connect(database)) as target:
        connection.connection.backup(target)
    monkeypatch.setitem(connections.databases, 'default', {**original.settings_dict, 'NAME': str(database)})
    del connections['default']
    settings.ABIES_INSTANCE = 'local'
    settings.DATA_DIR = tmp_path
    settings.TERRAIN_DIR = tmp_path / 'custom-terrain'
    settings.SATELLITE_DIR = tmp_path / 'satellite'
    settings.SATELLITE_DIR.mkdir()
    (settings.SATELLITE_DIR / 'imagery.tif').write_bytes(b'keep satellite imagery')
    region = parcels[0].region
    satellite = SatelliteRevision.objects.create(region=region)
    SatelliteSeason.objects.create(region=region, start='2026-06-01', date='2026-07-01', geometry='keep')
    terrain = TerrainRevision.objects.create(region=region, fingerprint='old', manifest={})
    for resolution in [1, 10]:
        source = terrain_storage.store_source(BytesIO(f'{resolution} m elevation'.encode()))
        terrain_storage.accept_dataset(f'DTM {resolution}', [{'source': source.pk, 'resolution': resolution}], {})
    TerrainRefresh.objects.create(region=region, revision=satellite, terrain_revision=terrain,
                                  source='keep map signature', state=TerrainRefresh.State.CURRENT,
                                  searched_through='2026-06-01')
    TerrainImport.objects.create(user=writer_user, state='review')
    for name in ['prepared/cache.tif', 'regions/test/tiles.png', '.uploads/test/chunk']:
        path = settings.TERRAIN_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    DigestStatus.objects.update_or_create(name='audit', defaults={'stale': False})
    try:
        yield {'root': settings.TERRAIN_DIR, 'database': database, 'satellite': satellite,
               'region': region, 'parcels': parcels,
               'history': set(TerrainDataset.history.values_list('history_id', flat=True))}
    finally:
        connections['default'].close()
        connections['default'] = original


def command():
    return runpy.run_path(str(SCRIPT))


def assert_original(data):
    assert TerrainDataset.objects.count() == 2
    assert TerrainDatasetRevision.objects.count() == 2
    assert TerrainSource.objects.count() == 2
    assert TerrainImport.objects.count() == 1
    assert TerrainRefresh.objects.get().terrain_revision_id is not None
    assert TerrainRefresh.objects.get().state == TerrainRefresh.State.CURRENT
    assert all(row.current_revision_id for row in TerrainDataset.objects.all())
    assert data['root'].joinpath('sources').is_dir()
    assert {path.read_bytes() for path in (data['root'] / 'sources').glob('*.tif')} == {
        b'1 m elevation', b'10 m elevation',
    }


def test_reset_retains_sqlite_and_files_but_preserves_satellite_and_parcels(reset_data, settings):
    data = reset_data
    files = {p.relative_to(data['root']): p.read_bytes() for p in data['root'].rglob('*') if p.is_file()}
    backup = command()['reset_terrain']()
    assert not data['root'].exists()
    assert {p.relative_to(backup / 'terrain'): p.read_bytes() for p in (backup / 'terrain').rglob('*')
            if p.is_file()} == files
    with closing(sqlite3.connect(backup / 'db.sqlite3')) as db:
        assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        assert db.execute('SELECT COUNT(*) FROM base_terraindataset').fetchone() == (2,)
        assert db.execute('SELECT COUNT(*) FROM base_terrainsource').fetchone() == (2,)
        assert db.execute('SELECT terrain_revision_id FROM base_terrainrefresh').fetchone()[0]
    assert (backup.stat().st_mode & 0o777) == 0o700
    assert ((backup / 'db.sqlite3').stat().st_mode & 0o777) == 0o600
    assert all(not model.objects.exists() for model in
               [TerrainDataset, TerrainDatasetRevision, TerrainSource, TerrainImport, TerrainRevision])
    job = TerrainRefresh.objects.get()
    assert job.terrain_revision_id is None
    assert job.revision_id == data['satellite'].pk
    assert job.source == 'keep map signature'
    assert str(job.searched_through) == '2026-06-01'
    assert job.state == TerrainRefresh.State.QUEUED and job.terrain_only
    assert SatelliteRevision.objects.count() == SatelliteSeason.objects.count() == 1
    assert all(type(parcel).objects.filter(pk=parcel.pk).exists() for parcel in data['parcels'])
    assert (settings.SATELLITE_DIR / 'imagery.tif').read_bytes() == b'keep satellite imagery'
    assert DigestStatus.objects.get(name='audit').stale
    assert data['history'] <= set(TerrainDataset.history.values_list('history_id', flat=True))


@pytest.mark.parametrize('instance', ['dev', 'prod'])
def test_reset_refuses_hosted_instances_before_backup(reset_data, settings, instance):
    settings.ABIES_INSTANCE = instance
    with pytest.raises(ValueError, match='local'):
        command()['reset_terrain']()
    assert_original(reset_data)
    assert not list(reset_data['root'].parent.glob('.terrain-reset-*'))


def test_reset_tolerates_missing_terrain_files(reset_data):
    import shutil
    shutil.rmtree(reset_data['root'])
    backup = command()['reset_terrain']()
    assert (backup / 'db.sqlite3').is_file()
    assert not TerrainDataset.objects.exists()
    assert TerrainRefresh.objects.get().terrain_only


@pytest.mark.parametrize('failure', ['backup', 'rename', 'commit'])
def test_reset_failure_preserves_original_database_and_files(reset_data, monkeypatch, failure):
    module = command()
    if failure == 'backup':
        def fail(*args):
            raise OSError('backup failed')
        monkeypatch.setitem(module['reset_terrain'].__globals__, 'backup_database', fail)
    elif failure == 'rename':
        rename = Path.rename
        def fail(path, target):
            if path == reset_data['root']:
                raise OSError('rename failed')
            return rename(path, target)
        monkeypatch.setattr(Path, 'rename', fail)
    else:
        def fail():
            raise OperationalError('commit failed')
        monkeypatch.setattr(connections['default'], 'commit', fail)
    with pytest.raises((OSError, OperationalError), match='failed'):
        module['reset_terrain']()
    assert_original(reset_data)


def test_reset_refuses_a_running_worker(reset_data, settings):
    with (settings.SATELLITE_DIR / '.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='worker'):
            command()['reset_terrain']()
    assert_original(reset_data)


@pytest.mark.parametrize('path', ['DATA_DIR', 'SATELLITE_DIR'])
def test_reset_rejects_paths_containing_other_installation_data(reset_data, settings, path):
    settings.TERRAIN_DIR = getattr(settings, path)
    with pytest.raises(ValueError, match='overlaps'):
        command()['reset_terrain']()
    assert_original(reset_data)


def test_reset_rejects_symlinked_terrain_root(reset_data, settings, tmp_path):
    alias = tmp_path / 'terrain-alias'
    alias.symlink_to(reset_data['root'], target_is_directory=True)
    settings.TERRAIN_DIR = alias
    with pytest.raises(ValueError, match='symlink'):
        command()['reset_terrain']()
    assert_original(reset_data)


def test_repeated_reset_retains_separate_recovery_snapshots(reset_data):
    reset = command()['reset_terrain']
    first = reset()
    second = reset()
    assert first != second
    assert (first / 'terrain').is_dir()
    assert (first / 'db.sqlite3').is_file() and (second / 'db.sqlite3').is_file()


def test_make_reset_terrain_stops_local_processes_without_resetting_other_data():
    plan = subprocess.run(['make', '-n', 'reset-terrain'], cwd=ROOT, capture_output=True, text=True)
    assert plan.returncode == 0, plan.stderr
    assert plan.stdout.index('bin/run-local.py --stop') < plan.stdout.index('bin/reset-terrain.py')
    assert 'rm -f data/db.sqlite3' not in plan.stdout
    assert 'load-canonical-data' not in plan.stdout


@pytest.mark.parametrize('target', ['local', 'run-local', 'deploy-local'])
def test_reset_is_not_a_dependency_of_setup_or_startup(target):
    plan = subprocess.run(['make', '-n', target], cwd=ROOT, check=True, capture_output=True, text=True)
    assert 'bin/reset-terrain.py' not in plan.stdout
