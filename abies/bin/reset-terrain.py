"""Reset local terrain imports and products while retaining a recovery snapshot."""
import argparse
import fcntl
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.base.file_io import fsync_directory
from apps.base.runtime_snapshot import runtime_snapshot_lock


def backup_database(database, destination):
    with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(destination)) as target:
        source.backup(target)
        if target.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise ValueError('SQLite backup failed its integrity check')
    destination.chmod(0o600)


def reset_terrain():
    from django.conf import settings
    from django.db import transaction

    from apps.base.digests import mark_stale
    from apps.base.models import (
        TerrainDataset, TerrainDatasetRevision, TerrainImport,
        TerrainLayer, TerrainRefresh, TerrainRevision, TerrainSource,
    )

    if settings.ABIES_INSTANCE != 'local':
        raise ValueError('Terrain reset is restricted to the local instance')
    database = Path(settings.DATABASES['default']['NAME']).resolve()
    root = Path(settings.TERRAIN_DIR)
    if not database.is_file():
        raise ValueError('The local SQLite database does not exist')
    if root.is_symlink():
        raise ValueError('The terrain directory must not be a symlink')
    root = root.resolve()
    protected = [database, settings.DATA_DIR, settings.SATELLITE_DIR, settings.GEO_DIR,
                 settings.DIGEST_DIR, settings.IPSO_INBOX_DIR, settings.OBSERVATION_MEDIA_DIR,
                 settings.OBSERVATION_THUMBNAIL_DIR, settings.MAP_CONTEXT_DIR]
    if any(Path(path).resolve().is_relative_to(root) for path in protected):
        raise ValueError('The terrain directory overlaps other installation data')

    settings.SATELLITE_DIR.mkdir(parents=True, exist_ok=True)
    with (settings.SATELLITE_DIR / '.worker.lock').open('a') as worker:
        try:
            fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Stop the terrain worker before resetting terrain') from exc
        with runtime_snapshot_lock(settings.RUNTIME_SNAPSHOT_LOCK_PATH, exclusive=True):
            root.parent.mkdir(parents=True, exist_ok=True)
            backup = Path(mkdtemp(prefix='.terrain-reset-', dir=root.parent))
            backup_database(database, backup / 'db.sqlite3')
            fsync_directory(backup)
            fsync_directory(backup.parent)
            print(f'Recovery snapshot: {backup}', flush=True)
            moved = False
            try:
                with transaction.atomic():
                    TerrainRefresh.objects.update(terrain_revision=None, state=TerrainRefresh.State.QUEUED,
                                                  terrain_only=True, retry_at=None, failure={})
                    TerrainLayer.objects.all().delete()
                    TerrainRevision.objects.all().delete()
                    TerrainImport.objects.all().delete()
                    TerrainDataset.objects.update(current_revision=None)
                    TerrainDatasetRevision.objects.all().delete()
                    TerrainDataset.objects.all().delete()
                    TerrainSource.objects.all().delete()
                    mark_stale('audit')
                    if root.exists():
                        root.rename(backup / 'terrain')
                        moved = True
                        fsync_directory(backup)
                        fsync_directory(root.parent)
            except BaseException:
                if moved:
                    (backup / 'terrain').rename(root)
                    fsync_directory(root.parent)
                raise
    return backup


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
    import django
    django.setup()
    from django.db import DatabaseError
    try:
        reset_terrain()
    except (ValueError, OSError, DatabaseError) as exc:
        raise SystemExit(f'Terrain reset failed: {exc}') from exc
    print('Terrain reset complete. Run make run-local, then reimport your DTM files.')


if __name__ == '__main__':
    main()
