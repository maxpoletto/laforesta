"""Terrain snapshot checks usable by backup tools without initializing Django."""
import hashlib
import json
import re
import shutil
import sqlite3
from uuid import UUID


def references(database):
    with sqlite3.connect(database) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='base_terraindatasetrevision'").fetchone():
            return []
        sources = dict(db.execute('SELECT checksum, size FROM base_terrainsource'))
        rows = list(db.execute('SELECT id, rasters, metadata FROM base_terraindatasetrevision'))
    files = {}
    for key, raw_rasters, raw_metadata in rows:
        revision = str(UUID(key))
        rasters, metadata = json.loads(raw_rasters), json.loads(raw_metadata)
        for item in rasters:
            checksum = item['source']
            if not re.fullmatch('[a-f0-9]{64}', checksum) or checksum not in sources:
                raise SystemExit('error: invalid terrain source reference')
            files[f'sources/{checksum}.tif'] = {'sha256': checksum, 'bytes': sources[checksum]}
        files[f'datasets/{revision}/manifest.json'] = {'manifest': {'rasters': rasters, 'metadata': metadata}}
        for item in metadata.get('files', []):
            checksum = item['checksum']
            if not re.fullmatch('[a-f0-9]{64}', checksum):
                raise SystemExit('error: invalid terrain metadata reference')
            files[f'datasets/{revision}/metadata/{checksum}'] = {'sha256': checksum}
    return [{'path': path, **expected} for path, expected in sorted(files.items())]


def safe_file(root, relative):
    path = root / relative
    current = path
    while current != root.parent:
        if current.is_symlink():
            raise SystemExit(f'error: terrain snapshot must not contain links: {relative}')
        current = current.parent
    if not path.is_file():
        raise SystemExit(f'error: terrain source missing: {relative}')
    return path


def copy_sources(database, source, destination):
    for item in references(database):
        path = safe_file(source, item['path'])
        target = destination / item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def verify(database, root):
    result = []
    for item in references(database):
        path = safe_file(root, item['path'])
        size = path.stat().st_size
        if 'bytes' in item and size != item['bytes']:
            raise SystemExit(f'error: terrain size mismatch: {item["path"]}')
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if 'sha256' in item and checksum != item['sha256']:
            raise SystemExit(f'error: terrain checksum mismatch: {item["path"]}')
        if 'manifest' in item and json.loads(path.read_text()) != item['manifest']:
            raise SystemExit(f'error: terrain manifest mismatch: {item["path"]}')
        result.append({'path': item['path'], 'bytes': size, 'sha256': checksum})
    return result
