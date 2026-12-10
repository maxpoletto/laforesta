"""Publication and readers retain a complete revision across edits and crashes."""
import gzip
import json
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from django.utils import timezone
from PIL import Image
from shapely.geometry import box, mapping

from apps.base.models import MapFeature, TerrainRefresh, TerrainRevision
from apps.bosco import terrain_products as products, terrain_storage as storage


pytestmark = pytest.mark.django_db


def candidate(stage):
    tile = stage / 'hillshade' / '1m' / '0' / '0' / '0.png'
    tile.parent.mkdir(parents=True)
    Image.new('RGBA', (256, 256), (150, 150, 150, 255)).save(tile)
    Image.new('RGBA', (64, 64), (150, 150, 150, 255)).save(stage / 'thumbnail-1m.png')
    (stage / 'print-context.json.gz').write_bytes(gzip.compress(json.dumps({
        'type': 'FeatureCollection', 'available': True, 'features': [],
    }).encode()))
    return {'layers': [{'key': '1m', 'resolution': 1, 'nativeZoom': 0,
                        'bounds': [16, 38, 17, 39], 'source': 'MASE', 'coverage': 1}]}


def test_stale_candidate_cannot_replace_active_revision(client, reader_user, parcels):
    parcel = parcels[0]
    feature = MapFeature.objects.create(parcel=parcel, geometry=mapping(box(16, 38, 16.001, 38.001)))
    inputs = products.inputs(parcel.region)
    with storage.staging() as stage:
        manifest = candidate(stage)
        first = products.publish(parcel.region, stage, inputs, manifest)
    assert first
    client.force_login(reader_user)
    catalog = client.get(f'/api/bosco/terrain/{parcel.region_id}/layers/').json()
    layer = catalog['layers'][0]
    assert str(first.pk) in layer['url']
    tile_url = layer['url'].replace('{z}', '0').replace('{x}', '0').replace('{y}', '0')
    assert client.get(tile_url).status_code == 200
    assert client.get(tile_url.replace(str(first.pk), str(uuid4()))).status_code == 404
    with storage.staging() as stage:
        manifest = candidate(stage)
        feature.version += 1
        feature.save()
        assert products.publish(parcel.region, stage, inputs, manifest) is None
    assert TerrainRefresh.objects.get().terrain_revision_id == first.pk
    assert client.get(tile_url).status_code == 200


def test_failed_publication_never_advances_pointer(parcels, monkeypatch):
    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    inputs = products.inputs(region)
    with storage.staging() as stage:
        previous = products.publish(region, stage, inputs, candidate(stage))
    def fail(*args, **kwargs):
        raise OSError('database unavailable')
    with storage.staging() as stage:
        manifest = candidate(stage)
        monkeypatch.setattr(TerrainRevision.objects, 'create', fail)
        with pytest.raises(OSError):
            products.publish(region, stage, inputs, manifest)
    assert TerrainRevision.objects.count() == 1
    assert TerrainRefresh.objects.get().terrain_revision_id == previous.pk


def test_retention_starts_when_superseded(parcels):
    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    inputs = products.inputs(region)
    with storage.staging() as stage:
        first = products.publish(region, stage, inputs, candidate(stage))
    TerrainRevision.objects.filter(pk=first.pk).update(created_at=timezone.now() - timedelta(days=30))
    with storage.staging() as stage:
        second = products.publish(region, stage, inputs, candidate(stage))
    products.prune(timezone.now())
    assert TerrainRevision.objects.filter(pk=first.pk).exists()
    products.prune(timezone.now() + timedelta(hours=25))
    assert not TerrainRevision.objects.filter(pk=first.pk).exists()
    assert TerrainRefresh.objects.get().terrain_revision_id == second.pk


def test_worker_keeps_a_stale_dataset_build_queued(parcels, monkeypatch):
    from io import BytesIO
    from apps.bosco import satellite_refresh, terrain_builder, terrain_queue

    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    terrain_queue.enqueue(region.pk)
    def stale(*_):
        captured = products.inputs(region)
        source = storage.store_source(BytesIO(b'accepted terrain'))
        storage.accept_dataset('New data', [{'source': source.pk, 'bounds': [16, 38, 17, 39], 'resolution': 1}], {})
        with storage.staging() as stage:
            return products.publish(region, stage, captured, candidate(stage))
    monkeypatch.setattr(terrain_builder, 'build', stale)
    monkeypatch.setattr(satellite_refresh, 'build', lambda *_: ('current', {}))
    satellite_refresh.refresh(terrain_queue.claim(), timezone.now())
    assert TerrainRefresh.objects.get().state == 'queued'


def test_print_requests_can_pin_the_previous_complete_revision(client, reader_user, parcels):
    from apps.bosco.map_context_data import published_region_geometry

    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    fingerprint, _ = published_region_geometry(region)
    published = []
    for label in ('first', 'second'):
        with storage.staging() as stage:
            manifest = candidate(stage)
            (stage / 'print-context.json.gz').write_bytes(gzip.compress(json.dumps({
                'type': 'FeatureCollection', 'available': True, 'features': [], 'schema_version': 1,
                'region_key': str(region.map_key), 'build': {'geometry_hash': fingerprint}, 'label': label,
            }).encode()))
            published.append(products.publish(region, stage, products.inputs(region), manifest))
    client.force_login(reader_user)
    url = f'/api/bosco/map-context/{region.pk}/'
    def context(response):
        return json.loads(gzip.decompress(b''.join(response.streaming_content)))
    assert context(client.get(url))['label'] == 'second'
    assert context(client.get(url, {'revision': str(published[0].pk)}))['label'] == 'first'
    assert client.get(url, {'revision': 'invalid'}).status_code == 404


def test_missing_tile_cannot_be_published(parcels):
    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    with storage.staging() as stage:
        manifest = candidate(stage)
        (stage / 'hillshade' / '1m' / '0' / '0' / '0.png').unlink()
        with pytest.raises(ValueError, match='Incomplete terrain tile pyramid'):
            products.publish(region, stage, products.inputs(region), manifest)
    assert not TerrainRevision.objects.exists()


def test_recovery_keeps_recent_source_staging(settings):
    root = settings.TERRAIN_DIR / '.staging'
    old, active = root / 'abandoned', root / 'accepting-source'
    old.mkdir(parents=True)
    active.mkdir()
    yesterday = (timezone.now() - timedelta(hours=25)).timestamp()
    os.utime(old, (yesterday, yesterday))
    products.recover()
    assert not old.exists()
    assert active.is_dir()


def test_missing_published_tile_queues_regeneration(parcels):
    from apps.bosco import terrain_queue

    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    with storage.staging() as stage:
        revision = products.publish(region, stage, products.inputs(region), candidate(stage))
    TerrainRefresh.objects.filter(pk=region.pk).update(state='current', source=terrain_queue.map_signatures()[region.pk])
    (storage.revision_path(region.map_key, revision.pk) / 'hillshade' / '1m' / '0' / '0' / '0.png').unlink()
    assert not products.ready(revision, region.map_key, check_tiles=True)
    terrain_queue.schedule(timezone.now().replace(hour=12))
    assert TerrainRefresh.objects.get(pk=region.pk).state == 'queued'


@pytest.mark.parametrize('kind', ['print', 'hillshade'])
def test_deleted_compresa_cancels_an_in_progress_publication(parcels, kind):
    from apps.base.models import Parcel, Region, TerrainLayer
    region = parcels[0].region
    MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    captured = products.inputs(region)
    worker_region = Region.objects.get(pk=region.pk)
    with storage.staging() as stage:
        manifest = candidate(stage)
        MapFeature.objects.filter(parcel__region=region).delete()
        Parcel.objects.filter(region=region).delete()
        region.delete()
        if kind == 'print':
            result = products.publish(worker_region, stage, captured, manifest)
        else:
            result = products.publish_layer(worker_region, stage, '1m', [], captured['bounds'], manifest['layers'][0])
    assert result is None
    assert not TerrainRefresh.objects.exists()
    assert not TerrainLayer.objects.exists()
    assert not TerrainRevision.objects.exists()
