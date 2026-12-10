"""Geometry edits must not duplicate numerical products or forget prepared coverage."""
import gzip
import json
from datetime import timedelta
from io import BytesIO

import pytest
import numpy as np
from rasterio.transform import from_bounds
from django.utils import timezone
from PIL import Image
from shapely.geometry import box, mapping

from apps.base.models import MapFeature, TerrainRefresh
from apps.bosco import terrain_builder, terrain_context, terrain_products as products, terrain_storage as storage

pytestmark = pytest.mark.django_db


@pytest.fixture
def terrain_case(parcels, monkeypatch):
    region = parcels[0].region
    feature = MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    source = storage.store_source(BytesIO(b'immutable numerical fixture'))
    item = {'source': source.pk, 'resolution': 10, 'bounds': [15, 37, 18, 40], 'crs': 'EPSG:4326'}
    dataset = storage.accept_dataset('Fixture', [item], {'provider': 'Fixture', 'priority': 0})
    calls = {'tiles': 0, 'contours': 0, 'osm': 0}
    def layer(items, bounds, stage, key, progress):
        calls['tiles'] += 1
        path = stage / 'hillshade' / key / '0' / '0' / '0.png'
        path.parent.mkdir(parents=True)
        Image.new('RGBA', (256, 256), 'grey').save(path)
        Image.new('RGBA', (64, 64), 'grey').save(stage / f'thumbnail-{key}.png')
        return {'key': key, 'nativeZoom': 0, 'resolution': int(key[:-1]), 'bounds': bounds, 'coverage': 1}
    def contours(*args, **kwargs):
        calls['contours'] += 1
        return []
    def osm(*args):
        calls['osm'] += 1
        return {'elements': []}
    monkeypatch.setattr(terrain_builder, 'ensure_ingv', lambda *_: None)
    monkeypatch.setattr(terrain_builder.rasters, 'build_layer', layer)
    monkeypatch.setattr(terrain_context, 'contours', contours)
    monkeypatch.setattr(terrain_context.map_context, 'fetch_osm', osm)
    return region, feature, dataset, item, calls


def test_geometry_metadata_and_shrink_reuse_products(terrain_case, settings):
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    for geometry in (box(16, 38, 16.0005, 38.0005), box(16, 38, 16.001, 38.001)):
        feature.geometry, feature.version = mapping(geometry), feature.version + 1
        feature.save()
        current = terrain_builder.build(region)
        assert current.pk != first.pk, 'Printable geometry has its own identity'
    assert calls == {'tiles': 1, 'contours': 1, 'osm': 1}
    assert len(list(settings.TERRAIN_DIR.glob('regions/*/layers/*'))) == 1
    assert len(list(settings.TERRAIN_DIR.glob('contours/*.json.gz'))) == 1
    for path in settings.TERRAIN_DIR.glob('regions/*/revisions/*/print-context.json.gz'):
        assert gzip.decompress(path.read_bytes())
        assert not (path.parent / 'hillshade').exists()
    before = calls.copy()
    storage.accept_dataset('Renamed attribution', [item], {'provider': 'New credit', 'priority': 0}, dataset=dataset)
    terrain_builder.build(region)
    assert calls == before, 'Attribution edits cannot regenerate numerical data'
    feature.geometry, feature.version = mapping(box(16, 38, 16.02, 38.001)), feature.version + 1
    feature.save()
    terrain_builder.build(region)
    assert calls['tiles'] == 2
    assert calls['contours'] == 2


def test_source_interpretation_and_missing_tiles_rebuild(terrain_case):
    from apps.base.models import TerrainLayer
    region, feature, dataset, item, calls = terrain_case
    terrain_builder.build(region)
    product = TerrainLayer.objects.get(active=True)
    tile = storage.layer_path(region.map_key, product.pk) / 'hillshade/10m/0/0/0.png'
    tile.unlink()
    terrain_builder.build(region)
    assert calls['tiles'] == 2
    assert calls['contours'] == 1, 'A missing image does not invalidate sound contours'
    storage.accept_dataset('Different interpretation', [{**item, 'nodata': -9999}],
                           {'provider': 'Fixture', 'priority': 0}, dataset=dataset)
    terrain_builder.build(region)
    assert calls['tiles'] == 3
    assert calls['contours'] == 2


def test_catalog_versions_change_only_for_replaced_products(terrain_case, client, reader_user):
    region, feature, dataset, item, calls = terrain_case
    terrain_builder.build(region)
    client.force_login(reader_user)
    url = f'/api/bosco/terrain/{region.pk}/layers/'
    first = client.get(url)
    original = first.json()
    assert client.get(url, HTTP_IF_NONE_MATCH=first['ETag']).status_code == 304
    contour = original['print']['contours']
    assert client.get(contour['url']).status_code == 200
    feature.version += 1
    feature.save()
    pending = client.get(url).json()
    assert pending['print'] is None, 'Stale print metadata must not describe fresh outlines'
    assert pending['layers'] == original['layers']
    terrain_builder.build(region)
    changed = client.get(url, HTTP_IF_NONE_MATCH=first['ETag'])
    assert changed.status_code == 200
    data = changed.json()
    assert data['layers'] == original['layers']
    assert data['print']['id'] != original['print']['id']
    assert data['print']['contours'] == contour


def test_rejected_candidate_cannot_replace_valid_numeric_data(terrain_case, monkeypatch):
    from apps.base.models import TerrainLayer
    region, feature, dataset, item, calls = terrain_case
    terrain_builder.build(region)
    before = TerrainLayer.objects.get(active=True)
    old_builder = terrain_builder.rasters.build_layer
    storage.accept_dataset('Updated priority', [item], {'priority': 3}, dataset=dataset)
    def concurrent(items, bounds, stage, key, progress):
        descriptor = old_builder(items, bounds, stage, key, progress)
        storage.accept_dataset('Changed again', [item], {'priority': 9}, dataset=dataset)
        return descriptor
    monkeypatch.setattr(terrain_builder.rasters, 'build_layer', concurrent)
    assert terrain_builder.build(region) is None
    assert TerrainLayer.objects.get(active=True).pk == before.pk
    assert TerrainRefresh.objects.get(pk=region.pk).state == 'queued'


def test_empty_coverage_and_unrelated_sources_do_not_loop(terrain_case, monkeypatch):
    region, feature, dataset, item, calls = terrain_case
    old_builder = terrain_builder.rasters.build_layer
    def empty(*args):
        return {**old_builder(*args), 'coverage': 0}
    monkeypatch.setattr(terrain_builder.rasters, 'build_layer', empty)
    # Avoid the global fallback so the fixture can verify a known empty DTM.
    monkeypatch.setattr(terrain_context.map_context, 'elevation_grid',
                        lambda *_: (np.zeros((4, 4)), from_bounds(15, 37, 18, 40, 4, 4)))
    first = terrain_builder.build(region)
    storage.accept_dataset('Elsewhere', [{**item, 'bounds': [-5, 56, -4, 57]}], {})
    assert terrain_builder.build(region).pk == first.pk
    assert calls['tiles'] == 1


def test_retention_protects_active_and_referenced_products(terrain_case, settings):
    from datetime import timedelta
    from django.utils import timezone
    from apps.base.models import TerrainLayer, TerrainRevision
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    first_layer = TerrainLayer.objects.get(active=True)
    feature.version += 1
    feature.save()
    terrain_builder.build(region)
    products.prune(timezone.now() + timedelta(minutes=11))
    assert not TerrainRevision.objects.filter(pk=first.pk).exists()
    assert TerrainLayer.objects.filter(pk=first_layer.pk).exists()
    assert storage.layer_path(region.map_key, first_layer.pk).is_dir()
    storage.accept_dataset('Changed priority', [item], {'priority': 2}, dataset=dataset)
    terrain_builder.build(region)
    products.prune(timezone.now())
    assert TerrainLayer.objects.filter(pk=first_layer.pk).exists(), 'An old print snapshot still references this product'
    products.prune(timezone.now() + timedelta(minutes=11))
    assert not TerrainLayer.objects.filter(pk=first_layer.pk).exists()
    assert not storage.layer_path(region.map_key, first_layer.pk).exists()
    assert len(list(settings.TERRAIN_DIR.glob('contours/*.json.gz'))) == 1


def test_sources_in_retained_coverage_are_checked_after_shrink(terrain_case):
    from apps.bosco import terrain_queue
    region, feature, dataset, item, calls = terrain_case
    feature.geometry = mapping(box(16, 38, 16.03, 38.03))
    feature.save()
    terrain_builder.build(region)
    prepared = products.inputs(region)['bounds']
    feature.geometry, feature.version = mapping(box(16, 38, 16.001, 38.001)), feature.version + 1
    feature.save()
    terrain_builder.build(region)
    current = products.inputs(region)
    extra = {**item, 'bounds': [prepared[2] - .001, 38, prepared[2], 38.001]}
    storage.accept_dataset('Retained eastern edge', [extra], {'priority': 5})
    assert products.inputs(region)['fingerprint'] == current['fingerprint']
    assert not products.layers_current(region)
    TerrainRefresh.objects.filter(pk=region.pk).update(state='current', source=terrain_queue.map_signatures()[region.pk])
    terrain_queue.schedule(timezone.now().replace(hour=12))
    assert TerrainRefresh.objects.get(pk=region.pk).state == 'queued'
    terrain_builder.build(region)
    assert calls['tiles'] == 2
    assert calls['contours'] == 2
    assert products.layers_current(region)


def test_missing_or_corrupt_contours_are_repaired_without_new_tiles(terrain_case):
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    path = storage.contour_path(first.manifest['contours'])
    path.write_bytes(b'partial compressed output')
    repaired = terrain_builder.build(region)
    assert repaired.pk != first.pk
    assert json.loads(gzip.decompress(path.read_bytes()))['type'] == 'FeatureCollection'
    assert calls['tiles'] == 1
    assert calls['contours'] == 2
    assert terrain_builder.build(region).pk == repaired.pk


def test_complete_legacy_products_are_adopted_without_reprocessing(terrain_case, settings):
    import hashlib
    from apps.base.models import TerrainLayer, TerrainRevision
    region, feature, dataset, item, calls = terrain_case
    captured = products.inputs(region)
    lines = [{'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [[16, 38], [16.001, 38.001]]},
              'properties': {'layer': 'contours', 'elevation': 100}}]
    with storage.staging() as stage:
        layer = terrain_builder.rasters.build_layer(captured['rasters'], captured['bounds'], stage, '10m', lambda: None)
        payload = {'type': 'FeatureCollection', 'available': True, 'features': lines, 'bbox': captured['bounds']}
        (stage / 'print-context.json.gz').write_bytes(gzip.compress(json.dumps(payload).encode()))
        old = products.publish(region, stage, captured, {'layers': [layer]})
    original = {key: value for key, value in captured.items()
                if key not in ('region', 'fingerprint', 'rasters', 'contour_settings', 'vector_version')}
    old.fingerprint = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    old.manifest.pop('sources')
    old.save(update_fields=['fingerprint', 'manifest'])
    current = terrain_builder.build(region)
    adopted = TerrainLayer.objects.get(active=True)
    assert calls['tiles'] == 1 and calls['contours'] == 0
    assert len(list(settings.TERRAIN_DIR.glob('regions/*/layers/*'))) == 1
    previous_tile = storage.revision_path(region.map_key, old.pk) / 'hillshade/10m/0/0/0.png'
    adopted_tile = storage.layer_path(region.map_key, adopted.pk) / 'hillshade/10m/0/0/0.png'
    assert previous_tile.stat().st_ino == adopted_tile.stat().st_ino, 'Adoption duplicates no raster bytes'
    assert json.loads(gzip.decompress(storage.contour_path(current.manifest['contours']).read_bytes()))['features'] == lines
    products.prune(timezone.now() + timedelta(minutes=11))
    assert not previous_tile.exists(), 'A small active resolution cannot retain unrelated old products'
    assert adopted_tile.is_file()
    MapFeature.objects.filter(parcel__region=region).delete()
    region.parcel_set.all().delete()
    region.delete()
    assert not TerrainLayer.objects.exists()
    assert not TerrainRevision.objects.exists()


def test_contour_settings_do_not_rebuild_hillshade(terrain_case, monkeypatch):
    from apps.base.models import TerrainLayer
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    layer = TerrainLayer.objects.get(active=True).pk
    monkeypatch.setattr(products, 'TERRAIN_CONTOUR_INTERVAL_M', 40)
    second = terrain_builder.build(region)
    assert first.manifest['contours'] != second.manifest['contours']
    assert TerrainLayer.objects.get(active=True).pk == layer
    assert calls == {'tiles': 1, 'contours': 2, 'osm': 1}


def test_print_metadata_references_one_external_vector_product(terrain_case, settings):
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    feature.version += 1
    feature.save()
    second = terrain_builder.build(region)
    assert first.manifest['vectors'] == second.manifest['vectors']
    assert len(list(settings.TERRAIN_DIR.glob('vectors/*.json.gz'))) == 1
    assert calls['osm'] == 1


def test_vector_settings_do_not_regenerate_numerical_data(terrain_case, monkeypatch):
    region, feature, dataset, item, calls = terrain_case
    first = terrain_builder.build(region)
    monkeypatch.setattr(products, 'TERRAIN_VECTOR_VERSION', 2)
    second = terrain_builder.build(region)
    assert first.manifest['vectors'] != second.manifest['vectors']
    assert first.manifest['contours'] == second.manifest['contours']
    assert calls == {'tiles': 1, 'contours': 1, 'osm': 2}


def test_one_metre_replacement_retains_ten_metre_identity(terrain_case):
    from apps.base.models import TerrainLayer
    region, feature, dataset, item, calls = terrain_case
    fine = storage.accept_dataset('Fine data', [{**item, 'resolution': 1}], {'priority': 2})
    first = terrain_builder.build(region)
    before = {row.key: row.pk for row in TerrainLayer.objects.filter(active=True)}
    storage.accept_dataset('Fine data', [{**item, 'resolution': 1, 'nodata': -9999}], {'priority': 2}, dataset=fine)
    second = terrain_builder.build(region)
    after = {row.key: row.pk for row in TerrainLayer.objects.filter(active=True)}
    assert after['10m'] == before['10m']
    assert after['1m'] != before['1m']
    assert first.manifest['contours'] != second.manifest['contours']
    assert calls == {'tiles': 3, 'contours': 2, 'osm': 1}
