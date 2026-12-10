"""Reference-only map edits do not remask every stored satellite acquisition."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from shapely.geometry import box, mapping

from apps.base.models import MapFeature, SatelliteRevision, SatelliteSeason, TerrainRefresh
from apps.bosco import satellite_refresh as refresh, terrain_queue
from apps.bosco.satellite_data import parcel_snapshot_key

pytestmark = pytest.mark.django_db


@pytest.fixture
def satellite_case(parcels, settings, monkeypatch):
    region = parcels[0].region
    feature = MapFeature.objects.create(parcel=parcels[0], geometry=mapping(box(16, 38, 16.001, 38.001)))
    inputs = refresh.map_inputs(region.pk)
    revision = SatelliteRevision.objects.create(region=region)
    job = TerrainRefresh.objects.create(region=region, revision=revision)
    root = terrain_queue.revision_dir(region.map_key, revision.pk)
    root.mkdir(parents=True)
    (root / 'manifest.json').write_text(json.dumps({'dates': ['2025-07-01']}))
    geometry = parcel_snapshot_key(inputs.parcels)
    (root / 'timeseries.json').write_text(json.dumps({'parcel_snapshot': geometry}))
    (root / 'parcel-mask.tif').touch()
    grid = refresh.rasters.Grid(inputs.bounds, 20, 20)
    monkeypatch.setattr(refresh, 'existing_grids', lambda _: {'2025-07-01': grid})
    monkeypatch.setattr(refresh, 'Provider', lambda: SimpleNamespace(credentials=True))
    now = datetime(2026, 9, 1, tzinfo=timezone.utc)
    SatelliteSeason.objects.bulk_create([SatelliteSeason(region=region, start=start, date=None, geometry=geometry)
                                        for start, _, _ in terrain_queue.seasons(now)])
    def unexpected(*_, **__):
        raise AssertionError('unnecessary mask work')
    monkeypatch.setattr(refresh.satellite, 'rasterize_parcels', unexpected)
    return region, feature, job, now


def test_same_geometry_and_coverage_skip_all_mask_work(satellite_case):
    region, feature, job, now = satellite_case
    feature.version += 1
    feature.save()
    state, result = refresh.build(job, refresh.map_inputs(region.pk), now, lambda: None)
    assert state == 'current'
    assert 'revision' not in result


@pytest.mark.parametrize('change', ['geometry', 'season', 'coverage', 'missing-products'])
def test_reuse_requires_geometry_coverage_seasons_and_products(satellite_case, change):
    region, feature, job, now = satellite_case
    inputs = refresh.map_inputs(region.pk)
    if change == 'geometry':
        feature.geometry = mapping(box(16, 38, 16.0005, 38.0005))
        feature.save()
        inputs = refresh.map_inputs(region.pk)
    elif change == 'season':
        SatelliteSeason.objects.order_by('start').first().delete()
    elif change == 'coverage':
        inputs = refresh.MapInputs(inputs.source, inputs.parcels, (15.9, 38, 16.2, 38.1))
    else:
        (terrain_queue.revision_dir(region.map_key, job.revision_id) / 'parcel-mask.tif').unlink()
    with pytest.raises(AssertionError, match='unnecessary mask work'):
        refresh.build(job, inputs, now, lambda: None)
