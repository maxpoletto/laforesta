"""Opt-in real-browser DTM review and publication on desktop and portrait."""
import os
import subprocess
import threading
from pathlib import Path

import pytest

from test.test_cartography_browser import live_server  # noqa: F401


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_terrain_upload_in_browser(live_server, client, writer_user, parcels, settings, monkeypatch, tmp_path, width):
    import numpy as np
    from django.db import close_old_connections
    from rasterio.transform import from_bounds
    from shapely.geometry import box, mapping
    from apps.base.models import MapFeature, TerrainImport, TerrainRefresh
    from apps.bosco import map_context, satellite_refresh, terrain_builder, terrain_imports, terrain_queue
    from test.test_terrain_imports import dtm_bytes

    parcel = parcels[0]
    region_parcels = [item for item in parcels if item.region_id == parcel.region_id]
    width_degrees = .00008 / len(region_parcels)
    for index, item in enumerate(region_parcels):
        MapFeature.objects.create(parcel=item, members={'type': 'Feature'},
                                  geometry=mapping(box(16 + index * width_degrees, 37.99992,
                                                       16 + (index + 1) * width_degrees, 38)))
    path = tmp_path / 'terrain.tif'
    path.write_bytes(dtm_bytes())
    monkeypatch.setattr(terrain_builder, 'ensure_ingv', lambda *args: None)
    monkeypatch.setattr(satellite_refresh, 'load_credentials', lambda: None)
    monkeypatch.setattr(map_context, 'fetch_osm', lambda *args: {'elements': []})
    monkeypatch.setattr(map_context, 'elevation_grid', lambda bounds, dem:
                        (np.tile(np.arange(5) * 20, (5, 1)), from_bounds(*bounds, 5, 5)))
    stopped, errors = threading.Event(), []

    def worker():
        try:
            while not stopped.wait(.1):
                close_old_connections()
                terrain_imports.process_pending()
                job = terrain_queue.claim()
                if job:
                    from django.utils import timezone
                    satellite_refresh.refresh(job, timezone.now())
        except BaseException as error:
            errors.append(error)
        finally:
            close_old_connections()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    client.force_login(writer_user)
    try:
        result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'terrain-import.cjs')],
                                env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                     'TEST_REGION': str(parcel.region_id), 'TEST_FILE': str(path),
                                     'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                                capture_output=True, text=True, timeout=100)
        assert result.returncode == 0, result.stdout + result.stderr
        assert not errors
        assert TerrainImport.objects.filter(state='accepted').count() == 1
        assert TerrainImport.objects.get(state='review', files__0__name='broken.tif').result['errors'][0]['filename'] == 'broken.tif'
        assert TerrainRefresh.objects.get().terrain_revision_id
    finally:
        stopped.set()
        thread.join(timeout=10)
