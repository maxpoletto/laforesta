"""Road clicks, elevation charts and the ruler coexist on small screens."""
import os
import subprocess
from pathlib import Path

import pytest
from shapely.geometry import box, mapping, shape

from apps.base.models import MapFeature
from test.test_cartography_browser import live_server  # noqa: F401
from test.test_road_details import road, publish, ramp  # noqa: F401 — shared fixture


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_road_modal_and_ruler(live_server, client, reader_user, road, parcels, settings, width):
    west, south, east, north = shape(road.geometry).bounds
    outline = box(west - .001, south - .001, east + .001, north + .001).difference(
        box((west + east) / 2, south - .0005, east + .0005, north + .0005))
    MapFeature.objects.create(parcel=parcels[0], members={'type': 'Feature'},
                              geometry=mapping(outline))
    publish(road, [(10, ramp(10)), (1, ramp(missing=True))])
    client.force_login(reader_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'bosco-road.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_REGION': str(road.region_id), 'TEST_ROAD': str(road.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
