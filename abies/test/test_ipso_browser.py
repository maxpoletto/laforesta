"""Ipso browser regressions at phone and desktop widths."""
import os
import subprocess
from pathlib import Path

import pytest

from test.test_cartography_browser import live_server  # noqa: F401


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [390, 1280])
def test_ipso_point_recording_map(live_server, settings, species, parcels, width):
    from apps.base.models import MapFeature

    settings.IPSO_SECRET = 'test-install-token'
    MapFeature.objects.create(parcel=parcels[0], members={'type': 'Feature'}, geometry={
        'type': 'Polygon', 'coordinates': [[[16.30, 38.60], [16.32, 38.60],
            [16.32, 38.62], [16.30, 38.62], [16.30, 38.60]]],
    })
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'ipso-points.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width)},
                            capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [390, 1280])
def test_ipso_geography_uses_one_canvas(live_server, settings, species, parcels, width):
    settings.IPSO_SECRET = 'test-install-token'
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'ipso-canvas.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width)},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [390, 1280])
def test_ipso_install_cookie_handoff(live_server, settings, species, parcels, width):
    settings.IPSO_SECRET = 'test-install-token'
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'ipso-install.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width)},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [390, 1280])
def test_ipso_picker_during_gps_updates(live_server, settings, species, parcels, width):
    settings.IPSO_SECRET = 'test-install-token'
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'ipso-picker.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width)},
                            capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
