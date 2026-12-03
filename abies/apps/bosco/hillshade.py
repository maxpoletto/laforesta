"""Fetch numerical INGV TINITALY 1.1 windows for the common terrain pipeline."""
import math

import requests
from rasterio.warp import transform_bounds


WCS_URL = 'https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs'
DEM_COVERAGE = 'TINItaly_1_1__tinitaly_dem'
NATIVE_CRS = 'EPSG:32632'
WEB_CRS = 'EPSG:3857'
MAP_CRS = 'EPSG:4326'
CELL_M = 10
MAX_PIXELS = 16_000_000


class HillshadeError(Exception):
    """The elevation source did not supply a usable raster."""


def native_bounds(bounds):
    """Align the request to the native grid and pad it for slope calculation."""
    west, south, east, north = transform_bounds(MAP_CRS, NATIVE_CRS, *bounds)
    return (CELL_M * (math.floor(west / CELL_M) - 2), CELL_M * (math.floor(south / CELL_M) - 2),
            CELL_M * (math.ceil(east / CELL_M) + 2), CELL_M * (math.ceil(north / CELL_M) + 2))


def download_dem(bounds):
    west, south, east, north = native_bounds(bounds)
    if (east - west) * (north - south) > MAX_PIXELS * CELL_M ** 2:
        raise HillshadeError('Requested TINITALY raster is too large')
    try:
        response = requests.get(WCS_URL, params={
            'service': 'WCS', 'version': '2.0.1', 'request': 'GetCoverage',
            'coverageId': DEM_COVERAGE, 'format': 'image/tiff',
            'subset': (f'E({west},{east})', f'N({south},{north})'),
        }, timeout=45)
        response.raise_for_status()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        raise HillshadeError(f'TINITALY download failed (HTTP {status})' if status else
                             'TINITALY download failed') from exc
    return response.content

