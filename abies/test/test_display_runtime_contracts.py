"""Shared palette semantics; deliberate formatting input differences."""
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_palette_and_formatting_contracts_across_desktop_and_mobile():
    if shutil.which('node') is None:
        pytest.skip('node required')
    root = Path(__file__).resolve().parents[1]
    with (root / 'apps/base/data/species.csv').open() as species_file:
        species_names = [row['common'] for row in csv.DictReader(species_file)]
    script = f'''
      import {{CATEGORICAL_COLORS, chartSeriesColor, speciesColorMap}} from {json.dumps((root / 'apps/base/static/base/js/charts.js').as_uri())};
      import {{fmtDecimal2}} from {json.dumps((root / 'apps/base/static/base/js/format.js').as_uri())};
      import {{createRequire}} from 'node:module';
      const require = createRequire(import.meta.url);
      const {{IpsoPalette}} = require({json.dumps(str(root / 'apps/ipso/static/ipso/pwa/palette.js'))});
      const {{IpsoFormat}} = require({json.dumps(str(root / 'apps/ipso/static/ipso/pwa/format.js'))});
      const indexes = [-1, 0, 1, 11, 12, 25];
      const names = [' Faggio ', 'Abete', 'Abete', ''];
      const all = ['Abete', 'Castagno', 'Faggio'];
      const catalog = {json.dumps(species_names)};
      const values = [null, '', 12.5, '12.5', 'text'];
      process.stdout.write(JSON.stringify({{
        palette: CATEGORICAL_COLORS,
        desktopColors: indexes.map(chartSeriesColor), mobileColors: indexes.map(IpsoPalette.chartSeriesColor),
        desktopNames: [...speciesColorMap(names, all)], mobileNames: [...IpsoPalette.speciesColorMap(names, all)],
        desktopCatalog: [...speciesColorMap(catalog)], mobileCatalog: [...IpsoPalette.speciesColorMap(catalog)],
        desktopNumbers: values.map(fmtDecimal2), mobileNumbers: values.map(IpsoFormat.fmtDecimal2),
      }}));
    '''
    result = subprocess.run(['node', '--input-type=module', '-e', script],
        text=True, capture_output=True, check=True, timeout=10)
    data = json.loads(result.stdout)
    assert data['desktopColors'] == data['mobileColors']
    assert data['desktopNames'] == data['mobileNames']
    assert data['desktopCatalog'] == data['mobileCatalog']
    catalog_colors = dict(data['desktopCatalog'])
    assert len(set(catalog_colors.values())) == len(species_names)
    assert {name: catalog_colors[name] for name in ['Abete', 'Faggio', 'Castagno']} == {
        'Abete': '#2e7d32', 'Faggio': '#f28e2b', 'Castagno': '#17becf',
    }
    css = (root / 'apps/base/static/base/css/map-basemaps.css').read_text()
    css_colors = dict(re.findall(r'--chart-series-(\d+):\s*(#[0-9a-f]{6});', css))
    assert [css_colors[str(i + 1)] for i in range(len(data['palette']))] == data['palette']
    assert data['desktopNumbers'] == ['', '', '12,50', '12.5', 'text']
    assert data['mobileNumbers'] == ['', '', '12,50', '12,50', 'text']
