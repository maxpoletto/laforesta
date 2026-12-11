"""Opt-in browser checks for regional height plots in the species editor."""
import json
import math
import os
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from apps.base import hypsometry
from apps.base.models import HypsoParam, HypsoParamSet, Sample, Survey, Tree, TreeSample
from test.test_cartography_browser import live_server  # Reuse the isolated WAL-backed browser server.


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_species_height_plots(live_server, client, writer_user, hypso_samples, parcels, settings, width):
    species = hypso_samples['species']
    survey = Survey.objects.create(name='Second source')
    sample = Sample.objects.create(survey=survey, date=date(2026, 12, 1))
    for index, diameter in enumerate([10, 15, 20, 25, 30], 1):
        TreeSample.objects.create(sample=sample, tree=Tree.objects.create(species=species),
            parcel=parcels[2], number=index, d_cm=diameter, h_measured=True,
            h_m=Decimal(str(round(6 * math.log(diameter) + 1, 2))))
    survey_ids = [hypso_samples['survey'].pk, survey.pk]
    hypsometry.merge_active_set(hypsometry.compute_params(survey_ids, 5), source='computed',
        set_options={'min_n': 5, 'survey_ids': survey_ids})
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'species-height-plots.cjs')],
        env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
             'TEST_SPECIES': str(species.pk), 'TEST_SPECIES_NAME': species.common_name,
             'TEST_COUNTS': json.dumps({str(hypso_samples['region'].pk): 12, str(parcels[2].region_id): 5}),
             'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
        capture_output=True, text=True, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
    assert HypsoParamSet.objects.count() == 1
    assert list(HypsoParam.objects.filter(species=species).order_by('region_id').values_list('n', flat=True)) == [12, 5]

