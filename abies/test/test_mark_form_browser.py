"""Single-tree editing preserves captured heights and reports missing equations."""
import os
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from test.test_cartography_browser import live_server  # noqa: F401


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_mark_height_form(live_server, client, writer_user, parcels, species, settings, width):
    from apps.base import hypsometry
    from apps.base.models import HarvestPlan, HarvestPlanItem, Tree, TreeMark

    plan = HarvestPlan.objects.create(name='Plan', year_start=2026, year_end=2027)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[0], year_planned=2026, state=1)
    mark = TreeMark.objects.create(harvest_plan_item=item, parcel=parcels[0],
        tree=Tree.objects.create(species=species[0]), number=939, date=date(2026, 12, 1),
        operator='Original', d_cm=30, h_m=Decimal('32'), h_measured=False,
        volume_m3=Decimal('3.1234'), mass_q=Decimal('9.123'))
    hypsometry.replace_active_set([
        hypsometry.ParamRow(parcels[0].region, species[0], 0, 31.94, None, None),
    ], source='manual', min_n=None, survey_ids=[])
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'mark-height-form.cjs')],
        env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
             'TEST_PLAN': str(plan.pk), 'TEST_ITEM': str(item.pk),
             'TEST_OTHER_SPECIES': str(species[2].pk), 'TEST_FIR': str(species[0].pk),
             'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
        capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    mark.refresh_from_db()
    assert mark.operator == 'Corrected'
    assert (mark.h_m, mark.h_measured, mark.volume_m3, mark.mass_q) == (
        Decimal('32'), False, Decimal('3.1234'), Decimal('9.123'))
