"""Marked-tree group persistence, exchange and editing contracts."""
import base64
import csv
import io
import json
from datetime import date
from decimal import Decimal

import pytest
from django.test import Client

from apps.base.models import HarvestPlan, HarvestPlanItem, Tree, TreeMark
from apps.base.digests import MARK_TREE_COLUMNS, build_tree_mark_record


@pytest.fixture
def group_item(parcels):
    plan = HarvestPlan.objects.create(name='Groups', year_start=2026, year_end=2030)
    return HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[0], year_planned=2026)


def make_mark(item, species, **values):
    return TreeMark.objects.create(harvest_plan_item=item, tree=Tree.objects.create(species=species),
        parcel=item.parcel, date=date(2026, 12, 6), number=1, d_cm=30,
        h_m=Decimal('20'), operator='Mario', **values)


def test_mark_group_survives_storage_digest_and_history(group_item, species, settings):
    mark = make_mark(group_item, species[0], group='A')
    mark.refresh_from_db()
    assert mark.group == 'A'
    row = dict(zip(MARK_TREE_COLUMNS, build_tree_mark_record(mark)))
    assert row['Gruppo'] == 'A'
    assert MARK_TREE_COLUMNS.index('Gruppo') == MARK_TREE_COLUMNS.index('Numero') + 1
    settings.IPSO_SECRET = 'groups-test'
    response = Client().get(f'/api/ipso/history/mark/{group_item.id}/', HTTP_AUTHORIZATION='Bearer groups-test')
    assert response.status_code == 200
    assert response.json()['trees'][0]['group'] == 'A'


def test_old_marks_default_to_no_group(group_item, species):
    assert make_mark(group_item, species[0]).group == ''
