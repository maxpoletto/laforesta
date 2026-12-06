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


def wire_record(**values):
    return dict(client_record_id='1', date='2026-12-06', region_id=1, parcel_id=1,
        species_id=1, number=1, d_cm=30, h_m='20', h_measured=False,
        lat=None, lon=None, acc_m=None, **values)


def test_upload_group_is_optional_and_does_not_change_legacy_identity():
    from apps.ipso.views import _normalize_record
    from apps.piano_di_taglio.mark_import import ipso_mark_fingerprint
    legacy = _normalize_record('martellate', 1, wire_record())
    assert 'group' not in legacy
    grouped = _normalize_record('martellate', 1, wire_record(group='A'))
    assert grouped['group'] == 'A'
    assert ipso_mark_fingerprint('session', legacy) != ipso_mark_fingerprint('session', grouped)
    assert ipso_mark_fingerprint('session', legacy) == ipso_mark_fingerprint('session', {**legacy, 'group': ''})


@pytest.mark.parametrize('group', ['AA', '1', '<', 7, []])
def test_upload_rejects_invalid_mark_groups(group):
    from apps.ipso.views import _normalize_record, UploadValidationError
    with pytest.raises(UploadValidationError):
        _normalize_record('martellate', 1, wire_record(group=group))


def test_csv_group_round_trip_and_idempotency(group_item, species, writer_user):
    from apps.piano_di_taglio.mark_import import render_mark_csv
    client = Client()
    client.force_login(writer_user)
    mark = make_mark(group_item, species[0], group='B')
    original = render_mark_csv(group_item)
    rows = list(csv.DictReader(io.StringIO(original), delimiter=';'))
    assert rows[0]['Gruppo'] == 'B'
    mark.delete()
    body = dict(harvest_plan_item_id=group_item.id, file=base64.b64encode(original.encode()).decode(), nonce='groups-csv')
    for nonce in ['groups-csv', 'groups-csv-retry']:
        body['nonce'] = nonce
        response = client.post('/api/piano-di-taglio/mark/import-csv/', json.dumps(body), content_type='application/json')
        assert response.status_code == 200, response.content
    assert TreeMark.objects.filter(harvest_plan_item=group_item).count() == 1
    assert TreeMark.objects.get(harvest_plan_item=group_item).group == 'B'


def test_staged_mark_import_keeps_group(group_item, species):
    from types import SimpleNamespace
    from apps.ipso.views import _martellate_import_rows, _normalize_record
    from apps.piano_di_taglio.mark_import import import_mark_rows
    record = wire_record(group='D')
    record.update(region_id=group_item.parcel.region_id, parcel_id=group_item.parcel_id,
                  species_id=species[0].id)
    record = _normalize_record('martellate', 1, record)
    rows, errors = _martellate_import_rows(SimpleNamespace(session_id='groups-import'),
        {'session': {'operator': 'Mario'}, 'records': [record]}, group_item)
    assert not errors
    assert not import_mark_rows(group_item, rows).errors
    assert TreeMark.objects.get(harvest_plan_item=group_item).group == 'D'
