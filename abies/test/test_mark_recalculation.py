"""Opt-in recalculation preserves captured measurements unless requested."""
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from math import log
from uuid import uuid4

import pytest
from django.db import connection
from django.test.utils import CaptureQueriesContext

from apps.base import hypsometry
from apps.base.models import (
    DigestStatus, HarvestPlanItem, HypsoParam, Species, Tree, TreeMark, UsedNonce,
    VolumeEquation,
)
from config import strings as S
from test.test_audit_ordering import audit
from test.test_mark_bulk_edit import marks, payload, post  # noqa: F401 — shared fixture

pytestmark = pytest.mark.django_db
HEIGHT = 'recalculate_heights'
VOLUME = 'recalculate_volumes'
MASS = 'recalculate_mass'


def equations(mark, *, height=True, volume=True, a=0, b=25):
    species = mark.tree.species
    if height:
        hypsometry.replace_active_set([
            hypsometry.ParamRow(mark.parcel.region, species, a, b, None, None),
        ], source='manual', min_n=None, survey_ids=[])
    if volume:
        VolumeEquation.objects.update_or_create(species=species,
            defaults={'proxy_species': None, 'b0': 0, 'b1': Decimal('.05'), 'b2': None})
    else:
        # Remove proxy dependants before removing their target equation.
        VolumeEquation.objects.filter(proxy_species=species).delete()
        VolumeEquation.objects.filter(species=species).delete()


@pytest.mark.parametrize('flags', [dict(zip((HEIGHT, VOLUME, MASS), flags))
                                 for flags in product((False, True), repeat=3) if any(flags)])
@pytest.mark.parametrize('state', ['measured', 'estimated', 'unknown'])
@pytest.mark.parametrize('has_height,has_volume', list(product((False, True), repeat=2)))
def test_recalculation_combinations(client, writer_user, marks, flags, state, has_height, has_volume):
    client.force_login(writer_user)
    tm = marks[0]
    tm.h_measured = state == 'measured'
    tm.h_m = None if state == 'unknown' else Decimal('20')
    tm.volume_m3 = None if state == 'unknown' else Decimal('7.1234')
    tm.mass_q = None if state == 'unknown' else Decimal('45.678')
    tm.save()
    equations(tm, height=has_height, volume=has_volume)
    before = TreeMark.objects.values().get(pk=tm.pk)
    unselected = list(TreeMark.objects.exclude(pk=tm.pk).values())
    history_count = tm.harvest_plan_item.history.count()
    response = post(client, payload([tm], flags))
    assert response.status_code == 200, response.content
    tm.refresh_from_db()
    height_changed = has_height and state != 'measured' and (
        flags[HEIGHT] or (flags[VOLUME] and state == 'unknown'))
    expected_h = Decimal('25') if height_changed else before['h_m']
    volume_computed = has_volume and expected_h is not None and (flags[VOLUME] or height_changed)
    expected_v = (Decimal('1.1250') if expected_h == 25 else Decimal('.9000')) if volume_computed else before['volume_m3']
    mass_computed = volume_computed or flags[MASS]
    expected_m = (expected_v * Decimal('9')).quantize(Decimal('.001')) if mass_computed and expected_v is not None else before['mass_q']
    assert (tm.h_m, tm.volume_m3, tm.mass_q) == (expected_h, expected_v, expected_m)
    assert tm.h_measured == before['h_measured']
    changed = (expected_h, expected_v, expected_m) != (before['h_m'], before['volume_m3'], before['mass_q'])
    assert tm.version == before['version'] + changed
    assert tm.harvest_plan_item.history.count() == history_count + changed
    after = TreeMark.objects.values().get(pk=tm.pk)
    for key in ('h_m', 'volume_m3', 'mass_q', 'version', 'modified_at'):
        before.pop(key)
        after.pop(key)
    assert after == before, 'Recalculation preserves identity, GPS, operator, group and import fingerprint'
    assert list(TreeMark.objects.exclude(pk=tm.pk).values()) == unselected


def test_height_and_volume_use_actual_parcel_region_and_current_species_ids(client, writer_user, marks, parcels, species):
    client.force_login(writer_user)
    tm = marks[1]
    tm.parcel = parcels[2]
    tm.save()
    equations(tm, a=7, b=-4)
    # The intervention's parcel and archived coefficients must not select the equation.
    hypsometry.merge_active_set([
        hypsometry.ParamRow(tm.parcel.region, tm.tree.species, 8, -5, None, None),
        hypsometry.ParamRow(parcels[0].region, tm.tree.species, 0, 90, None, None),
    ], source='manual')
    Species.objects.filter(pk=tm.tree.species_id).update(common_name='Renamed fir', density=Decimal('8.75'))
    result = post(client, payload([tm], {HEIGHT: True}))
    assert result.status_code == 200, result.content
    tm.refresh_from_db()
    height = Decimal(str(8 * log(30) - 5)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    assert tm.h_m == height
    expected_volume = Decimal(str(.05 * 900 * float(height) / 1000)).quantize(Decimal('.0001'))
    assert tm.volume_m3 == expected_volume
    assert tm.mass_q == (expected_volume * Decimal('8.75')).quantize(Decimal('.001'), rounding=ROUND_HALF_UP)


def test_volume_proxy_uses_own_density_but_not_proxy_height_equation(client, writer_user, marks, species):
    client.force_login(writer_user)
    tm = marks[2]
    equations(tm)
    bucket = species[4]
    Species.objects.filter(pk=bucket.pk).update(density=Decimal('7.25'))
    tm.tree.species = bucket
    tm.tree.save()
    response = post(client, payload([tm], {VOLUME: True}))
    assert response.status_code == 200
    tm.refresh_from_db()
    assert (tm.h_m, tm.volume_m3, tm.mass_q) == (None, None, None)
    hypsometry.merge_active_set([
        hypsometry.ParamRow(tm.parcel.region, bucket, 0, 30, None, None),
    ], source='manual')
    response = post(client, payload([tm], {VOLUME: True}))
    assert response.status_code == 200
    tm.refresh_from_db()
    assert (tm.h_m, tm.volume_m3, tm.mass_q) == (Decimal('30'), Decimal('1.3500'), Decimal('9.788'))


@pytest.mark.parametrize('b', [-5, 0, .004])
def test_nonpositive_or_rounded_zero_height_is_unavailable(client, writer_user, marks, b):
    client.force_login(writer_user)
    equations(marks[2], b=b)
    before = list(TreeMark.objects.values())
    result = post(client, payload(marks, {HEIGHT: True, VOLUME: True}))
    assert result.status_code == 200
    marks[2].refresh_from_db()
    assert marks[2].h_m is None and marks[2].volume_m3 is None and marks[2].mass_q is None
    marks[1].refresh_from_db()
    assert marks[1].h_m == before[1]['h_m'], 'Unavailable estimates also preserve an existing height'


def test_zero_volume_is_a_valid_result_not_an_unavailable_estimate(client, writer_user, marks):
    client.force_login(writer_user)
    equations(marks[0])
    VolumeEquation.objects.filter(species_id=marks[0].tree.species_id).update(b0=-1, b1=0)
    result = post(client, payload(marks[:2], {VOLUME: True}))
    assert result.status_code == 200
    for tm in marks[:2]:
        tm.refresh_from_db()
        assert tm.volume_m3 == 0 and tm.mass_q == 0


def test_mass_only_uses_stored_volume_without_requiring_equations(client, writer_user, marks):
    client.force_login(writer_user)
    marks[1].volume_m3 = Decimal('0')
    marks[1].save()
    equations(marks[0], height=False, volume=False)
    Species.objects.filter(pk=marks[0].tree.species_id).update(density=Decimal('8.25'))
    parent = HarvestPlanItem.objects.values().get(pk=marks[0].harvest_plan_item_id)
    result = post(client, payload(marks, {MASS: True, 'group': 'C'}))
    assert result.status_code == 200
    for tm in marks:
        original_h, original_v = tm.h_m, tm.volume_m3
        tm.refresh_from_db()
        assert (tm.h_m, tm.volume_m3) == (original_h, original_v)
        assert tm.mass_q == (original_v * Decimal('8.25')).quantize(Decimal('.001')) if original_v is not None else tm.mass_q is None
        assert tm.group == 'C' and tm.version == 2
    assert HarvestPlanItem.objects.values().get(pk=marks[0].harvest_plan_item_id) == parent


def test_matching_estimated_height_does_not_imply_a_volume_or_mass_request(client, writer_user, marks):
    client.force_login(writer_user)
    equations(marks[1])
    marks[1].h_m = Decimal('25')
    marks[1].save()
    before = TreeMark.objects.values().get(pk=marks[1].pk)
    response = post(client, payload([marks[1]], {HEIGHT: True}))
    assert response.status_code == 200
    assert TreeMark.objects.values().get(pk=marks[1].pk) == before


def test_volume_recalculation_patches_totals_and_audits_one_frozen_event(client, writer_user, marks, settings):
    client.force_login(writer_user)
    equations(marks[0])
    marks[2].h_m, marks[2].volume_m3, marks[2].mass_q = Decimal('20'), Decimal('10'), Decimal('90')
    marks[2].save()
    item = marks[0].harvest_plan_item
    parent = HarvestPlanItem.objects.values().get(pk=item.pk)
    count = item.history.count()
    for name in (f'mark_trees_{item.pk}', 'harvest_plan_items', 'future_production', 'audit'):
        DigestStatus.objects.update_or_create(name=name, defaults={'stale': False})
    response = post(client, payload(marks[:2], {VOLUME: True, 'operator': 'Corrected'}))
    assert response.status_code == 200, response.content
    item.refresh_from_db()
    assert item.volume_marked_m3 == Decimal('11.8000'), 'Totals include unselected marks'
    assert item.version == parent['version'] and item.state == parent['state']
    assert item.date_actual == parent['date_actual']
    assert item.history.count() == count + 1
    history = item.history.first()
    assert history.volume_marked_m3 == item.volume_marked_m3
    assert history.history_user_id == writer_user.pk
    assert len(history.mark_changes) == 2
    assert history.mark_changes[0]['before']['volume_m3'] == '7.1234'
    assert history.mark_changes[0]['after']['volume_m3'] == '0.9000'
    assert {patch['data_id'] for patch in response.json()['patches']} == {f'mark_trees_{item.pk}', 'harvest_plan_items'}
    assert response.json()['invalidates'] == {'data_ids': ['future_production', 'audit']}
    assert all(DigestStatus.objects.get(name=name).stale
               for name in (f'mark_trees_{item.pk}', 'harvest_plan_items', 'future_production', 'audit'))
    identity = f'base.harvestplanitem:{history.history_id}'
    event = next(row for row in audit(settings) if row['row_id'] == identity)
    assert '7,1234' in event[S.COL_OLD_VALUE] and '0,9000' in event[S.COL_NEW_VALUE]
    TreeMark.objects.filter(harvest_plan_item=item).delete()
    assert next(row for row in audit(settings) if row['row_id'] == identity) == event


def test_unchanged_recalculation_is_a_noop_and_nonce_replays_capture_original_result(client, writer_user, marks):
    client.force_login(writer_user)
    equations(marks[1])
    body = {**payload(marks, {HEIGHT: True, VOLUME: True, MASS: True}), 'nonce': str(uuid4())}
    response = post(client, body)
    assert response.status_code == 200
    before = list(TreeMark.objects.values())
    item = marks[0].harvest_plan_item
    parent, histories = HarvestPlanItem.objects.values().get(pk=item.pk), item.history.count()
    dirty = list(DigestStatus.objects.order_by('pk').values())
    fresh = list(TreeMark.objects.order_by('pk'))
    again = post(client, payload(fresh, {HEIGHT: True, VOLUME: True, MASS: True}))
    assert again.status_code == 200 and again.json().get('patches', []) == []
    assert list(TreeMark.objects.values()) == before
    assert HarvestPlanItem.objects.values().get(pk=item.pk) == parent
    assert item.history.count() == histories
    assert list(DigestStatus.objects.order_by('pk').values()) == dirty
    VolumeEquation.objects.filter(species_id=marks[0].tree.species_id).update(b0=1000)
    assert post(client, body).json() == response.json()
    assert list(TreeMark.objects.values()) == before and item.history.count() == histories


@pytest.mark.parametrize('key', [HEIGHT, VOLUME, MASS])
@pytest.mark.parametrize('bad', ['true', 'false', 1, 0, None, [], {}])
def test_recalculation_flags_are_strict_booleans(client, writer_user, marks, key, bad):
    client.force_login(writer_user)
    before = list(TreeMark.objects.values())
    result = post(client, payload(marks, {key: bad, 'group': 'C'}))
    assert result.status_code == 400
    assert list(TreeMark.objects.values()) == before


def test_false_flags_do_not_request_an_operation(client, writer_user, marks):
    client.force_login(writer_user)
    before = list(TreeMark.objects.values())
    result = post(client, payload(marks, {HEIGHT: False, VOLUME: False, MASS: False}))
    assert result.status_code == 400
    assert list(TreeMark.objects.values()) == before
    assert post(client, payload(marks, {HEIGHT: False, VOLUME: False, MASS: False, 'group': 'C'})).status_code == 200
    assert list(TreeMark.objects.values_list('h_m', flat=True)) == [row['h_m'] for row in before]


@pytest.mark.parametrize('failure', ['overflow_height', 'overflow_volume', 'overflow_mass', 'total'])
@pytest.mark.parametrize('with_nonce', [False, True])
def test_recalculation_failure_rolls_back_rows_totals_history_and_nonce(client, writer_user, marks, monkeypatch, failure, with_nonce):
    from apps.piano_di_taglio import mark_bulk_edit

    client.force_login(writer_user)
    equations(marks[0], b=1000 if failure == 'overflow_height' else 25)
    if failure == 'overflow_volume':
        VolumeEquation.objects.filter(species_id=marks[0].tree.species_id).update(b1=100000)
    if failure == 'overflow_mass':
        Species.objects.filter(pk=marks[0].tree.species_id).update(density=99)
        VolumeEquation.objects.filter(species_id=marks[0].tree.species_id).update(b1=Decimal('300'))
    before = list(TreeMark.objects.values())
    item = marks[0].harvest_plan_item
    parent, count = HarvestPlanItem.objects.values().get(pk=item.pk), item.history.count()
    dirty = list(DigestStatus.objects.order_by('pk').values())
    body = payload(marks, {HEIGHT: True, VOLUME: True})
    if with_nonce:
        body['nonce'] = str(uuid4())
    if failure == 'total':
        refresh = mark_bulk_edit.refresh_marked_total
        def fail(*args, **kwargs):
            refresh(*args, **kwargs)
            raise RuntimeError('Injected total failure')
        monkeypatch.setattr(mark_bulk_edit, 'refresh_marked_total', fail)
        with pytest.raises(RuntimeError, match='Injected total failure'):
            post(client, body)
    else:
        result = post(client, body)
        assert result.status_code == 400, result.content
    assert list(TreeMark.objects.values()) == before
    assert HarvestPlanItem.objects.values().get(pk=item.pk) == parent
    assert item.history.count() == count
    assert list(DigestStatus.objects.order_by('pk').values()) == dirty
    if with_nonce:
        assert not UsedNonce.objects.filter(nonce=body['nonce']).exists()


def test_reference_queries_do_not_scale_with_tree_count(client, writer_user, marks):
    client.force_login(writer_user)
    equations(marks[0])
    selection = list(TreeMark.objects.all())
    for number in range(4, 34):
        original = marks[1]
        selection.append(TreeMark.objects.create(harvest_plan_item=original.harvest_plan_item,
            tree=Tree.objects.create(species=original.tree.species), parcel=original.parcel,
            date=original.date, number=number, d_cm=30, h_m=20))
    with CaptureQueriesContext(connection) as queries:
        result = post(client, payload(selection, {HEIGHT: True, VOLUME: True, MASS: True}))
    assert result.status_code == 200
    for table in ('base_hypsoparam', 'base_volumeequation'):
        reads = [q['sql'] for q in queries if q['sql'].lstrip().upper().startswith('SELECT') and f'FROM "{table}"' in q['sql']]
        assert len(reads) == 1, reads


def test_equation_and_density_edits_preserve_existing_marks_samples_and_totals(client, writer_user, marks):
    from apps.base.models import Sample, Survey, TreeSample
    from test.test_species_equation_editor import body, post as save_species

    client.force_login(writer_user)
    tm = marks[0]
    spruce = Species.objects.create(common_name='Abete rosso', latin_name='Picea abies',
                                    botanical_type='conifer', density=9)
    tm.tree.species = spruce
    tm.tree.save()
    tm.volume_m3 = tm.mass_q = None
    tm.save()
    sample = Sample.objects.create(survey=Survey.objects.create(name='Reference preservation'), date=tm.date)
    TreeSample.objects.create(sample=sample, tree=Tree.objects.create(species=spruce), parcel=tm.parcel,
                              number=1, d_cm=30, h_m=20, h_measured=True,
                              volume_m3=Decimal('7.1234'), mass_q=Decimal('45.678'))
    before_marks = list(TreeMark.objects.values())
    before_samples = list(TreeSample.objects.values())
    before_parent = HarvestPlanItem.objects.values().get(pk=tm.harvest_plan_item_id)
    changes = body(client, spruce,
        volume_equation={'mode': 'own', 'b0': '1000', 'b1': '0', 'b2': '', 'source': 'New equation'},
        height_equations=[{'region_id': tm.parcel.region_id, 'enabled': True, 'a': '0', 'b': '25', 'n': '', 'r2': ''}])
    changes['density'] = '8.25'
    result = save_species(client, changes)
    assert result.status_code == 200, result.content
    assert list(TreeMark.objects.values()) == before_marks
    assert list(TreeSample.objects.values()) == before_samples
    assert HarvestPlanItem.objects.values().get(pk=tm.harvest_plan_item_id) == before_parent
    # This is the explicit opt-in needed to fill the formerly missing spruce volume.
    result = post(client, payload([tm], {VOLUME: True}))
    assert result.status_code == 200
    tm.refresh_from_db()
    assert (tm.h_m, tm.volume_m3, tm.mass_q) == (Decimal('20'), Decimal('1'), Decimal('8.250'))
    assert tm.h_measured is True
    assert list(TreeSample.objects.values()) == before_samples


def test_importing_new_height_parameters_also_preserves_captured_values(client, writer_user, marks):
    client.force_login(writer_user)
    before = list(TreeMark.objects.values())
    equations(marks[0])
    hypsometry.replace_active_set([
        hypsometry.ParamRow(marks[0].parcel.region, marks[0].tree.species, 9, -6, .8, 30),
    ], source='imported', min_n=None, survey_ids=[])
    assert list(TreeMark.objects.values()) == before
