"""Group edits must not silently reestimate historical measurements."""
import json
from decimal import Decimal

from django.test import Client
from test.test_mark_groups import group_item, make_mark


def test_group_edit_preserves_stored_volume_and_rejects_stale_edit(group_item, species, writer_user):
    mark = make_mark(group_item, species[0], group='A', volume_m3=Decimal('9.8765'), mass_q=Decimal('12.345'))
    client = Client()
    client.force_login(writer_user)
    form = client.get(f'/api/piano-di-taglio/mark/form/{mark.id}/').json()['html']
    assert 'name="group"' in form and 'value="A" selected' in form
    body = dict(row_id=mark.id, version=mark.version, harvest_plan_item_id=group_item.id,
        species_id=species[0].id, number=1, group='B', d_cm=30, h_m='20', h_measured=False,
        date='2026-12-06', operator='Mario', nonce='group-edit')
    response = client.post('/api/piano-di-taglio/mark/save/', json.dumps(body), content_type='application/json')
    assert response.status_code == 200, response.content
    mark.refresh_from_db()
    assert mark.group == 'B'
    assert mark.volume_m3 == Decimal('9.8765')
    assert mark.mass_q == Decimal('12.345')
    body.update(group='C', nonce='stale-group-edit')
    stale = client.post('/api/piano-di-taglio/mark/save/', json.dumps(body), content_type='application/json')
    assert stale.json()['status'] == 'conflict', stale.content
    mark.refresh_from_db()
    assert mark.group == 'B'
