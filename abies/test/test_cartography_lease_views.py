"""Lease HTTP contracts and cross-entry-point/concurrency protection."""
from uuid import uuid4

import pytest

pytestmark = pytest.mark.django_db


def test_fresh_edit_snapshots_are_compressed_for_mobile_connections(client, writer_user, parcels):
    import gzip
    import json
    from apps.base.models import MapDrawing
    region = parcels[0].region
    MapDrawing.objects.create(region=region, name='Long walk', parts=[{'type': 'LineString',
        'coordinates': [[16 + index / 1e6, 38] for index in range(2000)]}])
    client.force_login(writer_user)
    root = f'/api/impostazioni/cartography/{region.pk}/'
    for response in (client.get(root, HTTP_ACCEPT_ENCODING='gzip'),
                     client.post(root + 'lease/acquire/', {'token': str(uuid4())},
                                 content_type='application/json', HTTP_ACCEPT_ENCODING='gzip')):
        assert response.status_code == 200
        assert response['Content-Encoding'] == 'gzip'
        decoded = gzip.decompress(response.content)
        assert len(response.content) < len(decoded) / 3
        data = json.loads(decoded)
        workspace = data.get('workspace', data)
        assert len(workspace['drawings'][0]['parts'][0]['coordinates']) == 2000


def test_api_acquisition_and_guarded_writes_use_live_ownership(client, writer_user, regions):
    from apps.base.models import CartographyLease, MapDrawing

    region = regions[0]
    client.force_login(writer_user)
    root = f'/api/impostazioni/cartography/{region.pk}/'
    token = str(uuid4())
    response = client.post(root + 'lease/acquire/', {'token': token}, content_type='application/json')
    assert response.status_code == 200, response.content
    snapshot = response.json()
    assert snapshot['token'] == token and snapshot['workspace']['drawings'] == []
    assert snapshot['geo']['type'] == 'FeatureCollection'
    blocked = client.post(root + 'lease/acquire/', {'token': str(uuid4())}, content_type='application/json')
    assert blocked.status_code == 409
    body = {'nonce': str(uuid4()), 'name': 'Fresh drawing',
            'parts': [{'type': 'Point', 'coordinates': [16, 38]}]}
    assert client.post(root + 'create/', body, content_type='application/json').status_code == 409
    assert not MapDrawing.objects.exists()
    body['cartography_lease'] = token
    saved = client.post(root + 'create/', body, content_type='application/json')
    assert saved.status_code == 200, saved.content
    assert MapDrawing.objects.get().name == 'Fresh drawing'
    assert not CartographyLease.objects.filter(pk=region.pk).exists()
    # Reusing the acquisition token reads a fresh workspace, not an old receipt.
    fresh = client.post(root + 'lease/acquire/', {'token': token}, content_type='application/json')
    assert fresh.status_code == 200
    assert fresh.json()['workspace']['drawings'][0]['name'] == 'Fresh drawing'
    assert fresh.json()['baseline'] != snapshot['baseline']


def test_lease_api_permissions_and_malformed_tokens(client, reader_user, writer_user, regions):
    root = f'/api/impostazioni/cartography/{regions[0].pk}/lease/'
    assert client.post(root + 'acquire/', {}).status_code == 302
    client.force_login(reader_user)
    assert client.post(root + 'acquire/', {'token': str(uuid4())}, content_type='application/json').status_code == 403
    client.force_login(writer_user)
    for token in (None, '', 12, [], {}, 'not-a-uuid'):
        assert client.post(root + 'acquire/', {'token': token}, content_type='application/json').status_code == 400


def test_bosco_and_region_writes_cannot_bypass_an_editor(client, writer_user, parcels):
    from apps.base import cartography_leases as leases

    parcel = parcels[0]
    leases.acquire(parcel.region_id, writer_user, uuid4())
    client.force_login(writer_user)
    body = {'nonce': str(uuid4()), 'row_id': parcel.pk, 'version': parcel.version}
    response = client.post('/api/bosco/parcels/metadata/save/', body, content_type='application/json')
    assert response.status_code == 409, response.content
    response = client.post(f'/api/impostazioni/cartography/regions/{parcel.region_id}/save/',
                           {'nonce': str(uuid4()), 'version': parcel.region.version, 'name': 'Blocked'},
                           content_type='application/json')
    assert response.status_code == 409, response.content
    assert parcel.region.__class__.objects.get(pk=parcel.region_id).name == parcel.region.name


@pytest.mark.django_db(transaction=True)
def test_overlapping_acquisitions_have_one_owner(regions, writer_user, tmp_path, monkeypatch):
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from django.db import connection, connections
    from django.test import Client
    from apps.base import cartography_leases as leases

    clients = [Client(), Client()]
    for client in clients:
        client.force_login(writer_user)
    database = tmp_path / 'leases.sqlite3'
    connection.ensure_connection()
    with closing(sqlite3.connect(database)) as snapshot:
        connection.connection.backup(snapshot)
        snapshot.execute('PRAGMA journal_mode=WAL')
    monkeypatch.setitem(connections.databases, 'default', {**connection.settings_dict, 'NAME': str(database)})
    acquired, proceed, competing = (threading.Event() for _ in range(3))
    original = leases.baseline

    def pause(region_id):
        if threading.current_thread().name.startswith('first'):
            acquired.set()
            assert proceed.wait(10)
        return original(region_id)

    monkeypatch.setattr(leases, 'baseline', pause)
    tokens = [str(uuid4()), str(uuid4())]

    def submit(index):
        def observe(execute, sql, params, many, context):
            if index == 1 and sql.lstrip().upper().startswith('UPDATE'):
                competing.set()
            return execute(sql, params, many, context)
        try:
            with connections['default'].execute_wrapper(observe):
                return clients[index].post(f'/api/impostazioni/cartography/{regions[0].pk}/lease/acquire/',
                                           {'token': tokens[index]}, content_type='application/json')
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='first') as first_pool, \
            ThreadPoolExecutor(max_workers=1, thread_name_prefix='second') as second_pool:
        first = first_pool.submit(submit, 0)
        try:
            assert acquired.wait(10)
            second = second_pool.submit(submit, 1)
            assert competing.wait(10)
            assert not second.done()
        finally:
            proceed.set()
        assert first.result(10).status_code == 200
        assert second.result(10).status_code == 409
    with closing(sqlite3.connect(database)) as snapshot:
        assert snapshot.execute('SELECT token FROM base_cartographylease').fetchall() == [(tokens[0].replace('-', ''),)]
