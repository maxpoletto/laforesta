"""Tests for middleware: CSP, nonce dedup, rate limiting."""

import json
from datetime import timedelta

import pytest
from django.conf import settings
from django.contrib.auth.models import AnonymousUser
from django.core.files.uploadedfile import SimpleUploadedFile
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.test import Client, RequestFactory

from apps.base.middleware import (
    CSPMiddleware, NonceMiddleware, RateLimitMiddleware, save_nonce,
)
from apps.base.models import UsedNonce
from config import strings as S
from config.constants import (
    DATA_ID, FIELD_DATE, FIELD_NONCE, RECORD, ROW_ID, STATUS,
    STATUS_RATE_LIMITED,
)


# -- Helpers ----------------------------------------------------------------

def ok_response(request):
    return HttpResponse('OK')


def json_ok_response(request):
    return JsonResponse({'result': 'ok'})


# -- CSP -------------------------------------------------------------------

class TestCSPMiddleware:
    def test_header_on_html_page(self, db):
        resp = Client().get('/login/')
        csp = resp['Content-Security-Policy']
        assert "script-src 'self'" in csp
        assert "default-src 'self'" in csp
        assert "base-uri 'self'" in csp
        assert "object-src 'none'" in csp
        img_src = csp.split('img-src')[1].split(';')[0]
        assert 'blob:' in img_src

    def test_blocks_inline_scripts(self, db):
        resp = Client().get('/login/')
        csp = resp['Content-Security-Policy']
        assert "'unsafe-inline'" not in csp.split('script-src')[1].split(';')[0]

    def test_header_on_arbitrary_view(self):
        mw = CSPMiddleware(ok_response)
        resp = mw(RequestFactory().get('/anything/'))
        assert 'Content-Security-Policy' in resp


# -- Nonce -----------------------------------------------------------------

class TestNonceMiddleware:
    def test_multipart_replay_returns_cached_response(self, admin_user):
        cached = {DATA_ID: 'observations', ROW_ID: 42}
        save_nonce('multipart-replay', admin_user, cached)
        request = RequestFactory().post(
            '/api/bosco/observations/save/',
            {FIELD_NONCE: 'multipart-replay'},
        )
        request.user = admin_user

        response = NonceMiddleware(json_ok_response)(request)

        assert json.loads(response.content) == cached

    def test_fresh_multipart_preserves_form_fields_and_file(self, admin_user):
        content = b'\xff\xd8\xffphoto'
        request = RequestFactory().post('/api/bosco/observations/save/', {
            FIELD_NONCE: 'multipart-fresh',
            'category_ids': ['1', '2'],
            'photos': SimpleUploadedFile('photo.jpg', content, 'image/jpeg'),
        })
        request.user = admin_user

        def view(request):
            assert request.POST.getlist('category_ids') == ['1', '2']
            assert request.FILES['photos'].read() == content
            return json_ok_response(request)

        assert NonceMiddleware(view)(request).status_code == 200

    def test_replay_returns_cached_response(self, admin_user):
        cached = {DATA_ID: 'prelievi', ROW_ID: 42, RECORD: [42, '2024-01-01']}
        save_nonce('nonce-aaa', admin_user, cached)

        request = RequestFactory().post(
            '/api/prelievi/save/',
            data=json.dumps({FIELD_NONCE: 'nonce-aaa', FIELD_DATE: '2024-01-01'}),
            content_type='application/json',
        )
        request.user = admin_user
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == cached

    def test_fresh_nonce_passes_through(self, db):
        request = RequestFactory().post(
            '/api/prelievi/save/',
            data=json.dumps({FIELD_NONCE: 'nonce-bbb'}),
            content_type='application/json',
        )
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == {'result': 'ok'}

    def test_replay_is_scoped_to_user(self, admin_user, writer_user):
        cached = {DATA_ID: 'prelievi', ROW_ID: 42, RECORD: [42, '2024-01-01']}
        save_nonce('nonce-scoped', admin_user, cached)

        request = RequestFactory().post(
            '/api/prelievi/save/',
            data=json.dumps({FIELD_NONCE: 'nonce-scoped'}),
            content_type='application/json',
        )
        request.user = writer_user
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == {'result': 'ok'}

    def test_no_nonce_field_passes_through(self, db):
        request = RequestFactory().post(
            '/api/prelievi/save/',
            data=json.dumps({FIELD_DATE: '2024-01-01'}),
            content_type='application/json',
        )
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == {'result': 'ok'}

    def test_non_json_post_passes_through(self, db):
        request = RequestFactory().post(
            '/api/prelievi/save/',
            data={FIELD_NONCE: 'nonce-ccc'},
        )
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == {'result': 'ok'}

    def test_get_request_passes_through(self):
        request = RequestFactory().get('/api/prelievi/data/')
        resp = NonceMiddleware(ok_response)(request)
        assert resp.content == b'OK'

    def test_malformed_json_passes_through(self, db):
        request = RequestFactory().post(
            '/api/prelievi/save/',
            data=b'{bad json',
            content_type='application/json',
        )
        resp = NonceMiddleware(json_ok_response)(request)
        assert json.loads(resp.content) == {'result': 'ok'}

    def test_save_nonce_creates_record(self, admin_user):
        save_nonce('nonce-ddd', admin_user, {ROW_ID: 1})
        used = UsedNonce.objects.get(nonce='nonce-ddd')
        assert json.loads(used.response_json) == {ROW_ID: 1}
        assert used.user == admin_user

    def test_save_nonce_prunes_old_records(self, admin_user):
        old = UsedNonce.objects.create(
            nonce='nonce-old', user=admin_user, response_json='{}',
        )
        UsedNonce.objects.filter(pk=old.pk).update(
            created_at=timezone.now() - timedelta(hours=25),
        )
        recent = UsedNonce.objects.create(
            nonce='nonce-recent', user=admin_user, response_json='{}',
        )

        save_nonce('nonce-new', admin_user, {ROW_ID: 1})

        assert not UsedNonce.objects.filter(pk=old.pk).exists()
        assert UsedNonce.objects.filter(pk=recent.pk).exists()
        assert UsedNonce.objects.filter(nonce='nonce-new').exists()

    def test_save_nonce_ignores_duplicate_nonce(self, admin_user):
        save_nonce('nonce-dupe', admin_user, {ROW_ID: 1})
        save_nonce('nonce-dupe', admin_user, {ROW_ID: 2})

        used = UsedNonce.objects.get(nonce='nonce-dupe', user=admin_user)
        assert json.loads(used.response_json) == {ROW_ID: 1}


# -- Rate limiting ---------------------------------------------------------


def test_rate_limit_middleware_wraps_nonce_replay():
    middleware = list(settings.MIDDLEWARE)
    assert middleware.index('apps.base.middleware.RateLimitMiddleware') < \
        middleware.index('apps.base.middleware.NonceMiddleware')


class TestRateLimitMiddleware:
    def test_terrain_tiles_and_binary_chunks_do_not_consume_domain_quotas(self, settings, writer_user):
        settings.API_READ_RATE_LIMIT = settings.API_WRITE_RATE_LIMIT = 1
        settings.API_TILE_RATE_LIMIT = settings.API_UPLOAD_RATE_LIMIT = 3
        from django.test import RequestFactory
        factory = RequestFactory()
        middleware = RateLimitMiddleware(ok_response)
        def request(path, method='get'):
            value = getattr(factory, method)(path)
            value.user = writer_user
            return middleware(value).status_code
        key = '00000000-0000-0000-0000-000000000001'
        tile = f'/api/bosco/terrain/1/{key}/hillshade/1m/20/1/1.png'
        chunk = f'/api/impostazioni/terrain/imports/{key}/files/{key}/'
        for _ in range(3):
            assert request(tile) == request(chunk, 'put') == 200
        assert request(tile) == request(chunk, 'put') == 429
        assert request('/api/bosco/parcels/data/') == 200
        assert request('/api/impostazioni/terrain/imports/', 'post') == 200

    @pytest.fixture(autouse=True)
    def _rate_limit_settings(self, settings):
        settings.API_READ_RATE_LIMIT = 60
        settings.API_WRITE_RATE_LIMIT = 60
        settings.API_RATE_WINDOW_S = 60

    def test_lease_control_has_a_separate_bounded_quota(self, admin_user, settings):
        settings.API_LEASE_RATE_LIMIT = 2
        settings.API_WRITE_RATE_LIMIT = 1
        mw = RateLimitMiddleware(ok_response)

        def send(path):
            request = RequestFactory().post(path)
            request.user = admin_user
            return mw(request).status_code

        path = '/api/impostazioni/cartography/1/lease/renew/'
        assert [send(path) for _ in range(3)] == [200, 200, 429]
        assert send('/api/impostazioni/cartography/1/road-points/') == 200
        assert send('/api/impostazioni/cartography/1/road-points/') == 429
        assert send('/api/impostazioni/cartography/1/lease/unknown/') == 429

    def test_under_limit_passes(self, admin_user):
        mw = RateLimitMiddleware(ok_response)
        for _ in range(5):
            request = RequestFactory().get('/api/prelievi/data/')
            request.user = admin_user
            assert mw(request).status_code == 200

    def test_over_limit_returns_429(self, admin_user):
        mw = RateLimitMiddleware(ok_response)
        for _ in range(60):
            request = RequestFactory().get('/api/prelievi/data/')
            request.user = admin_user
            mw(request)

        request = RequestFactory().get('/api/prelievi/data/')
        request.user = admin_user
        resp = mw(request)
        assert resp.status_code == 429
        assert json.loads(resp.content)[STATUS] == STATUS_RATE_LIMITED

    def test_reads_and_writes_use_separate_quotas(
        self, admin_user, settings,
    ):
        settings.API_READ_RATE_LIMIT = 2
        settings.API_WRITE_RATE_LIMIT = 1
        mw = RateLimitMiddleware(ok_response)

        for _ in range(2):
            request = RequestFactory().get('/api/prelievi/data/')
            request.user = admin_user
            assert mw(request).status_code == 200

        request = RequestFactory().post('/api/prelievi/save/')
        request.user = admin_user
        assert mw(request).status_code == 200

        request = RequestFactory().get('/api/prelievi/data/')
        request.user = admin_user
        assert mw(request).status_code == 429
        request = RequestFactory().post('/api/prelievi/save/')
        request.user = admin_user
        assert mw(request).status_code == 429

    def test_non_api_path_not_limited(self, admin_user):
        mw = RateLimitMiddleware(ok_response)
        for _ in range(100):
            request = RequestFactory().get('/prelievi')
            request.user = admin_user
            assert mw(request).status_code == 200

    def test_unauthenticated_not_limited(self):
        mw = RateLimitMiddleware(ok_response)
        for _ in range(100):
            request = RequestFactory().get('/api/prelievi/data/')
            request.user = AnonymousUser()
            assert mw(request).status_code == 200

    def test_different_users_have_separate_limits(self, admin_user, writer_user):
        mw = RateLimitMiddleware(ok_response)

        # Exhaust admin's quota.
        for _ in range(60):
            request = RequestFactory().get('/api/prelievi/data/')
            request.user = admin_user
            mw(request)

        # Writer should still pass.
        request = RequestFactory().get('/api/prelievi/data/')
        request.user = writer_user
        assert mw(request).status_code == 200

        # Admin should be blocked.
        request = RequestFactory().get('/api/prelievi/data/')
        request.user = admin_user
        assert mw(request).status_code == 429
