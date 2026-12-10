"""Region leases protect long edits without holding an SQLite transaction."""
from datetime import timedelta
from uuid import uuid4

import pytest
from django.utils import timezone

pytestmark = pytest.mark.django_db


def test_lease_ownership_tabs_expiry_and_late_release(regions, writer_user, reader_user):
    from apps.base import cartography_leases as leases

    region = regions[0]
    now = timezone.now()
    first = uuid4()
    record = leases.acquire(region.pk, writer_user, first, now=now)
    assert record.token == first
    assert record.expires_at == now + leases.LIFETIME
    assert leases.acquire(region.pk, writer_user, first, now=now).token == first
    for user in (writer_user, reader_user):
        with pytest.raises(leases.LeaseConflict):
            leases.acquire(region.pk, user, uuid4(), now=now)
    with pytest.raises(leases.LeaseConflict):
        leases.guard(region.pk, writer_user, None, now=now)
    leases.guard(region.pk, writer_user, str(first), now=now)
    second = uuid4()
    after = now + leases.LIFETIME + timedelta(seconds=1)
    leases.acquire(region.pk, writer_user, second, now=after)
    assert not leases.release(region.pk, writer_user, first)
    with pytest.raises(leases.LeaseConflict):
        leases.renew(region.pk, writer_user, first, now=after)
    leases.guard(region.pk, writer_user, second, now=after)
    assert leases.release(region.pk, writer_user, second)


def test_regions_are_independent_and_renewal_extends_ownership(regions, writer_user):
    from apps.base import cartography_leases as leases

    now = timezone.now()
    tokens = [uuid4(), uuid4()]
    for region, token in zip(regions, tokens):
        leases.acquire(region.pk, writer_user, token, now=now)
    renewed = leases.renew(regions[0].pk, writer_user, tokens[0], now=now + timedelta(seconds=30))
    assert renewed.expires_at == now + timedelta(seconds=30) + leases.LIFETIME
    with pytest.raises(leases.LeaseConflict):
        leases.renew(regions[1].pk, writer_user, tokens[0], now=now)


def test_expired_draft_can_only_resume_an_unchanged_baseline(regions, writer_user):
    from apps.base import cartography_leases as leases
    from apps.base.models import MapDrawing

    region = regions[0]
    now = timezone.now()
    record = leases.acquire(region.pk, writer_user, uuid4(), now=now)
    baseline = leases.baseline(region.pk)
    after = record.expires_at + timedelta(seconds=1)
    leases.acquire(region.pk, writer_user, uuid4(), expected=baseline, now=after)
    MapDrawing.objects.create(region=region, name='Another edit', parts=[])
    with pytest.raises(leases.LeaseConflict):
        leases.acquire(region.pk, writer_user, uuid4(), expected=baseline, now=after + leases.LIFETIME)


def test_lease_bookkeeping_never_changes_domain_versions_or_audit(regions, writer_user):
    from apps.base import cartography_leases as leases

    region = regions[0]
    version, history = region.version, region.history.count()
    token = uuid4()
    leases.acquire(region.pk, writer_user, token)
    leases.renew(region.pk, writer_user, token)
    leases.release(region.pk, writer_user, token)
    region.refresh_from_db()
    assert region.version == version and region.history.count() == history

