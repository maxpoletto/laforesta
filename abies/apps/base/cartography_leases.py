"""Renewable compresa ownership, shared by every cartographic write path."""
import hashlib
import json
from datetime import timedelta
from functools import wraps
from uuid import UUID

from django.db import transaction
from django.db.models import F, Q
from django.http import Http404, JsonResponse
from django.utils import timezone

from apps.base.models import CartographyLease, MapDrawing, MapFeature, Parcel, Region
from config import strings as S

LIFETIME = timedelta(minutes=5)


class LeaseConflict(Exception):
    pass


def lease_errors(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        try:
            return view(*args, **kwargs)
        except LeaseConflict as exc:
            return JsonResponse({'status': 'cartography_locked', 'message': str(exc)}, status=409)
    return wrapped


def lock_region(region_id):
    if not Region.objects.filter(pk=region_id).update(name=F('name')):
        raise Http404


def baseline(region_id):
    rows = [Region.objects.get(pk=region_id).version]
    for query in (
        Parcel.objects.filter(region_id=region_id),
        MapFeature.objects.filter(Q(region_id=region_id) | Q(parcel__region_id=region_id)),
        MapDrawing.objects.filter(region_id=region_id),
    ):
        rows.append(list(query.order_by('pk').values_list('pk', 'version')))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def owned(record, user, token, now):
    return (record is not None and record.expires_at > now and record.owner_id == user.pk
            and str(record.token) == str(token))


def conflict(record=None):
    return LeaseConflict(S.CARTOGRAPHY_LOCKED_BY.format(
        owner=record.owner.get_full_name() or record.owner.username) if record else S.CARTOGRAPHY_LEASE_EXPIRED)


@transaction.atomic
def acquire(region_id, user, token, *, expected=None, now=None):
    lock_region(region_id)
    now = now or timezone.now()
    token = UUID(str(token))
    record = CartographyLease.objects.select_related('owner').filter(pk=region_id).first()
    if record and record.expires_at > now and not owned(record, user, token, now):
        raise conflict(record)
    if expected is not None and expected != baseline(region_id):
        raise LeaseConflict(S.CARTOGRAPHY_STALE)
    record, _ = CartographyLease.objects.update_or_create(region_id=region_id, defaults={
        'owner': user, 'token': token, 'expires_at': now + LIFETIME,
    })
    return record


@transaction.atomic
def renew(region_id, user, token, *, now=None):
    lock_region(region_id)
    now = now or timezone.now()
    record = CartographyLease.objects.select_related('owner').filter(pk=region_id).first()
    if not owned(record, user, token, now):
        raise conflict()
    record.expires_at = now + LIFETIME
    record.save(update_fields=['expires_at'])
    return record


@transaction.atomic
def release(region_id, user, token):
    lock_region(region_id)
    return bool(CartographyLease.objects.filter(region_id=region_id, owner=user, token=token).delete()[0])


def guard(region_id, user, token=None, *, now=None):
    """Called within the domain write transaction, before reading/editing rows."""
    lock_region(region_id)
    now = now or timezone.now()
    record = CartographyLease.objects.select_related('owner').filter(pk=region_id).first()
    if owned(record, user, token, now):
        return
    if record and record.expires_at > now:
        raise conflict(record)
    if token:
        raise conflict()
    # One-shot writes without a long-lived editor are serialized by this
    # transaction's SQLite writer lock and retain their row-version checks.
