"""Base models — shared across all domains."""

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from uuid import uuid4

from django.conf import settings
from django.contrib.auth.models import AbstractUser
from django.db import models, router, transaction
from simple_history.models import HistoricalRecords

from apps.base.map_keys import initial_map_key
from config import strings as S
from config.constants import (
    DEFAULT_RADIUS_M, DIAMETER_CLASS_CENTERED, PRESSLER_DEFAULT,
)

_NATSORT_RE = re.compile(r'(\d+)')


def natural_sort_key(s: str) -> list:
    return [int(c) if c.isdigit() else c.lower() for c in _NATSORT_RE.split(s)]


def parcel_sort_key(p) -> tuple:
    """Sort key for natural ordering: region name, then parcel name."""
    return (p.region.name, natural_sort_key(p.name))


def render_flag_note(damaged: bool, unhealthy: bool, psr: bool) -> str:
    """Comma-joined Italian string for the damaged/unhealthy/psr flags.

    Used by the prelievi digest, the harvest_plan_items digest, and any
    UI surface that renders the Note column.  At most two of the three
    co-occur in practice.  Empty string when no flag is set.
    """
    parts = []
    if damaged:
        parts.append(S.FLAG_DAMAGED)
    if unhealthy:
        parts.append(S.FLAG_UNHEALTHY)
    if psr:
        parts.append(S.FLAG_PSR)
    return ', '.join(parts)


def next_sequence_number(queryset, field: str) -> int:
    """Return ``max(field) + 1`` over `queryset`, or 1 if it is empty or every
    row is NULL.  For defaulting sequential integer columns such as a
    tree-mark number or a harvest VDP.  Free-text or per-group sequences
    (e.g. SampleArea.number) are parsed and grouped differently and do not use
    this helper.
    """
    return (queryset.aggregate(_max=models.Max(field))['_max'] or 0) + 1


# Tree mass (quintals) is materialised from Tabacchi volume × species density,
# stored quantized to 0.001 q.
MASS_QUANTUM_Q = Decimal('0.001')


def tree_mass_q(volume_m3: Decimal, density: Decimal) -> Decimal:
    """Materialised tree mass in quintals: ``volume_m3 × density``, quantized to
    0.001 q (half-up)."""
    from apps.base.validation import InputValidationError
    try:
        return (volume_m3 * density).quantize(MASS_QUANTUM_Q, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InputValidationError(S.ERR_JSON_FIELD_INVALID) from exc


def _coordinate_constraints(prefix: str) -> list[models.CheckConstraint]:
    """Common coordinate invariants for persisted tree observations."""
    return [
        models.CheckConstraint(
            condition=(
                models.Q(lat__isnull=True, lon__isnull=True) |
                models.Q(lat__isnull=False, lon__isnull=False)
            ),
            name=f'{prefix}_lat_lon_pair',
        ),
        models.CheckConstraint(
            condition=(
                models.Q(lat__isnull=True) |
                (models.Q(lat__gte=-90) & models.Q(lat__lte=90))
            ),
            name=f'{prefix}_lat_range',
        ),
        models.CheckConstraint(
            condition=(
                models.Q(lon__isnull=True) |
                (models.Q(lon__gte=-180) & models.Q(lon__lte=180))
            ),
            name=f'{prefix}_lon_range',
        ),
        models.CheckConstraint(
            condition=(models.Q(acc_m__isnull=True) | models.Q(acc_m__gte=0)),
            name=f'{prefix}_acc_m_nonnegative',
        ),
    ]


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class TimestampedModel(models.Model):
    """Caller-owned edit token and row timestamps, including partial writes."""
    version = models.IntegerField(default=1)
    created_at = models.DateTimeField(auto_now_add=True)
    modified_at = models.DateTimeField(auto_now=True)

    def save(self, *args, **kwargs):
        from apps.base.validation import validate_decimal_storage
        fields = kwargs.get('update_fields')
        if fields is not None:
            fields = set(fields)
            kwargs['update_fields'] = fields | {'modified_at'} if fields else fields
        validate_decimal_storage(self, kwargs.get('update_fields'))
        return super().save(*args, **kwargs)

    class Meta:
        abstract = True


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

class Role(models.TextChoices):
    ADMIN = 'admin', 'Admin'
    WRITER = 'writer', 'Writer'
    READER = 'reader', 'Reader'


WRITER_ROLES = frozenset({Role.ADMIN, Role.WRITER})


class LoginMethod(models.TextChoices):
    PASSWORD = 'password', 'Password'
    OAUTH = 'oauth', 'OAuth'


class User(AbstractUser):
    version = models.PositiveIntegerField(default=1)
    role = models.CharField(max_length=10, choices=Role.choices, default=Role.READER)
    login_method = models.CharField(
        max_length=10, choices=LoginMethod.choices, default=LoginMethod.PASSWORD,
    )
    landing_page = models.CharField(max_length=255, blank=True)
    history = HistoricalRecords()

    class Meta(AbstractUser.Meta):
        verbose_name = S.USER
        verbose_name_plural = S.USERS

    def save(self, *args, **kwargs):
        # Authentication's last_login bookkeeping must not stale edit forms.
        fields = kwargs.get('update_fields')
        if self._state.adding or (fields is not None and set(fields) <= {'last_login'}):
            return super().save(*args, **kwargs)
        using = kwargs.get('using') or router.db_for_write(type(self), instance=self)
        with transaction.atomic(using=using):
            current = type(self).objects.using(using).filter(pk=self.pk)
            current.update(version=models.F('version') + 1)
            self.version = current.values_list('version', flat=True).get()
            if fields is not None:
                kwargs['update_fields'] = set(fields) | {'version'}
            return super().save(*args, **kwargs)

    @property
    def can_modify(self) -> bool:
        return self.role in WRITER_ROLES


class SiteSettings(models.Model):
    """Runtime-wide settings edited from Impostazioni."""
    singleton_id = models.PositiveSmallIntegerField(
        primary_key=True, default=1, editable=False,
    )
    default_landing_page = models.CharField(max_length=255, blank=True)
    diameter_class_mode = models.CharField(
        max_length=20,
        default=DIAMETER_CLASS_CENTERED,
    )
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.SITE_SETTINGS
        verbose_name_plural = S.SITE_SETTINGS

    @classmethod
    def load(cls):
        obj, _created = cls.objects.get_or_create(singleton_id=1)
        return obj


class SatelliteCredentials(TimestampedModel):
    """Installation credentials. History records edits without the pair."""
    singleton_id = models.PositiveSmallIntegerField(primary_key=True, default=1, editable=False)
    client_id = models.CharField(max_length=255, blank=True)
    encrypted_secret = models.TextField(blank=True)
    history = HistoricalRecords(excluded_fields=['client_id', 'encrypted_secret'])

    class Meta:
        verbose_name = S.SATELLITE_CREDENTIALS
        verbose_name_plural = S.SATELLITE_CREDENTIALS


# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------

class Region(TimestampedModel):
    """Forest region (compresa)."""
    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    map_key = models.UUIDField(unique=True, editable=False)
    history = HistoricalRecords(excluded_fields=['map_key'], verbose_name=S.REGION_REVISION,
                                verbose_name_plural=S.REGION_REVISIONS)

    def save(self, *args, **kwargs):
        if self._state.adding and self.map_key is None:
            key = initial_map_key(self.name)
            alias = kwargs.get('using') or router.db_for_write(type(self), instance=self)
            # A new compresa reusing an old name must never inherit its rasters.
            reserved = (Region.history.using(alias).filter(name=self.name).exists()
                        or Region.objects.using(alias).filter(map_key=key).exists())
            self.map_key = uuid4() if reserved else key
        return super().save(*args, **kwargs)

    class Meta:
        verbose_name = S.REGION
        verbose_name_plural = S.REGIONS

    def __str__(self):
        return self.name


class CartographyLease(models.Model):
    """Expiring edit ownership; operational state, deliberately without history."""
    region = models.OneToOneField(Region, on_delete=models.CASCADE, primary_key=True)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    token = models.UUIDField()
    expires_at = models.DateTimeField()


class TerrainRefresh(models.Model):
    """Durable work and progress for one compresa's terrain products."""
    class State(models.TextChoices):
        QUEUED = 'queued', S.TERRAIN_STATE_QUEUED
        RUNNING = 'running', S.TERRAIN_STATE_RUNNING
        CURRENT = 'current', S.TERRAIN_STATE_CURRENT
        WAITING = 'credentials', S.TERRAIN_STATE_WAITING
        FAILED = 'failed', S.TERRAIN_STATE_FAILED
        EMPTY = 'empty', S.TERRAIN_STATE_EMPTY

    region = models.OneToOneField(Region, on_delete=models.CASCADE, primary_key=True)
    state = models.CharField(max_length=12, choices=State.choices, default=State.QUEUED)
    source = models.CharField(max_length=64, blank=True)
    searched_through = models.DateField(null=True)
    retry_at = models.DateTimeField(null=True)
    finished_at = models.DateTimeField(null=True)
    revision = models.ForeignKey('SatelliteRevision', on_delete=models.SET_NULL, null=True)
    terrain_revision = models.ForeignKey('TerrainRevision', on_delete=models.SET_NULL, null=True)
    terrain_only = models.BooleanField(default=False)
    failure = models.JSONField(default=dict, blank=True)
    requested_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True)
    history = HistoricalRecords(excluded_fields=[
        'source', 'searched_through', 'retry_at', 'revision', 'terrain_revision', 'terrain_only', 'failure', 'requested_by',
    ])


class TerrainSource(models.Model):
    """An immutable accepted numerical raster, addressed by its content hash."""
    checksum = models.CharField(max_length=64, primary_key=True)
    size = models.PositiveBigIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)


class TerrainDataset(TimestampedModel):
    """Current accepted interpretation of a collection of elevation rasters."""
    name = models.CharField(max_length=200)
    active = models.BooleanField(default=True)
    current_revision = models.ForeignKey('TerrainDatasetRevision', on_delete=models.PROTECT,
                                         null=True, related_name='+')
    history = HistoricalRecords(verbose_name=S.TERRAIN_DATASET_REVISION)

    class Meta:
        verbose_name = S.TERRAIN_DATASET


class TerrainDatasetRevision(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    dataset = models.ForeignKey(TerrainDataset, on_delete=models.PROTECT, related_name='revisions')
    rasters = models.JSONField(default=list)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)


class TerrainRevision(models.Model):
    """An immutable printable-context snapshot with reusable contour references."""
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    region = models.ForeignKey(Region, on_delete=models.CASCADE)
    fingerprint = models.CharField(max_length=64)
    manifest = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    superseded_at = models.DateTimeField(null=True)


class TerrainLayer(models.Model):
    """Numerical hillshade products, independent of parcel and road revisions."""
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    region = models.ForeignKey(Region, on_delete=models.CASCADE)
    key = models.CharField(max_length=30)
    fingerprint = models.CharField(max_length=64)
    manifest = models.JSONField(default=dict)
    active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    superseded_at = models.DateTimeField(null=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['region', 'key'], condition=models.Q(active=True),
                                                name='terrain_active_layer')]


class TerrainImport(models.Model):
    """Private resumable upload and worker inspection; not accepted geography."""
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    state = models.CharField(max_length=16, default='uploading')
    files = models.JSONField(default=list)
    result = models.JSONField(default=dict)
    options = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    modified_at = models.DateTimeField(auto_now=True)


class SatelliteRevision(models.Model):
    """Immutable files that Bosco can pin across requests."""
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    region = models.ForeignKey(Region, on_delete=models.CASCADE)
    superseded_at = models.DateTimeField(null=True)


class SatelliteSeason(models.Model):
    """Selected acquisition (or empty search) for one completed window."""
    region = models.ForeignKey(Region, on_delete=models.CASCADE)
    start = models.DateField()
    date = models.DateField(null=True)
    geometry = models.CharField(max_length=64)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['region', 'start'], name='unique_satellite_season')]


class Eclass(TimestampedModel):
    """Parcel economic class (comparto)."""
    name = models.CharField(max_length=10, unique=True)
    description = models.TextField(blank=True)
    coppice = models.BooleanField(default=False)
    min_harvest_volume = models.IntegerField(default=0)
    history = HistoricalRecords(verbose_name=S.ECLASS_REVISION,
                                verbose_name_plural=S.ECLASS_REVISIONS)

    class Meta:
        verbose_name = S.ECLASS
        verbose_name_plural = S.ECLASSES
        ordering = ['name']

    def __str__(self):
        return self.name


class Crew(TimestampedModel):
    """Team of lumberjacks (squadra)."""
    name = models.CharField(max_length=100, unique=True)
    notes = models.TextField(blank=True)
    active = models.BooleanField(default=True)

    class Meta:
        verbose_name = S.CREW
        verbose_name_plural = S.CREWS

    history = HistoricalRecords()

    def __str__(self):
        return self.name


class Tractor(TimestampedModel):
    """Tractor used in harvest operations."""
    name = models.CharField(max_length=100, unique=True, null=True, blank=True)
    manufacturer = models.CharField(max_length=100)
    model = models.CharField(max_length=100)
    year = models.IntegerField(null=True, blank=True)
    active = models.BooleanField(default=True)

    history = HistoricalRecords()

    class Meta:
        verbose_name = S.TRACTOR
        verbose_name_plural = S.TRACTORS

    @property
    def display_name(self):
        return self.name or f'{self.manufacturer} {self.model}'.strip()

    def __str__(self):
        return self.display_name


class SpeciesType(models.TextChoices):
    CONIFER = 'conifer', S.COL_CONIFER
    BROADLEAF = 'broadleaf', S.COL_BROADLEAF


class Species(TimestampedModel):
    """Tree species."""
    common_name = models.CharField(max_length=100, unique=True)
    latin_name = models.CharField(max_length=100, blank=True)
    sort_order = models.IntegerField(default=0)
    density = models.DecimalField(
        max_digits=5, decimal_places=2, default=Decimal('5.00'),
        help_text='Wood density in q/m³ (typical range 4–8).',
    )
    pressler_default = models.DecimalField(
        max_digits=4, decimal_places=2, default=PRESSLER_DEFAULT,
        help_text='Default Pressler coefficient for volume increment.',
    )
    minor = models.BooleanField(default=False)
    botanical_type = models.CharField(
        max_length=10, choices=SpeciesType.choices, blank=True, default='',
    )
    active = models.BooleanField(default=True)
    history = HistoricalRecords()

    def save(self, *args, **kwargs):
        adding = self._state.adding
        with transaction.atomic(using=kwargs.get('using')):
            result = super().save(*args, **kwargs)
            if adding:
                from apps.base.equations import seed_volume_equation
                seed_volume_equation(self)
            return result

    @property
    def volume_coefficients(self):
        from apps.base.equations import coefficients_for_species
        return coefficients_for_species(self.pk)

    @property
    def volume_coefficients_json(self):
        import json
        coefficients = self.volume_coefficients
        return json.dumps([float(value) for value in coefficients]) if coefficients else 'null'

    class Meta:
        verbose_name = S.SPECIES
        verbose_name_plural = S.SPECIES_PLURAL
        ordering = ['sort_order']

    def __str__(self):
        return self.common_name

    @property
    def selectable(self):
        """Legacy Altro remains reference data, never a new-entry choice."""
        return self.active and self.common_name != S.SPECIES_OTHER


class VolumeEquation(TimestampedModel):
    """Species-owned Tabacchi coefficients, or an explicit species proxy."""
    species = models.OneToOneField(
        Species, on_delete=models.CASCADE, related_name='volume_equation',
    )
    proxy_species = models.ForeignKey(
        Species, on_delete=models.PROTECT, null=True, blank=True,
        related_name='volume_equation_users',
    )
    b0 = models.DecimalField(max_digits=18, decimal_places=10, null=True, blank=True)
    b1 = models.DecimalField(max_digits=18, decimal_places=10, null=True, blank=True)
    b2 = models.DecimalField(max_digits=18, decimal_places=10, null=True, blank=True)
    source = models.TextField(blank=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.VOLUME_EQUATION
        verbose_name_plural = S.VOLUME_EQUATIONS
        constraints = [
            models.CheckConstraint(condition=(
                models.Q(proxy_species__isnull=True, b0__isnull=False, b1__isnull=False)
                | models.Q(proxy_species__isnull=False, b0__isnull=True,
                           b1__isnull=True, b2__isnull=True)
            ), name='volume_equation_coefficients_or_proxy'),
            models.CheckConstraint(condition=(
                models.Q(proxy_species__isnull=True)
                | ~models.Q(species=models.F('proxy_species'))
            ), name='volume_equation_not_self_proxy'),
        ]

    @property
    def coefficients(self):
        from apps.base.equations import coefficients_for_species
        return coefficients_for_species(self.species_id)


class Product(models.Model):
    """Harvested product type (extensible enum)."""
    name = models.CharField(max_length=100, unique=True)

    class Meta:
        verbose_name = S.PRODUCT
        verbose_name_plural = S.PRODUCTS

    def __str__(self):
        return self.name


class ObservationCategory(TimestampedModel):
    """Admin-managed category for field observations."""
    name = models.CharField(max_length=100, unique=True)
    sort_order = models.IntegerField(default=0)
    active = models.BooleanField(default=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.OBSERVATION_CATEGORY
        verbose_name_plural = S.OBSERVATION_CATEGORIES
        ordering = ['sort_order', 'name', 'id']

    def __str__(self):
        return self.name


class RoadType(TimestampedModel):
    """Site-wide classification for forest roads and trails."""
    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    sort_order = models.IntegerField()
    active = models.BooleanField(default=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.ROAD_TYPE
        verbose_name_plural = S.ROAD_TYPES
        ordering = ['sort_order', 'name', 'id']

    def __str__(self):
        return self.name


class Observation(TimestampedModel):
    """A geo-referenced field observation."""
    date = models.DateField()
    text = models.TextField(blank=True)
    lat = models.FloatField()
    lon = models.FloatField()
    region = models.ForeignKey(
        Region, on_delete=models.PROTECT, null=True, blank=True,
        related_name='observations',
    )
    acc_m = models.IntegerField(null=True, blank=True)
    operator = models.CharField(max_length=100, blank=True)
    source = models.CharField(max_length=32, blank=True)
    upload_session_id = models.CharField(max_length=64, blank=True)
    client_record_id = models.CharField(max_length=100, blank=True)
    import_fingerprint = models.CharField(max_length=67, null=True, blank=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True,
        related_name='created_observations',
    )
    categories = models.ManyToManyField(
        ObservationCategory, through='ObservationCategoryAssignment',
        related_name='observations', blank=True,
    )
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.OBSERVATION
        verbose_name_plural = S.OBSERVATIONS
        ordering = ['-date', '-id']
        constraints = [
            models.UniqueConstraint(
                fields=['import_fingerprint'],
                condition=(
                    models.Q(import_fingerprint__isnull=False)
                    & ~models.Q(import_fingerprint='')
                ),
                name='uniq_observation_import_fingerprint',
            ),
            *_coordinate_constraints('observation'),
        ]

    def __str__(self):
        text = ' '.join(self.text.split())
        if len(text) > 40:
            text = text[:37] + '…'
        return f'{self.date} {text}'.strip()


class ObservationCategoryAssignment(models.Model):
    """Category membership for an observation."""
    observation = models.ForeignKey(
        Observation, on_delete=models.CASCADE, related_name='category_assignments',
    )
    category = models.ForeignKey(ObservationCategory, on_delete=models.PROTECT)

    class Meta:
        verbose_name = S.OBSERVATION_CATEGORY_ASSIGNMENT
        verbose_name_plural = S.OBSERVATION_CATEGORY_ASSIGNMENTS
        unique_together = [('observation', 'category')]

    def __str__(self):
        return f'{self.observation_id}:{self.category}'


class ObservationPhoto(TimestampedModel):
    """Metadata for one filesystem-backed observation photo."""
    observation = models.ForeignKey(
        Observation, on_delete=models.CASCADE, related_name='photos',
    )
    file_path = models.CharField(max_length=500, unique=True)
    content_type = models.CharField(max_length=100)
    size_bytes = models.PositiveBigIntegerField()
    width_px = models.PositiveIntegerField(null=True, blank=True)
    height_px = models.PositiveIntegerField(null=True, blank=True)
    checksum = models.CharField(max_length=64, db_index=True)
    original_filename = models.CharField(max_length=255, blank=True)
    lat = models.FloatField(null=True, blank=True)
    lon = models.FloatField(null=True, blank=True)
    taken_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = S.OBSERVATION_PHOTO
        verbose_name_plural = S.OBSERVATION_PHOTOS
        ordering = ['id']
        constraints = [
            models.CheckConstraint(
                condition=models.Q(size_bytes__gte=0),
                name='observation_photo_size_nonnegative',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(width_px__isnull=True) | models.Q(width_px__gt=0)
                ),
                name='observation_photo_width_positive',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(height_px__isnull=True) | models.Q(height_px__gt=0)
                ),
                name='observation_photo_height_positive',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(lat__isnull=True, lon__isnull=True) |
                    models.Q(lat__isnull=False, lon__isnull=False)
                ),
                name='observation_photo_lat_lon_pair',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(lat__isnull=True) |
                    (models.Q(lat__gte=-90) & models.Q(lat__lte=90))
                ),
                name='observation_photo_lat_range',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(lon__isnull=True) |
                    (models.Q(lon__gte=-180) & models.Q(lon__lte=180))
                ),
                name='observation_photo_lon_range',
            ),
        ]

    def absolute_path(self):
        from apps.base.observation_storage import observation_photo_absolute_path
        return observation_photo_absolute_path(self.file_path)

    def __str__(self):
        return self.file_path


# ---------------------------------------------------------------------------
# Forest structure
# ---------------------------------------------------------------------------

class HarvestPlan(TimestampedModel):
    """Multi-year harvest plan.

    Writer-editable from the plan-selector pencil affordance; tracked
    by HistoricalRecords for audit and carries `version` for optimistic
    locking, like every other mutable domain table.
    """
    name = models.CharField(max_length=100, unique=True)
    year_start = models.IntegerField()
    year_end = models.IntegerField()
    description = models.TextField(blank=True)
    active = models.BooleanField(default=False)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.HARVEST_PLAN
        verbose_name_plural = S.HARVEST_PLANS
        constraints = [
            models.UniqueConstraint(
                fields=['active'], condition=models.Q(active=True),
                name='uniq_active_harvest_plan',
            ),
        ]

    def __str__(self):
        return self.name


class HarvestDetail(models.Model):
    """Reusable harvest instruction for a parcel."""
    description = models.TextField()
    interval = models.IntegerField(null=True, blank=True)

    class Meta:
        verbose_name = S.HARVEST_DETAIL
        verbose_name_plural = S.HARVEST_DETAILS

    def __str__(self):
        return self.description[:80]


class Parcel(TimestampedModel):
    """Forest parcel (particella)."""
    name = models.CharField(max_length=20)
    region = models.ForeignKey(Region, on_delete=models.PROTECT)
    eclass = models.ForeignKey(Eclass, on_delete=models.PROTECT)
    area_ha = models.DecimalField(max_digits=7, decimal_places=2, null=True, blank=True)
    ave_age = models.IntegerField(null=True, blank=True)
    location_name = models.CharField(max_length=200, blank=True)
    altitude_min_m = models.IntegerField(null=True, blank=True)
    altitude_max_m = models.IntegerField(null=True, blank=True)
    aspect = models.CharField(max_length=20, blank=True)
    grade_pct = models.IntegerField(null=True, blank=True)
    desc_veg = models.TextField(blank=True)
    desc_geo = models.TextField(blank=True)
    cutting_plan = models.TextField(blank=True)
    harvest_mechanism = models.CharField(max_length=200, blank=True)
    intervention_interval = models.IntegerField(null=True, blank=True)
    standards_per_ha = models.IntegerField(null=True, blank=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.PARCEL
        verbose_name_plural = S.PARCELS
        unique_together = [('name', 'region')]

    def __str__(self):
        return f'{self.region.name}-{self.name}'


def region_cadastral_areas(region_ids=None) -> dict[int, Decimal]:
    parcels = Parcel.objects.all()
    if region_ids is not None:
        parcels = parcels.filter(region_id__in=region_ids)
    # SUM skips nulls. Only a complete set of measurements is a regional total.
    complete = parcels.values('region_id').annotate(
        area=models.Sum('area_ha'), measured=models.Count('area_ha'), parcels=models.Count('pk'),
    ).filter(measured=models.F('parcels'))
    return dict(complete.values_list('region_id', 'area'))


class MapCollection(models.Model):
    """Original collection-level GeoJSON members, without the features array."""
    members = models.JSONField(default=dict)


class MapFeature(TimestampedModel):
    """One independently versioned parcel outline or classified forest road."""
    published = models.BooleanField(default=True)
    region = models.ForeignKey(Region, on_delete=models.PROTECT, null=True, blank=True)
    road_type = models.ForeignKey(RoadType, on_delete=models.PROTECT, null=True, blank=True)
    name = models.CharField(max_length=100, blank=True)
    parcel = models.ForeignKey(Parcel, on_delete=models.PROTECT, null=True,
                               blank=True, related_name='map_features')
    geometry = models.JSONField()
    members = models.JSONField(default=dict)
    history = HistoricalRecords(verbose_name=S.MAP_FEATURE_REVISION,
                                verbose_name_plural=S.MAP_FEATURE_REVISIONS)

    class Meta:
        ordering = ['pk']
        constraints = [models.CheckConstraint(
            condition=(models.Q(road_type__isnull=True, region__isnull=True)
                       | models.Q(road_type__isnull=False, region__isnull=False, parcel__isnull=True)),
            name='map_feature_parcel_or_road',
        )]
        verbose_name = S.MAP_FEATURE
        verbose_name_plural = S.MAP_FEATURES


class MapPointSet(models.Model):
    """Original Ipso measurements, retained independently of the inbox."""
    region = models.ForeignKey(Region, on_delete=models.PROTECT)
    session_id = models.CharField(max_length=64, unique=True)
    name = models.CharField(max_length=100)
    operator = models.CharField(max_length=100, blank=True)
    date = models.CharField(max_length=10, blank=True)
    records = models.JSONField()


class MapDrawing(TimestampedModel):
    """Editable geometry, optionally the working copy of a recorded walk."""
    region = models.ForeignKey(Region, on_delete=models.PROTECT)
    source = models.OneToOneField(MapPointSet, on_delete=models.SET_NULL, null=True)
    name = models.CharField(max_length=100)
    parts = models.JSONField()

    class Meta:
        ordering = ['id']


class HarvestPlanItemState(models.IntegerChoices):
    """State machine for HarvestPlanItem.

    State normally advances. Auto-transitions: `planned → marked` on first
    linked TreeMark; `open → harvesting` on first linked Harvest. Manual
    transitions via HarvestTransition: `planned|marked → open` (Apri
    cantiere), `open|harvesting → closed` (Chiudi cantiere), and the
    admin-only `closed → open` exception (Riapri cantiere). Coppice items
    skip `marked`.
    """
    PLANNED    = 0, S.STATE_PLANNED
    MARKED     = 1, S.STATE_MARKED
    OPEN       = 2, S.STATE_OPEN
    HARVESTING = 3, S.STATE_HARVESTING
    CLOSED     = 4, S.STATE_CLOSED


class MarkEditHistoryDetails(models.Model):
    """Frozen before/after metadata for a single selected-tree operation."""
    mark_changes = models.JSONField(null=True, blank=True)

    class Meta:
        abstract = True


class HarvestPlanItem(TimestampedModel):
    """Scheduled harvest of a parcel (or region-wide intervento) within a
    plan.

    Either `region` or `parcel` is set, never both (enforced by SQLite
    trigger; see migration 0001_initial.py). Volumes are materialized
    aggregates over the linked tree_marks and harvests; see
    `docs/database.md` for the invalidation chain.
    """
    harvest_plan = models.ForeignKey(HarvestPlan, on_delete=models.CASCADE)
    # Region XOR parcel.  Region-wide items exist for damaged / unhealthy
    # operations approved across an entire region.
    region = models.ForeignKey(
        Region, on_delete=models.PROTECT, null=True, blank=True,
        related_name='harvest_plan_items',
    )
    parcel = models.ForeignKey(
        Parcel, on_delete=models.PROTECT, null=True, blank=True,
        related_name='harvest_plan_items',
    )
    state = models.IntegerField(
        choices=HarvestPlanItemState.choices,
        default=HarvestPlanItemState.PLANNED,
    )
    year_planned = models.IntegerField()
    # Date of the implicit planned → marked transition (= date of the
    # earliest linked TreeMark). For coppice items: date of the first
    # linked Harvest. NULL while state is still `planned`.
    date_actual = models.DateField(null=True, blank=True)
    # Materialized volume aggregates. NULL for coppice items where it
    # does not apply.
    volume_planned_m3 = models.DecimalField(
        max_digits=10, decimal_places=3, null=True, blank=True,
        help_text='Planned cut volume from CSV import; NULL for coppice.',
    )
    volume_marked_m3 = models.DecimalField(
        max_digits=10, decimal_places=3, null=True, blank=True,
        help_text='SUM(tree_mark.volume_m3); NULL for coppice items.',
    )
    volume_actual_m3 = models.DecimalField(
        max_digits=10, decimal_places=3, default=0,
        help_text='SUM(harvest.volume_m3) over linked harvests.',
    )
    intervention_area_ha = models.DecimalField(
        max_digits=7, decimal_places=2, null=True, blank=True,
        help_text='Coppice staged-cut area; NULL for whole-parcel cuts.',
    )
    damaged = models.BooleanField(default=False)
    unhealthy = models.BooleanField(default=False)
    psr = models.BooleanField(default=False)
    note = models.CharField(max_length=255, blank=True)
    history = HistoricalRecords(bases=[MarkEditHistoryDetails])

    class Meta:
        verbose_name = S.HARVEST_PLAN_ITEM
        verbose_name_plural = S.HARVEST_PLAN_ITEMS

    def clean(self):
        """Validate the plan-item storage and state invariants.

        SQLite enforces region XOR parcel. State normally advances; the one
        permitted regression is the admin-only reopen operation, whose role
        check is enforced by the transition endpoint.
        """
        from django.core.exceptions import ValidationError
        if (self.region_id is None) == (self.parcel_id is None):
            raise ValidationError(S.ERR_REGION_XOR_PARCEL)
        if self.pk is not None:
            old_state = (
                type(self).objects.filter(pk=self.pk).values_list('state', flat=True).first()
            )
            reopening = (
                old_state == HarvestPlanItemState.CLOSED
                and self.state == HarvestPlanItemState.OPEN
            )
            if old_state is not None and self.state < old_state and not reopening:
                raise ValidationError(
                    S.ERR_STATE_REGRESSION.format(old_state, self.state)
                )

    def __str__(self):
        scope = self.parcel or self.region or '?'
        return f'{self.harvest_plan.name} {self.year_planned} {scope}'


class HarvestTransition(models.Model):
    """Open / close event on a HarvestPlanItem cantiere.

    Reopened cantieri retain each opening and closing event. The item's
    `state` is updated server-side when a new transition row is written. These
    system-managed events are owned by the item and cascade when it is deleted.
    """
    harvest_plan_item = models.ForeignKey(
        HarvestPlanItem, on_delete=models.CASCADE,
        related_name='transitions',
    )
    open = models.BooleanField(help_text='True = Apri cantiere, False = Chiudi cantiere.')
    date = models.DateField()
    note = models.CharField(
        max_length=255, blank=True,
        help_text='Typically the regional permit number.',
    )
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.HARVEST_TRANSITION
        verbose_name_plural = S.HARVEST_TRANSITIONS


class ParcelPlanDetail(models.Model):
    """Maps a harvest detail to a parcel within a plan."""
    harvest_plan = models.ForeignKey(HarvestPlan, on_delete=models.CASCADE)
    parcel = models.ForeignKey(Parcel, on_delete=models.CASCADE)
    harvest_detail = models.ForeignKey(HarvestDetail, on_delete=models.CASCADE)

    class Meta:
        verbose_name = S.PARCEL_PLAN_DETAIL
        verbose_name_plural = S.PARCEL_PLAN_DETAILS
        unique_together = [('harvest_plan', 'parcel')]


class SampleGrid(TimestampedModel):
    """A named layout of sample areas across one or more regions.

    Multiple surveys can reference the same grid over time.  Each
    `sample_area` row belongs to exactly one grid via FK.
    """
    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.SAMPLE_GRID
        verbose_name_plural = S.SAMPLE_GRIDS

    def __str__(self):
        return self.name


class SampleArea(TimestampedModel):
    """Geo-referenced sample plot (area di saggio)."""
    sample_grid = models.ForeignKey(SampleGrid, on_delete=models.CASCADE)
    # `number` is a manually assigned identifier, usually a numeric string
    # like "27", occasionally with a suffix like "27 bis" for late
    # additions.  Unique per (grid, region) — enforced in the app layer
    # (campionamenti views), since Django can't express uniqueness across the
    # parcel→region relation; the unique_together below is a weaker
    # (grid, parcel) DB backstop.
    number = models.CharField(max_length=20)
    parcel = models.ForeignKey(Parcel, on_delete=models.CASCADE)
    lat = models.FloatField()
    lon = models.FloatField()
    altitude_m = models.IntegerField(null=True, blank=True)
    r_m = models.IntegerField(default=DEFAULT_RADIUS_M)
    note = models.CharField(max_length=255, blank=True)
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.SAMPLE_AREA
        verbose_name_plural = S.SAMPLE_AREAS
        unique_together = [('sample_grid', 'parcel', 'number')]


class SampleEditHistoryDetails(models.Model):
    """Frozen before/after measurements for a selected-tree recalculation."""
    sample_changes = models.JSONField(null=True, blank=True)

    class Meta:
        abstract = True


class Survey(TimestampedModel):
    """A high-level tree survey.

    Structured surveys point at a SampleGrid and their Samples must point at
    SampleAreas in that grid.  Unstructured surveys have no grid and their
    Samples must not point at SampleAreas.
    """
    name = models.CharField(max_length=100, unique=True)
    sample_grid = models.ForeignKey(
        SampleGrid, null=True, blank=True, on_delete=models.PROTECT,
    )
    description = models.TextField(blank=True)
    active = models.BooleanField(default=False)
    history = HistoricalRecords(bases=[SampleEditHistoryDetails])

    class Meta:
        verbose_name = S.SURVEY
        verbose_name_plural = S.SURVEYS
        constraints = [
            models.CheckConstraint(
                condition=(
                    models.Q(active=False) |
                    models.Q(sample_grid__isnull=False)
                ),
                name='survey_active_requires_sample_grid',
            ),
        ]

    def __str__(self):
        return self.name


class Sample(TimestampedModel):
    """A single dated group of tree measurements within a survey.

    Structured surveys store one Sample per sample area.  Unstructured surveys
    store Samples without a sample area.  Schema-level invariants are enforced
    by SQLite triggers in migrations.
    """
    sample_area = models.ForeignKey(
        SampleArea, null=True, blank=True, on_delete=models.CASCADE,
    )
    survey = models.ForeignKey(Survey, on_delete=models.CASCADE)
    date = models.DateField()
    # Deliberately NOT history-tracked: imports create one Sample per visited
    # sample area, and those rows add high-volume noise to Controllo.  The
    # surrounding Survey, SampleGrid, and SampleArea metadata remain audited.

    class Meta:
        verbose_name = S.SAMPLE
        verbose_name_plural = S.SAMPLES
        unique_together = [('sample_area', 'survey')]


class Tree(TimestampedModel):
    """A physical tree, tracked over time.

    Sampled trees can be revisited across surveys (same `tree_id`);
    marked trees and PAI trees are static observations.  See
    `database.md` for the cross-sample-identity convention.
    """
    species = models.ForeignKey(Species, on_delete=models.PROTECT)
    estimated_birth_year = models.IntegerField(null=True, blank=True)
    coppice = models.BooleanField(default=False)
    # Deliberately NOT history-tracked: tree rows are written in bulk by CSV
    # imports (sampled trees, PAI) and would swamp the Controllo audit log
    # with tens of thousands of entries.  Excluded from the audit by design.

    class Meta:
        verbose_name = S.TREE
        verbose_name_plural = S.TREES


class TreeMark(TimestampedModel):
    """A (high-forest) tree marked for felling, under a HarvestPlanItem.

    Synthetic `id` PK plus UNIQUE(harvest_plan_item, tree) preserves the
    natural compound key. There is no separate `Mark` aggregate row: the
    set of TreeMark rows sharing a harvest_plan_item is "the mark" in
    user-facing language.
    """
    harvest_plan_item = models.ForeignKey(
        HarvestPlanItem, on_delete=models.PROTECT,
        related_name='tree_marks',
    )
    tree = models.ForeignKey(Tree, on_delete=models.CASCADE)
    parcel = models.ForeignKey(Parcel, on_delete=models.PROTECT)
    number = models.IntegerField(null=True, blank=True)
    group = models.CharField(max_length=1, blank=True, default='')
    date = models.DateField()
    d_cm = models.IntegerField()
    h_m = models.DecimalField(
        max_digits=5, decimal_places=2, null=True, blank=True,
    )
    h_measured = models.BooleanField(default=False)
    volume_m3 = models.DecimalField(max_digits=8, decimal_places=4, null=True, blank=True)
    mass_q = models.DecimalField(max_digits=8, decimal_places=3, null=True, blank=True)
    lat = models.FloatField(null=True, blank=True)
    lon = models.FloatField(null=True, blank=True)
    acc_m = models.IntegerField(null=True, blank=True)
    operator = models.CharField(max_length=100)
    # Row-content fingerprint used for idempotent CSV re-imports (see
    # `docs/page-piano-di-taglio.md` "Importa CSV martellate").  Null
    # for manually entered rows.
    import_fingerprint = models.CharField(max_length=67, null=True, blank=True)
    # Deliberately NOT history-tracked: marks are written in bulk by CSV
    # import and would swamp the Controllo audit log.  The parent
    # HarvestPlanItem (state/volume changes) is audited instead.

    class Meta:
        verbose_name = S.TREE_MARK
        verbose_name_plural = S.TREE_MARKS
        unique_together = [('harvest_plan_item', 'tree')]
        constraints = [
            models.UniqueConstraint(
                fields=['harvest_plan_item', 'number'],
                name='uniq_tree_mark_item_number',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(h_m__isnull=False) |
                    models.Q(h_measured=False)
                ),
                name='tree_mark_h_measured_false_without_h_m',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(h_m__isnull=False) |
                    (
                        models.Q(volume_m3__isnull=True) &
                        models.Q(mass_q__isnull=True)
                    )
                ),
                name='tree_mark_no_derived_values_without_h_m',
            ),
            *_coordinate_constraints('tree_mark'),
        ]


class TreeSample(TimestampedModel):
    """Measurements taken on a tree during a sample.

    Synthetic `id` PK + UNIQUE(sample, tree, shoot) preserves the
    natural compound key while keeping row_id semantics uniform with
    other Abies tables.
    """
    sample = models.ForeignKey(Sample, on_delete=models.CASCADE)
    tree = models.ForeignKey(Tree, on_delete=models.PROTECT)
    parcel = models.ForeignKey(Parcel, on_delete=models.PROTECT)
    shoot = models.IntegerField(default=0)
    standard = models.BooleanField(default=False)
    number = models.IntegerField()
    preserved_number = models.IntegerField(null=True, blank=True)
    d_cm = models.IntegerField()
    h_m = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)
    h_measured = models.BooleanField(default=False)
    l10_mm = models.IntegerField(default=0)
    pressler_coeff = models.DecimalField(
        max_digits=4, decimal_places=2, default=PRESSLER_DEFAULT,
        help_text='Pressler coefficient for volume increment.',
    )
    volume_m3 = models.DecimalField(
        max_digits=8, decimal_places=4, null=True, blank=True,
        help_text='Tabacchi-derived volume; NULL for coppice rows.',
    )
    mass_q = models.DecimalField(
        max_digits=8, decimal_places=3, null=True, blank=True,
        help_text='volume_m3 × species.density; NULL for coppice rows.',
    )
    lat = models.FloatField(null=True, blank=True)
    lon = models.FloatField(null=True, blank=True)
    acc_m = models.IntegerField(null=True, blank=True)
    operator = models.CharField(max_length=100, blank=True)
    note = models.TextField(blank=True)
    import_fingerprint = models.CharField(max_length=67, null=True, blank=True)
    # Deliberately NOT history-tracked: measurements are written in bulk by
    # CSV import (one per sampled tree) and would swamp the Controllo audit
    # log.  Excluded from the audit by design.

    class Meta:
        verbose_name = S.TREE_SAMPLE
        verbose_name_plural = S.TREE_SAMPLES
        unique_together = [('sample', 'tree', 'shoot')]
        constraints = [
            models.UniqueConstraint(
                fields=['sample', 'number', 'shoot'],
                name='uniq_tree_sample_number_shoot',
            ),
            models.UniqueConstraint(
                fields=['sample', 'parcel', 'preserved_number'],
                condition=models.Q(preserved_number__isnull=False),
                name='uniq_tree_sample_preserved_number_per_sample_parcel',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(preserved_number__isnull=True) |
                    models.Q(preserved_number__gt=0)
                ),
                name='tree_sample_preserved_number_positive',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(preserved_number__isnull=False) |
                    models.Q(h_m__isnull=False)
                ),
                name='tree_sample_h_m_required_unless_preserved',
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(h_m__isnull=False) |
                    models.Q(h_measured=False)
                ),
                name='tree_sample_h_measured_false_without_h_m',
            ),
            *_coordinate_constraints('tree_sample'),
        ]


# ---------------------------------------------------------------------------
# Hypsometry (height-from-diameter regression parameters)
# ---------------------------------------------------------------------------

HYPSO_FUNC_LN = 'ln'


class HypsoParamSource(models.TextChoices):
    COMPUTED = 'computed', S.HYPSO_SOURCE_COMPUTED
    IMPORTED = 'imported', S.HYPSO_SOURCE_IMPORTED
    MANUAL = 'manual', S.HYPSO_SOURCE_MANUAL
    MIXED = 'mixed', S.HYPSO_SOURCE_MIXED


class HypsoParamSetManager(models.Manager):
    def active(self):
        """The set(s) currently in effect — at most one (see invariant)."""
        return self.filter(superseded_at__isnull=True)


class HypsoParamSet(TimestampedModel):
    """One set of hypsometric regression parameters and its live interval.

    At most one row has `superseded_at` NULL — the currently-active set.
    Replacing the parameters archives the prior set (stamps `superseded_at`)
    instead of deleting it, so (`created_at`, `superseded_at`) records which
    parameters were live when.  See `docs/hypsometry.md`.
    """
    source = models.CharField(max_length=10, choices=HypsoParamSource.choices)
    min_n = models.IntegerField(null=True, blank=True)
    use_for_height_plots = models.BooleanField(default=False)
    superseded_at = models.DateTimeField(null=True, blank=True)
    surveys = models.ManyToManyField(Survey, blank=True)
    history = HistoricalRecords()

    objects = HypsoParamSetManager()

    class Meta:
        verbose_name = S.HYPSO_PARAM_SET
        verbose_name_plural = S.HYPSO_PARAM_SETS


class HypsoParam(TimestampedModel):
    """One (region, species) regression within a HypsoParamSet.

    Immutable once written: a set is created whole and never edited row by
    row.  Rows are still history-tracked so Controllo shows the actual
    coefficients created by each set replacement.
    """
    param_set = models.ForeignKey(
        HypsoParamSet, on_delete=models.CASCADE, related_name='params')
    region = models.ForeignKey(Region, on_delete=models.PROTECT)
    species = models.ForeignKey(Species, on_delete=models.PROTECT)
    func = models.CharField(max_length=10, default=HYPSO_FUNC_LN)
    a = models.DecimalField(max_digits=10, decimal_places=4)
    b = models.DecimalField(max_digits=10, decimal_places=4)
    r2 = models.DecimalField(max_digits=6, decimal_places=4, null=True, blank=True)
    n = models.IntegerField(null=True, blank=True)
    source = models.CharField(max_length=10, choices=HypsoParamSource.choices, default='imported')
    origin_set = models.ForeignKey(
        HypsoParamSet, on_delete=models.PROTECT, null=True, blank=True, related_name='+',
    )
    history = HistoricalRecords()

    class Meta:
        verbose_name = S.HYPSO_PARAM
        verbose_name_plural = S.HYPSO_PARAMS
        unique_together = [('param_set', 'region', 'species')]


# ---------------------------------------------------------------------------
# Digest staleness tracking
# ---------------------------------------------------------------------------

class DigestStatus(models.Model):
    """Tracks whether a pre-computed JSON digest needs regeneration."""
    name = models.CharField(max_length=100, primary_key=True)
    stale = models.BooleanField(default=False)
    # Monotonic token bumped on every staleness mark.  regenerate_if_stale()
    # snapshots it before generating and clears `stale` only if it is
    # unchanged afterwards, so a write that lands mid-generation is never
    # lost to the clear (which would leave a stale digest served as fresh).
    dirty_seq = models.PositiveBigIntegerField(default=0)

    class Meta:
        verbose_name = S.DIGEST_STATUS
        verbose_name_plural = S.DIGEST_STATUSES


# ---------------------------------------------------------------------------
# Idempotency nonces
# ---------------------------------------------------------------------------

class UsedNonce(models.Model):
    """Prevents duplicate form submissions."""
    nonce = models.CharField(max_length=64)
    request_hash = models.CharField(max_length=64, blank=True, default='')
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    response_json = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=['nonce', 'user'], name='uniq_used_nonce_user',
            ),
        ]
        verbose_name = S.USED_NONCE
        verbose_name_plural = S.USED_NONCES
