"""Hypsometric height-from-diameter regression.

Fits ``h = a·ln(D) + b`` over (diameter, height) samples, mirroring the
logarithmic regression in ``pdg-2026/pdg/computation.py``, and manages the
single active parameter set (archiving superseded sets).  See
``docs/hypsometry.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np

from config import strings as S
from config.constants import DIGEST_HYPSO_PARAMS, DIGEST_PARCEL_DENDROMETRY_POINTS

if TYPE_CHECKING:
    from apps.base.models import HypsoParamSet, Region, Species

_DECIMAL_PLACES = Decimal('0.0001')


def _clean_samples(diameters, heights):
    d = np.asarray(diameters, dtype=float)
    h = np.asarray(heights, dtype=float)
    keep = (d > 0) & (h > 0) & np.isfinite(d) & np.isfinite(h)
    return d[keep], h[keep]


def fit_log(
    diameters: Sequence[float],
    heights: Sequence[float],
    min_n: int,
) -> tuple[float, float, float, int] | None:
    """Fit ``h = a·ln(D) + b`` by least squares.

    Points with non-positive or non-finite ``D`` or ``h`` are dropped first.
    Returns ``(a, b, r2, n)`` for the cleaned sample, or ``None`` if fewer
    than ``min_n`` valid points remain.
    """
    d, h = _clean_samples(diameters, heights)

    n = len(d)
    # Need >= min_n points AND >= 2 distinct diameters: a single (or zero)
    # distinct D makes ln(D) constant, so the fit is degenerate (and an empty
    # vector would make polyfit raise).
    if n < min_n or len(np.unique(d)) < 2:
        return None

    a, b = np.polyfit(np.log(d), h, 1)

    h_pred = a * np.log(d) + b
    ss_tot = float(np.sum((h - np.mean(h)) ** 2))
    ss_res = float(np.sum((h - h_pred) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return float(a), float(b), float(r2), n


@dataclass
class ParamRow:
    """One fitted/parsed (region, species) regression, before persistence."""
    region: Region
    species: Species
    a: float
    b: float
    r2: float | None
    n: int | None
    source: str | None = None
    origin_set_id: int | None = None
    points: list[tuple[float, float]] | None = None


def compute_params(survey_ids: Sequence[int], min_n: int, *, species_id=None) -> list[ParamRow]:
    """Fit a regression per (region, species) over the given surveys' samples.

    Coppice samples are excluded.  A (region, species) group is fit only if it
    has at least ``min_n`` valid samples.  Sorted by region then species name.
    """
    from apps.base.models import TreeSample

    qs = (TreeSample.objects
          .filter(
              sample__survey_id__in=list(survey_ids),
              h_measured=True,
              tree__coppice=False,
          )
          .select_related('parcel__region', 'tree__species'))
    if species_id is not None:
        qs = qs.filter(tree__species_id=species_id)

    groups: dict[tuple[int, int], dict] = {}
    for ts in qs:
        region = ts.parcel.region
        species = ts.tree.species
        group = groups.setdefault(
            (region.id, species.id),
            {'region': region, 'species': species, 'd': [], 'h': []},
        )
        group['d'].append(ts.d_cm)
        group['h'].append(float(ts.h_m) if ts.h_m is not None else np.nan)

    out = []
    for group in groups.values():
        fit = fit_log(group['d'], group['h'], min_n)
        if fit is None:
            continue
        a, b, r2, n = fit
        d, h = _clean_samples(group['d'], group['h'])
        out.append(ParamRow(group['region'], group['species'], a, b, r2, n,
                            points=list(zip(d.tolist(), h.tolist()))))
    out.sort(key=lambda r: (r.region.name, r.species.common_name))
    return out


def computed_plot_points(parameters):
    """Recover source points only when they still reproduce the saved fit.

    Each row's origin supplies its surveys, even after partial replacements.
    Sample records are mutable; a changed count or rounded fit is unavailable.
    """
    from apps.base.models import HypsoParamSource

    groups = {}
    for parameter in parameters:
        if parameter.source == HypsoParamSource.COMPUTED and parameter.origin_set_id:
            groups.setdefault(parameter.origin_set, []).append(parameter)
    points = {}
    for origin, rows in groups.items():
        species_ids = {row.species_id for row in rows}
        fitted = {(row.region.pk, row.species.pk): row for row in compute_params(
            [survey.pk for survey in origin.surveys.all()], 2,
            species_id=next(iter(species_ids)) if len(species_ids) == 1 else None,
        )}
        for row in rows:
            key = row.region_id, row.species_id
            fit = fitted.get(key)
            if fit and (row.a, row.b, row.r2, row.n) == (_dec(fit.a), _dec(fit.b), _dec(fit.r2), fit.n):
                points[key] = fit.points
    return points


def parse_param_csv(source) -> tuple[list[ParamRow], list[str]]:
    """Parse an `equazioni_ipsometro.csv` (decoded text or upload) into
    ParamRows + error list.

    Reading (decode, delimiter/decimal detection) is delegated to
    `apps.base.csv_io`; headers are matched case-insensitively.  A malformed
    file, or any unresolved region/species, wrong function, or unparseable
    number, is reported as an error (the caller aborts on a non-empty list).
    """
    from apps.base import csv_io
    from apps.base.csv_validation import CsvRow
    from apps.base.models import HYPSO_FUNC_LN, Region, Species

    region_cache = {r.name.lower(): r for r in Region.objects.all()}
    species_cache = {sp.common_name.lower(): sp for sp in Species.objects.all()}

    try:
        reader = csv_io.read(source)
    except csv_io.CsvError as exc:
        return [], [str(exc)]

    rows: list[ParamRow] = []
    errors: list[str] = []
    seen: set[tuple[int, int]] = set()
    for i, raw in enumerate(reader, 2):
        row = {(k or '').strip().lower(): v for k, v in raw.items()}
        region_name = (row.get(S.CSV_COL_REGION.lower()) or '').strip()
        species_name = (row.get(S.CSV_COL_SPECIES.lower()) or '').strip()
        function = (row.get(S.CSV_COL_FUNCTION) or '').strip().lower()
        region = region_cache.get(region_name.lower())
        if region is None:
            errors.append(S.ERR_CSV_REGION_NOT_FOUND.format(i, region_name))
            continue
        species = species_cache.get(species_name.lower())
        if species is None:
            errors.append(S.ERR_CSV_SPECIES_NOT_FOUND.format(i, species_name))
            continue
        if function != HYPSO_FUNC_LN:
            errors.append(S.ERR_CSV_FUNCTION_INVALID.format(i, function))
            continue
        cells = CsvRow(reader, row, i)
        a = cells.decimal(S.CSV_COL_A, storage=('base.HypsoParam', 'a'))
        b = cells.decimal(S.CSV_COL_B, storage=('base.HypsoParam', 'b'))
        r2 = cells.decimal(S.CSV_COL_R2, required=False, minimum=0, maximum=1,
                           storage=('base.HypsoParam', 'r2'))
        n = cells.integer(S.CSV_COL_N_REGRESSION, required=False, positive=True)
        if not cells.validate(errors):
            continue
        a, b, r2 = float(a), float(b), float(r2) if r2 is not None else None
        key = (region.id, species.id)
        if key in seen:
            errors.append(S.ERR_CSV_DUPLICATE_PARAM.format(i, region_name, species_name))
            continue
        seen.add(key)
        rows.append(ParamRow(region, species, a, b, r2, n))
    return rows, errors


def active_set() -> HypsoParamSet | None:
    """The currently-active parameter set, or None if none is active."""
    from apps.base.models import HypsoParamSet
    return HypsoParamSet.objects.active().first()


def _dec(x: float | None) -> Decimal | None:
    return Decimal(str(x)).quantize(_DECIMAL_PLACES) if x is not None else None


def replace_active_set(
    rows: Sequence[ParamRow],
    *,
    source: str,
    min_n: int | None,
    survey_ids: Sequence[int],
    use_for_height_plots: bool = False,
) -> HypsoParamSet:
    """Archive the current active set (if any) and persist a new active set.

    The whole operation is one transaction, upholding the invariant that at
    most one set has ``superseded_at`` NULL.
    """
    from django.db import transaction
    from django.utils import timezone

    from apps.base.models import HypsoParam, HypsoParamSet
    from apps.base.equations import lock_species
    from apps.base.digests import mark_stale

    with transaction.atomic():
        lock_species()
        _archive_active_sets(HypsoParamSet, timezone.now())
        new_set = HypsoParamSet.objects.create(
            source=source, min_n=min_n,
            use_for_height_plots=use_for_height_plots,
        )
        if survey_ids:
            new_set.surveys.set(list(survey_ids))
        for r in rows:
            HypsoParam.objects.create(
                param_set=new_set, region=r.region, species=r.species,
                a=_dec(r.a), b=_dec(r.b), r2=_dec(r.r2), n=r.n,
                source=r.source or source, origin_set_id=r.origin_set_id or new_set.pk,
            )
        mark_stale('species', DIGEST_HYPSO_PARAMS, DIGEST_PARCEL_DENDROMETRY_POINTS, 'audit')
    return new_set


def merge_active_set(rows, *, source, remove_keys=(), set_options=None):
    """Publish a new snapshot, preserving every equation outside this edit."""
    from django.db import transaction
    from apps.base.equations import lock_species
    from apps.base.models import HypsoParam, HypsoParamSource
    with transaction.atomic():
        lock_species()
        current = active_set()
        combined = {}
        if current is not None:
            for p in HypsoParam.objects.filter(param_set=current).select_related('region', 'species'):
                combined[(p.region_id, p.species_id)] = ParamRow(
                    p.region, p.species, p.a, p.b, p.r2, p.n,
                    p.source, p.origin_set_id or p.param_set_id,
                )
        for key in remove_keys:
            combined.pop(key, None)
        for row in rows:
            row.source = source
            combined[(row.region.pk, row.species.pk)] = row
        incoming = {(row.region.pk, row.species.pk) for row in rows}
        retained = bool(set(combined) - incoming)
        options = {
            'min_n': current.min_n if current and retained else None,
            'survey_ids': list(current.surveys.values_list('pk', flat=True)) if current and retained else [],
            'use_for_height_plots': current.use_for_height_plots if current and retained else False,
        }
        if set_options:
            options.update(set_options)
        return replace_active_set(
            list(combined.values()), source=HypsoParamSource.MIXED if current and retained else source,
            **options,
        )


def clear_active_set() -> bool:
    """Archive the active set so that no parameters are active.

    Returns True if a set was archived, False if there was none.
    """
    from django.db import transaction
    from django.utils import timezone

    from apps.base.models import HypsoParamSet
    from apps.base.digests import mark_stale
    from apps.base.equations import lock_species

    with transaction.atomic():
        lock_species()
        archived = _archive_active_sets(HypsoParamSet, timezone.now())
        mark_stale('species', DIGEST_HYPSO_PARAMS, DIGEST_PARCEL_DENDROMETRY_POINTS, 'audit')
    return archived > 0


def _archive_active_sets(model, superseded_at) -> int:
    archived = 0
    for param_set in model.objects.active().select_for_update():
        param_set.superseded_at = superseded_at
        param_set.version += 1
        param_set.save(update_fields=['superseded_at', 'version'])
        archived += 1
    return archived
