"""Explicit recalculation rules shared by marked and sampled trees."""
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite, log

from apps.base.equations import estimate_volume_and_mass
from apps.base.models import HYPSO_FUNC_LN, HypsoParam, VolumeEquation, tree_mass_q
from config.constants import (
    FIELD_H_M, FIELD_MASS_Q, FIELD_RECALCULATE_HEIGHTS,
    FIELD_RECALCULATE_MASS, FIELD_RECALCULATE_VOLUMES, FIELD_VOLUME_M3,
)

RECALCULATION_FIELDS = (FIELD_RECALCULATE_HEIGHTS, FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS)


def _estimated_height(observation, parameters):
    parameter = parameters.get((observation.parcel.region_id, observation.tree.species_id))
    if parameter is None or parameter.func != HYPSO_FUNC_LN or observation.d_cm <= 0:
        return None
    value = float(parameter.a) * log(observation.d_cm) + float(parameter.b)
    if not isfinite(value) or value <= 0:
        return None
    height = Decimal(str(value)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    return height if height > 0 else None


def recalculated_values(observation, requested, parameters, equations, *, volume_enabled=True):
    values = {}
    height = observation.h_m
    if not observation.h_measured and (requested[FIELD_RECALCULATE_HEIGHTS]
            or (requested[FIELD_RECALCULATE_VOLUMES] and height is None)):
        estimate = _estimated_height(observation, parameters)
        if estimate is not None and estimate != height:
            height = values[FIELD_H_M] = estimate
    if volume_enabled and observation.d_cm > 0 and (requested[FIELD_RECALCULATE_VOLUMES] or FIELD_H_M in values):
        volume, mass = estimate_volume_and_mass(observation.d_cm, height, observation.tree.species, equations=equations)
        if volume is not None:
            values.update({FIELD_VOLUME_M3: volume, FIELD_MASS_Q: mass})
    volume = values.get(FIELD_VOLUME_M3, observation.volume_m3)
    if volume_enabled and requested[FIELD_RECALCULATE_MASS] and volume is not None:
        values[FIELD_MASS_Q] = tree_mass_q(volume, observation.tree.species.density)
    return {key: value for key, value in values.items() if getattr(observation, key) != value}


def recalculation_inputs(objects, requested):
    """Read the active equations once for the complete selected observation set."""
    if not (requested[FIELD_RECALCULATE_HEIGHTS] or requested[FIELD_RECALCULATE_VOLUMES]):
        return {}, {}
    parameters = {(p.region_id, p.species_id): p for p in HypsoParam.objects.filter(
        param_set__superseded_at__isnull=True,
        region_id__in={row.parcel.region_id for row in objects},
        species_id__in={row.tree.species_id for row in objects},
    )}
    return parameters, {eq.species_id: eq for eq in VolumeEquation.objects.all()}


def snapshot_values(values):
    """Keep canonical stored decimal precision in frozen JSON audit details."""
    return {key: str(value) if isinstance(value, Decimal) else value for key, value in values.items()}
