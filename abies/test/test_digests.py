"""Tests for digest generation and staleness management."""

import gzip
import json
import math
from datetime import date, datetime, timezone as dt_timezone
from decimal import Decimal
from importlib import import_module
from pathlib import Path

import pytest
from django.conf import settings
from django.db import transaction

from apps.base import hypsometry
from apps.base.digests import (
    aggregate_sp_pcts, annual_increment_pct, basal_area_m2,
    build_harvest_record, build_parcel_record, diameter_class_cm, generate_future_production,
    generate_parcel_dendrometry, generate_parcel_dendrometry_points,
    generate_sampled_trees_for_survey,
    generate_prelievi, generate_preserved_trees, generate_parcels,
    generate_audit, generate_all, generate_observations, mark_stale,
    regenerate_if_stale, prelievi_species_cols, _write_gzip_json,
    _audit_configs, _tracked_models,
)
from apps.base.models import (
    Crew, DigestStatus, HarvestPlan, HarvestPlanItem, HarvestPlanItemState,
    HypsoParamSet, HypsoParamSource, MapFeature, Observation, ObservationCategory,
    ObservationCategoryAssignment, ObservationPhoto, Parcel, Role, Sample,
    SampleArea, SampleGrid, Survey, Tree, TreeMark, TreeSample, User,
)
from apps.campionamenti import csv_grid
from apps.ipso.models import (
    IpsoUpload, IpsoUploadMode, IpsoUploadState, IpsoUploadTargetType,
)
from apps.mannesi.models import ProductionCredit, WorkHour
from apps.prelievi import csv_harvests
from apps.prelievi.models import Harvest, HarvestSpecies, HarvestTractor
from apps.prelievi.views import _rematerialize_volume_actual
from config import strings as S
from config.constants import (
    COLUMNS, COL_COPPICE, COL_PARCEL_ID, COL_REGION_ID, COL_SPECIES_ID,
    COL_SURVEY_ID, COL_TREE_ID, DIGEST_FUTURE_PRODUCTION,
    DIAMETER_CLASS_CENTERED, DIAMETER_CLASS_SHIFTED_DOWN,
    DIAMETER_CLASS_SHIFTED_UP,
    DIGEST_PARCEL_DENDROMETRY,
    DIGEST_OBSERVATIONS, DIGEST_PARCEL_DENDROMETRY_POINTS,
    DIGEST_PRESERVED_TREES, FIELD_CATEGORIES, FIELD_CATEGORY_IDS,
    FIELD_DIAMETER_CLASS_MODE, FIELD_ID, FIELD_NAME, FIELD_PHOTO_COUNT, FIELD_REGION_ID, ROWS,
    ROW_ID, VERSION,
)


# ---------------------------------------------------------------------------
# _write_gzip_json
# ---------------------------------------------------------------------------

class TestWriteGzipJSON:
    def test_creates_valid_gzip_json(self, tmp_path):
        dest = tmp_path / 'test.json.gz'
        data = {COLUMNS: ['a', 'b'], ROWS: [[1, 2]]}
        _write_gzip_json(data, dest)
        assert dest.exists()
        with gzip.open(dest, 'rt') as f:
            loaded = json.load(f)
        assert loaded == data

    def test_atomic_write_no_partial_on_error(self, tmp_path):
        dest = tmp_path / 'test.json.gz'
        # Write an initial valid file.
        _write_gzip_json({'ok': True}, dest)
        # Now write something that will fail during json.dump.
        class BadObj:
            pass
        with pytest.raises(TypeError):
            _write_gzip_json(BadObj(), dest)
        # Original file should still be intact.
        with gzip.open(dest, 'rt') as f:
            assert json.load(f) == {'ok': True}


# ---------------------------------------------------------------------------
# mark_stale / regenerate_if_stale
# ---------------------------------------------------------------------------

class TestStaleness:
    def test_mark_stale_creates_record(self, db):
        mark_stale('prelievi')
        ds = DigestStatus.objects.get(name='prelievi')
        assert ds.stale is True

    def test_mark_stale_idempotent(self, db):
        mark_stale('prelievi')
        mark_stale('prelievi')
        assert DigestStatus.objects.filter(name='prelievi').count() == 1

    def test_mark_stale_retries_after_concurrent_create(self, db, monkeypatch):
        def raced_get_or_create(*, name, defaults):
            status = DigestStatus.objects.create(
                name=name, stale=False, dirty_seq=0,
            )
            return status, False

        monkeypatch.setattr(
            DigestStatus.objects, 'get_or_create', raced_get_or_create,
        )

        mark_stale('prelievi')

        ds = DigestStatus.objects.get(name='prelievi')
        assert ds.stale is True
        assert ds.dirty_seq == 1

    def test_regenerate_clears_stale_flag(self, db, parcels, crews, species,
                                          tractors, products):
        mark_stale('prelievi')
        regenerate_if_stale('prelievi')
        ds = DigestStatus.objects.get(name='prelievi')
        assert ds.stale is False

    def test_regenerate_creates_file(self, db, parcels, crews, species,
                                     tractors, products):
        mark_stale('prelievi')
        path = regenerate_if_stale('prelievi')
        assert path.exists()
        assert path.suffix == '.gz'

    def test_unknown_digest_does_not_create_status_or_file(self, db, settings,
                                                           tmp_path):
        settings.DIGEST_DIR = tmp_path
        name = 'sampled_trees_999999'

        with pytest.raises(ValueError):
            regenerate_if_stale(name)

        assert not DigestStatus.objects.filter(name=name).exists()
        assert not (tmp_path / f'{name}.json.gz').exists()

    def test_accuracy_schema_migration_stales_dynamic_tree_digests(
        self, parcels, species,
    ):
        plan = HarvestPlan.objects.create(
            name='Piano', year_start=2026, year_end=2026,
        )
        item = HarvestPlanItem.objects.create(
            harvest_plan=plan, parcel=parcels[0], year_planned=2026,
        )
        marked_tree = Tree.objects.create(species=species[0])
        TreeMark.objects.create(
            harvest_plan_item=item, tree=marked_tree, parcel=parcels[0],
            number=1, date='2026-06-15', d_cm=30, h_m=Decimal('18.0'),
        )
        survey = Survey.objects.create(name='Rilevamento')
        sample = Sample.objects.create(survey=survey, date='2026-06-15')
        sampled_tree = Tree.objects.create(species=species[0])
        TreeSample.objects.create(
            sample=sample, tree=sampled_tree, parcel=parcels[0],
            number=1, d_cm=30, h_m=Decimal('18.0'),
        )

        mark_status = DigestStatus.objects.create(
            name=f'mark_trees_{item.id}', stale=False, dirty_seq=7,
        )
        empty_sample_status = DigestStatus.objects.create(
            name='sampled_trees_999999', stale=False, dirty_seq=3,
        )
        migration = import_module(
            'apps.base.migrations.0021_refresh_tree_position_digests',
        )

        class CurrentApps:
            @staticmethod
            def get_model(app_label, model_name):
                assert app_label == 'base'
                models = {
                    'DigestStatus': DigestStatus,
                    'TreeMark': TreeMark,
                    'TreeSample': TreeSample,
                }
                return models[model_name]

        migration.mark_tree_position_digests_stale(CurrentApps(), None)

        mark_status.refresh_from_db()
        empty_sample_status.refresh_from_db()
        sample_status = DigestStatus.objects.get(
            name=f'sampled_trees_{survey.id}',
        )
        assert (mark_status.stale, mark_status.dirty_seq) == (True, 8)
        assert (
            empty_sample_status.stale,
            empty_sample_status.dirty_seq,
        ) == (True, 4)
        assert (sample_status.stale, sample_status.dirty_seq) == (True, 1)

    def test_concurrent_mark_during_regeneration_survives(
        self, db, settings, tmp_path, monkeypatch,
    ):
        """A staleness mark that lands *while* a digest is generating must
        not be cleared by that regeneration.

        Otherwise the on-disk digest reflects the pre-write data yet reads
        as fresh forever, and the only recovery is deleting the file by
        hand.  This is the intermittent empty/stale prelievi digest: a
        regeneration whose data snapshot fell inside a destructive
        re-import window wrote an empty file, then swallowed the import's
        own staleness mark.
        """
        from apps.base import digests

        settings.DIGEST_DIR = tmp_path
        name = 'prelievi'
        mark_stale(name)

        def gen_with_concurrent_write():
            # The generator reads its snapshot and writes the file; a
            # concurrent writer then commits and re-marks the digest
            # stale, between this write and the post-generation clear.
            digests._write_gzip_json(
                {COLUMNS: [ROW_ID], ROWS: []}, digests._dest(name))
            mark_stale(name)

        monkeypatch.setitem(digests._GENERATORS, name, gen_with_concurrent_write)
        regenerate_if_stale(name)

        assert DigestStatus.objects.get(name=name).stale is True, (
            'regeneration cleared a staleness mark raised during generation'
        )


# ---------------------------------------------------------------------------
# generate_prelievi
# ---------------------------------------------------------------------------

class TestGeneratePrelievi:
    @pytest.fixture
    def harvest_data(self, parcels, crews, products, species, tractors):
        op = Harvest.objects.create(
            date='2024-06-01', product=products[0], parcel=parcels[0],
            crew=crews[0], mass_q=Decimal('200'),
        )
        HarvestSpecies.objects.create(harvest=op, species=species[0], percent=60)
        HarvestSpecies.objects.create(harvest=op, species=species[1], percent=40)
        HarvestTractor.objects.create(harvest=op, tractor=tractors[0], percent=100)
        return op

    def test_output_shape(self, harvest_data):
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        assert COLUMNS in data
        assert ROWS in data
        assert data[COLUMNS][0] == ROW_ID
        assert len(data[ROWS]) == 1

    def test_includes_stable_region_and_parcel_ids(self, harvest_data):
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        cols = data[COLUMNS]
        row = data[ROWS][0]
        assert row[cols.index(COL_REGION_ID)] == harvest_data.parcel.region_id
        assert row[cols.index(COL_PARCEL_ID)] == harvest_data.parcel_id

    def test_species_quintal_columns(self, harvest_data):
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        cols = data[COLUMNS]
        row = data[ROWS][0]
        # Abete at 60% of 200 = 120.0
        abete_idx = cols.index('Abete')
        assert row[abete_idx] == 120.0
        # Castagno at 40% of 200 = 80.0
        castagno_idx = cols.index('Castagno')
        assert row[castagno_idx] == 80.0
        # Altro at 0%
        other_idx = cols.index('Altro')
        assert row[other_idx] == 0.0

    def test_percentage_columns_present(self, harvest_data):
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        cols = data[COLUMNS]
        assert 'Abete %' in cols
        row = data[ROWS][0]
        assert row[cols.index('Abete %')] == 60

    def test_tractor_columns_use_canonical_name(self, harvest_data, tractors):
        tractors[0].name = 'T1'
        tractors[0].save(update_fields=['name'])
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        cols = data[COLUMNS]
        row = data[ROWS][0]
        assert 'T1' in cols
        assert 'T1 %' in cols
        assert 'Fiat 110-90' not in cols
        assert row[cols.index('T1')] == 200.0
        assert row[cols.index('T1 %')] == 100

    def test_empty_table(self, db, species, tractors):
        generate_prelievi()
        path = settings.DIGEST_DIR / 'prelievi.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        assert data[ROWS] == []
        assert len(data[COLUMNS]) > 0

    def test_build_record_with_precomputed_maps_matches_generator(
            self, harvest_data, species, tractors, tmp_path, settings,
            django_assert_num_queries,
    ):
        settings.DIGEST_DIR = tmp_path
        generate_prelievi()
        with gzip.open(tmp_path / 'prelievi.json.gz', 'rt') as f:
            data = json.load(f)

        full = Harvest.objects.select_related(
            'parcel__region', 'crew', 'product',
        ).get(pk=harvest_data.pk)
        species_ids, _, minor_targets = prelievi_species_cols()
        tractor_ids = [t.id for t in tractors]
        sp_pcts = aggregate_sp_pcts(
            {species[0].id: 60, species[1].id: 40}, minor_targets,
        )
        tr_pcts = {tractors[0].id: 100}

        with django_assert_num_queries(0):
            built = build_harvest_record(
                full, species_ids=species_ids, tractor_ids=tractor_ids,
                sp_pcts=sp_pcts, tr_pcts=tr_pcts,
            )
        assert built == data[ROWS][0]

    def test_generator_uses_bulk_harvest_percentage_maps(
            self, harvest_data, tmp_path, settings, django_assert_num_queries,
    ):
        settings.DIGEST_DIR = tmp_path

        with django_assert_num_queries(5):
            generate_prelievi()


# ---------------------------------------------------------------------------
# generate_parcels
# ---------------------------------------------------------------------------

class TestGenerateParcels:
    def test_output(self, parcels):
        generate_parcels()
        path = settings.DIGEST_DIR / 'parcels.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        assert len(data[ROWS]) == 3
        assert data[COLUMNS][0] == ROW_ID


# ---------------------------------------------------------------------------
# Bosco digests
# ---------------------------------------------------------------------------

class TestGenerateBoscoDigests:
    def _read(self, tmp_path, name):
        with gzip.open(tmp_path / f'{name}.json.gz', 'rt') as f:
            return json.load(f)

    def test_parcels_include_bosco_metadata(self, parcels, tmp_path, settings):
        settings.DIGEST_DIR = tmp_path
        p = parcels[0]
        p.ave_age = 72
        p.location_name = 'Mulu'
        p.altitude_min_m = 840
        p.altitude_max_m = 895
        p.aspect = 'S-E'
        p.grade_pct = 7
        p.desc_veg = 'Descrizione vegetazione'
        p.desc_geo = 'Descrizione geologia'
        p.cutting_plan = 'Piano selettivo'
        p.harvest_mechanism = 'Strascico con trattori'
        p.save()

        generate_parcels()
        data = self._read(tmp_path, 'parcels')
        cols = data[COLUMNS]
        row = next(r for r in data[ROWS] if r[0] == p.id)

        for col in (VERSION, COL_REGION_ID, COL_COPPICE, S.COL_AREA_CAD_HA,
                    S.COL_TYPE, S.COL_DESC_VEG, S.COL_DESC_GEO,
                    S.COL_CUTTING_PLAN, S.COL_HARVEST_MECHANISM,
                    S.COL_STUMPS_PER_HA, S.COL_INTERVENTION_INTERVAL,
                    S.COL_STANDARDS_PER_HA):
            assert col in cols
        assert row[cols.index(VERSION)] == 1
        assert row[cols.index(COL_REGION_ID)] == p.region_id
        assert row[cols.index(COL_COPPICE)] is False
        assert row[cols.index(S.COL_TYPE)] == S.TYPE_HIGHFOREST
        assert row[cols.index(S.COL_DESC_VEG)] == 'Descrizione vegetazione'
        assert row[cols.index(S.COL_DESC_GEO)] == 'Descrizione geologia'
        assert row[cols.index(S.COL_CUTTING_PLAN)] == 'Piano selettivo'
        assert row[cols.index(S.COL_HARVEST_MECHANISM)] == 'Strascico con trattori'
        assert row[cols.index(S.COL_STUMPS_PER_HA)] is None
        assert row[cols.index(S.COL_INTERVENTION_INTERVAL)] is None
        assert row[cols.index(S.COL_STANDARDS_PER_HA)] is None

    @pytest.mark.parametrize('shoot_counts', [(1, 1), (3, 2)],
                             ids=['single-shoot-stumps', 'multi-shoot-stumps'])
    def test_parcels_include_coppice_stumps_per_ha(
            self, regions, eclasses, species, tmp_path, settings, shoot_counts):
        settings.DIGEST_DIR = tmp_path
        parcel = Parcel.objects.create(
            name='C1', region=regions[0], eclass=eclasses[2],
            area_ha=Decimal('1.00'), intervention_interval=18,
            standards_per_ha=75,
        )
        grid = SampleGrid.objects.create(name='Grid')
        survey = Survey.objects.create(name='Survey', sample_grid=grid, active=True)
        area1 = SampleArea.objects.create(
            sample_grid=grid, parcel=parcel, number='1', lat=0, lon=0, r_m=20,
        )
        area2 = SampleArea.objects.create(
            sample_grid=grid, parcel=parcel, number='2', lat=0, lon=0, r_m=20,
        )
        sample1 = Sample.objects.create(
            survey=survey, sample_area=area1, date=date(2026, 1, 1),
        )
        sample2 = Sample.objects.create(
            survey=survey, sample_area=area2, date=date(2026, 1, 2),
        )

        for number, coppice in ((1, True), (2, True), (3, False)):
            tree = Tree.objects.create(species=species[0], coppice=coppice)
            shoots = range(1, shoot_counts[number - 1] + 1) if coppice else (0,)
            for shoot in shoots:
                TreeSample.objects.create(
                    sample=sample1, tree=tree, parcel=parcel, number=number,
                    shoot=shoot, d_cm=20, h_m=10,
                )
        tree = Tree.objects.create(species=species[0], coppice=False)
        TreeSample.objects.create(
            sample=sample2, tree=tree, parcel=parcel, number=1,
            d_cm=20, h_m=10,
        )

        generate_parcels()
        data = self._read(tmp_path, 'parcels')
        cols = data[COLUMNS]
        row = next(r for r in data[ROWS] if r[0] == parcel.id)
        sampled_area_ha = math.pi * 20 * 20 / 10000

        assert math.isclose(
            row[cols.index(S.COL_STUMPS_PER_HA)],
            round(2 / sampled_area_ha, 6),
        )
        assert build_parcel_record(parcel) == row

    @pytest.mark.parametrize('shoot_count', [1, 3],
                             ids=['single-shoot-stumps', 'multi-shoot-stumps'])
    def test_coppice_stumps_count_each_sample_visit_with_its_area(
            self, regions, eclasses, species, tmp_path, settings, shoot_count):
        settings.DIGEST_DIR = tmp_path
        parcel = Parcel.objects.create(
            name='C1', region=regions[0], eclass=eclasses[2],
            area_ha=Decimal('1.00'), intervention_interval=18,
            standards_per_ha=75,
        )
        grid = SampleGrid.objects.create(name='Grid')
        survey1 = Survey.objects.create(
            name='First survey', sample_grid=grid, active=True,
        )
        survey2 = Survey.objects.create(
            name='Second survey', sample_grid=grid, active=True,
        )
        small_area = SampleArea.objects.create(
            sample_grid=grid, parcel=parcel, number='1', lat=0, lon=0, r_m=10,
        )
        large_area = SampleArea.objects.create(
            sample_grid=grid, parcel=parcel, number='2', lat=0, lon=0, r_m=20,
        )
        stump1 = Tree.objects.create(species=species[1], coppice=True)
        stump2 = Tree.objects.create(species=species[1], coppice=True)
        stump3 = Tree.objects.create(species=species[1], coppice=True)
        stump4 = Tree.objects.create(species=species[1], coppice=True)
        visits = (
            (survey1, small_area, (stump1, stump2), date(2025, 1, 1)),
            (survey1, large_area, (stump3,), date(2025, 1, 2)),
            (survey2, small_area, (stump1, stump2, stump4), date(2026, 1, 1)),
        )
        for survey, area, stumps, sample_date in visits:
            sample = Sample.objects.create(
                survey=survey, sample_area=area, date=sample_date,
            )
            for number, stump in enumerate(stumps, start=1):
                for shoot in range(1, shoot_count + 1):
                    TreeSample.objects.create(
                        sample=sample, tree=stump, parcel=parcel, number=number,
                        shoot=shoot, d_cm=20, h_m=10,
                    )

        generate_parcels()
        data = self._read(tmp_path, 'parcels')
        row = next(r for r in data[ROWS] if r[0] == parcel.id)
        # Two stumps in the small plot, one in the large plot, then three in
        # the revisited small plot. Both numerator and area include each visit.
        sampled_area_ha = math.pi * (10 * 10 + 20 * 20 + 10 * 10) / 10000

        assert row[data[COLUMNS].index(S.COL_STUMPS_PER_HA)] == round(
            6 / sampled_area_ha, 6,
        )
        assert build_parcel_record(parcel) == row

    def test_preserved_trees_digest(self, parcels, species, tmp_path, settings):
        settings.DIGEST_DIR = tmp_path
        kept = Tree.objects.create(
            species=species[0],
            estimated_birth_year=1920,
        )
        survey = Survey.objects.create(name='PAI')
        sample = Sample.objects.create(survey=survey, date='2024-09-15')
        pai = TreeSample.objects.create(
            sample=sample, tree=kept, parcel=parcels[0], number=7,
            preserved_number=7,
            d_cm=42, h_m=Decimal('18.50'), h_measured=True,
            lat=38.1, lon=16.2, acc_m=5, note='nota',
        )
        Tree.objects.create(species=species[1])

        generate_preserved_trees()
        data = self._read(tmp_path, DIGEST_PRESERVED_TREES)
        cols = data[COLUMNS]
        assert data[ROWS] == [[
            pai.id, pai.version, kept.id, parcels[0].id, species[0].id,
            parcels[0].region.name, parcels[0].name, species[0].common_name,
            7, '2024-09-15', 1920, 42, 18.5, True, 38.1, 16.2, 5, 'nota',
        ]]
        assert cols == [
            ROW_ID, VERSION, COL_TREE_ID, COL_PARCEL_ID, COL_SPECIES_ID,
            S.COL_REGION, S.COL_PARCEL, S.COL_SPECIES, S.COL_NUMBER,
            S.COL_DATE, S.COL_ESTIMATED_BIRTH_YEAR, S.COL_D_CM, S.COL_H_M,
            S.COL_H_MEASURED, S.COL_LAT, S.COL_LON, S.CSV_COL_ACC_M, S.COL_NOTE,
        ]

    def test_preserved_trees_digest_allows_unknown_height(self, parcels, species, tmp_path, settings):
        settings.DIGEST_DIR = tmp_path
        kept = Tree.objects.create(
            species=species[0],
        )
        survey = Survey.objects.create(name='PAI')
        sample = Sample.objects.create(survey=survey, date='1970-01-01')
        pai = TreeSample.objects.create(
            sample=sample, tree=kept, parcel=parcels[0], number=7,
            preserved_number=7, d_cm=42, h_m=None, h_measured=False,
            lat=38.1, lon=16.2,
        )

        generate_preserved_trees()

        data = self._read(tmp_path, DIGEST_PRESERVED_TREES)
        row = data[ROWS][0]
        cols = data[COLUMNS]
        assert row[cols.index(ROW_ID)] == pai.id
        assert row[cols.index(S.COL_H_M)] is None
        assert row[cols.index(S.COL_H_MEASURED)] is False

    def test_observations_digest(self, db, parcels, tmp_path, settings):
        settings.DIGEST_DIR = tmp_path
        cat1 = ObservationCategory.objects.create(name='rifiuti-test', sort_order=20)
        cat2 = ObservationCategory.objects.create(name='viabilita, test', sort_order=10)
        obs = Observation.objects.create(
            date='2026-07-25', text='Frana sul sentiero', lat=38.5, lon=16.3,
            region=parcels[0].region, acc_m=4, operator='Mario',
        )
        ObservationCategoryAssignment.objects.create(observation=obs, category=cat1)
        ObservationCategoryAssignment.objects.create(observation=obs, category=cat2)
        ObservationPhoto.objects.create(
            observation=obs, file_path='1/photo.jpg', content_type='image/jpeg',
            size_bytes=3, checksum='a' * 64,
        )

        generate_observations()

        data = self._read(tmp_path, DIGEST_OBSERVATIONS)
        cols = data[COLUMNS]
        assert data[ROWS] == [[
            obs.id, obs.version, parcels[0].region_id, [cat2.id, cat1.id],
            '2026-07-25',
            'Frana sul sentiero', 38.5, 16.3, 4, 'Mario',
            ['viabilita, test', 'rifiuti-test'], 1,
        ]]
        assert cols == [
            ROW_ID, VERSION, FIELD_REGION_ID, FIELD_CATEGORY_IDS,
            S.COL_DATE, S.COL_TEXT,
            S.COL_LAT, S.COL_LON, S.CSV_COL_ACC_M, S.COL_OPERATOR,
            S.COL_OBSERVATION_CATEGORIES, FIELD_PHOTO_COUNT,
        ]
        digest_categories = {
            row[FIELD_ID]: row[FIELD_NAME] for row in data[FIELD_CATEGORIES]
        }
        assert digest_categories[cat1.id] == 'rifiuti-test'
        assert digest_categories[cat2.id] == 'viabilita, test'

    def test_future_production_active_highforest_only(
            self, parcels, regions, eclasses, tmp_path, settings,
    ):
        settings.DIGEST_DIR = tmp_path
        plan = HarvestPlan.objects.create(
            name='Piano attivo', year_start=2026, year_end=2040, active=True,
        )
        highforest = HarvestPlanItem.objects.create(
            harvest_plan=plan, parcel=parcels[0], year_planned=2028,
            volume_planned_m3=Decimal('12.500'),
        )
        coppice_parcel = Parcel.objects.create(
            name='C1', region=regions[0], eclass=eclasses[2],
            area_ha=Decimal('3.00'), intervention_interval=18,
            standards_per_ha=75,
        )
        HarvestPlanItem.objects.create(
            harvest_plan=plan, parcel=coppice_parcel, year_planned=2029,
            volume_planned_m3=Decimal('99.000'),
        )
        HarvestPlanItem.objects.create(
            harvest_plan=plan, region=regions[0], year_planned=2030,
            volume_planned_m3=Decimal('88.000'), damaged=True,
        )

        generate_future_production()
        data = self._read(tmp_path, DIGEST_FUTURE_PRODUCTION)
        cols = data[COLUMNS]
        assert data['default_plan_id'] == plan.id
        assert data['plans'][0][ROWS] == [[
            highforest.id, highforest.version, plan.id, parcels[0].id,
            parcels[0].region.name, parcels[0].name, 2028, 12.5,
        ]]
        assert cols == [
            ROW_ID, VERSION, S.COL_HARVEST_PLAN, COL_PARCEL_ID,
            S.COL_REGION, S.COL_PARCEL, S.COL_YEAR_PLANNED,
            S.COL_VOLUME_PLANNED,
        ]

    def test_diameter_class_and_increment_helpers(self):
        assert diameter_class_cm(17) == 15
        assert diameter_class_cm(18) == 20
        assert diameter_class_cm(22) == 20
        assert diameter_class_cm(23) == 25
        assert diameter_class_cm(19, DIAMETER_CLASS_SHIFTED_UP) == 15
        assert diameter_class_cm(20, DIAMETER_CLASS_SHIFTED_UP) == 20
        assert diameter_class_cm(24, DIAMETER_CLASS_SHIFTED_UP) == 20
        assert diameter_class_cm(25, DIAMETER_CLASS_SHIFTED_UP) == 25
        assert diameter_class_cm(15, DIAMETER_CLASS_SHIFTED_DOWN) == 15
        assert diameter_class_cm(16, DIAMETER_CLASS_SHIFTED_DOWN) == 20
        assert diameter_class_cm(20, DIAMETER_CLASS_SHIFTED_DOWN) == 20
        assert diameter_class_cm(21, DIAMETER_CLASS_SHIFTED_DOWN) == 25
        assert annual_increment_pct(18, 9, 2) == 2.0
        assert annual_increment_pct(30, 15, 2) == 2.0
        assert annual_increment_pct(18, 0, 2) is None

    def test_unstructured_sampled_tree_digest_uses_tree_parcel(
            self, parcels, species, tmp_path, settings,
    ):
        settings.DIGEST_DIR = tmp_path
        survey = Survey.objects.create(name='Unstructured survey')
        sample = Sample.objects.create(
            sample_area=None, survey=survey, date=date(2026, 7, 16),
        )
        tree = Tree.objects.create(
            species=species[0],
        )
        ts = TreeSample.objects.create(
            sample=sample, tree=tree, parcel=parcels[0], number=12,
            d_cm=30, h_m=Decimal('17.50'),
            lat=38.1, lon=16.2, acc_m=6,
        )

        generate_sampled_trees_for_survey(survey.id)

        data = self._read(tmp_path, f'sampled_trees_{survey.id}')
        cols = data[COLUMNS]
        assert data[FIELD_DIAMETER_CLASS_MODE] == DIAMETER_CLASS_CENTERED
        assert data[ROWS] == [[
            ts.id, ts.version, None, '2026-07-16',
            parcels[0].region.name, parcels[0].name, '',
            12, species[0].common_name, S.TYPE_HIGHFOREST, False,
            0, False, 30, 17.5, 0, 2.0, None, None, False, 38.1, 16.2, 6, False,
        ]]
        assert cols[2] == S.COL_SAMPLE_AREA
        assert cols[-4:] == [S.COL_LAT, S.COL_LON, S.COL_ACC_M, S.COL_H_MEASURED]

    def test_unstructured_samples_are_excluded_from_dendrometry(
            self, parcels, species, tmp_path, settings,
    ):
        settings.DIGEST_DIR = tmp_path
        survey = Survey.objects.create(name='Unstructured survey')
        sample = Sample.objects.create(
            sample_area=None, survey=survey, date=date(2026, 7, 16),
        )
        tree = Tree.objects.create(species=species[0])
        TreeSample.objects.create(
            sample=sample, tree=tree, parcel=parcels[0], number=12,
            d_cm=30, h_m=Decimal('17.50'),
            volume_m3=Decimal('0.1000'), mass_q=Decimal('1.000'),
        )

        generate_parcel_dendrometry()
        generate_parcel_dendrometry_points()

        assert self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY)[ROWS] == []
        assert self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY_POINTS)[ROWS] == []

    def test_parcel_dendrometry_uses_active_surveys(
            self, parcels, species, tmp_path, settings,
    ):
        settings.DIGEST_DIR = tmp_path
        grid = SampleGrid.objects.create(name='Bosco grid')
        area = SampleArea.objects.create(
            sample_grid=grid, parcel=parcels[0], number='1', lat=38.0, lon=16.0,
        )
        active = Survey.objects.create(name='Active survey', sample_grid=grid, active=True)
        inactive = Survey.objects.create(name='Inactive survey', sample_grid=grid)
        sample = Sample.objects.create(sample_area=area, survey=active, date='2026-06-01')
        inactive_sample = Sample.objects.create(
            sample_area=area, survey=inactive, date='2026-06-02',
        )
        tree1 = Tree.objects.create(species=species[0])
        tree2 = Tree.objects.create(species=species[0])
        tree3 = Tree.objects.create(species=species[1])
        ts1 = TreeSample.objects.create(
            sample=sample, tree=tree1, parcel=parcels[0], number=1, d_cm=18,
            h_m=Decimal('20.00'), l10_mm=9,
            volume_m3=Decimal('0.1000'), mass_q=Decimal('1.000'),
        )
        ts2 = TreeSample.objects.create(
            sample=sample, tree=tree2, parcel=parcels[0], number=2, d_cm=22,
            h_m=Decimal('22.00'), l10_mm=0,
            volume_m3=Decimal('0.2000'), mass_q=Decimal('2.000'),
        )
        ts3 = TreeSample.objects.create(
            sample=inactive_sample, tree=tree3, parcel=parcels[0], number=1, d_cm=40,
            h_m=Decimal('30.00'), l10_mm=20,
            volume_m3=Decimal('9.0000'), mass_q=Decimal('9.000'),
        )

        generate_parcel_dendrometry()
        data = self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY)
        cols = data[COLUMNS]
        assert data[FIELD_DIAMETER_CLASS_MODE] == DIAMETER_CLASS_CENTERED
        assert cols == [
            ROW_ID, COL_PARCEL_ID, COL_SURVEY_ID, COL_SPECIES_ID,
            S.COL_REGION, S.COL_PARCEL, S.COL_SURVEY, S.COL_SAMPLE_AREA_HA, S.COL_SPECIES,
            S.COL_DIAM_CLASS_CM, S.COL_N_TREES, S.COL_VOLUME_M3,
            S.COL_BASAL_AREA_M2, S.COL_AVG_H_M, S.COL_INCREMENT_PCT,
        ]
        assert len(data[ROWS]) == 1
        row = data[ROWS][0]
        assert row[cols.index(COL_PARCEL_ID)] == parcels[0].id
        assert row[cols.index(COL_SURVEY_ID)] == active.id
        assert row[cols.index(COL_SPECIES_ID)] == species[0].id
        assert row[cols.index(S.COL_SAMPLE_AREA_HA)] == round(math.pi * area.r_m ** 2 / 10000, 6)
        assert row[cols.index(S.COL_DIAM_CLASS_CM)] == 20
        assert row[cols.index(S.COL_N_TREES)] == 2
        assert row[cols.index(S.COL_VOLUME_M3)] == 0.3
        expected_basal = round(basal_area_m2(18) + basal_area_m2(22), 6)
        assert row[cols.index(S.COL_BASAL_AREA_M2)] == expected_basal
        assert row[cols.index(S.COL_AVG_H_M)] == 21.0
        assert row[cols.index(S.COL_INCREMENT_PCT)] == 2.0

        generate_parcel_dendrometry_points()
        points = self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY_POINTS)
        assert [r[0] for r in points[ROWS]] == [ts1.id, ts2.id]
        assert points[COLUMNS] == [
            ROW_ID, COL_PARCEL_ID, COL_SURVEY_ID, COL_TREE_ID,
            COL_SPECIES_ID, S.COL_REGION, S.COL_PARCEL, S.COL_SURVEY,
            S.COL_SPECIES, S.COL_D_CM, S.COL_H_M,
        ]
        point_cols = points[COLUMNS]
        assert points[ROWS][0][point_cols.index(COL_SPECIES_ID)] == species[0].id

        hypso_set = HypsoParamSet.objects.create(
            source=HypsoParamSource.COMPUTED, min_n=5,
            use_for_height_plots=True,
        )
        hypso_set.surveys.set([inactive])

        generate_parcel_dendrometry()
        data = self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY)
        assert data[ROWS][0][cols.index(COL_SURVEY_ID)] == active.id

        generate_parcel_dendrometry_points()
        points = self._read(tmp_path, DIGEST_PARCEL_DENDROMETRY_POINTS)
        assert [r[0] for r in points[ROWS]] == [ts3.id]
        assert points[ROWS][0][point_cols.index(COL_SURVEY_ID)] == inactive.id


# ---------------------------------------------------------------------------
# generate_audit — user display name
# ---------------------------------------------------------------------------

class TestGenerateAudit:
    def test_first_map_edit_uses_imported_baseline(self, parcels, writer_user, import_parcel_map):
        import_parcel_map(*parcels)
        feature = MapFeature.objects.get(parcel=parcels[0])
        feature.geometry['coordinates'][0].reverse()
        feature.version += 1
        feature._history_user = writer_user
        feature.save()

        generate_audit()
        with gzip.open(settings.DIGEST_DIR / 'audit.json.gz', 'rt') as stream:
            changes = [r for r in json.load(stream)[ROWS] if r[3] == S.MAP_FEATURE.capitalize()]
        row, = changes
        assert row[2] == (writer_user.get_full_name() or writer_user.username)
        assert row[4] == S.AUDIT_UPDATE
        for value, version in zip(row[5:7], (1, 2)):
            assert f'{S.COL_PARCEL}: {parcels[0]}' in value
            assert f'{S.COL_MAP_REVISION}: {version}' in value

    def test_user_with_name(self, db):
        user = User.objects.create_user(
            username='jdoe', password='testpass123!',
            first_name='John', last_name='Doe', role=Role.WRITER,
        )
        c = Crew(name='TestCrew', active=True)
        c._history_user = user
        c.save()

        generate_audit()
        path = settings.DIGEST_DIR / 'audit.json.gz'
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        # Find the crew insert row — user column should show "John Doe"
        crew_rows = [r for r in data[ROWS] if 'TestCrew' in (r[6] or '')]
        assert len(crew_rows) >= 1
        assert crew_rows[0][2] == 'John Doe'

    def test_covers_all_tracked_models(self, db):
        """Every history-tracked model is wired into the audit config.

        Locks the contract that broke the Controllo log: a model gains
        HistoricalRecords() but is never added to _audit_configs(), so its
        writes are silently absent from the audit.  To stop auditing a
        model, remove its HistoricalRecords() — don't drop it from here.
        """
        configured = {model for model, _, _ in _audit_configs()}
        assert _tracked_models() == configured

    def test_bulk_sample_tree_models_not_tracked(self, db):
        """High-volume sample/tree rows are excluded from history and audit."""
        tracked = _tracked_models()
        assert Sample not in tracked
        assert Tree not in tracked
        assert TreeSample not in tracked
        assert TreeMark not in tracked

    def test_audit_values_use_human_readable_labels(
        self, db, parcels, settings, tmp_path,
    ):
        """FK and choice values render as labels, not raw ids/codes."""
        settings.DIGEST_DIR = tmp_path
        harvest_plan = HarvestPlan.objects.create(
            name='Piano audit labels', year_start=2026, year_end=2026,
        )
        HarvestPlanItem.objects.create(
            harvest_plan=harvest_plan,
            parcel=parcels[0],
            state=HarvestPlanItemState.OPEN,
            year_planned=2026,
        )

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        rows = [r for r in data[ROWS]
                if r[3] == S.TABLE_HARVEST_PLAN_ITEM
                and r[4] == S.AUDIT_INSERT]
        row = next(
            r for r in rows
            if f'{S.COL_YEAR_PLANNED}: 2026' in (r[6] or '')
        )
        assert f'{S.COL_HARVEST_PLAN}: {harvest_plan.name}' in row[6]
        assert f'{S.COL_PARCEL}: {parcels[0]}' in row[6]
        assert f'{S.COL_STATE}: {HarvestPlanItemState.OPEN.label}' in row[6]
        assert f'{S.COL_PARCEL}: {parcels[0].id}' not in row[6]
        assert f'{S.COL_STATE}: {int(HarvestPlanItemState.OPEN)}' not in row[6]

    @pytest.mark.parametrize(
        ('mode', 'mode_label', 'state', 'state_label',
         'target_type', 'target_label'),
        [
            (
                IpsoUploadMode.MARTELLATE, S.IPSO_MODE_MARTELLATE_LABEL,
                IpsoUploadState.RECEIVED, S.IPSO_STATE_RECEIVED,
                IpsoUploadTargetType.HARVEST_PLAN_ITEM,
                S.TABLE_HARVEST_PLAN_ITEM,
            ),
            (
                IpsoUploadMode.SAMPLES, S.IPSO_MODE_SAMPLES_LABEL,
                IpsoUploadState.IMPORTED, S.IPSO_STATE_IMPORTED,
                IpsoUploadTargetType.SURVEY, S.TABLE_SURVEY,
            ),
            (
                IpsoUploadMode.FREE_SURVEY, S.IPSO_MODE_FREE_SURVEY_LABEL,
                IpsoUploadState.REJECTED, S.IPSO_STATE_REJECTED,
                IpsoUploadTargetType.SURVEY, S.TABLE_SURVEY,
            ),
            (
                IpsoUploadMode.OBSERVATIONS, S.IPSO_MODE_OBSERVATIONS_LABEL,
                IpsoUploadState.CONFLICT, S.IPSO_STATE_CONFLICT,
                IpsoUploadTargetType.OBSERVATIONS,
                S.IPSO_MODE_OBSERVATIONS_LABEL,
            ),
        ],
    )
    def test_ipso_upload_audit_localizes_protocol_codes(
        self, db, settings, tmp_path, mode, mode_label, state, state_label,
        target_type, target_label,
    ):
        settings.DIGEST_DIR = tmp_path
        session_id = '05a42dbc-9d9e-45a3-94f5-3632c64404c5'
        IpsoUpload.objects.create(
            session_id=session_id,
            mode=mode,
            schema_version=1,
            operator='Mario',
            record_count=15,
            record_date='2026-06-15',
            checksum='a' * 64,
            inbox_path='/tmp/ipso-audit-test',
            state=state,
            target_type=target_type,
        )

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        row = next(
            r for r in data[ROWS]
            if r[3] == S.TABLE_IPSO_UPLOAD
            and r[4] == S.AUDIT_INSERT
            and f'{S.IPSO_COL_SESSION}: {session_id}' in (r[6] or '')
        )
        after = row[6]
        assert f'{S.IPSO_COL_MODE}: {mode_label}' in after
        assert f'{S.IPSO_COL_STATE}: {state_label}' in after
        assert f'{S.IPSO_COL_TARGET}: {target_label}' in after
        assert f'{S.IPSO_COL_MODE}: {mode.value}' not in after
        assert f'{S.IPSO_COL_STATE}: {state.value}' not in after
        assert f'{S.IPSO_COL_TARGET}: {target_type.value}' not in after

    @pytest.mark.parametrize('target_type', [
        IpsoUploadTargetType.SURVEY, IpsoUploadTargetType.HARVEST_PLAN_ITEM,
    ])
    def test_ipso_upload_audit_resolves_destination_names(
        self, parcels, settings, tmp_path, target_type,
    ):
        settings.DIGEST_DIR = tmp_path
        if target_type == IpsoUploadTargetType.SURVEY:
            targets = [Survey.objects.create(name=name) for name in ('Field survey', 'Other survey')]
        else:
            plan = HarvestPlan.objects.create(name='Forest plan', year_start=2026, year_end=2027)
            targets = [HarvestPlanItem.objects.create(
                harvest_plan=plan, parcel=parcels[0], year_planned=year,
            ) for year in (2026, 2027)]
        upload = IpsoUpload.objects.create(
            session_id='audit-named-destination', mode=IpsoUploadMode.SAMPLES,
            schema_version=1, checksum='a' * 64, inbox_path='/tmp/audit-destination',
            target_type=target_type, target_id=targets[0].pk,
        )
        upload.target_id = targets[1].pk
        upload.save(update_fields=['target_id'])

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as source:
            rows = [row for row in json.load(source)[ROWS] if row[3] == S.TABLE_IPSO_UPLOAD]
        insertion = next(row for row in rows if row[4] == S.AUDIT_INSERT)
        update = next(row for row in rows if row[4] == S.AUDIT_UPDATE)
        for record, target in ((insertion[6], targets[0]), (update[5], targets[0]), (update[6], targets[1])):
            assert str(target) in record
            assert record.count(f'{S.IPSO_COL_TARGET}:') == 1
            assert f'{S.IPSO_COL_TARGET}: {target.pk};' not in record

    def test_ipso_upload_audit_handles_a_deleted_destination(self, db, settings, tmp_path):
        settings.DIGEST_DIR = tmp_path
        survey = Survey.objects.create(name='Removed survey')
        survey_id = survey.pk
        IpsoUpload.objects.create(
            session_id='audit-deleted-destination', mode=IpsoUploadMode.SAMPLES,
            schema_version=1, checksum='a' * 64, inbox_path='/tmp/audit-destination',
            target_type=IpsoUploadTargetType.SURVEY, target_id=survey_id,
        )
        survey.delete()

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as source:
            row = next(row for row in json.load(source)[ROWS] if row[3] == S.TABLE_IPSO_UPLOAD)
        assert f'{S.IPSO_COL_TARGET}: {S.TABLE_SURVEY} — #{survey_id}' in row[6]

    def test_audit_diff_values_use_human_readable_labels(
        self, db, parcels, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        harvest_plan = HarvestPlan.objects.create(
            name='Piano audit diff labels', year_start=2026, year_end=2026,
        )
        item = HarvestPlanItem.objects.create(
            harvest_plan=harvest_plan,
            parcel=parcels[0],
            state=HarvestPlanItemState.OPEN,
            year_planned=2026,
        )
        item.parcel = parcels[1]
        item.save()

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        rows = [r for r in data[ROWS]
                if r[3] == S.TABLE_HARVEST_PLAN_ITEM
                and r[4] == S.AUDIT_UPDATE]
        assert any(
            f'{S.COL_PARCEL}: {parcels[0]}' in (r[5] or '')
            and f'{S.COL_PARCEL}: {parcels[1]}' in (r[6] or '')
            for r in rows
        )
        row = next(
            r for r in rows
            if f'{S.COL_PARCEL}: {parcels[0]}' in (r[5] or '')
            and f'{S.COL_PARCEL}: {parcels[1]}' in (r[6] or '')
        )
        assert f'{S.COL_HARVEST_PLAN}: {harvest_plan.name}' in row[5]
        assert f'{S.COL_HARVEST_PLAN}: {harvest_plan.name}' in row[6]
        assert f'{S.COL_STATE}: {HarvestPlanItemState.OPEN.label}' in row[5]
        assert f'{S.COL_STATE}: {HarvestPlanItemState.OPEN.label}' in row[6]

    def test_audit_updates_show_full_before_and_after_records(
        self, products, parcels, crews, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        harvest = Harvest.objects.create(
            date=date(2026, 1, 2), product=products[0], parcel=parcels[0],
            crew=crews[0], record1=77, mass_q=Decimal('12.50'),
            volume_m3=Decimal('2.500'), note='prima nota',
        )
        harvest.parcel = parcels[1]
        harvest.note = 'sradicate'
        harvest.save()

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        row = next(
            r for r in data[ROWS]
            if r[3] == S.TABLE_HARVEST and r[4] == S.AUDIT_UPDATE
        )
        before, after = row[5] or '', row[6] or ''
        assert f'{S.COL_PARCEL}: {parcels[0]}' in before
        assert f'{S.COL_PARCEL}: {parcels[1]}' in after
        assert f'{S.COL_EXTRA_NOTE}: prima nota' in before
        assert f'{S.COL_EXTRA_NOTE}: sradicate' in after
        for text in (before, after):
            assert f'{S.COL_DATE}: 2026-01-02' in text
            assert f'{S.COL_PRODUCT}: {products[0]}' in text
            assert f'{S.COL_CREW}: {crews[0]}' in text
            assert f'{S.COL_VDP}: 77' in text

    def test_user_password_change_has_semantic_audit_message(
        self, db, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        user = User.objects.create_user(username='pw-audit', password='oldpass123!')
        user.set_password('newpass123!')
        user.save(update_fields=['password'])

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        rows = [r for r in data[ROWS]
                if r[3] == S.TABLE_USER and r[4] == S.AUDIT_UPDATE]
        assert any((r[6] or '') == S.PASSWORD_CHANGED for r in rows)
        assert not any(not (r[5] or '') and not (r[6] or '') for r in rows)

    def test_user_last_login_change_is_not_audit_noise(
        self, db, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        user = User.objects.create_user(username='login-audit', password='pass1234!')
        user.last_login = datetime(2026, 1, 2, 12, 0, tzinfo=dt_timezone.utc)
        user.save(update_fields=['last_login'])

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        assert not [r for r in data[ROWS]
                    if r[3] == S.TABLE_USER and r[4] == S.AUDIT_UPDATE]

    def test_parcel_metadata_update_appears(self, parcels, settings, tmp_path):
        """Parcel metadata edits are audited for the Controllo page."""
        settings.DIGEST_DIR = tmp_path
        parcel = parcels[0]
        parcel.desc_veg = 'Vegetazione audit'
        parcel.save()

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        rows = [r for r in data[ROWS]
                if r[3] == S.TABLE_PARCEL and r[4] == S.AUDIT_UPDATE]
        assert any(f'{S.COL_DESC_VEG}: Vegetazione audit' in (r[6] or '')
                   for r in rows)

    def test_observation_audit_includes_region_context(
            self, parcels, settings, tmp_path):
        settings.DIGEST_DIR = tmp_path
        observation = Observation.objects.create(
            date='2026-07-25', text='Frana sul sentiero', lat=38.5, lon=16.3,
            region=parcels[0].region,
        )

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        rows = [r for r in data[ROWS]
                if r[3] == S.TABLE_OBSERVATION and r[4] == S.AUDIT_INSERT]
        assert any(
            f'{S.COL_REGION}: {observation.region}' in (r[6] or '')
            for r in rows
        )

    def test_domain_model_inserts_appear(self, db, settings, tmp_path):
        """Inserts into formerly-missing domain models surface in the audit."""
        settings.DIGEST_DIR = tmp_path
        plan = HarvestPlan.objects.create(
            name='Piano 2026', year_start=2026, year_end=2030,
        )
        grid = SampleGrid.objects.create(name='Griglia A')
        Survey.objects.create(name='Rilievo 1', sample_grid=grid)
        HypsoParamSet.objects.create(source=HypsoParamSource.COMPUTED, min_n=5)
        crew = Crew.objects.create(name='Mannesi audit crew')
        WorkHour.objects.create(date='2026-01-01', crew=crew, hours=Decimal('3'))
        ProductionCredit.objects.create(date='2026-01-01', crew=crew, mass_q=Decimal('4'))

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        tables = {row[3] for row in data[ROWS] if row[4] == S.AUDIT_INSERT}
        for table in (S.TABLE_HARVEST_PLAN, S.TABLE_SAMPLE_GRID,
                      S.TABLE_SURVEY, S.TABLE_HYPSO_PARAM_SET,
                      S.TABLE_MANNESI_HOURS, S.TABLE_MANNESI_CREDIT):
            assert table in tables, f'{table} insert missing from audit'

        plan_rows = [r for r in data[ROWS] if r[3] == S.TABLE_HARVEST_PLAN]
        assert any('Piano 2026' in (r[6] or '') for r in plan_rows)

    def test_audit_timestamps_use_local_timezone(self, db, settings, tmp_path):
        settings.DIGEST_DIR = tmp_path
        crew = Crew.objects.create(name='UTC audit crew')
        history = crew.history.first()
        history.history_date = datetime(2026, 1, 1, 12, 0, tzinfo=dt_timezone.utc)
        history.save(update_fields=['history_date'])

        generate_audit()

        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)
        crew_rows = [row for row in data[ROWS] if row[3] == S.TABLE_CREW]
        label_index = data[COLUMNS].index('timestamp_label')
        assert any(row[label_index] == '2026-01-01 13:00:00' for row in crew_rows)
        assert any(row[1] == '2026-01-01T12:00:00.000000+00:00' for row in crew_rows)

    def test_hypso_params_and_archive_updates_appear(
        self, hypso_samples, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        rows = hypsometry.compute_params([hypso_samples['survey'].id], min_n=5)
        hypsometry.replace_active_set(
            rows, source=HypsoParamSource.COMPUTED, min_n=5,
            survey_ids=[hypso_samples['survey'].id],
            use_for_height_plots=True,
        )
        hypsometry.replace_active_set(
            rows, source=HypsoParamSource.IMPORTED, min_n=None, survey_ids=[],
        )

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        param_rows = [r for r in data[ROWS]
                      if r[3] == S.TABLE_HYPSO_PARAM
                      and r[4] == S.AUDIT_INSERT]
        assert any(f'{S.COL_A}:' in (r[6] or '') and f'{S.COL_B}:' in (r[6] or '')
                   for r in param_rows)

        set_rows = [r for r in data[ROWS] if r[3] == S.TABLE_HYPSO_PARAM_SET]
        assert any(S.COL_USE_FOR_HEIGHT_PLOTS in (r[6] or '') for r in set_rows)
        assert any(r[4] == S.AUDIT_UPDATE
                   and S.COL_SUPERSEDED_AT in (r[6] or '')
                   for r in set_rows)

    def test_prelievi_csv_import_harvests_appear_in_audit(
        self, products, parcels, crews, species, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        csv_harvests.apply([{
            'date': date(2026, 1, 2),
            'product': products[0],
            'parcel': parcels[0],
            'region': None,
            'crew': crews[0],
            'record1': 77,
            'record2': None,
            'mass_q': Decimal('12.50'),
            'volume_m3': Decimal('2.500'),
            'damaged': False,
            'unhealthy': False,
            'psr': False,
            'note': 'import audit',
            'species_pcts': [(species[0], 100)],
            'tractor_pcts': [],
        }])

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        harvest_rows = [r for r in data[ROWS]
                        if r[3] == S.TABLE_HARVEST
                        and r[4] == S.AUDIT_INSERT]
        assert any('import audit' in (r[6] or '') for r in harvest_rows)

    def test_grid_csv_import_sample_areas_appear_in_audit(
        self, parcels, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        grid = SampleGrid.objects.create(name='Grid audit')
        csv_grid.apply(grid, [{
            'parcel': parcels[0],
            'number': '42',
            'lat': 38.12345,
            'lon': 16.12345,
            'altitude': 850,
            'r_m': 12,
            'note': '',
        }])

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        area_rows = [r for r in data[ROWS]
                     if r[3] == S.TABLE_SAMPLE_AREA
                     and r[4] == S.AUDIT_INSERT]
        assert any(f'{S.COL_NUMBER}: 42' in (r[6] or '') for r in area_rows)

    def test_materialized_plan_item_volume_updates_do_not_appear_in_audit(
        self, products, parcels, crews, settings, tmp_path,
    ):
        settings.DIGEST_DIR = tmp_path
        plan = HarvestPlan.objects.create(
            name='Piano volumi audit', year_start=2026, year_end=2026,
        )
        item = HarvestPlanItem.objects.create(
            harvest_plan=plan, parcel=parcels[0], year_planned=2026,
        )
        Harvest.objects.create(
            date='2026-01-03', product=products[0], parcel=parcels[0],
            crew=crews[0], harvest_plan_item=item, mass_q=Decimal('10.00'),
            volume_m3=Decimal('1.250'),
        )

        with transaction.atomic():
            _rematerialize_volume_actual(item.id)

        generate_audit()
        with gzip.open(tmp_path / 'audit.json.gz', 'rt') as f:
            data = json.load(f)

        item_rows = [r for r in data[ROWS]
                     if r[3] == S.TABLE_HARVEST_PLAN_ITEM
                     and r[4] == S.AUDIT_UPDATE]
        assert not item_rows


# ---------------------------------------------------------------------------
# generate_all
# ---------------------------------------------------------------------------

class TestGenerateAll:
    def test_generates_all_digests(self, db, parcels, crews, species, tractors, products,
                                   tmp_path, settings):
        # Redirect to tmp_path so the test doesn't clobber dev digests.
        settings.DIGEST_DIR = tmp_path
        generate_all()
        for name in ('prelievi', 'parcels', 'audit'):
            path = settings.DIGEST_DIR / f'{name}.json.gz'
            assert path.exists(), f'{name}.json.gz not generated'
