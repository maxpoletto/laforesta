import json
from decimal import Decimal

import pytest
from django.test import Client

from apps.base import hypsometry
from apps.base.models import HypsoParam, HypsoParamSet, VolumeEquation, Species
from config import strings as S

pytestmark = pytest.mark.django_db


@pytest.fixture
def client(writer_user):
    client = Client()
    client.force_login(writer_user)
    return client


def post(client, body):
    return client.post('/api/impostazioni/species/save/', json.dumps(body), content_type='application/json')


def form_state(client, species):
    response = client.get(f'/api/impostazioni/species/form/{species.pk}/')
    import re
    from html import unescape
    html = response.json()['html']
    match = re.search(r'name="equation_state" value="([^"]+)"', html)
    assert match, 'Unified form must carry equation concurrency state'
    return unescape(match.group(1))


def body(client, species, **changes):
    return dict(row_id=species.pk, version=species.version,
                common_name=species.common_name, latin_name=species.latin_name,
                density=str(species.density), pressler_default='2',
                botanical_type=species.botanical_type, active=True,
                equation_state=form_state(client, species), **changes)


def test_combined_edit_persists_species_and_equations_together(client, species, regions):
    fir = species[0]
    payload = body(client, fir,
        height_equations=[dict(region_id=regions[0].pk, enabled=True, a='7', b='-4', n='', r2='')],
        volume_equation=dict(mode='own', b0='1000', b1='0', b2='', source='Example source'))
    payload['common_name'] = 'Abete bianco'
    response = post(client, payload)
    assert response.status_code == 200, response.content
    fir.refresh_from_db()
    assert fir.common_name == 'Abete bianco' and fir.version == 2
    assert fir.volume_equation.b0 == 1000
    assert fir.volume_equation.source == 'Example source'
    p = HypsoParam.objects.get(param_set__superseded_at__isnull=True, species=fir)
    assert p.region_id == regions[0].pk and p.a == 7 and p.source == 'manual'
    assert p.n is None and p.r2 is None


def test_form_exposes_all_equations_and_per_region_coverage(client, species, regions):
    response = client.get(f'/api/impostazioni/species/form/{species[0].pk}/')
    html = response.json()['html']
    assert 'volume_b0' in html and 'volume_source' in html
    for region in regions:
        assert f'data-region-id="{region.pk}"' in html
    data = client.get('/api/impostazioni/species/data/').json()
    assert 'Eq. altezza' in data['columns'] and 'Eq. volume' in data['columns']


@pytest.mark.parametrize('bad', [
    dict(mode='own', b0='NaN', b1='0'),
    dict(mode='own', b0='1', b1='bad'),
    dict(mode='proxy', proxy_species_id=999999),
])
def test_invalid_equation_leaves_metadata_and_history_unchanged(client, species, bad):
    fir = species[0]
    payload = body(client, fir, volume_equation=bad)
    payload['common_name'] = 'Must not persist'
    before = (fir.history.count(), VolumeEquation.history.count(), HypsoParamSet.objects.count())
    response = post(client, payload)
    assert response.status_code == 400
    fir.refresh_from_db()
    assert fir.common_name == 'Abete' and fir.version == 1
    assert before == (fir.history.count(), VolumeEquation.history.count(), HypsoParamSet.objects.count())


def test_stale_equation_snapshot_cannot_overwrite_newer_changes(client, species):
    fir = species[0]
    payload = body(client, fir, volume_equation=dict(mode='none'))
    equation = fir.volume_equation
    equation.b0 = Decimal('12')
    equation.version += 1
    equation.save()
    response = post(client, payload)
    assert response.status_code == 400 and response.json()['status'] == 'conflict'
    equation.refresh_from_db()
    assert equation.b0 == 12


def test_cannot_remove_an_equation_needed_by_a_proxy(client, species):
    response = post(client, body(client, species[0], volume_equation=dict(mode='none')))
    assert response.status_code == 400
    assert VolumeEquation.objects.filter(species=species[0]).exists()


def test_height_removal_is_scoped_and_other_rows_retain_provenance(client, species, regions):
    old = hypsometry.replace_active_set([
        hypsometry.ParamRow(regions[0], species[0], 7, -4, .6, 20),
        hypsometry.ParamRow(regions[1], species[1], 8, -5, .7, 30),
    ], source='imported', min_n=None, survey_ids=[])
    response = post(client, body(client, species[0],
        height_equations=[dict(region_id=regions[0].pk, enabled=False)]))
    assert response.status_code == 200, response.content
    current = HypsoParam.objects.get(param_set__superseded_at__isnull=True)
    assert current.species_id == species[1].pk and current.origin_set_id == old.pk
    assert current.source == 'imported' and current.n == 30
    assert HypsoParam.objects.filter(param_set=old).count() == 2


def test_reader_cannot_edit_equations(reader_user, species):
    client = Client()
    client.force_login(reader_user)
    assert client.get(f'/api/impostazioni/species/form/{species[0].pk}/').status_code == 403


def test_species_section_owns_the_equation_tools(client):
    html = client.get('/impostazioni').content.decode()
    assert 'data-settings-section="hypso"' not in html
    assert 'data-action="import-height"' in html
    assert 'data-action="import-volume"' in html
    assert 'data-action="export-volume"' in html
    assert 'data-role="equation-compute"' in html


def test_form_snapshot_precedes_loading_its_equation_values(species, regions, monkeypatch):
    from apps.impostazioni import species_equations as editor
    hypsometry.merge_active_set([
        hypsometry.ParamRow(regions[0], species[0], 7, -4, None, None),
    ], source='manual')
    original = editor.equation_state
    changed = False
    def concurrent_change():
        nonlocal changed
        if not changed:
            changed = True
            hypsometry.merge_active_set([
                hypsometry.ParamRow(regions[0], species[0], 8, -4, None, None),
            ], source='manual')
        return original()
    monkeypatch.setattr(editor, 'equation_state', concurrent_change)
    context = editor.editor_context(species[0])
    row = next(row for row in context['height_regions'] if row['region'].pk == regions[0].pk)
    assert row['equation'].a == 8, 'A fresh token must not accompany old displayed coefficients'


def computed_set(samples):
    return hypsometry.merge_active_set(
        hypsometry.compute_params([samples['survey'].pk], min_n=5), source='computed',
        set_options={'min_n': 5, 'survey_ids': [samples['survey'].pk]},
    )


def plot_payload(client, species):
    import re
    html = client.get(f'/api/impostazioni/species/form/{species.pk}/').json()['html']
    match = re.search(r'<script id="species-height-plots" type="application/json">(.*?)</script>', html, re.S)
    return html, json.loads(match.group(1)) if match else None


def test_computed_height_plot_matches_regression_inputs(client, hypso_samples):
    from apps.base.models import TreeSample
    computed_set(hypso_samples)
    html, data = plot_payload(client, hypso_samples['species'])
    assert data['speciesId'] == hypso_samples['species'].pk
    assert data['species'] == hypso_samples['species'].common_name
    points = data['regions'][str(hypso_samples['region'].pk)]
    expected = list(TreeSample.objects.filter(
        sample__survey=hypso_samples['survey'], tree__species=hypso_samples['species'],
        tree__coppice=False, h_measured=True,
    ).order_by('d_cm').values_list('d_cm', 'h_m'))
    assert sorted(points) == [[d, float(h)] for d, h in expected]
    assert len(points) == hypso_samples['n_abete']
    assert html.index('data-field="r2"') < html.index('data-role="height-plot"') < html.index('Fonte:')
    assert 'height-plot-info' not in html
    assert 'aria-describedby="species-height-info-' not in html


def test_height_plot_uses_each_equations_original_surveys(client, hypso_samples, species, regions):
    original = computed_set(hypso_samples)
    hypsometry.merge_active_set([
        hypsometry.ParamRow(regions[1], species[1], 8, -5, None, None),
    ], source='manual', set_options={'survey_ids': []})
    _, data = plot_payload(client, hypso_samples['species'])
    assert len(data['regions'][str(hypso_samples['region'].pk)]) == hypso_samples['n_abete']
    equation = HypsoParam.objects.get(param_set__superseded_at__isnull=True, species=hypso_samples['species'])
    assert equation.origin_set_id == original.pk


@pytest.mark.parametrize('change', ['height', 'delete', 'estimated', 'coppice'])
def test_height_plot_explains_changed_source_data(client, hypso_samples, change):
    from apps.base.models import TreeSample
    computed_set(hypso_samples)
    sample = TreeSample.objects.filter(tree__species=hypso_samples['species'], tree__coppice=False).first()
    if change == 'height':
        sample.h_m += 1
        sample.save()
    elif change == 'delete':
        sample.delete()
    elif change == 'estimated':
        sample.h_measured = False
        sample.save()
    else:
        sample.tree.coppice = True
        sample.tree.save()
    html, data = plot_payload(client, hypso_samples['species'])
    assert data is None
    assert 'data-role="height-plot"' not in html
    assert S.EQUATION_PLOT_UNAVAILABLE in html


@pytest.mark.parametrize('source', ['manual', 'imported'])
def test_height_plots_are_only_for_computed_equations(client, hypso_samples, source):
    hypsometry.merge_active_set(hypsometry.compute_params([hypso_samples['survey'].pk], 5),
        source=source, set_options={'survey_ids': [hypso_samples['survey'].pk]})
    html, data = plot_payload(client, hypso_samples['species'])
    assert data is None
    assert S.EQUATION_PLOT_UNAVAILABLE not in html


def test_height_plot_json_is_canonical_and_escapes_names(client, hypso_samples):
    computed_set(hypso_samples)
    species = hypso_samples['species']
    species.common_name = '</script><script>alert(1)</script>'
    species.save()
    html, data = plot_payload(client, species)
    assert data['species'] == species.common_name
    assert data['species'] in data['allSpeciesNames']
    assert '</script><script>alert(1)</script>' not in html
    assert isinstance(data['regions'][str(hypso_samples['region'].pk)][0][1], float)


def test_height_plot_ids_and_integer_inputs_are_not_localized(client, hypso_samples, settings):
    from apps.base.models import Region, TreeSample
    settings.USE_THOUSAND_SEPARATOR = True
    region = Region.objects.create(pk=1001, name='Nord')
    parcel = TreeSample.objects.filter(sample__survey=hypso_samples['survey']).first().parcel
    parcel.region = region
    parcel.save()
    computed_set(hypso_samples)
    html, data = plot_payload(client, hypso_samples['species'])
    assert 'data-region-id="1001"' in html
    assert len(data['regions']['1001']) == hypso_samples['n_abete']
    equation = HypsoParam.objects.get(species=hypso_samples['species'])
    equation.n = 1200
    equation.save()
    html, _ = plot_payload(client, hypso_samples['species'])
    assert 'data-field="n" value="1200"' in html


def test_manual_height_edit_does_not_display_retained_chart_surveys(client, hypso_samples):
    import re
    from html import unescape

    surveys = [hypso_samples['survey'].pk]
    hypsometry.merge_active_set(hypsometry.compute_params(surveys, min_n=2), source='computed',
        set_options={'survey_ids': surveys, 'use_for_height_plots': True})
    species = hypso_samples['species']
    equation = HypsoParam.objects.get(species=species, param_set__superseded_at__isnull=True)
    response = post(client, body(client, species, height_equations=[dict(
        region_id=equation.region_id, enabled=True, a=str(equation.a + 1), b=str(equation.b),
        n=equation.n, r2=str(equation.r2),
    )]))
    assert response.status_code == 200, response.content
    equation = HypsoParam.objects.get(species=species, param_set__superseded_at__isnull=True)
    assert equation.source == 'manual'
    assert list(equation.origin_set.surveys.values_list('pk', flat=True)) == surveys
    assert equation.origin_set.use_for_height_plots is True
    html, data = plot_payload(client, species)
    assert data is None
    source = unescape(re.search(r'<p class="text-muted">Fonte:(.*?)</p>', html, re.S).group(1))
    assert equation.get_source_display() in source
    assert re.search(r'\d{4}-\d{2}-\d{2}', source)
    assert hypso_samples['survey'].name not in source


@pytest.mark.parametrize('source', ['computed', 'imported'])
def test_height_source_only_lists_surveys_for_calculated_equations(client, hypso_samples, source):
    import re
    from apps.base.models import Survey
    sources = [hypso_samples['survey'], Survey.objects.create(name='Second survey'),
               Survey.objects.create(name='Third survey')]
    surveys = [survey.pk for survey in sources]
    hypsometry.merge_active_set(hypsometry.compute_params(surveys, min_n=2), source='computed',
        set_options={'survey_ids': surveys})
    if source == 'imported':
        hypsometry.merge_active_set([
            row for row in hypsometry.compute_params(surveys, 2)
            if row.species.pk == hypso_samples['species'].pk
        ], source=source)
    html, _ = plot_payload(client, hypso_samples['species'])
    source_text = re.search(r'<p class="text-muted">Fonte:(.*?)</p>', html, re.S).group(1)
    for survey in sources:
        assert (survey.name in source_text) is (source == 'computed')
    if source == 'computed':
        assert source_text.endswith(' · ' + ', '.join(survey.name for survey in sources))
        assert source_text.count(' · ') == 2
