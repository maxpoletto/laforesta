import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const {IpsoPalette} = require('./palette.js');
const {speciesColorMap, chartSeriesColor} = require('../../../../base/static/base/js/palette-core.js');

const reference = {species_names:['Abete', 'Castagno', 'Faggio', 'Specie ritirata'],
  species:[{id:1, common:'Abete'}, {id:2, common:'Faggio'}]};
const local = [{species_id:2, specie:'Vecchio nome', gruppo:'B'},
  {species_id:1, specie:'Abete', gruppo:''}];
const history = [{species_id:2, species:'Faggio', group:'B'},
  {species_id:1, species:'Abete', group:''}];
const expected = speciesColorMap(['Abete', 'Faggio'], reference.species_names);
for (const trees of [local, history]) {
  const species = IpsoPalette.markColorer(trees, reference, 'species');
  assert.equal(species(trees[0]), expected.get('Faggio'), 'species match the full Bosco palette');
  assert.equal(species(trees[1]), expected.get('Abete'));
  const groups = IpsoPalette.markColorer(trees, reference, 'group');
  assert.equal(groups(trees[0]), chartSeriesColor(2));
  assert.equal(groups(trees[1]), IpsoPalette.unassignedColor());
}
assert.equal(IpsoPalette.groupColor('A'), chartSeriesColor(0));
assert.equal(IpsoPalette.groupColor('B'), chartSeriesColor(2));
assert.equal(IpsoPalette.groupColor('C'), chartSeriesColor(4));
assert.equal(new Set('ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').map(IpsoPalette.groupColor)).size, 26);
assert.equal(IpsoPalette.markColorer([local[0]], reference, 'group')(local[0]),
  IpsoPalette.groupColor('B'), 'group colors do not shift when A is absent');
assert.equal(IpsoPalette.markColorer([{specie:'Faggio'}], {}, 'species')({specie:'Faggio'}),
  chartSeriesColor(0), 'older offline references can still color known records');
assert.equal(IpsoPalette.markColorer([{specie:'Faggio'}], {species:reference.species}, 'species')({specie:'Faggio'}),
  chartSeriesColor(1), 'legacy references use their whole available species catalog');
for (const group of ['', null, undefined, 'AA']) {
  assert.equal(IpsoPalette.groupColor(group), IpsoPalette.unassignedColor());
}
console.log('Ipso palettes: Bosco species parity, fixed groups, unassigned and legacy references passed.');
