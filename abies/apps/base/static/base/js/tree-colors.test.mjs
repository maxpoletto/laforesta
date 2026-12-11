import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {Element, installDOM} from '../../../../../test/js-dom.mjs';
import {speciesColorMap} from './charts.js';
import {groupColor, speciesColorer, unassignedColor, withTreeColorColumns} from './tree-colors.js';
import * as S from './strings.js';

installDOM();
document.documentElement = {lang:'it'};
const {IpsoPalette} = createRequire(import.meta.url)('../../../../ipso/static/ipso/pwa/palette.js');
const universe = ['Retired species', 'Abete', 'Castagno', 'Faggio'];
const color = speciesColorer(universe);
const expected = speciesColorMap(universe);
for (const name of universe) assert.equal(color(name), expected.get(name));
assert.equal(color('Faggio'), IpsoPalette.markColorer([{species: 'Faggio'}], {species_names: universe}, 'species')({species: 'Faggio'}));
for (const group of [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ', '', null, undefined]) {
  assert.equal(groupColor(group), IpsoPalette.groupColor(group));
}
assert.equal(groupColor(''), unassignedColor());
assert.notEqual(groupColor('A'), groupColor('B'));
assert.equal(color(''), unassignedColor());
const columns = [S.COL_SPECIES, S.COL_GROUP];
const defs = withTreeColorColumns({[S.COL_SPECIES]: {width: '120px'}, [S.COL_GROUP]: {width: '80px'}}, columns, universe, {groups:true});
const row = ['Faggio', 'B'];
for (const [column, index, expectedColor] of [[S.COL_SPECIES, 0, color('Faggio')], [S.COL_GROUP, 1, groupColor('B')]]) {
  const cell = new Element();
  defs[column].renderCell(cell, row[index], row);
  assert.equal(cell.textContent, row[index]);
  assert.equal(cell.querySelector('.tree-color-dot').style['--tree-color'], expectedColor);
  assert.equal(cell.querySelector('.tree-color-dot').getAttribute('aria-hidden'), 'true');
}
assert.deepEqual(row, ['Faggio', 'B']);
const blank = new Element();
defs[S.COL_GROUP].renderCell(blank, '', ['Abete', '']);
assert.equal(blank.textContent, '-');
assert.equal(blank.querySelector('.tree-color-dot').style['--tree-color'], unassignedColor());
assert.equal(withTreeColorColumns({}, columns, universe)[S.COL_GROUP], undefined);
console.log('Tree colors: Ipso parity, full species universe, group fallback and decorative table cells passed');
