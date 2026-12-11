import assert from 'node:assert/strict';
import { volumeFromCoefficientsM3 } from './volume.js';
import { heightEquationFor, wireHeightAutofill } from './equations.js';

assert.equal(volumeFromCoefficientsM3(30, 20, [.81151, .038965]), .70218151);
assert.equal(volumeFromCoefficientsM3(1, 1, [-2, .036524, .74466]), 0);
assert.equal(volumeFromCoefficientsM3(30, 20, null), null);
assert.equal(volumeFromCoefficientsM3(30, 20, [1000, 0]), 1);
assert.equal(volumeFromCoefficientsM3(0, 20, [1000, 0]), null);
const digest = {
  columns: ['row_id', 'Compresa', 'Specie', 'funzione', 'a', 'b', 'n', 'r²', 'region_id', 'species_id'],
  rows: [[1, 'Old region label', 'Abete', 'ln', 7, -4, 20, .6, 2, 17]],
};
assert.deepEqual(heightEquationFor(digest, 2, 17), { a: 7, b: -4, func: 'ln' });
assert.equal(heightEquationFor(digest, 2, 18), null);
assert.equal(heightEquationFor(digest, 3, 17), null);
class Field {
  constructor(value) { this.value = value; this.listeners = {}; }
  addEventListener(kind, fn) { (this.listeners[kind] ??= []).push(fn); }
  dispatchEvent(event) { for (const fn of this.listeners[event.type] || []) fn(); }
}
const fields = { diameter: new Field('30'), height: new Field(''), species: new Field('17'),
  measured: new Field('0'), notice: { hidden: true, textContent: '' } };
wireHeightAutofill(fields, digest, 2);
assert.ok(fields.height.value);
fields.species.value = '18';
fields.species.dispatchEvent(new Event('change'));
assert.equal(fields.height.value, '');
assert.equal(fields.measured.value, '0');
assert.equal(fields.notice.hidden, false);
fields.height.value = '23';
fields.height.dispatchEvent(new Event('input'));
fields.diameter.value = '40';
fields.diameter.dispatchEvent(new Event('input'));
assert.equal(fields.height.value, '23'); // Preserve a measured height while editing D.

// Opening a saved tree is not a request to recalculate its captured height.
const current = {...digest, rows: [[1, 'Serra', 'Abete', 'ln', 0, 31.94, 20, .6, 2, 17]]};
for (const initial of ['32,00', '32.00']) {
  for (const measured of ['0', '1']) {
    const saved = {diameter: new Field('30'), height: new Field(initial), species: new Field('17'),
      measured: new Field(measured), notice: {hidden: true, textContent: ''}};
    let inputs = 0;
    saved.height.addEventListener('input', () => inputs++);
    wireHeightAutofill(saved, current, 2);
    assert.equal(saved.height.value, initial, 'Opening preserves measured and estimated heights');
    assert.equal(saved.measured.value, measured);
    assert.equal(inputs, 0, 'Initialization does not trigger a new volume preview from a different height');
    assert.equal(saved.notice.hidden, true);
    saved.diameter.value = '40';
    saved.diameter.dispatchEvent(new Event('input'));
    assert.equal(saved.height.value, measured === '1' ? initial : '31,94',
      'Diameter changes recalculate only an unmeasured height');
  }
}
const historical = {diameter: new Field('30'), height: new Field('32,00'), species: new Field('18'),
  measured: new Field('0'), notice: {hidden: true, textContent: ''}};
wireHeightAutofill(historical, current, 2);
assert.equal(historical.height.value, '32,00', 'Missing current equations do not erase a captured height on opening');
assert.equal(historical.notice.hidden, true, 'An existing height needs no missing-height hint');
historical.diameter.value = '40';
historical.diameter.dispatchEvent(new Event('input'));
assert.equal(historical.height.value, '');
assert.equal(historical.notice.hidden, false, 'Changing D requires a new estimate or a manual height');
console.log('Equation previews: stable identity, custom coefficients and unavailable values passed');
