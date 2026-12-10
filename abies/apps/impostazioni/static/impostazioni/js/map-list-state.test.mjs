import assert from 'node:assert/strict';
import {MapListState} from './map-list-state.js';

const state = new MapListState();
const rows = Array.from({length: 50}, (_, i) => ({id: i + 1, name: `Traccia ${i + 1}`}));
state.reconcile(rows);
state.filter = 'TRACCIA 49';
assert.deepEqual(rows.filter(row => state.matches(row.name)).map(row => row.id), [49]);
assert.equal(state.reveal('Traccia 49'), false);
assert.equal(state.reveal('Traccia 3'), true);
assert.equal(state.filter, '');
state.filter = 'no matches';
assert.equal(rows.some(row => state.matches(row.name)), false);
state.filter = 'TrAcCiA';
assert.equal(rows.every(row => state.matches(row.name)), true);
state.scrollTop = 123;
state.reconcile([{id: 1, name: 'Renamed'}]);
assert.equal(state.scrollTop, 123);
console.log('Map lists: name filtering, selection reveal and refresh state passed');
