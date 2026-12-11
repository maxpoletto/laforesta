import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-mark-groups-'));
process.on('exit', () => fs.rmSync(root, {recursive: true, force: true}));
fs.mkdirSync(path.join(root, 'piano_di_taglio/js'), {recursive: true});
fs.copyFileSync(path.join(here, 'mark-groups.js'), path.join(root, 'piano_di_taglio/js/mark-groups.js'));
fs.cpSync(path.resolve(here, '../../../../base/static/base/js'), path.join(root, 'base/js'), {recursive: true});
const {summarizeMarkGroups} = await import(pathToFileURL(path.join(root, 'piano_di_taglio/js/mark-groups.js')));
const S = await import(pathToFileURL(path.join(root, 'base/js/strings.js')));

const columns = [S.COL_GROUP, S.COL_V_M3];
assert.deepEqual(summarizeMarkGroups([], columns), []);
assert.deepEqual(summarizeMarkGroups([['A', 1], ['A', 2]], columns), [
  {group: 'A', count: 2, volume: 3},
]);
assert.deepEqual(summarizeMarkGroups([['B', null], ['', 0], ['A', 1.25],
  [null, 2], ['A', .5], ['B', null]], columns), [
  {group: 'A', count: 2, volume: 1.75},
  {group: 'B', count: 2, volume: null},
  {group: '', count: 2, volume: 2},
]);
assert.deepEqual(summarizeMarkGroups([[2], [3]], [S.COL_V_M3]), [
  {group: '', count: 2, volume: 5},
], 'Missing group metadata is a single unassigned category');
assert.deepEqual(summarizeMarkGroups([['A']], [S.COL_GROUP]), [
  {group: 'A', count: 1, volume: null},
]);
const rows = Array.from({length: 60}, (_, i) => [i % 2 ? 'A' : '', 1]);
const before = structuredClone(rows);
assert.deepEqual(summarizeMarkGroups(rows, columns), [
  {group: 'A', count: 30, volume: 30}, {group: '', count: 30, volume: 30},
], 'All rows contribute, independently of tree-table pagination');
assert.deepEqual(rows, before, 'Aggregation leaves source rows unchanged');
assert.equal(summarizeMarkGroups([['A', 1], ['', null]], columns).length, 2,
  'Unassigned plus one named group counts as two categories');
assert.equal(summarizeMarkGroups([['A', 1], ['B', null]], columns).length, 2);
console.log('Mark groups: categories, missing volumes, zero, totals and source rows passed');
