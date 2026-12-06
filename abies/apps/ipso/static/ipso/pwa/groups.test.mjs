import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const {summarizeMarkGroups} = createRequire(import.meta.url)('./groups.js');
const trees = [{group:'B'}, {gruppo:'A'}, {group:'B'}, {group:''}];
const summary = summarizeMarkGroups(trees, [{volume:1.2345},{volume:0},{volume:null},{volume:2}]);
assert.deepEqual(summary.groups.map(row=>[row.group,row.count,row.volume,row.missing]),
  [['A',1,0,0],['B',2,1.2345,1],['',1,2,0]]);
assert.equal(summary.total.count,4);
assert.ok(Math.abs(summary.total.volume-3.2345)<1e-12);
assert.equal(summary.total.missing,1);
assert.deepEqual(summarizeMarkGroups([],[]).groups,[]);
assert.equal(summarizeMarkGroups([{group:'A'}],[{volume:null}]).groups[0].missing,1);
console.log('Mark groups: counts, stored/estimated volumes, zero, missing and unassigned trees passed.');
