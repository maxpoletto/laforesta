import assert from 'node:assert/strict';
import {loadTerrainCatalog} from './terrain-catalog.js';

const bodies = new Map();
let version = 1;
const calls = [];
globalThis.fetch = async (url, options) => {
  calls.push({url, headers: options.headers});
  const tag = `"catalog-${version}"`;
  const unchanged = options.headers['If-None-Match'] === tag;
  const data = bodies.get(version) || {layers: [{key: '1m', id: 'stable'}], print: {id: version}};
  return {ok: true, status: unchanged ? 304 : 200, headers: {get: key => key === 'ETag' ? tag : null},
    json: async () => data};
};
const first = await loadTerrainCatalog(91);
assert.equal(await loadTerrainCatalog(91), first);
assert.equal(calls[1].headers['If-None-Match'], '"catalog-1"');
version++;
const next = await loadTerrainCatalog(91);
assert.notEqual(next.print.id, first.print.id);
assert.deepEqual(next.layers, first.layers);
assert.equal(calls.length, 3, 'Catalog changes never fetch tiles or print context implicitly');
console.log('Terrain catalogs: shared conditional cache and independent identities passed');
