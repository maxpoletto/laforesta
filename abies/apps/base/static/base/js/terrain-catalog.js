/** Small shared catalogs revalidate independently of immutable terrain products. */
import * as cache from './cache.js';

export function loadTerrainCatalog(regionId) {
  const key = `terrain_catalog_${regionId}`;
  cache.register(key, `/api/bosco/terrain/${regionId}/layers/`);
  return cache.load(key);
}
