// Inspect real Leaflet geometry without depending on SVG path elements.
async function observeMaps(context) {
  for (const [pattern, suffix] of [
    ['**/static/base/js/map-common.js', `
      const createForTest = MapCommon.create;
      MapCommon.create = (...args) => {
        const wrapper = createForTest(...args);
        (window.testMaps ||= []).push(wrapper.getLeafletMap());
        return wrapper;
      };`],
    ['**/static/impostazioni/js/cartography-map.js', `
      const renderForTest = CartographyMap.prototype.render;
      CartographyMap.prototype.render = function(...args) {
        window.testEditor = this;
        return renderForTest.apply(this, args);
      };`],
    ['**/static/impostazioni/js/cartography.js', `
      const openForTest = CartographyEditor.prototype.open;
      CartographyEditor.prototype.open = function(...args) {
        window.testController = this;
        return openForTest.apply(this, args);
      };`],
  ]) {
    await context.route(pattern, async route => {
      const response = await route.fetch();
      await route.fulfill({response, body: await response.text() + suffix});
    });
  }
}

const roadCount = page => page.evaluate(() => (window.testMaps || [])
  .filter(map => map.getContainer().isConnected)
  .flatMap(map => Object.values(map._layers))
  .filter(layer => layer.feature?.properties.road_type_id).length);

async function clickPath(page, {part, fraction = .5, offset = 0} = {}) {
  const position = await page.evaluate(({part, fraction, offset}) => {
    const map = part == null ? window.testMaps.findLast(map => map.getContainer().isConnected)
      : window.testEditor.map;
    const layer = part == null ? Object.values(map._layers).find(layer => layer.feature?.properties.road_type_id)
      : window.testEditor.preview.getLayers().filter(layer => layer.options.className === 'cartography-draft-part')[part];
    if (!(layer._renderer instanceof L.Canvas)) throw new Error('Geographic paths must use Canvas');
    const points = layer._point ? [layer._point] : layer._parts.flat();
    const lengths = points.slice(1).map((p, i) => p.distanceTo(points[i]));
    let remaining = lengths.reduce((a, b) => a + b, 0) * fraction, point = points[0];
    for (let i = 0; i < lengths.length; i++) {
      if (remaining <= lengths[i]) {
        point = points[i].add(points[i + 1].subtract(points[i]).multiplyBy(remaining / lengths[i]));
        break;
      }
      remaining -= lengths[i];
    }
    const p = map.layerPointToContainerPoint(point), box = map.getContainer().getBoundingClientRect();
    return {x: box.left + p.x, y: box.top + p.y + offset};
  }, {part, fraction, offset});
  await page.mouse.move(position.x, position.y);
  await page.mouse.click(position.x, position.y);
}

module.exports = {observeMaps, roadCount, clickPath};
