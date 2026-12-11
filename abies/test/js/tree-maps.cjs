const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport:{width:Number(process.env.TEST_WIDTH),height:900}});
    await context.addCookies([{name:'sessionid',value:process.env.TEST_SESSION,url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(10000);
    const coordinates = JSON.parse(process.env.TEST_COORDINATES);
    const table = page.locator('.tree-measurement-table');
    const rows = table.locator('.sortable-table-row');
    async function mapState(selector, expected) {
      await page.waitForFunction(selector => {
        const root=document.querySelector(selector), map=window.testMaps?.find(map=>map.getContainer()===root);
        return map && map.getSize().x===root.clientWidth && map.getSize().y===root.clientHeight;
      },selector);
      return page.evaluate(({selector,expected}) => {
        const root=document.querySelector(selector), map=window.testMaps.find(map=>map.getContainer()===root);
        const layers=Object.values(map._layers).filter(layer=>layer instanceof L.CircleMarker);
        const bounds=L.latLngBounds(expected);
        return {count:layers.length, center:[map.getCenter().lat,map.getCenter().lng,map.getZoom()],
          zoom:map.getZoom(), expectedZoom:Math.min(20,map.getBoundsZoom(bounds,false,L.point(40,40))),
          frameHeight:(root.closest('[data-target=survey-map]') || root.closest('.tree-detail-map-host')).getBoundingClientRect().height,
          inset:expected.every(point=>{const p=map.latLngToContainerPoint(point),size=map.getSize();
            return p.x>=19 && p.y>=19 && p.x<=size.x-19 && p.y<=size.y-19;})};
      },{selector,expected});
    }
    function checkFrame(state, count) {
      assert.equal(state.count,count);
      assert.equal(state.frameHeight,840,'Marks and survey maps share the same height');
      assert.equal(state.zoom,state.expectedZoom,'The viewport frames the listed data, with a zoom cap for one point');
      assert.ok(state.inset,'Listed points have margin on every side');
    }
    async function filter(text, count) {
      await table.locator('.table-search').fill(text);
      await page.waitForFunction(count=>document.querySelectorAll('.tree-measurement-table .sortable-table-row').length===count,count);
    }
    for (const [path,numberLabel] of [
      [`/piano-di-taglio?p=${process.env.TEST_PLAN}&i=${process.env.TEST_ITEM}`,'numero'],
      [`/campionamenti?s=${process.env.TEST_FREE}`,'albero'],
    ]) {
      await page.goto(url+path);
      await rows.first().waitFor();
      assert.equal(await rows.count(),20,'Both tree tables show twenty rows per page');
      const all=await mapState('.tree-detail-map',coordinates);
      checkFrame(all,24);
      await table.locator('.sortable-table-pagination button').last().click();
      assert.equal(await rows.count(),5);
      assert.deepEqual((await mapState('.tree-detail-map',coordinates)).center,all.center,
        'Pagination does not narrow the map to the current page');
      await filter(`${numberLabel}:<2`,1);
      const single=await mapState('.tree-detail-map',[coordinates[0]]);
      checkFrame(single,1);
      await filter(`${numberLabel}:>24`,1);
      await page.waitForFunction(() => {
        const root=document.querySelector('.tree-detail-map');
        const map=window.testMaps.find(map=>map.getContainer()===root);
        return !Object.values(map._layers).some(layer=>layer instanceof L.CircleMarker);
      });
      const noGPS=await mapState('.tree-detail-map',[coordinates[0]]);
      assert.equal(noGPS.count,0);
      assert.deepEqual(noGPS.center,single.center,'Rows without GPS do not cause a viewport jump');
      await filter('no-such-tree',0);
      assert.deepEqual((await mapState('.tree-detail-map',[coordinates[0]])).center,single.center);
      await filter('',20);
      checkFrame(await mapState('.tree-detail-map',coordinates),24);
    }
    await page.goto(`${url}/campionamenti?s=${process.env.TEST_STRUCTURED}`);
    await rows.first().waitFor();
    assert.equal(await rows.count(),20);
    checkFrame(await mapState('.rilevamenti-map',[[38.2,16.2],[38.21,16.21]]),3);
    await filter('area:1',13);
    checkFrame(await mapState('.rilevamenti-map',[[38.2,16.2]]),3);
    await filter('area:3',0);
    assert.equal((await mapState('.rilevamenti-map',[[38.2,16.2]])).zoom,20,
      'An unvisited area remains available without an empty table resetting the viewport');
    await filter('',20);
    checkFrame(await mapState('.rilevamenti-map',[[38.2,16.2],[38.21,16.21]]),3);
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
