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
        const layers=Object.values(map._layers).filter(layer=>layer instanceof L.CircleMarker && layer.options.interactive !== false);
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
      assert.ok(state.inset,`Listed points have margin on every side: ${JSON.stringify({state,errors})}`);
    }
    async function filter(text, count) {
      await table.locator('.table-search').fill(text);
      if (/\/(?:campionamenti|rilevamenti)\/?$/.test(new URL(page.url()).pathname)) {
        await page.waitForFunction(text=>(new URLSearchParams(location.search).get('tf') || '')===text,text);
      }
      await page.waitForFunction(count=>document.querySelectorAll('.tree-measurement-table .sortable-table-row').length===count,count);
    }
    async function clickPoint(selector, coordinate) {
      await page.evaluate(({selector,coordinate}) => {
        const map=window.testMaps.find(map=>map.getContainer()===document.querySelector(selector));
        const marker=Object.values(map._layers).find(layer=>layer instanceof L.CircleMarker
          && layer.options.interactive !== false && layer.getLatLng().equals(L.latLng(coordinate)));
        marker.fire('click');
      },{selector,coordinate});
    }
    const halos = selector => page.evaluate(selector => {
      const map=window.testMaps.find(map=>map.getContainer()===document.querySelector(selector));
      return Object.values(map._layers).filter(layer=>layer instanceof L.CircleMarker && layer.options.interactive === false)
        .map(marker=>({color:marker.options.color,lat:marker.getLatLng().lat}));
    },selector);
    for (const [path,numberLabel] of [
      [`/piano-di-taglio?p=${process.env.TEST_PLAN}&i=${process.env.TEST_ITEM}`,'numero'],
      [`/campionamenti?s=${process.env.TEST_FREE}`,'albero'],
    ]) {
      await page.goto(url+path);
      await rows.first().waitFor();
      assert.equal(await rows.count(),20,'Both tree tables show twenty rows per page');
      const all=await mapState('.tree-detail-map',coordinates);
      checkFrame(all,24);
      assert.equal(await table.locator('.table-delete-checkbox').count(),20);
      assert.equal(await table.locator('.action-edit,.action-delete').count(),0);
      await rows.first().locator('.table-delete-checkbox').check();
      await clickPoint('.tree-detail-map',coordinates[22]);
      assert.equal(await table.locator('.table-selection-count').innerText(),'2 selezionati');
      assert.equal((await halos('.tree-detail-map')).length,2);
      assert.deepEqual((await mapState('.tree-detail-map',coordinates)).center,all.center,
        'Selection leaves the viewport and filter unchanged');
      assert.equal(await table.locator('.table-search').inputValue(),'');
      assert.equal(await page.locator('#modal-container form').count(),0,'Map clicks select without opening forms');
      await table.getByRole('button',{name:'Raggruppa',exact:true}).click();
      assert.equal(await rows.locator('.table-delete-checkbox:checked').count(),2,
        'Selected-first ordering collects records from different pages');
      const orange=await page.evaluate(()=>getComputedStyle(document.documentElement).getPropertyValue('--map-tree-selection').trim());
      assert.ok((await halos('.tree-detail-map')).every(halo=>halo.color===orange));
      await table.getByRole('button',{name:'Annulla',exact:true}).click();
      assert.equal((await halos('.tree-detail-map')).length,0);
      await table.locator('.sortable-table-pagination button').last().click();
      assert.equal(await rows.count(),5);
      assert.deepEqual((await mapState('.tree-detail-map',coordinates)).center,all.center,
        'Pagination does not narrow the map to the current page');
      if (numberLabel === 'albero') {
        await table.locator('.table-select-all-checkbox').check();
        await table.locator('.table-selection-edit').click();
        const form=page.locator('.tree-bulk-edit');
        assert.equal(await form.locator('[data-role="measured-height-count"]').innerText(),
          '(1 altezza misurata esclusa)');
        await form.getByRole('checkbox',{name:'Ricalcola altezze'}).check();
        await form.getByRole('button',{name:'Salva',exact:true}).click();
        await form.waitFor({state:'hidden'});
        const data=await (await page.request.get(`${url}/api/campionamenti/trees/${process.env.TEST_FREE}/`)).json();
        const number=data.columns.indexOf('N. albero'), height=data.columns.indexOf('h (m)');
        assert.equal(data.rows.find(row=>row[number]===1)[height],20,'Measured sample height stays unchanged');
        assert.ok(data.rows.filter(row=>row[number]!==1).every(row=>row[height]===25),
          'Survey bulk recalculation updates selected trees across every page');
      }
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
    await rows.first().locator('.table-delete-checkbox').check();
    await rows.nth(13).locator('.table-delete-checkbox').check();
    assert.equal((await halos('.rilevamenti-map')).length,2,'Selected trees highlight both represented plots');
    await rows.first().locator('.table-delete-checkbox').uncheck();
    assert.equal((await halos('.rilevamenti-map')).length,1,'The last unchecked tree removes its plot halo');
    await clickPoint('.rilevamenti-map',[38.21,16.21]);
    await page.waitForFunction(()=>document.querySelectorAll('.tree-measurement-table .sortable-table-row').length===12);
    assert.equal((await halos('.rilevamenti-map')).length,0,'A plot filter clears every checked tree');
    assert.ok((await table.locator('.table-search').inputValue()).includes('area:2'));
    const filterColor=await page.evaluate(()=>{
      const map=window.testMaps.find(map=>map.getContainer()===document.querySelector('.rilevamenti-map'));
      return Object.values(map._layers).find(layer=>layer instanceof L.CircleMarker && layer.options.weight===3)?.options.color;
    });
    assert.equal(filterColor,'#1261a0','The active plot filter is blue rather than selection orange');
    await rows.first().locator('.table-delete-checkbox').check();
    await table.getByRole('button',{name:'+ Nuovo albero',exact:true}).click();
    const addForm=page.locator('#campionamenti-tree-form');
    await addForm.locator('#tf-d-cm').fill('30');
    await addForm.locator('#tf-h-m').fill('25');
    await addForm.getByRole('button',{name:'Salva',exact:true}).click();
    await addForm.waitFor({state:'hidden'});
    assert.equal(await rows.locator('.table-delete-checkbox:checked').count(),1,
      'An added measurement leaves unchanged selected records checked');
    assert.equal((await halos('.rilevamenti-map')).length,1,
      'Rebuilding the plot map after a sample update restores the selected-tree halo');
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
