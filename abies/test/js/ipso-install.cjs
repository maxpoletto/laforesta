const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, secret = 'test-install-token';
    const createContext = async () => {
      const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 844},
        serviceWorkers: 'block'});
      await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
        ? route.continue() : route.abort());
      return context;
    };
    const tabContext = await createContext(), tab = await tabContext.newPage();
    const provisionedAt = Date.now() / 1000;
    await tab.goto(`${url}/ipso/#secret=${secret}`);
    await tab.locator('#screen-mode').waitFor();
    assert.equal(await tab.evaluate(() => localStorage.getItem('ipso.bearer_token')), secret);
    assert.equal(new URL(tab.url()).hash, '');
    const cookie = (await tabContext.cookies(url + '/ipso/')).find(row => row.name === 'ipso.install_secret');
    assert.ok(cookie, 'the existing provisioning link supplies an installation cookie');
    assert.equal(cookie.value, secret);
    assert.equal(cookie.path, '/ipso/');
    assert.equal(cookie.sameSite, 'Strict');
    assert.equal(cookie.httpOnly, false, 'the app reads the cookie to restore its bearer header');
    assert.ok(Math.abs(cookie.expires - provisionedAt - 365 * 86400) < 60);
    assert.equal((await tabContext.cookies(url + '/api/ipso/')).some(row => row.name === cookie.name), false,
      'the cookie is scoped away from the upload API');

    // Model iOS's documented installation behavior: cookies are copied once;
    // localStorage, IndexedDB and service-worker state are not copied.
    const installedContext = await createContext();
    await installedContext.addCookies([cookie]);
    await installedContext.addInitScript(() => {
      window.tokenBeforeBoot = localStorage.getItem('ipso.bearer_token');
    });
    const app = await installedContext.newPage(), errors = [], requests = [];
    app.on('pageerror', error => errors.push(error.message));
    app.on('request', request => {
      if (new URL(request.url()).pathname === '/ipso/reference.json') requests.push(request.headers());
    });
    await app.goto(url + '/ipso/index.html');
    await app.locator('#screen-mode').waitFor();
    assert.equal(await app.evaluate(() => window.tokenBeforeBoot), null);
    assert.equal(await app.evaluate(() => localStorage.getItem('ipso.bearer_token')), secret);
    assert.equal(requests[0]?.authorization, 'Bearer ' + secret);
    assert.equal(await app.locator('#btn-mode-setup, #screen-setup').count(), 0);
    assert.equal(new URL(app.url()).hash, '', 'the installed app never needs a provisioning URL');
    await installedContext.clearCookies();
    await app.reload();
    await app.locator('#screen-mode').waitFor();
    assert.equal(await app.evaluate(() => localStorage.getItem('ipso.bearer_token')), secret);
    assert.equal((await installedContext.cookies()).length, 0, 'cookie expiry needs no renewal or reinstallation');
    await app.locator('#btn-mode-points').click();
    await app.locator('#screen-pre').waitFor();
    assert.ok(await app.locator('#in-compresa option').count() > 1, 'enrollment supplies the region catalog');
    // Cached reference data and the saved credential also survive an offline
    // cold start after the installation cookie has expired.
    await installedContext.route(/\/(reference\.json|map\.geojson|map-overlays\.json)$/, route => route.abort());
    await app.reload();
    await app.locator('#screen-mode').waitFor();
    await app.locator('#btn-mode-points').click();
    await app.locator('#screen-pre').waitFor();
    assert.ok(await app.locator('#in-compresa option').count() > 1);
    assert.equal(await app.evaluate(() => localStorage.getItem('ipso.bearer_token')), secret);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
