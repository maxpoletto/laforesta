import { readFileSync } from 'node:fs';

const css = readFileSync(new URL('../../apps/base/static/base/css/map-basemaps.css', import.meta.url), 'utf8');
const colors = new Map([...css.matchAll(/(--[\w-]+):\s*([^;]+);/g)]
  .map(([, name, value]) => [name, value]));

globalThis.document ??= { documentElement: {} };
globalThis.getComputedStyle = () => ({
  getPropertyValue(name) {
    if (name.startsWith('--map-') && !colors.has(name)) throw new Error(`Missing map color ${name}`);
    return colors.get(name) ?? '';
  },
});
