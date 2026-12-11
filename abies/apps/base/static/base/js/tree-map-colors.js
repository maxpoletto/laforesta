import * as S from './strings.js';

let nextCaptionId = 0;

/** Per-map controls; resize observers keep the caption clear of map credits. */
export function attachTreeMapColors(map, {groups = false, onToggle, mode = 'species'} = {}) {
  const root = map.getContainer();
  const caption = document.createElement('div');
  caption.id = `tree-map-color-caption-${++nextCaptionId}`;
  caption.className = 'tree-map-color-caption';
  caption.setAttribute('role', 'status');
  root.appendChild(caption);
  let button, control;
  if (groups) {
    const bar = document.createElement('div');
    bar.className = 'leaflet-bar';
    button = document.createElement('button');
    button.type = 'button';
    button.className = 'tree-map-color-toggle';
    button.setAttribute('aria-label', S.MAP_TOGGLE_TREE_COLORS);
    button.setAttribute('aria-describedby', caption.id);
    const icon = document.createElement('img');
    icon.src = '/static/base/img/icons/palette.png';
    icon.alt = '';
    button.appendChild(icon);
    button.addEventListener('click', event => { event.stopPropagation(); onToggle(); });
    bar.appendChild(button);
    L.DomEvent.disableClickPropagation(bar);
    control = L.control({position: 'topleft'});
    control.onAdd = () => bar;
    control.addTo(map);
  }
  function position() {
    if (!root.clientWidth) return;
    const bounds = root.getBoundingClientRect();
    const scale = root.querySelector('.leaflet-control-scale')?.getBoundingClientRect();
    const credit = map.attributionControl?.getContainer()?.getBoundingClientRect();
    const left = scale?.right ?? bounds.left + 8;
    const right = credit?.left ?? bounds.right - 8;
    const fits = right - left >= caption.offsetWidth + 12;
    const center = fits ? (left + right) / 2 - bounds.left : bounds.width / 2;
    const bottom = fits ? 0 : bounds.bottom - Math.min(scale?.top ?? bounds.bottom, credit?.top ?? bounds.bottom) + 4;
    caption.style.setProperty('--tree-caption-left', `${center}px`);
    caption.style.setProperty('--tree-caption-bottom', `${bottom}px`);
  }
  function setMode(value) {
    caption.textContent = value === 'group' ? S.MAP_COLORS_GROUP : S.MAP_COLORS_SPECIES;
    if (button) {
      button.title = value === 'group' ? S.MAP_COLOR_TO_SPECIES : S.MAP_COLOR_TO_GROUP;
      button.setAttribute('aria-pressed', String(value === 'group'));
    }
    position();
  }
  const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(position);
  for (const element of [root, caption, map.attributionControl?.getContainer(), root.querySelector('.leaflet-control-scale')]) {
    if (element) observer?.observe(element);
  }
  map.on('resize', position);
  setMode(mode);
  return {setMode, destroy() {
    observer?.disconnect();
    map.off('resize', position);
    control?.remove();
    caption.remove();
  }};
}
