// Ipso's read-only cartography preferences and settings screen.
'use strict';

const IpsoMapLayers = (() => {
  const storageKey = 'ipso.map_layers';
  const validIds = value => Array.isArray(value) ? value.filter(id => Number.isSafeInteger(id) && id > 0) : [];

  function preferences(value) {
    return {
      parcels: value?.parcels !== false,
      roads: value?.roads !== false,
      drawings: value?.drawings === true,
      hiddenRoadTypes: validIds(value?.hiddenRoadTypes),
      hiddenDrawings: validIds(value?.hiddenDrawings),
    };
  }

  function load() {
    try { return preferences(JSON.parse(localStorage.getItem(storageKey))); }
    catch (_) { return preferences(); }
  }

  function save(value) {
    try { localStorage.setItem(storageKey, JSON.stringify(value)); } catch (_) {}
  }

  function forRegion(data, regionId) {
    const features = key => {
      const rows = data?.[key]?.features || [];
      return regionId === null ? rows : rows.filter(feature => feature.properties.region_id === regionId);
    };
    return {roads: features('roads'), drawings: features('drawings')};
  }

  function roadTypes(roads) {
    return [...new Map(roads.map(({properties}) => [properties.road_type_id, properties])).values()]
      .sort((a, b) => a.sort_order - b.sort_order || a.road_type.localeCompare(b.road_type));
  }

  function visible(scope, value) {
    const roads = new Set(value.hiddenRoadTypes);
    const drawings = new Set(value.hiddenDrawings);
    return {
      roads: value.roads ? scope.roads.filter(f => !roads.has(f.properties.road_type_id)) : [],
      drawings: value.drawings ? scope.drawings.filter(f => !drawings.has(f.id)) : [],
    };
  }

  function setVisible(hidden, ids, show) {
    const result = new Set(hidden);
    for (const id of ids) {
      if (show) result.delete(id);
      else result.add(id);
    }
    return [...result];
  }

  function createSettings(onClose) {
    const el = id => document.getElementById(id);
    const roads = el('map-road-types');
    const drawings = el('map-drawing-list');
    const all = el('map-drawings-toggle-all');
    const drawingScroll = el('map-drawing-scroll');
    const status = el('map-overlay-status');
    const masters = [
      ['parcels', el('map-layer-parcels'), null, S.MAP_LAYER_PARCELS],
      ['roads', el('map-layer-roads'), el('map-road-controls'), S.MAP_LAYER_ROADS],
      ['drawings', el('map-layer-drawings'), el('map-drawing-controls'), S.MAP_LAYER_DRAWINGS],
    ];
    let draft;
    let drawingRows = [];

    function updateEyes() {
      let anyVisible = false;
      const hidden = new Set(draft.hiddenDrawings);
      for (const {id, name, eye} of drawingRows) {
        const show = !hidden.has(id);
        anyVisible ||= show;
        setEye(eye, show, show ? S.MAP_HIDE_DRAWING(name) : S.MAP_SHOW_DRAWING(name));
      }
      setEye(all, anyVisible, anyVisible ? S.MAP_HIDE_ALL_DRAWINGS : S.MAP_SHOW_ALL_DRAWINGS);
    }

    function setEye(button, checked, label) {
      button.setAttribute('aria-pressed', checked);
      button.setAttribute('aria-label', label);
      button.title = label;
    }

    for (const [key, input, group, label] of masters) {
      el('map-label-' + key).textContent = label;
      input.addEventListener('change', () => {
        draft[key] = input.checked;
        if (group) group.disabled = !input.checked;
      });
    }
    all.addEventListener('click', () => {
      draft.hiddenDrawings = setVisible(draft.hiddenDrawings, drawingRows.map(row => row.id),
                                       all.getAttribute('aria-pressed') === 'false');
      updateEyes();
    });
    for (const [key, label, confirm] of [
      ['cancel', S.CANCEL, false], ['confirm', S.MAP_LAYERS_CONFIRM, true],
    ]) {
      const button = el('map-layers-' + key);
      button.textContent = label;
      button.addEventListener('click', () => onClose(confirm ? draft : null));
    }

    function open(applied, scope, regionNames, message) {
      draft = preferences(applied);
      for (const [key, input, group] of masters) {
        input.checked = draft[key];
        if (group) group.disabled = !draft[key];
      }
      refresh(scope, regionNames, message);
      drawingScroll.scrollTop = 0;
    }

    function refresh(scope, regionNames, message) {
      setStatus(message);

      roads.replaceChildren();
      for (const {road_type_id: id, road_type: name} of roadTypes(scope.roads)) {
        const label = document.createElement('label');
        label.className = 'check';
        const input = document.createElement('input');
        input.type = 'checkbox';
        input.checked = !draft.hiddenRoadTypes.includes(id);
        input.addEventListener('change', () => {
          draft.hiddenRoadTypes = setVisible(draft.hiddenRoadTypes, [id], input.checked);
        });
        const text = document.createElement('span');
        text.textContent = name;
        label.append(input, text);
        roads.appendChild(label);
      }

      drawings.replaceChildren();
      drawingRows = [...scope.drawings].map(({id, properties}) => ({
        id,
        name: regionNames?.has(properties.region_id)
          ? S.MAP_DRAWING_REGION(properties.name, regionNames.get(properties.region_id))
          : properties.name,
      })).sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true}));
      for (const row of drawingRows) {
        const item = document.createElement('li');
        item.className = 'map-layer-drawing';
        const label = document.createElement('span');
        label.textContent = row.name;
        label.title = row.name;
        const eye = row.eye = document.createElement('button');
        eye.className = 'map-layer-eye';
        eye.type = 'button';
        eye.addEventListener('click', () => {
          draft.hiddenDrawings = setVisible(draft.hiddenDrawings, [row.id],
                                            draft.hiddenDrawings.includes(row.id));
          updateEyes();
        });
        item.append(label, eye);
        drawings.appendChild(item);
      }
      el('map-road-empty').hidden = roads.children.length > 0;
      el('map-road-empty').textContent = S.MAP_NO_ROADS;
      el('map-drawing-empty').hidden = drawingRows.length > 0;
      el('map-drawing-empty').textContent = S.MAP_NO_DRAWINGS;
      drawingScroll.hidden = !drawingRows.length;
      updateEyes();
    }

    function setStatus(message) {
      status.textContent = message;
      status.hidden = !message;
    }

    return {open, refresh, setStatus};
  }

  return {preferences, load, save, forRegion, roadTypes, visible, setVisible, createSettings};
})();

if (typeof module !== 'undefined') module.exports = {IpsoMapLayers};
