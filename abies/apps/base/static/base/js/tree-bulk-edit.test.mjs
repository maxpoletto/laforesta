import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {Element, installDOM} from '../../../../../test/js-dom.mjs';

const body = installDOM();
document.documentElement = {lang: 'it'};
Object.defineProperty(Element.prototype, 'isConnected', {get() { return body.contains(this); }});
Object.defineProperty(Element.prototype, 'elements', {get() {
  return Object.fromEntries(this.querySelectorAll('[name]').map(node => [node.getAttribute('name'), node]));
}});
const matches = Element.prototype.matches;
Element.prototype.matches = function(selector) {
  return matches.call(this, selector.replace(/\[([\w-]+)=([^"\]]+)\]/g, '[$1="$2"]'));
};
Element.prototype.before = function(node) {
  node.remove();
  const siblings = this.parentNode.children;
  node.parentNode = this.parentNode;
  siblings.splice(siblings.indexOf(this), 0, node);
};
globalThis.FormData = class {
  constructor(form) { this.form = form; }
  *[Symbol.iterator]() {
    for (const node of this.form.querySelectorAll('[name]')) {
      if (node.disabled || (node.getAttribute('type') === 'checkbox' && !node.checked)) continue;
      yield [node.getAttribute('name'), node.value ?? 'on'];
    }
  }
};
const container = new Element();
container.id = 'modal-container';
body.appendChild(container);
const template = new Element('template');
template.id = 'tmpl-pdt-mark-bulk-edit';
template.content = new Element('#fragment');
const initial = new Element('form');
initial.appendChild(new Element('h2'));
for (const [tag, name, type] of [['input', 'change_group', 'checkbox'], ['select', 'group'],
                               ['input', 'change_operator', 'checkbox'], ['input', 'operator', 'text'],
                               ['input', 'recalculate_heights', 'checkbox'],
                               ['input', 'recalculate_volumes', 'checkbox'],
                               ['input', 'recalculate_mass', 'checkbox']]) {
  const node = new Element(tag);
  node.setAttribute('name', name);
  if (type) node.setAttribute('type', type);
  initial.appendChild(node);
}
const measuredCount = new Element('span');
measuredCount.dataset.role = 'measured-height-count';
initial.appendChild(measuredCount);
const actions = new Element();
actions.className = 'form-actions';
const cancel = new Element('button');
cancel.dataset.action = 'cancel';
actions.appendChild(cancel);
const submit = new Element('button');
submit.setAttribute('type', 'submit');
actions.appendChild(submit);
initial.appendChild(actions);
template.content.appendChild(initial);
body.appendChild(template);

// Keep the production form, modal and HTTP implementations; only DOM and network are simulated.
const here = path.dirname(fileURLToPath(import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-mark-bulk-'));
process.on('exit', () => fs.rmSync(root, {recursive: true, force: true}));
fs.cpSync(here, path.join(root, 'base/js'), {recursive:true});
const {editSelectedTrees} = await import(pathToFileURL(path.join(root, 'base/js/tree-bulk-edit.js')));
const modals = await import(pathToFileURL(path.join(root, 'base/js/modals.js')));
const S = await import(pathToFileURL(path.join(root, 'base/js/strings.js')));
const columns = ['row_id', S.COL_GROUP, S.COL_OPERATOR, 'version', S.COL_H_MEASURED];
const rows = [[7, 'A', 'Alice', 2, true], [9, 'B', 'Bob', 3, false]];
let posts = [], writes = [], respond = async () => ({status: 200, json: async () => ({patches: []})});
globalThis.fetch = async (url, options) => {
  posts.push({url, body: JSON.parse(options.body), headers: options.headers});
  return respond();
};
function open(source = rows) {
  const promise = editSelectedTrees({scope:{harvest_plan_item_id:12}, rows:source, columns, onWrite:data=>writes.push(data),
    url:'/api/piano-di-taglio/mark/bulk-edit/', templateId:'tmpl-pdt-mark-bulk-edit', title:S.MARK_BULK_TITLE});
  return {promise, form: container.querySelector('form')};
}
function choose(form, key, value) {
  form.elements[`change_${key}`].checked = true;
  form.elements[`change_${key}`].onchange();
  form.elements[key].value = value;
}
const save = form => form.dispatch('submit');

assert.equal(await editSelectedTrees({rows: []}), false);
let attempt = open();
assert.equal(attempt.form.elements.group.value, '', 'Mixed groups have no implied common replacement');
assert.equal(attempt.form.elements.operator.value, '');
assert.equal(attempt.form.elements.operator.disabled, true);
assert.equal(attempt.form.querySelector('[data-role="measured-height-count"]').textContent,
  S.TREE_BULK_MEASURED_HEIGHTS('1'), 'The form reports measured trees in the complete selection');
for (const key of ['recalculate_heights', 'recalculate_volumes', 'recalculate_mass']) {
  assert.ok(!attempt.form.elements[key].checked, 'Recalculations are opt-in');
}
await save(attempt.form);
assert.equal(posts.length, 0, 'No chosen fields means no request');
assert.equal(attempt.form.querySelector('.form-error').textContent, S.MARK_BULK_FIELDS);
modals.dismiss();
assert.equal(await attempt.promise, false);

attempt = open();
choose(attempt.form, 'group', '');
await save(attempt.form);
assert.equal(await attempt.promise, true);
assert.deepEqual(posts.at(-1).body.changes, {group: ''}, 'Explicit clearing is distinct from keeping groups');
assert.deepEqual(posts.at(-1).body.rows, [{row_id: 7, version: 2}, {row_id: 9, version: 3}]);
assert.equal(posts.at(-1).body.harvest_plan_item_id, 12);
assert.equal(posts.at(-1).headers['X-CSRFToken'], 'test-csrf');

const source = structuredClone(rows);
attempt = open(source);
choose(attempt.form, 'operator', ' Corrected ');
assert.equal(attempt.form.elements.operator.required, true);
source[0][3] = 99;
respond = async () => ({status: 400, json: async () => ({message: 'Rejected'})});
await save(attempt.form);
const rejected = posts.at(-1).body;
assert.deepEqual(rejected.changes, {operator: 'Corrected'});
assert.equal(rejected.rows[0].version, 2, 'The modal retains the reviewed version');
assert.equal(attempt.form.querySelector('.form-error').textContent, 'Rejected');
assert.equal(attempt.form.elements.operator.value, ' Corrected ', 'Validation keeps typed input');
assert.equal(Boolean(attempt.form.querySelector('[type="submit"]').disabled), false);
respond = async () => { throw new Error('Offline'); };
await save(attempt.form);
assert.equal(attempt.form.querySelector('.form-error').textContent, S.ERROR_NETWORK);
assert.equal(posts.at(-1).body.nonce, rejected.nonce, 'Network retries retain the nonce');
let release;
respond = () => new Promise(resolve => { release = resolve; });
const pending = save(attempt.form);
assert.equal(attempt.form.querySelector('[type="submit"]').disabled, true);
const count = posts.length;
await save(attempt.form);
assert.equal(posts.length, count, 'A pending save cannot be submitted twice');
release({status: 200, json: async () => ({patches: []})});
await pending;
assert.equal(await attempt.promise, true);

attempt = open();
choose(attempt.form, 'operator', 'Corrected');
respond = async () => ({status: 400, json: async () => ({status: 'conflict', patches: []})});
await save(attempt.form);
assert.equal(attempt.form.querySelector('.form-error').textContent, S.TREE_BULK_RESELECT);
const conflicts = posts.length;
await save(attempt.form);
assert.equal(posts.length, conflicts, 'A conflict requires an explicitly reviewed new selection');
modals.dismiss();
assert.equal(await attempt.promise, false);

attempt = open();
choose(attempt.form, 'operator', 'Corrected');
respond = () => new Promise(resolve => { release = resolve; });
const late = save(attempt.form);
modals.dismiss();
assert.equal(await attempt.promise, false);
modals.show(new Element('p', 'Another dialog'));
const writesBefore = writes.length;
release({status: 200, json: async () => ({patches: []})});
await late;
assert.equal(writes.length, writesBefore + 1, 'Accepted late writes still update the cache');
assert.ok(container.textContent.includes('Another dialog'), 'A late response cannot close another dialog');
modals.dismiss();
for (const keys of [['recalculate_heights'], ['recalculate_volumes'], ['recalculate_mass'],
                    ['recalculate_heights', 'recalculate_volumes', 'recalculate_mass']]) {
  respond = async () => ({status: 200, json: async () => ({patches: []})});
  attempt = open();
  for (const key of keys) attempt.form.elements[key].checked = true;
  await save(attempt.form);
  assert.equal(await attempt.promise, true);
  assert.deepEqual(posts.at(-1).body.changes, Object.fromEntries(keys.map(key => [key, true])),
    'Recalculation alone is valid and sends only explicit boolean operations');
  for (const key of ['recalculate_heights', 'recalculate_volumes', 'recalculate_mass']) {
    assert.ok(!(key in posts.at(-1).body), 'Checkbox form strings never leak into the payload');
  }
}
attempt = open(rows.map(row => [...row.slice(0, 4), false]));
assert.equal(attempt.form.querySelector('[data-role="measured-height-count"]').textContent,
  S.TREE_BULK_MEASURED_HEIGHTS('0'));
modals.dismiss();
assert.equal(await attempt.promise, false);
console.log('Marked-tree bulk form: payloads, retries, locking, conflicts and dismissal passed');

const sampleTemplate = new Element('template');
sampleTemplate.id = 'tmpl-sample-tree-bulk-edit';
sampleTemplate.content = template.content.cloneNode(true);
for (const name of ['change_group','group','change_operator','operator']) {
  sampleTemplate.content.querySelector(`[name="${name}"]`).remove();
}
body.appendChild(sampleTemplate);
const sample = editSelectedTrees({rows, columns, scope:{survey_id:42},
  url:'/api/campionamenti/tree/bulk-edit/', templateId:'tmpl-sample-tree-bulk-edit',
  title:S.SAMPLE_BULK_TITLE, onWrite:data=>writes.push(data)});
const sampleForm=container.querySelector('form');
await save(sampleForm);
assert.equal(sampleForm.querySelector('.form-error').textContent,S.TREE_RECALCULATION_FIELDS);
sampleForm.elements.recalculate_heights.checked=true;
await save(sampleForm);
assert.equal(await sample,true);
assert.equal(posts.at(-1).url,'/api/campionamenti/tree/bulk-edit/');
assert.equal(posts.at(-1).body.survey_id,42);
assert.deepEqual(posts.at(-1).body.changes,{recalculate_heights:true});
assert.equal(sampleForm.querySelector('[data-role="measured-height-count"]').textContent,
  S.TREE_BULK_MEASURED_HEIGHTS('1'));
