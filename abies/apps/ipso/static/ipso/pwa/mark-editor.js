// Offline mark editing. Capture identity and GPS remain immutable in the store.
'use strict';
if (typeof module !== 'undefined') {
  globalThis.S ||= require('./strings_it.js').S;
}
function editedMark(original, values, parcel, species, height) {
  const d = Number(values.d), h = Number(values.h);
  let number = String(values.number).trim() === '' ? null : Number(values.number);
  if (!species?.common || !parcel?.particella || !Number.isInteger(d) || d < 1 || d > 999 ||
      !Number.isInteger(h) || h < 1 || h > 99 ||
      (number != null && (!Number.isInteger(number) || number <= 0)) || !/^[A-Z]?$/.test(values.group)) {
    throw new Error(S.EDIT_INVALID);
  }
  if (d <= 17) number = null;
  return {...original, numero:number, d_cm:d, h_m:h, gruppo:values.group,
    specie:species.common, species_id:species.id ?? original.species_id,
    particella:parcel.particella, parcel_id:parcel.parcel_id ?? original.parcel_id,
    region_id:parcel.region_id ?? original.region_id,
    h_measured:height.measured ? 1 : 0, hypso_param_set_id:height.paramSetId};
}
function wireMarkEditor() {
  const el = id => document.getElementById(id);
  const labels = { 'edit-mark-title':S.EDIT_MARK_TITLE, 'edit-number-label':S.REC_NUMBER,
    'edit-species-label':S.REC_SPECIE, 'edit-parcel-label':S.DATA_COL_PARTICELLA,
    'edit-group-label':S.REC_GRUPPO, 'edit-d-label':S.REC_D, 'edit-h-label':S.REC_H,
    'edit-mark-cancel':S.CANCEL, 'edit-mark-save':S.EDIT_SAVE };
  for (const [id, text] of Object.entries(labels)) el(id).textContent = text;
  el('edit-mark-cancel').addEventListener('click', closeMarkEditor);
  el('mark-edit-form').addEventListener('submit', saveMarkEdit);
  for (const id of ['edit-species', 'edit-parcel', 'edit-d']) el(id).addEventListener('change', updateMarkEditHeight);
  el('edit-d').addEventListener('input', updateMarkEditHeight);
  el('edit-h').addEventListener('input', () => {
    if (State.editingMark) State.editingMark.height = {measured:true, paramSetId:null};
    el('edit-height-notice').hidden = true;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && State.editingMark) { event.preventDefault(); closeMarkEditor(); }
  });
}
function openMarkEditor(tree) {
  if (sessionActionBlocked() || State.session.status !== Store.STATUS_OPEN || activeMode().id !== IpsoModes.MARTELLATE) return;
  const el = id => document.getElementById(id);
  const species = (State.reference?.species || []).filter(row => row.selectable !== false && row.common !== S.SPECIES_OTHER);
  if (!species.some(row => row.id === tree.species_id && row.common === tree.specie)) species.push({id:tree.species_id,common:tree.specie});
  const parcels = (State.reference?.parcels || []).filter(row => row.region_id === State.session.region_id || row.compresa === State.session.compresa);
  if (!parcels.some(row => row.parcel_id === tree.parcel_id && row.particella === tree.particella)) {
    parcels.push({parcel_id:tree.parcel_id,region_id:tree.region_id,particella:tree.particella});
  }
  State.editingMark = {sessionId:State.session.id, tree:{...tree}, species, parcels,
    height:{measured:!!tree.h_measured,paramSetId:tree.hypso_param_set_id ?? null}};
  for (const [name, rows, label] of [['species',species,'common'], ['parcel',parcels,'particella']]) {
    const select=el('edit-'+name); select.replaceChildren();
    rows.forEach((row,index) => appendOption(select,String(index),row[label]));
    select.value=String(rows.findIndex(row => name==='species'
      ? row.id===tree.species_id && row.common===tree.specie
      : row.parcel_id===tree.parcel_id && row.particella===tree.particella));
  }
  const groups=el('edit-group'); groups.replaceChildren(); appendOption(groups,'',S.DATA_MISSING);
  for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') appendOption(groups,letter,letter);
  groups.value=tree.gruppo || '';
  el('edit-number').value=tree.numero ?? '';
  el('edit-number').disabled=tree.d_cm<=17;
  el('edit-d').value=tree.d_cm ?? '';
  el('edit-h').value=tree.h_m ?? '';
  el('edit-mark-error').textContent='';
  el('edit-height-notice').hidden=true;
  el('edit-mark-save').disabled=el('edit-mark-cancel').disabled=false;
  updateMarkEditParcel();
  showModal('modal-edit-mark');
  updateSessionActions();
  el('edit-number').focus();
}
function updateMarkEditParcel() {
  const edit=State.editingMark;
  if (!edit) return;
  const select=document.getElementById('edit-parcel');
  const parcel=edit.parcels[Number(select.value)];
  const feature=Number.isFinite(edit.tree.lat) && Number.isFinite(edit.tree.lon)
    ? findContainingParcel(edit.tree.lon,edit.tree.lat,State.parcelFeatures || []) : null;
  const identity=parcelIdentity(feature);
  const gps=(State.reference?.parcels || []).find(row => row.compresa===identity.regionName && row.particella===identity.parcelName);
  select.classList.toggle('error',!session.markParcelMatches(gps,parcel,State.session.harvest_item));
}
function updateMarkEditHeight() {
  const edit=State.editingMark;
  if (!edit) return;
  updateMarkEditParcel();
  const el=id=>document.getElementById(id);
  el('edit-number').disabled=Number(el('edit-d').value)<=17;
  if (edit.height.measured) return;
  const sp=edit.species[Number(el('edit-species').value)], parcel=edit.parcels[Number(el('edit-parcel').value)];
  const eq=ipso.lookupReference(State.reference,parcel?.region_id,sp?.id,State.session.compresa,sp?.common);
  const h=ipso.computeH(eq,Number(el('edit-d').value));
  el('edit-h').value=Number.isInteger(h) && h>=1 && h<=99 ? h : '';
  edit.height.paramSetId=eq?.hypso_param_set_id ?? null;
  el('edit-height-notice').textContent=S.EDIT_HEIGHT_UNAVAILABLE;
  el('edit-height-notice').hidden=!!el('edit-h').value;
}
function closeMarkEditor() {
  if (State.saveInProgress) return;
  State.editingMark=null;
  hideModal('modal-edit-mark');
  updateSessionActions();
  document.getElementById('btn-data-back').focus();
}
async function saveMarkEdit(event) {
  event.preventDefault();
  const edit=State.editingMark;
  if (!edit || State.saveInProgress || State.closingSession || State.session?.id!==edit.sessionId) return;
  const el=id=>document.getElementById(id);
  let changes;
  try {
    changes=editedMark(edit.tree,{number:el('edit-number').value,group:el('edit-group').value,
      d:el('edit-d').value,h:el('edit-h').value},edit.parcels[Number(el('edit-parcel').value)],
      edit.species[Number(el('edit-species').value)],edit.height);
  } catch (error) { el('edit-mark-error').textContent=error.message; return; }
  State.saveInProgress=true;
  el('edit-mark-save').disabled=el('edit-mark-cancel').disabled=true;
  updateSessionActions();
  let saved=false;
  try {
    await Store.updateTree(State.db,edit.sessionId,edit.tree.id,changes);
    saved=true;
    if (State.session?.id!==edit.sessionId) return;
    State.dataTrees=(await Store.listTrees(State.db,edit.sessionId)).sort((a,b)=>a.seq-b.seq);
    renderTreesTable(State.dataTrees);
    await refreshMapRecords();
    if (shouldReplaceNumberDefault()) await prefillNumber();
    State.editingMark=null;
    hideModal('modal-edit-mark');
    document.getElementById('btn-data-back').focus();
  } catch (error) {
    if (saved) {
      State.editingMark=null; hideModal('modal-edit-mark');
      showToast(S.TOAST_SAVE_FOLLOWUP_ERROR(error.message));
    } else el('edit-mark-error').textContent=S.EDIT_ERROR(error.message);
  }
  finally {
    State.saveInProgress=false;
    el('edit-mark-save').disabled=el('edit-mark-cancel').disabled=false;
    updateSessionActions();
  }
}
if (typeof module !== 'undefined') module.exports={editedMark};
