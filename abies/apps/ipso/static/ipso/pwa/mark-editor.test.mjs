import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const {editedMark} = createRequire(import.meta.url)('./mark-editor.js');
const original={id:1,seq:8,ts:'capture',lat:38.6,lon:16.3,acc_m:3,revision:2,h_measured:1,hypso_param_set_id:null};
const changed=editedMark(original,{number:'12',group:'B',d:'30',h:'22'},
  {parcel_id:7,region_id:2,particella:'3'}, {id:9,common:'Faggio'}, {measured:true,paramSetId:null});
assert.equal(changed.species_id,9); assert.equal(changed.parcel_id,7); assert.equal(changed.gruppo,'B');
assert.equal(changed.numero,12); assert.equal(changed.h_m,22);
for(const key of ['id','seq','ts','lat','lon','acc_m','revision'])assert.equal(changed[key],original[key]);
assert.equal(editedMark(original,{number:'12',group:'',d:'17',h:'22'}, {parcel_id:7,region_id:2,particella:'3'}, {id:9,common:'Faggio'}, {measured:true,paramSetId:null}).numero,null);
assert.throws(()=>editedMark(original,{number:'1',group:'AA',d:'30',h:'22'}, {}, {}, {}));
console.log('Mark editor: canonical selections, mutable fields, captured GPS and small-tree numbering passed.');
