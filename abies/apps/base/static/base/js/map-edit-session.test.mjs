import assert from 'node:assert/strict';
import {MapEditSession} from './map-edit-session.js';

const calls = [];
let fail = false, conflict = false;
const post = async (url, body) => {
  calls.push({url, body});
  if (fail) throw new Error('Network failed');
  if (conflict) return {status: 409, data: {message: 'changed'}};
  return {status: 200, data: {token: body.token, baseline: 'original',
    expires_at: '2099-01-01T00:00:00Z', workspace: {roads: [{id: 4}]}}};
};
const scheduled = [];
const options = {post, schedule: fn => { scheduled.push(fn); return scheduled.length; }, unschedule() {}};
const session = new MapEditSession(3, options);
const fresh = await session.acquire();
assert.equal(fresh.workspace.roads[0].id, 4);
assert.equal(session.valid, true);
assert.equal(session.baseline, 'original');
assert.ok(calls[0].url.endsWith('/3/lease/acquire/'));
assert.equal('nonce' in calls[0].body, false, 'Ownership proof is never a cached domain receipt');
await session.ensure();
assert.ok(calls.at(-1).url.endsWith('/renew/'));
fail = true;
await assert.rejects(session.ensure());
assert.equal(session.valid, false);
assert.equal(session.baseline, 'original', 'Network loss must not replace the draft baseline');
fail = false;
await session.ensure();
assert.equal(session.valid, true);
const previous = session.token;
const renew = post;
session.post = async (url, body) => url.endsWith('/renew/')
  ? {status: 409, data: {message: 'expired'}} : renew(url, body);
await session.ensure();
assert.notEqual(session.token, previous, 'Reacquisition rotates the session token');
assert.equal(calls.at(-1).body.baseline, 'original');
conflict = true;
await assert.rejects(session.ensure(), /changed/);
assert.equal(session.baseline, 'original');
conflict = false;
await session.close();
assert.equal(session.closed, true);
assert.ok(calls.at(-1).url.endsWith('/release/'));
const count = calls.length;
await scheduled[0]();
assert.equal(calls.length, count, 'A closed session cannot restart its heartbeat');
console.log('Map edit sessions: fresh entry, live proof, recovery and teardown passed');

let accepted = null, requests = 0, renewals = 0;
const retry = new MapEditSession(7, {...options, post: async (url, body) => {
  if (url.endsWith('/acquire/')) return {status: 200, data: {token: body.token, baseline: 'initial', expires_at: '2099-01-01T00:00:00Z'}};
  if (url.endsWith('/renew/')) { renewals++; return {status: 200, data: {token: body.token}}; }
  requests++;
  if (!accepted) { accepted = body; throw new Error('Response lost after commit'); }
  assert.deepEqual(body, accepted, 'Retry retains its nonce, lease token and exact fields');
  return {status: 200, data: {id: 12}};
}});
await retry.acquire();
await assert.rejects(retry.postMutation('/save/', {name: 'Road'}));
assert.equal(retry.closed, undefined);
assert.deepEqual(await retry.postMutation('/save/', {name: 'Road'}), {status: 200, data: {id: 12}});
assert.equal(renewals, 1, 'An uncertain committed save is replayed without reacquiring over newer geometry');
assert.equal(requests, 2);
assert.equal(retry.closed, true);

let releaseDone, released = false;
const queued = new MapEditSession(9, {...options, post: async (url, body) => {
  if (url.endsWith('/release/')) {
    await new Promise(resolve => { releaseDone = resolve; });
    released = true;
  }
  return {status: 200, data: {token: body.token, baseline: 'same', expires_at: '2099-01-01T00:00:00Z'}};
}});
await queued.acquire();
const closing = queued.close();
const next = new MapEditSession(9, {...options, post: async (url, body) => {
  assert.ok(released, 'The next editor waits for the previous modal to release ownership');
  return {status: 200, data: {token: body.token, baseline: 'same', expires_at: '2099-01-01T00:00:00Z'}};
}});
const acquiring = next.acquire();
releaseDone();
await Promise.all([closing, acquiring]);
await next.close();
