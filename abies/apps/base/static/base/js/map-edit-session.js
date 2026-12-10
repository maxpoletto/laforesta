import {postJSON} from './api.js';
import * as S from './strings.js';

const expired = () => Object.assign(new Error(S.CARTOGRAPHY_LEASE_EXPIRED), {userMessage: S.CARTOGRAPHY_LEASE_EXPIRED});
const pendingReleases = new Map();

/** Ownership follows an in-memory draft even when its map is unmounted. */
export class MapEditSession {
  constructor(regionId, {post = postJSON, schedule = (fn, ms) => setTimeout(fn, ms),
    unschedule = id => clearTimeout(id)} = {}) {
    Object.assign(this, {regionId, post, schedule, unschedule, token: crypto.randomUUID(), valid: false});
  }

  async request(action, body) {
    let response;
    try { response = await this.post(`/api/impostazioni/cartography/${this.regionId}/lease/${action}/`, body); }
    catch { throw Object.assign(new Error(S.ERROR_NETWORK), {userMessage: S.ERROR_NETWORK}); }
    if (response.status >= 400) {
      const error = new Error(response.data.message || S.ERROR_GENERIC);
      error.userMessage = error.message;
      error.status = response.status;
      throw error;
    }
    return response.data;
  }

  changed(error = '') {
    this.error = error;
    this.valid = !error && !this.closed;
    this.onChange?.();
  }

  async acquire(baseline) {
    await pendingReleases.get(this.regionId);
    if (this.closed) throw expired();
    const token = this.acquired ? crypto.randomUUID() : this.token;
    try {
      const data = await this.request('acquire', {token, ...(baseline && {baseline})});
      if (this.closed) {
        await this.request('release', {token});
        throw expired();
      }
      if (!(Date.parse(data.expires_at) > Date.now())) throw expired();
      Object.assign(this, {token, baseline: data.baseline, acquired: true});
      this.changed();
      this.heartbeat();
      return data;
    } catch (error) { this.changed(error.message); throw error; }
  }

  async renew() {
    const token = this.token;
    try {
      const data = await this.request('renew', {token});
      if (!this.closed && this.token === token) this.changed();
      return data;
    } catch (error) {
      if (!this.closed && this.token === token) this.changed(error.message);
      throw error;
    }
  }

  heartbeat() {
    if (this.closed || this.timer) return;
    this.timer = this.schedule(async () => {
      this.timer = null;
      if (this.closed) return;
      try { await this.renew(); } catch { /* Keep the local draft and display its error. */ }
      this.heartbeat();
    }, 30000);
    this.timer?.unref?.();
  }

  async ensure() {
    if (this.closed) throw expired();
    if (!this.checking) this.checking = (async () => {
      try { await this.renew(); }
      catch (error) {
        if (error.status !== 409) throw error;
        await this.acquire(this.baseline);
      }
    })().finally(() => { this.checking = null; });
    return this.checking;
  }

  async postMutation(url, body) {
    const {nonce, ...fields} = body;
    delete fields.cartography_lease;
    const key = JSON.stringify([url, fields]);
    if (!this.attempt || this.attempt.key !== key) {
      await this.ensure();
      this.attempt = {key, payload: {...fields, nonce: nonce || crypto.randomUUID(), cartography_lease: this.token}};
    }
    // After a lost response, replay the exact request before trying to renew
    // ownership: the successful original save may already have released it.
    let response;
    try { response = await this.post(url, this.attempt.payload); }
    catch { this.changed(S.ERROR_NETWORK); throw new Error(S.ERROR_NETWORK); }
    if (response.status < 500) this.attempt = null;
    if (response.status === 200) this.finish();
    return response;
  }

  finish() {
    this.closed = true;
    this.valid = false;
    this.unschedule(this.timer);
    this.timer = null;
    this.onChange = null;
  }

  async close() {
    if (this.closed) return this.closing;
    this.finish();
    this.closing = this.request('release', {token: this.token}).catch(() => {});
    pendingReleases.set(this.regionId, this.closing);
    try { await this.closing; }
    finally {
      if (pendingReleases.get(this.regionId) === this.closing) pendingReleases.delete(this.regionId);
    }
  }
}
