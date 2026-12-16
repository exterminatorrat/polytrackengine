import zlib from "node:zlib";

function encodeToggleArray(frames) {
  const buf = new Uint8Array(3 + 3 * frames.length);
  buf[0] = frames.length & 255;
  buf[1] = (frames.length >>> 8) & 255;
  buf[2] = (frames.length >>> 16) & 255;
  for (let i = 0; i < frames.length; i++) {
    // PolyTrack stores each toggle frame as a delta from the previous one and accumulates on read
    // (simulation_worker.bundle.js: recordFrame/deserialize). Absolute frames here are silently
    // misinterpreted by the real game, so every replay must be written in this form.
    const f = i === 0 ? frames[i] : frames[i] - frames[i - 1];
    const off = 3 + 3 * i;
    buf[off] = f & 255;
    buf[off + 1] = (f >>> 8) & 255;
    buf[off + 2] = (f >>> 16) & 255;
  }
  return buf;
}

function decodeToggleArray(buf, offset, accumulate = true) {
  if (offset + 3 > buf.length) return null;
  const len = buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16);
  const nextOffset = offset + 3 + 3 * len;
  if (nextOffset > buf.length) return null;
  const frames = new Array(len);
  for (let i = 0; i < len; i++) {
    const off = offset + 3 + 3 * i;
    const delta = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16);
    frames[i] = accumulate && i > 0 ? frames[i - 1] + delta : delta;
  }
  return { frames, nextOffset };
}

export class ReplayRecorder {
  constructor() {
    this.toggles = { up: [], right: [], down: [], left: [], reset: [] };
    this.prev = { up: false, right: false, down: false, left: false, reset: false };
    this.frames = 0;
  }

  recordFrame(controls) {
    const f = this.frames;
    for (const k of ["up", "right", "down", "left", "reset"]) {
      const v = !!controls[k];
      if (v !== this.prev[k]) {
        this.toggles[k].push(f);
        this.prev[k] = v;
      }
    }
    this.frames++;
  }

  clone() {
    const copy = new ReplayRecorder();
    for (const k of ["up", "right", "down", "left", "reset"]) {
      copy.toggles[k] = this.toggles[k].slice();
      copy.prev[k] = this.prev[k];
    }
    copy.frames = this.frames;
    return copy;
  }

  serialize() {
    const parts = [
      encodeToggleArray(this.toggles.up),
      encodeToggleArray(this.toggles.right),
      encodeToggleArray(this.toggles.down),
      encodeToggleArray(this.toggles.left),
      encodeToggleArray(this.toggles.reset),
    ];
    const total = parts.reduce((acc, p) => acc + p.length, 0);
    const raw = new Uint8Array(total);
    let off = 0;
    for (const p of parts) {
      raw.set(p, off);
      off += p.length;
    }
    const compressed = zlib.deflateSync(raw, { level: 9 });
    return compressed
      .toString("base64")
      .replace(/\+/g, "-")
      .replace(/\//g, "_")
      .replace(/=/g, "");
  }

  static deserialize(str) {
    const b64 = str.replace(/-/g, "+").replace(/_/g, "/");
    const raw = new Uint8Array(zlib.inflateSync(Buffer.from(b64, "base64")));
    let off = 0;
    const toggles = {};
    for (const k of ["up", "right", "down", "left", "reset"]) {
      const decoded = decodeToggleArray(raw, off);
      if (!decoded) throw new Error(`Failed to decode replay channel: ${k}`);
      toggles[k] = decoded.frames;
      off = decoded.nextOffset;
    }
    return toggles;
  }

  // Pre-2026-12-13 replays in this repo stored absolute toggle frames instead of PolyTrack's
  // deltas. The game cannot read them, but saved work still can, so keep a decoder for them.
  static deserializeLegacy(str) {
    const b64 = str.replace(/-/g, "+").replace(/_/g, "/");
    const raw = new Uint8Array(zlib.inflateSync(Buffer.from(b64, "base64")));
    let off = 0;
    const toggles = {};
    for (const k of ["up", "right", "down", "left", "reset"]) {
      const decoded = decodeToggleArray(raw, off, false);
      if (!decoded) throw new Error(`Failed to decode replay channel: ${k}`);
      toggles[k] = decoded.frames;
      off = decoded.nextOffset;
    }
    return toggles;
  }

  static getControlsAtFrame(toggles, frame) {
    const active = (arr) => {
      let lo = 0,
        hi = arr.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (arr[mid] <= frame) lo = mid + 1;
        else hi = mid;
      }
      return (lo & 1) === 1;
    };
    return {
      up: active(toggles.up),
      right: active(toggles.right),
      down: active(toggles.down),
      left: active(toggles.left),
      reset: active(toggles.reset),
    };
  }
}
