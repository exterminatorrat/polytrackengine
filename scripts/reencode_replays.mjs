// One-time migration: rewrite replay files from the legacy (absolute-frame) encoding this project
// used before the delta fix, into the encoding PolyTrack itself uses. Usage:
//   node scripts/reencode_replays.mjs replays/*.replay
import fs from "node:fs";
import zlib from "node:zlib";
import { ReplayRecorder } from "../sim/replay.mjs";

const CH = ["up", "right", "down", "left", "reset"];

function decodeLegacyAbsolute(str) {
  const b64 = str.replace(/-/g, "+").replace(/_/g, "/");
  const raw = new Uint8Array(zlib.inflateSync(Buffer.from(b64, "base64")));
  let off = 0;
  const toggles = {};
  for (const k of CH) {
    const len = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16);
    off += 3;
    if (off + 3 * len > raw.length) throw new Error(`legacy decode overran buffer on channel ${k}`);
    const frames = new Array(len);
    for (let i = 0; i < len; i++) {
      frames[i] = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16);
      off += 3;
    }
    toggles[k] = frames;
  }
  return toggles;
}

for (const file of process.argv.slice(2)) {
  const str = fs.readFileSync(file, "utf8").trim();
  let toggles;
  try {
    toggles = JSON.parse(JSON.stringify(decodeLegacyAbsolute(str)));
    const rec = new ReplayRecorder();
    rec.toggles = toggles;
    rec.frames = Math.max(0, ...Object.values(toggles).flat()) + 1;
    fs.writeFileSync(file, rec.serialize() + "\n");
    console.log(`re-encoded ${file}`);
  } catch (err) {
    console.error(`skipped ${file}: ${err.message}`);
  }
}
