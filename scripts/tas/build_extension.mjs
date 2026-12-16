#!/usr/bin/env node
// Builds the browser extension that runs the TAS client in Vivaldi, Chrome, Edge or Brave, so the pill,
// hotkeys and replay playback work in a normal browsing session with no launcher and no local port.
//
//   node scripts/tas/build_extension.mjs        # writes dist/polytrack-tas-extension/
//
// The extension is a thin MV3 wrapper around scripts/tas/kodub_tas_client.js: a main-world content
// script on the game frame at document start. Load the output folder once per browser with
// "Load unpacked" on vivaldi://extensions (or chrome://extensions) in Developer mode.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const CLIENT_PATH = path.join(ROOT, "scripts/tas/kodub_tas_client.js");
const OUT_DIR = path.join(ROOT, "dist/polytrack-tas-extension");

const manifest = {
  manifest_version: 3,
  name: "PolyTrack TAS",
  version: "1.0.0",
  description: "Frame-accurate replay playback inside the real PolyTrack game on kodub.com.",
  host_permissions: ["https://app-polytrack.kodub.com/*"],
  content_scripts: [
    {
      matches: ["https://app-polytrack.kodub.com/*"],
      all_frames: true,
      run_at: "document_start",
      world: "MAIN",
      js: ["tas-client.js"],
    },
  ],
};

fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });
fs.writeFileSync(path.join(OUT_DIR, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
fs.copyFileSync(CLIENT_PATH, path.join(OUT_DIR, "tas-client.js"));

console.log(`extension written to ${path.relative(ROOT, OUT_DIR)}/`);
console.log(`
Load it once:
  1. open vivaldi://extensions  (or chrome://extensions, edge://extensions, brave://extensions)
  2. turn on Developer mode
  3. "Load unpacked" and pick  ${path.relative(ROOT, OUT_DIR)}/

Then open https://www.kodub.com/apps/polytrack, click Play and pick a track; the TAS pill appears at
the top right. Load a replay from the pill (or drop a .replay anywhere on the page), press \`_\` then
\`+\` to start or restart it, and Esc to go back to manual driving.`);
