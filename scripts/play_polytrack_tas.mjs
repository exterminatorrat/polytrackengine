#!/usr/bin/env node
// Play a PolyTrack replay 1:1 inside the real game on kodub.com.
//
// The website embeds https://app-polytrack.kodub.com/0.6.3/, the same engine this repository studies.
// This launcher opens that page in Chrome with remote debugging, injects scripts/tas/kodub_tas_client.js
// into the game frame before it boots, and keeps a small local replay API the page can read. The client
// hands the replay to the game's own simulation worker as a recording-driven car, so the shipped engine
// steps the run at its native 1 ms cadence, frame-locked and independent of animation timing.
//
//   node scripts/play_polytrack_tas.mjs replays/summer1_wr_21.904s.replay --port 4174
//
// In the game: load a track and the replay starts on its own. `_` then `+` (or Ctrl+Shift+=) restarts,
// Esc hands the car back to manual driving, and the TAS pill lists every replay in replays/.
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ReplayRecorder } from "../sim/replay.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CLIENT_PATH = path.join(ROOT, "scripts/tas/kodub_tas_client.js");
const SITE_URL = process.env.PT_SITE || "https://www.kodub.com/apps/polytrack";
const APP_ORIGIN = "https://app-polytrack.kodub.com";
const CHANNELS = ["up", "right", "down", "left", "reset"];

const args = parseArgs(process.argv.slice(2));
const replayPath = path.resolve(ROOT, args.replay || "replays/summer1_wr_21.904s.replay");
const apiPort = Number(args.port || process.env.PORT || 4174);
const cdpPort = Number(args.cdpPort || process.env.CDP_PORT || 9333);
const profileDir = path.resolve(args.profile || path.join(os.homedir(), ".capy/work/polytrack-tas-chrome"));
const chromeBin =
  args.chrome ||
  process.env.CHROME_BIN ||
  ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"].find(
    (candidate) => fs.existsSync(candidate)
  );

if (!chromeBin) fail("Chrome not found; pass --chrome <path> or set CHROME_BIN");
if (!fs.existsSync(CLIENT_PATH)) fail(`missing TAS client at ${CLIENT_PATH}`);

const replayText = readReplay(replayPath);
const clientSource = fs.readFileSync(CLIENT_PATH, "utf8");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function main() {
  const server = startReplayApi(apiPort);
  const chrome = launchChrome();
  const cdp = await attachToGame();
  await inject(cdp);

  const ready = confirmClient(cdp);
  console.log(`
PolyTrack TAS on the real website
  site      ${SITE_URL}
  replay    ${path.relative(ROOT, replayPath)}
  replay API http://127.0.0.1:${apiPort}/
  cdp       http://127.0.0.1:${cdpPort}/

Load a track and the replay plays itself. \`_\` then \`+\` restarts, Esc returns to manual driving.
Close the game window or press Ctrl+C here to stop.
`);
  await ready;

  // Holding the devtools connection keeps the injected client's session alive for the whole run.
  const watchChrome = setInterval(() => {
    if (cdp.closed || chrome.exitCode !== null || chrome.signalCode !== null) shutdown(0);
  }, 500);

  function shutdown(code) {
    clearInterval(watchChrome);
    server.close();
    if (chrome.exitCode === null) chrome.kill("SIGTERM");
    process.exit(code);
  }
  process.on("SIGINT", () => shutdown(0));
  process.on("SIGTERM", () => shutdown(0));
}

// ---------------------------------------------------------------- replay input

function parseArgs(argv) {
  const out = { replay: null };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith("--")) {
      out.replay = arg;
      continue;
    }
    const key = arg.slice(2);
    const value = argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[++i] : "true";
    out[key] = value;
  }
  return out;
}

function readReplay(file) {
  if (!fs.existsSync(file)) fail(`replay not found: ${file}`);
  const text = fs.readFileSync(file, "utf8").trim();
  const toggles = ReplayRecorder.deserialize(text);
  const lastFrame = Math.max(...CHANNELS.map((channel) => toggles[channel].at(-1) ?? 0), 0);
  console.log(`replay ${path.basename(file)}: ${text.length} chars, last input at frame ${lastFrame}`);
  return text;
}

function listReplays() {
  const dir = path.join(ROOT, "replays");
  return fs
    .readdirSync(dir)
    .filter((name) => name.endsWith(".replay"))
    .map((name) => {
      const stats = fs.statSync(path.join(dir, name));
      return { name, size: stats.size, modified: stats.mtimeMs };
    })
    .sort((a, b) => b.modified - a.modified);
}

// ---------------------------------------------------------------- local replay API

function startReplayApi(port) {
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, `http://127.0.0.1:${port}`);
    const cors = {
      "Access-Control-Allow-Origin": APP_ORIGIN,
      "Access-Control-Allow-Private-Network": "true",
      "Access-Control-Allow-Headers": "*",
      "Cache-Control": "no-store",
    };
    if (request.method === "OPTIONS") {
      response.writeHead(204, cors);
      response.end();
      return;
    }
    if (url.pathname === "/api/replays") {
      response.writeHead(200, { ...cors, "Content-Type": "application/json" });
      response.end(JSON.stringify(listReplays()));
      return;
    }
    if (url.pathname === "/api/replay") {
      const name = url.searchParams.get("name") || "";
      const safe = !name.includes("/") && !name.includes("..") && name.endsWith(".replay");
      const file = path.join(ROOT, "replays", name);
      if (!safe || !fs.existsSync(file)) {
        response.writeHead(404, cors);
        response.end("not found");
        return;
      }
      response.writeHead(200, { ...cors, "Content-Type": "text/plain; charset=utf-8" });
      response.end(fs.readFileSync(file, "utf8").trim());
      return;
    }
    response.writeHead(200, { ...cors, "Content-Type": "text/html; charset=utf-8" });
    response.end(`<!doctype html><meta charset="utf-8"><title>PolyTrack TAS</title>
<body style="font:14px/1.6 ui-monospace,Menlo,monospace;background:#0f1115;color:#e5e7eb;padding:28px">
<h1 style="font-size:16px;letter-spacing:.08em">POLYTRACK TAS · REAL WEBSITE</h1>
<p>The game is playing <b>${path.basename(replayPath)}</b> in the Chrome window.</p>
<p>In the game: load a track to start the replay, <code>_</code> then <code>+</code> to restart, <code>Esc</code> for manual driving.</p>
<p><a style="color:#22c55e" href="${SITE_URL}" target="_blank">${SITE_URL}</a></p>
<h2 style="font-size:13px;margin-top:22px">replays</h2>
<ul>${listReplays()
      .map((item) => `<li>${item.name}</li>`)
      .join("")}</ul>
</body>`);
  });
  server.on("error", (error) => fail(`replay API could not bind port ${port}: ${error.message}`));
  server.listen(port, "127.0.0.1", () => console.log(`replay API on http://127.0.0.1:${port}/`));
  return server;
}

// ---------------------------------------------------------------- chrome + CDP

function launchChrome() {
  fs.mkdirSync(profileDir, { recursive: true });
  const child = spawn(
    chromeBin,
    [
      `--remote-debugging-port=${cdpPort}`,
      `--user-data-dir=${profileDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--autoplay-policy=no-user-gesture-required",
      "--window-size=1440,900",
      SITE_URL,
    ],
    { stdio: ["ignore", "ignore", "pipe"] }
  );
  child.stderr.on("data", () => {});
  child.on("exit", () => {});
  return child;
}

async function attachToGame() {
  const pageTarget = await waitFor(async () => {
    const targets = await listTargets();
    return targets.find((target) => target.type === "page" && target.webSocketDebuggerUrl);
  }, 30000, "Chrome devtools never came up");

  const client = await Cdp.connect(pageTarget.webSocketDebuggerUrl);
  await client.send("Page.enable");
  await client.send("Runtime.enable");

  // The site hosts the game in a same-site iframe, so it shares this page target instead of being an
  // out-of-process frame with its own target.
  await waitFor(async () => {
    const { frameTree } = await client.send("Page.getFrameTree");
    return findFrame(frameTree, (frame) => frame.url.includes("app-polytrack.kodub.com"));
  }, 60000, "the game frame never loaded; is the site reachable?");
  return client;
}

function findFrame(tree, matches) {
  if (matches(tree.frame)) return tree.frame;
  for (const child of tree.childFrames || []) {
    const hit = findFrame(child, matches);
    if (hit) return hit;
  }
  return null;
}

async function inject(client) {
  const source = `window.__POLYTRACK_TAS_BOOT = ${JSON.stringify({
    api: `http://127.0.0.1:${apiPort}`,
    replay: replayText,
    replayName: path.basename(replayPath),
    autoArm: args.manual !== "true",
  })};\n${clientSource}`;
  await client.send("Page.addScriptToEvaluateOnNewDocument", { source });
  await client.send("Page.reload", { ignoreCache: false });
}

async function confirmClient(client) {
  for (let attempt = 0; attempt < 60; attempt++) {
    if ((await client.evaluate("!!window.__polytrackTas")) === true) {
      console.log("TAS client ready in the game frame");
      return;
    }
    await sleep(500);
  }
  console.warn("warning: the TAS client did not start in the game frame; reload the page in Chrome to retry");
}

async function listTargets() {
  try {
    return await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
  } catch {
    return [];
  }
}

async function waitFor(probe, timeoutMs, message) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const value = await probe();
    if (value) return value;
    await sleep(250);
  }
  fail(message);
}

class Cdp {
  static connect(wsUrl) {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(wsUrl);
      const client = new Cdp(socket);
      socket.addEventListener("open", () => resolve(client), { once: true });
      socket.addEventListener("error", () => reject(new Error(`devtools socket failed: ${wsUrl}`)), { once: true });
    });
  }

  constructor(socket) {
    this.socket = socket;
    this.closed = false;
    this.nextId = 0;
    this.pending = new Map();
    this.gameContextId = null;
    socket.addEventListener("close", () => {
      this.closed = true;
    });
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.method === "Runtime.executionContextCreated") {
        const context = message.params.context;
        if (context.auxData?.isDefault && context.origin === APP_ORIGIN) this.gameContextId = context.id;
        return;
      }
      const resolver = message.id && this.pending.get(message.id);
      if (!resolver) return;
      this.pending.delete(message.id);
      message.error ? resolver.reject(new Error(`${message.error.message}`)) : resolver.resolve(message.result);
    });
  }

  send(method, params = {}) {
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.socket.send(JSON.stringify({ id, method, params }));
    });
  }

  // A Runtime.evaluate issued while the frame is navigating can go unanswered, so every probe races a
  // timeout instead of stalling the caller.
  async evaluate(expression, timeoutMs = 2000) {
    const contextId = this.gameContextId;
    if (!contextId) return null;
    const run = this.send("Runtime.evaluate", { expression, contextId, returnByValue: true, awaitPromise: true })
      .then((reply) => reply.result?.value ?? null)
      .catch(() => null);
    return Promise.race([run, sleep(timeoutMs).then(() => null)]);
  }
}

function fail(message) {
  console.error(`error: ${message}`);
  process.exit(1);
}

await main();
