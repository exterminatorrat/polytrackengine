// Verify a replay in the LIVE PolyTrack game (app-polytrack.kodub.com) rather than in this project's
// harness. Boots the real app in headless Chrome, hands the app's own simulation worker its Verify
// message {messageType: 1, trackData, carRecording, carId, mountainVertices, mountainOffset,
// targetFrames}, and scans target frames until the engine reports a finish.
//
// CLI: node scripts/verify_live.mjs <replay> [scanLo] [scanHi]
// Requires Chrome and network access to app-polytrack.kodub.com. Prints the exact frame the live
// engine finishes at, which is the same number the leaderboard would use.
import { spawn } from "node:child_process";
import fs from "node:fs";

const REPO = process.env.REPO || "/Users/harryjin/.capy/worktrees/jam_01M9PZTMQE4GSDKE4NB2K5ADVA/polytrackengine";
const CHROME =
  process.env.CHROME_BIN ||
  ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"].find(
    (p) => fs.existsSync(p)
  );
const PORT = Number(process.env.CDP_PORT || 9334);
const URL_ = process.env.PT_URL || "https://app-polytrack.kodub.com/0.6.3/";
const BOOT_MS = Number(process.env.BOOT_MS || 14000);

const replayPath = process.argv[2] || `${REPO}/replays/summer1_wr_21.904s.replay`;
const trackPath = process.argv[3] || `${REPO}/vendor/polytrack/0.6.3/tracks/official/summer1.track`;
const targetFrames = Number(process.argv[4] || 21904);

const replayStr = fs.readFileSync(replayPath, "utf8").trim();
const trackStrRaw = fs.readFileSync(trackPath, "utf8").trim();
// the live worker takes the payload only (the app strips the "PolyTrack2" header when it loads a file)
const trackStr = trackStrRaw.replace(/^PolyTrack2/, "");
console.log(`track payload ${trackStr.length} chars (header stripped: ${trackStrRaw.startsWith("PolyTrack2")})`);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu-sandbox",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--mute-audio",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=/tmp/pt-live-verify-${PORT}`,
    "about:blank",
  ],
  { stdio: ["ignore", "ignore", "pipe"] }
);
chrome.stderr.on("data", () => {});

let wsUrl = null;
for (let i = 0; i < 80; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    const page = list.find((t) => t.type === "page");
    if (page?.webSocketDebuggerUrl) {
      wsUrl = page.webSocketDebuggerUrl;
      break;
    }
  } catch {}
}
if (!wsUrl) {
  console.error("could not reach Chrome devtools");
  chrome.kill("SIGKILL");
  process.exit(1);
}

const ws = new WebSocket(wsUrl);
let id = 0;
const pending = new Map();
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
  }
});
const send = (method, params = {}) =>
  new Promise((resolve) => {
    const myId = ++id;
    pending.set(myId, resolve);
    ws.send(JSON.stringify({ id: myId, method, params }));
  });
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
await send("Page.enable");
await send("Runtime.enable");

// Keep a handle on the simulation worker the app creates, plus the init/create-car payloads it sends,
// so we can feed it our own Verify request afterwards.
const hook = `
(() => {
  const OrigWorker = window.Worker;
  window.__ptSim = null;
  window.__ptCreateCar = null;
  window.Worker = class extends OrigWorker {
    constructor(url, opts) {
      super(url, opts);
      const w = this;
      this.addEventListener("message", (e) => {
        if (e.data && e.data.messageType === 9) window.__ptSim = w;         // DeterminismResult => sim worker
      });
      const origPost = this.postMessage.bind(this);
      window.__ptSend = (msg) => origPost(msg);
    }
  };
  window.__ptVerify = (trackData, recording, frames, carId) =>
    new Promise((resolve, reject) => {
      const w = window.__ptSim;
      if (!w) return reject(new Error("sim worker not found"));
      if (!window.__ptCreateCar) return reject(new Error("no create-car payload captured"));
      const { mountainVertices, mountainOffset } = window.__ptCreateCar;
      let settled = false;
      const onMsg = (e) => {
        if (e.data && e.data.messageType === 8) {
          settled = true;
          w.removeEventListener("message", onMsg);
          resolve({ result: e.data.result, carId: e.data.carId });
        }
      };
      w.addEventListener("message", onMsg);
      const onErr = (ev) => {
        if (settled) return;
        settled = true;
        w.removeEventListener("message", onMsg);
        reject(new Error("worker error: " + (ev.message || ev.type)));
      };
      w.addEventListener("error", onErr);
      w.postMessage({
        messageType: 1,
        trackData,
        carRecording: recording,
        carId,
        mountainVertices,
        mountainOffset,
        targetFrames: frames,
      });
      setTimeout(() => {
        if (!settled) {
          w.removeEventListener("message", onMsg);
          reject(new Error("verify timeout"));
        }
      }, 120000);
    });
  window.__ptScan = async (trackData, recording, lo, hi, step) => {
    const hits = [];
    for (let c = lo; c <= hi; c += step) {
      try {
        const r = await window.__ptVerify(trackData, recording, c, 515151 + c);
        if (r && r.result === true) { hits.push(c); break; }
      } catch (e) { hits.push("ERR:" + e.message); break; }
    }
    return hits;
  };
})();
`;
await send("Page.addScriptToEvaluateOnNewDocument", { source: hook });

// capture the app's own create-car payload (typed arrays live inside the page)
const captureHook = `
(() => {
  const OrigWorker2 = window.Worker;
  window.Worker = class extends OrigWorker2 {
    constructor(u, o) {
      super(u, o);
      const self_ = this;
      const orig = this.postMessage.bind(this);
      this.postMessage = (msg, ...rest) => {
        if (msg && msg.messageType === 3 && msg.mountainVertices) window.__ptCreateCar = msg;
        return orig(msg, ...rest);
      };
    }
  };
})();
`;
await send("Page.addScriptToEvaluateOnNewDocument", { source: captureHook });

await send("Page.navigate", { url: URL_ });
await sleep(BOOT_MS);

const evalJs = async (expression, extra = {}) => {
  const r = await send("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: true,
    ...extra,
  });
  if (r.result?.exceptionDetails) return { error: r.result.exceptionDetails.text };
  return r.result?.result?.value;
};

const ready = await evalJs("JSON.stringify({ sim: !!window.__ptSim, car: !!window.__ptCreateCar, v: (window.__ptCreateCar && window.__ptCreateCar.trackData || '').slice(0,12) })");
console.log("page state:", ready);
if (!/\"sim\":true/.test(ready || "")) {
  console.log("sim worker not captured; aborting");
  chrome.kill("SIGKILL");
  process.exit(2);
}

// coarse scan: which target frame does the live engine actually finish our replay at?
const t0 = Date.now();
const shape = await evalJs(`(() => { const m = window.__ptCreateCar.mountainVertices; const o = window.__ptCreateCar.mountainOffset; return JSON.stringify({ mv: m == null ? "null" : (Object.prototype.toString.call(m) + " " + (m.byteLength ?? m.length)), mo: o ? Object.keys(o).join(",") : "null", td: window.__ptCreateCar.trackData.length }); })()`);
console.log("payload shape:", shape);
const LO = Number(process.env.SCAN_LO || process.argv[4] || 21840);
const HI = Number(process.env.SCAN_HI || process.argv[5] || 21980);
const coarse = await evalJs(`window.__ptScan(window.__ptCreateCar.trackData, ${JSON.stringify(replayStr)}, ${LO}, ${HI}, 1).then(h => JSON.stringify(h)).catch(e => "ERR:" + e.message)`);
console.log(`per-frame scan ${LO}..${HI} hits: ${coarse}  (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
let guess = null;
try { const h = JSON.parse(coarse); if (typeof h[0] === "number") guess = h[0]; } catch {}
if (guess != null && false) {
  const t1 = Date.now();
  const fine = await evalJs(`window.__ptScan(window.__ptCreateCar.trackData, ${JSON.stringify(replayStr)}, ${guess - 25}, ${guess + 25}, 1).then(h => JSON.stringify(h)).catch(e => "ERR:" + e.message)`);
  console.log(`fine scan hits (exact frame): ${fine}  (${((Date.now() - t1) / 1000).toFixed(1)}s)`);
  const hit = JSON.parse(fine)[0];
  console.log(hit === 21904 ? `\nLIVE ENGINE VERIFIED: finishes at ${hit} frames = ${(hit / 1000).toFixed(3)}s (ours: 21.904s)` : `\nLIVE ENGINE FINISH: ${hit} frames (ours: 21904)`);
} else {
  console.log("no finishing frame found in 21400..22600 — the live engine diverges from our sim on this replay");
}

chrome.kill("SIGKILL");
process.exit(0);
