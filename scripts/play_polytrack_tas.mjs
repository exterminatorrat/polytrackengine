import fs from "node:fs";
import path from "node:path";
import http from "node:http";
import { spawn } from "node:child_process";

// Local 1:1 Frame-Locked PolyTrack 0.6.3 TAS Player
// Serves vendor/polytrack/0.6.3/ locally and hooks `_ + +` (or Ctrl+Shift+=) directly into
// PolyTrack's own 1000Hz simulation_worker `CreateCar.carRecording` so the REAL PolyTrack 0.6.3
// game drives `replays/summer1_wr_21.904s.replay` 100.000% bit-for-bit accurately (00:21.904)!
//
// Usage: node scripts/play_polytrack_tas.mjs [replayPath] [--port 4174] [--no-open]

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const VENDOR_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

let replayArg = "replays/summer1_wr_21.904s.replay";
let port = 4174;
let noOpen = false;

const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === "--port" && argv[i + 1]) port = Number(argv[++i]);
  else if (argv[i] === "--no-open") noOpen = true;
  else if (!argv[i].startsWith("-")) replayArg = argv[i];
}

const replayPath = path.resolve(REPO, replayArg);
if (!fs.existsSync(replayPath)) {
  console.error(`Replay not found: ${replayPath}`);
  process.exit(1);
}
const replayName = path.basename(replayPath);
const replayString = fs.readFileSync(replayPath, "utf8").trim();

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".glb": "model/gltf-binary",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".woff2": "font/woff2",
  ".ogg": "audio/ogg",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".track": "text/plain; charset=utf-8",
  ".bin": "application/octet-stream",
};

const HOOK_JS = `(() => {
  const REPLAY_NAME = ${JSON.stringify(replayName)};
  const REPLAY_STR = ${JSON.stringify(replayString)};
  let tasArmed = false;
  let lastUnderscoreTs = 0;

  // Hook Worker.prototype.postMessage so CreateCar (messageType === 3) for the player's car
  // receives our exact 1000Hz frame-locked carRecording when TAS is armed!
  const OrigWorker = window.Worker;
  window.Worker = class TasHookWorker extends OrigWorker {
    constructor(url, opts) {
      super(url, opts);
      const origPost = this.postMessage.bind(this);
      this.postMessage = (msg, transfer) => {
        if (tasArmed && msg && msg.messageType === 3 && msg.carRecording == null) {
          const patched = Object.assign({}, msg, { carRecording: REPLAY_STR });
          updatePill("RUNNING 1:1", "#10b981");
          return origPost(patched, transfer);
        }
        return origPost(msg, transfer);
      };
    }
  };

  function updatePill(status, color) {
    const el = document.getElementById("__pt_tas_pill");
    if (!el) return;
    el.innerHTML =
      '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:' +
      color +
      ';margin-right:7px;"></span>' +
      '<b>TAS ' + REPLAY_NAME.replace("summer1_wr_", "").replace(".replay", "") + '</b> · ' +
      status +
      ' <span style="opacity:0.65;margin-left:6px;">(_ + + run · Esc manual)</span>';
  }

  function triggerTasRun() {
    tasArmed = true;
    updatePill("STARTING...", "#f59e0b");
    // Dispatch R keydown/keyup so PolyTrack restarts the car immediately with our 1000Hz recording!
    const down = new KeyboardEvent("keydown", { key: "r", code: "KeyR", keyCode: 82, which: 82, bubbles: true });
    const up = new KeyboardEvent("keyup", { key: "r", code: "KeyR", keyCode: 82, which: 82, bubbles: true });
    window.dispatchEvent(down);
    document.dispatchEvent(down);
    setTimeout(() => {
      window.dispatchEvent(up);
      document.dispatchEvent(up);
    }, 35);
  }

  window.addEventListener("keydown", (e) => {
    const now = performance.now();
    // Sequence: '_' then '+' within 700ms (or Ctrl+Shift+=)
    if (e.key === "_" || (e.shiftKey && e.code === "Minus")) {
      lastUnderscoreTs = now;
      return;
    }
    const isPlus = e.key === "+" || (e.shiftKey && e.code === "Equal");
    if (isPlus && lastUnderscoreTs > 0 && now - lastUnderscoreTs < 700) {
      lastUnderscoreTs = 0;
      e.preventDefault();
      triggerTasRun();
      return;
    }
    if (e.ctrlKey && e.shiftKey && (e.code === "Equal" || e.key === "+")) {
      e.preventDefault();
      triggerTasRun();
      return;
    }
    if (e.key === "Escape" && tasArmed) {
      tasArmed = false;
      updatePill("MANUAL", "#94a3b8");
    }
  }, true);

  window.addEventListener("DOMContentLoaded", () => {
    const pill = document.createElement("div");
    pill.id = "__pt_tas_pill";
    pill.style.cssText =
      "position:fixed;top:10px;right:12px;z-index:99999;padding:6px 12px;border-radius:6px;" +
      "background:rgba(15,23,42,0.88);color:#f8fafc;font:12px/1.2 system-ui,sans-serif;" +
      "border:1px solid rgba(255,255,255,0.16);cursor:pointer;user-select:none;backdrop-filter:blur(6px);";
    pill.title = "Click or press _ + + to run the 1:1 1000Hz TAS replay";
    pill.addEventListener("click", triggerTasRun);
    document.body.appendChild(pill);
    updatePill("READY", "#38bdf8");
  });
})();`;

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];

  if (urlPath === "/__tas_hook.js") {
    res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8", "Cache-Control": "no-store" });
    res.end(HOOK_JS);
    return;
  }
  if (urlPath === "/error_screen.bundle.js") {
    res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
    res.end("");
    return;
  }
  if (urlPath === "/manifest.json") {
    res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
    res.end("{}");
    return;
  }

  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const filePath = path.join(VENDOR_DIR, rel);
  if (!filePath.startsWith(VENDOR_DIR) || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Not found: " + rel);
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  if (rel === "index.html") {
    let html = fs.readFileSync(filePath, "utf8");
    html = html.replace('<script defer="defer" src="main.bundle.js">', '<script src="/__tas_hook.js"></script><script defer="defer" src="main.bundle.js">');
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
    res.end(html);
    return;
  }

  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(port, "127.0.0.1", () => {
  const url = `http://127.0.0.1:${port}/`;
  console.log(`\n=== PolyTrack 0.6.3 Local 1:1 TAS Player ===`);
  console.log(`  URL:     ${url}`);
  console.log(`  Replay:  ${replayName} (${replayString.length} chars, exact 1000Hz frame-locked)`);
  console.log(`  Trigger: Press _ then + (or Ctrl+Shift+=, or click the top-right TAS pill) on Summer 1!`);
  console.log(`  Manual:  Press Esc to switch back to manual driving.\n`);

  if (!noOpen && process.platform === "darwin") {
    const child = spawn("open", [url], { stdio: "ignore", detached: true });
    child.unref();
  }
});
