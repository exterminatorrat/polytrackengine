import fs from "node:fs";
import path from "node:path";
import http from "node:http";
import { spawn } from "node:child_process";

const VERSION = process.env.POLYTRACK_VERSION || "0.6.3";
const BASE_URL = `https://app-polytrack.kodub.com/${VERSION}`;
const OUT_DIR = path.resolve("vendor/polytrack", VERSION);

const ASSETS = [
  "main.bundle.js",
  "simulation_worker.bundle.js",
  "lib/polytrack_physics.js",
  "polytrack_physics.wasm",
  "lib/draco/draco_decoder.wasm",
  "lib/draco/draco_wasm_wrapper.js",
  "models/blocks.glb",
  "models/car.glb",
  "models/pillar.glb",
  "models/planes.glb",
  "models/road.glb",
  "models/road_wide.glb",
  "models/signs.glb",
  "models/wall_track.glb",
  "tracks/official/summer1.track",
  "tracks/official/summer2.track",
  "tracks/official/summer3.track",
  "tracks/official/summer4.track",
  "tracks/official/summer5.track",
  "tracks/official/summer6.track",
  "tracks/official/summer7.track",
  "tracks/official/winter1.track",
  "tracks/official/winter2.track",
  "tracks/official/winter3.track",
  "tracks/official/winter4.track",
  "tracks/official/winter5.track",
  "tracks/official/desert1.track",
  "tracks/official/desert2.track",
  "tracks/official/desert3.track",
  "tracks/official/desert4.track",
  "tracks/official/desert5.track",
];

async function downloadAsset(relPath) {
  const dest = path.join(OUT_DIR, relPath);
  if (fs.existsSync(dest) && fs.statSync(dest).size > 0) {
    return;
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const url = `${BASE_URL}/${relPath}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, buf);
}

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Could not find Chrome/Chromium. Set CHROME_PATH env var.");
}

function contentType(filePath) {
  if (filePath.endsWith(".js")) return "application/javascript";
  if (filePath.endsWith(".wasm")) return "application/wasm";
  if (filePath.endsWith(".glb")) return "model/gltf-binary";
  if (filePath.endsWith(".html")) return "text/html";
  if (filePath.endsWith(".json")) return "application/json";
  return "application/octet-stream";
}

async function extractInitPayload() {
  const payloadPath = path.join(OUT_DIR, "init_payload.bin");
  if (fs.existsSync(payloadPath) && fs.statSync(payloadPath).size > 0) {
    console.log(`Already extracted: ${payloadPath}`);
    return;
  }

  let resolvePayload, rejectPayload;
  const payloadPromise = new Promise((res, rej) => {
    resolvePayload = res;
    rejectPayload = rej;
  });

  const extractHtml = `<!doctype html>
<html>
<head><meta charset="utf-8"></head>
<body>
<canvas id="screen" width="64" height="64"></canvas>
<div id="ui"></div>
<div id="transition-layer"></div>
<script>
  const OrigWorker = window.Worker;
  window.Worker = function(url, opts) {
    if (typeof url === "string" && url.includes("simulation_worker")) {
      const listeners = { message: [], error: [] };
      const fake = {
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        removeEventListener(type, fn) {
          if (listeners[type]) listeners[type] = listeners[type].filter(f => f !== fn);
        },
        terminate() {},
        postMessage(msg) {
          if (msg && msg.messageType === 2) {
            // TestDeterminism
            setTimeout(() => {
              for (const fn of listeners.message) fn({ data: { messageType: 9, isDeterminstic: true } });
            }, 0);
          } else if (msg && msg.messageType === 0) {
            // Init payload! Pack into a compact binary buffer:
            // [4B jsonLen][json metadata][Float32Array carCollisionShapeVertices][Float32Array trackPart vertices...]
            const meta = {
              version: msg.version,
              carMassOffset: msg.carMassOffset,
              carCollisionVertexCount: msg.carCollisionShapeVertices.length,
              trackParts: msg.trackParts.map(p => ({
                id: p.id,
                vertexCount: p.vertices.length,
                detector: p.detector,
                startOffset: p.startOffset,
              })),
            };
            const metaBytes = new TextEncoder().encode(JSON.stringify(meta));
            const pad = (4 - (metaBytes.length % 4)) % 4;
            let floatCount = msg.carCollisionShapeVertices.length;
            for (const p of msg.trackParts) floatCount += p.vertices.length;
            const totalBytes = 4 + metaBytes.length + pad + floatCount * 4;
            const buf = new ArrayBuffer(totalBytes);
            const dv = new DataView(buf);
            dv.setUint32(0, metaBytes.length, true);
            new Uint8Array(buf, 4, metaBytes.length).set(metaBytes);
            let floatOffset = (4 + metaBytes.length + pad) / 4;
            const f32 = new Float32Array(buf);
            f32.set(msg.carCollisionShapeVertices, floatOffset);
            floatOffset += msg.carCollisionShapeVertices.length;
            for (const p of msg.trackParts) {
              f32.set(p.vertices, floatOffset);
              floatOffset += p.vertices.length;
            }
            fetch("/__init_payload", { method: "POST", body: buf });
          }
        },
      };
      return fake;
    }
    return new OrigWorker(url, opts);
  };
  window.addEventListener("error", (e) => {
    fetch("/__log", { method: "POST", body: "ERROR: " + (e.message || e) });
  });
  window.addEventListener("unhandledrejection", (e) => {
    fetch("/__log", { method: "POST", body: "REJECTION: " + (e.reason && e.reason.stack || e.reason) });
  });
</script>
<script defer src="main.bundle.js"></script>
</body>
</html>`;

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    if (req.method === "POST" && urlPath === "/__init_payload") {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const buf = Buffer.concat(chunks);
        res.writeHead(200);
        res.end("ok");
        resolvePayload(buf);
      });
      return;
    }
    if (req.method === "POST" && urlPath === "/__log") {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        console.error("[chrome]", Buffer.concat(chunks).toString("utf8"));
        res.writeHead(200);
        res.end("ok");
      });
      return;
    }
    if (urlPath === "/" || urlPath === "/extract.html") {
      res.writeHead(200, { "Content-Type": "text/html" });
      res.end(extractHtml);
      return;
    }
    const rel = urlPath.replace(/^\/+/, "");
    const localFile = path.join(OUT_DIR, rel);
    if (localFile.startsWith(OUT_DIR) && fs.existsSync(localFile) && fs.statSync(localFile).isFile()) {
      res.writeHead(200, { "Content-Type": contentType(localFile) });
      fs.createReadStream(localFile).pipe(res);
      return;
    }
    // Proxy any secondary runtime asset (audio/images/fonts) during one-time Init extraction
    fetch(`${BASE_URL}/${rel}`)
      .then(async (upstream) => {
        const buf = Buffer.from(await upstream.arrayBuffer());
        res.writeHead(upstream.status, {
          "Content-Type": upstream.headers.get("content-type") || "application/octet-stream",
        });
        res.end(buf);
      })
      .catch(() => {
        res.writeHead(404);
        res.end("Not found");
      });
  });

  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  const chromePath = findChrome();

  const chrome = spawn(
    chromePath,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu-sandbox",
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      "--autoplay-policy=no-user-gesture-required",
      `http://127.0.0.1:${port}/extract.html`,
    ],
    { stdio: ["ignore", "ignore", "pipe"] }
  );

  const timeout = setTimeout(() => {
    rejectPayload(new Error("Timed out waiting for PolyTrack Init payload (25s)"));
  }, 25000);

  try {
    const buf = await payloadPromise;
    fs.writeFileSync(payloadPath, buf);
    const metaLen = buf.readUInt32LE(0);
    const meta = JSON.parse(buf.subarray(4, 4 + metaLen).toString("utf8"));
    console.log(
      `Extracted ${payloadPath} (${(buf.length / 1024 / 1024).toFixed(2)} MB): ` +
        `version=${meta.version}, carMassOffset=${meta.carMassOffset}, ` +
        `carVerts=${meta.carCollisionVertexCount}, trackParts=${meta.trackParts.length}`
    );
  } finally {
    clearTimeout(timeout);
    chrome.kill("SIGKILL");
    server.close();
  }
}

async function main() {
  console.log(`Fetching PolyTrack ${VERSION} assets into ${OUT_DIR}...`);
  await Promise.all(ASSETS.map(downloadAsset));
  console.log(`Downloaded ${ASSETS.length} assets.`);
  await extractInitPayload();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
