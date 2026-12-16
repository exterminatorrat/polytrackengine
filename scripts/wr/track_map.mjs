// Rasterise a track's drivable surface to a top-down PNG so a plan and a line can be
// inspected visually. Track-agnostic: derives everything from the .track file.
//
//   node scripts/wr/track_map.mjs <track> [--cell 1] [--path runs/<track>/plan.json]
//                                  [--out runs/<track>/map.png]
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ROTATION_QUATERNIONS } from "../../sim/track.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

export function argOf(name, dflt = null) {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
}

/** Extract every upward-facing drivable triangle in world space. */
export function drivableTriangles(sim, track, onlyIds = null) {
  const tris = [];
  for (const p of track.parts) {
    if (onlyIds && !onlyIds.has(p.id)) continue;
    const meta = sim.partMetaById.get(p.id);
    if (!meta || meta.vertices.length < 9) continue;
    const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
    const ox = p.x * 5, oy = p.y * 5, oz = p.z * 5;
    const v = meta.vertices;
    for (let i = 0; i + 8 < v.length; i += 9) {
      const rot = (ax, ay, az) => {
        const [qx, qy, qz, qw] = q;
        const tx = 2 * (qy * az - qz * ay);
        const ty = 2 * (qz * ax - qx * az);
        const tz = 2 * (qx * ay - qy * ax);
        return [
          ax + qw * tx + (qy * tz - qz * ty) + ox,
          ay + qw * ty + (qz * tx - qx * tz) + oy,
          az + qw * tz + (qx * ty - qy * tx) + oz,
        ];
      };
      const a = rot(v[i], v[i + 1], v[i + 2]);
      const b = rot(v[i + 3], v[i + 4], v[i + 5]);
      const c = rot(v[i + 6], v[i + 7], v[i + 8]);
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const mag = Math.hypot(nx, ny, nz);
      if (mag < 1e-4) continue;
      if (ny / mag <= 0.25) continue; // only walkable / banked surfaces
      tris.push([a, b, c, 0.5 * mag]);
    }
  }
  return tris;
}

/** PNG (8-bit RGB, filter 0) from a width*height*3 byte buffer. */
export function encodePng(width, height, rgb) {
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 3 + 1)] = 0;
    rgb.copy(raw, y * (width * 3 + 1) + 1, y * width * 3, (y + 1) * width * 3);
  }
  const chunks = [];
  const chunk = (type, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body) >>> 0);
    chunks.push(len, body, crc);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  chunk("IHDR", ihdr);
  chunk("IDAT", zlib.deflateSync(raw, { level: 9 }));
  chunk("IEND", Buffer.alloc(0));
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), ...chunks]);
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return c ^ 0xffffffff;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2];
  if (!trackName) {
    console.error("usage: node scripts/wr/track_map.mjs <track> [--cell 1] [--path plan.json] [--out map.png]");
    process.exit(1);
  }
  const cell = Number(argOf("cell", 1.0));
  const idsArg = argOf("ids", null);
  const onlyIds = idsArg ? new Set(idsArg.split(",").map(Number)) : null;
  const planPath = argOf("path", path.join(REPO, `runs/${trackName}/plan.json`));
  const outPath = argOf("out", path.join(REPO, `runs/${trackName}/map.png`));

  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  let tris = drivableTriangles(sim, track, onlyIds);
  const band = argOf("yband", null);
  if (band) {
    const [lo, hi] = band.split(",").map(Number);
    tris = tris.filter(([a, b, c]) => {
      const y = (a[1] + b[1] + c[1]) / 3;
      return y >= lo && y <= hi;
    });
  }

  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [a, b, c] of tris) for (const v of [a, b, c]) {
    if (v[0] < minX) minX = v[0];
    if (v[0] > maxX) maxX = v[0];
    if (v[2] < minZ) minZ = v[2];
    if (v[2] > maxZ) maxZ = v[2];
    if (v[1] < minY) minY = v[1];
    if (v[1] > maxY) maxY = v[1];
  }
  const pad = 6;
  minX -= pad; maxX += pad; minZ -= pad; maxZ += pad;
  const zoom = argOf("zoom", null);
  if (zoom) {
    const [zx0, zz0, zx1, zz1] = zoom.split(",").map(Number);
    minX = zx0; maxX = zx1; minZ = zz0; maxZ = zz1;
  }
  const W = Math.ceil((maxX - minX) / cell);
  const H = Math.ceil((maxZ - minZ) / cell);
  const height = new Float32Array(W * H).fill(-1e9);

  // z points down in PolyTrack forward (-Z), so render +Z at the top.
  const toPx = (x, z) => [Math.floor((x - minX) / cell), Math.floor((z - minZ) / cell)];

  for (const [a, b, c, area] of tris) {
    const x0 = Math.min(a[0], b[0], c[0]), x1 = Math.max(a[0], b[0], c[0]);
    const z0 = Math.min(a[2], b[2], c[2]), z1 = Math.max(a[2], b[2], c[2]);
    const [px0, pz0] = toPx(x0, z0);
    const [px1, pz1] = toPx(x1, z1);
    for (let pz = Math.max(0, pz0); pz <= Math.min(H - 1, pz1); pz++) {
      for (let px = Math.max(0, px0); px <= Math.min(W - 1, px1); px++) {
        const wx = minX + (px + 0.5) * cell;
        const wz = minZ + (pz + 0.5) * cell;
        // barycentric test in XZ
        const d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if (Math.abs(d) < 1e-9) continue;
        const l1 = ((b[2] - c[2]) * (wx - c[0]) + (c[0] - b[0]) * (wz - c[2])) / d;
        const l2 = ((c[2] - a[2]) * (wx - c[0]) + (a[0] - c[0]) * (wz - c[2])) / d;
        const l3 = 1 - l1 - l2;
        if (l1 < -0.02 || l2 < -0.02 || l3 < -0.02) continue;
        const y = l1 * a[1] + l2 * b[1] + l3 * c[1];
        const idx = pz * W + px;
        if (y > height[idx]) height[idx] = y;
      }
    }
  }

  const rgb = Buffer.alloc(W * H * 3, 255);
  const put = (px, pz, r, g, b, rad = 0) => {
    for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
      const x = px + dx, z = pz + dy;
      if (x < 0 || z < 0 || x >= W || z >= H) continue;
      const o = (z * W + x) * 3;
      rgb[o] = r; rgb[o + 1] = g; rgb[o + 2] = b;
    }
  };

  let cells = 0;
  for (let pz = 0; pz < H; pz++) {
    for (let px = 0; px < W; px++) {
      const y = height[pz * W + px];
      if (y < -1e8) continue;
      cells++;
      const t = (y - minY) / Math.max(1e-6, maxY - minY);
      const shade = 90 + Math.round(140 * t);
      put(px, pz, Math.round(shade * 0.55), Math.round(shade * 0.75), Math.round(shade * 1.0));
    }
  }

  if (planPath && fs.existsSync(planPath)) {
    const plan = JSON.parse(fs.readFileSync(planPath, "utf8"));
    for (const p of plan.points) {
      const [px, pz] = toPx(p[0], p[2]);
      put(px, pz, 255, 0, 255);
    }
  }

  const st = track.startTransform.position;
  const [sx, sz] = toPx(st.x, st.z);
  put(sx, sz, 0, 200, 0, 3);
  for (const cp of track.checkpoints) {
    const [cx, cz] = toPx(cp.x, cp.z);
    put(cx, cz, 0, 0, 255, 3);
  }
  for (const f of track.finishes) {
    const [fx, fz] = toPx(f.x, f.z);
    put(fx, fz, 255, 0, 0, 3);
  }

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, encodePng(W, H, rgb));
  console.log(JSON.stringify({
    track: trackName, out: path.relative(REPO, outPath), size: [W, H], cell,
    drivableCells: cells, tris: tris.length,
    bbox: { minX: +minX.toFixed(1), maxX: +maxX.toFixed(1), minZ: +minZ.toFixed(1), maxZ: +maxZ.toFixed(1) },
    y: { min: +minY.toFixed(1), max: +maxY.toFixed(1) },
    start: [st.x, st.y, st.z], checkpoints: track.checkpoints.map((c) => [c.x, c.y, c.z]),
  }));
}
