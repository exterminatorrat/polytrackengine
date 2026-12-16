// Track-agnostic route planning over a track's drivable surface.
//
// The PolyTrack maps are built from 20 cm / 5 m grid parts: flat road tiles, ramps,
// banked curves and solid blocks. Every part's upward-facing triangles are drivable,
// so the physical road is recovered by rasterising all of them into a height-layered
// grid and only linking neighbouring cells whose height difference is climbable.
// A vertical block face (5 m step over 1 m) is therefore a wall, a ramp is a route.
import { PART_SIZE } from "./track.mjs";
import { ROTATION_QUATERNIONS } from "./track.mjs";
import { forwardVectorFromQuat } from "./geometry.mjs";

const LAYER_SHIFT = 4;
const LAYER_MASK = (1 << LAYER_SHIFT) - 1;
const LAYER_MULT = 1 << LAYER_SHIFT;

const UP_NY = 0.25;

function rotate(v, i, q, ox, oy, oz) {
  const ax = v[i], ay = v[i + 1], az = v[i + 2];
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * az - qz * ay);
  const ty = 2 * (qz * ax - qx * az);
  const tz = 2 * (qx * ay - qy * ax);
  return [
    ax + qw * tx + (qy * tz - qz * ty) + ox,
    ay + qw * ty + (qz * tx - qx * tz) + oy,
    az + qw * tz + (qx * ty - qy * tx) + oz,
  ];
}

/**
 * Rasterise every drivable (upward-facing) triangle into a grid of height layers.
 * Each grid cell keeps the distinct surface heights above it, so bridges and
 * underpasses stay separate routes instead of collapsing onto one height.
 */
export function buildRoadGrid(sim, track, { cell = 1.0, layerTol = 0.45, maxLayers = 12, minClearance = 2 } = {}) {
  const tris = [];
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const p of track.parts) {
    const meta = sim.partMetaById.get(p.id);
    if (!meta || meta.vertices.length < 9) continue;
    const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
    const ox = p.x * PART_SIZE, oy = p.y * PART_SIZE, oz = p.z * PART_SIZE;
    const v = meta.vertices;
    for (let i = 0; i + 8 < v.length; i += 9) {
      const a = rotate(v, i, q, ox, oy, oz);
      const b = rotate(v, i + 3, q, ox, oy, oz);
      const c = rotate(v, i + 6, q, ox, oy, oz);
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const mag = Math.hypot(nx, ny, nz);
      if (mag < 1e-4 || ny / mag <= UP_NY) continue;
      tris.push([a, b, c]);
      for (const vtx of [a, b, c]) {
        if (vtx[0] < minX) minX = vtx[0];
        if (vtx[0] > maxX) maxX = vtx[0];
        if (vtx[2] < minZ) minZ = vtx[2];
        if (vtx[2] > maxZ) maxZ = vtx[2];
      }
    }
  }

  const walls = [];
  for (const p of track.parts) {
    const meta = sim.partMetaById.get(p.id);
    if (!meta || meta.vertices.length < 9) continue;
    const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
    const ox0 = p.x * PART_SIZE, oy0 = p.y * PART_SIZE, oz0 = p.z * PART_SIZE;
    const v = meta.vertices;
    for (let i = 0; i + 8 < v.length; i += 9) {
      const a = rotate(v, i, q, ox0, oy0, oz0);
      const b = rotate(v, i + 3, q, ox0, oy0, oz0);
      const c = rotate(v, i + 6, q, ox0, oy0, oz0);
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const mag = Math.hypot(nx, ny, nz);
      if (mag < 1e-4 || Math.abs(ny / mag) > 0.25) continue;
      const ymin = Math.min(a[1], b[1], c[1]);
      const ymax = Math.max(a[1], b[1], c[1]);
      if (ymax - ymin < 0.35) continue;
      walls.push([a, b, c, ymin, ymax]);
    }
  }

  const pad = 4;
  const ox = minX - pad, oz = minZ - pad;
  const W = Math.ceil((maxX - minX + 2 * pad) / cell) + 1;
  const H = Math.ceil((maxZ - minZ + 2 * pad) / cell) + 1;
  const cells = new Map();

  for (const [a, b, c] of tris) {
    const ax0 = Math.min(a[0], b[0], c[0]), ax1 = Math.max(a[0], b[0], c[0]);
    const az0 = Math.min(a[2], b[2], c[2]), az1 = Math.max(a[2], b[2], c[2]);
    const px0 = Math.max(0, Math.floor((ax0 - ox) / cell));
    const px1 = Math.min(W - 1, Math.floor((ax1 - ox) / cell));
    const pz0 = Math.max(0, Math.floor((az0 - oz) / cell));
    const pz1 = Math.min(H - 1, Math.floor((az1 - oz) / cell));
    const d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
    if (Math.abs(d) < 1e-9) continue;
    for (let pz = pz0; pz <= pz1; pz++) {
      for (let px = px0; px <= px1; px++) {
        const wx = ox + (px + 0.5) * cell;
        const wz = oz + (pz + 0.5) * cell;
        const l1 = ((b[2] - c[2]) * (wx - c[0]) + (c[0] - b[0]) * (wz - c[2])) / d;
        const l2 = ((c[2] - a[2]) * (wx - c[0]) + (a[0] - c[0]) * (wz - c[2])) / d;
        const l3 = 1 - l1 - l2;
        if (l1 < -0.02 || l2 < -0.02 || l3 < -0.02) continue;
        const y = l1 * a[1] + l2 * b[1] + l3 * c[1];
        const key = pz * W + px;
        let layers = cells.get(key);
        if (!layers) cells.set(key, (layers = []));
        let found = false;
        for (let k = 0; k < layers.length; k++) {
          if (Math.abs(layers[k] - y) <= layerTol) {
            layers[k] = Math.max(layers[k], y);
            found = true;
            break;
          }
        }
        if (!found && layers.length < maxLayers) layers.push(y);
      }
    }
  }
  for (const layers of cells.values()) layers.sort((a2, b2) => a2 - b2);

  const wallSpans = new Map();
  for (const [a, b, c, ymin, ymax] of walls) {
    const px0 = Math.max(0, Math.floor((Math.min(a[0], b[0], c[0]) - ox) / cell));
    const px1 = Math.min(W - 1, Math.floor((Math.max(a[0], b[0], c[0]) - ox) / cell));
    const pz0 = Math.max(0, Math.floor((Math.min(a[2], b[2], c[2]) - oz) / cell));
    const pz1 = Math.min(H - 1, Math.floor((Math.max(a[2], b[2], c[2]) - oz) / cell));
    const d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
    if (Math.abs(d) < 1e-9) continue;
    for (let pz = pz0; pz <= pz1; pz++) {
      for (let px = px0; px <= px1; px++) {
        const wx = ox + (px + 0.5) * cell;
        const wz = oz + (pz + 0.5) * cell;
        const l1 = ((b[2] - c[2]) * (wx - c[0]) + (c[0] - b[0]) * (wz - c[2])) / d;
        const l2 = ((c[2] - a[2]) * (wx - c[0]) + (a[0] - c[0]) * (wz - c[2])) / d;
        if (l1 < -0.02 || l2 < -0.02 || 1 - l1 - l2 < -0.02) continue;
        const key = pz * W + px;
        let spans = wallSpans.get(key);
        if (!spans) wallSpans.set(key, (spans = []));
        spans.push([ymin, ymax]);
      }
    }
  }

  // a drivable surface is unusable where a solid vertical face stands on it
  for (const [key, layers] of cells) {
    const spans = wallSpans.get(key);
    if (!spans) continue;
    const keep = layers.filter((y) => !spans.some(([lo, hi]) => hi > y + 0.15 && lo < y + 1.6));
    if (keep.length === layers.length) continue;
    if (keep.length) cells.set(key, keep);
    else cells.delete(key);
  }

  const wide = minClearance > 0 ? erodeNarrow(cells, W, H, minClearance) : cells;
  const grid = { cell, ox, oz, W, H, cells: wide, triCount: tris.length, rawCells: cells, wallSpans };
  grid.components = computeComponents(grid, 0.7);
  grid.airLinks = buildAirLinks(grid, { maxGap: 40, maxDrop: 30, maxRise: 5.0, riseMinRun: 10, penalty: 5.0 });
  return grid;
}



/**
 * Drop surfaces narrower than a car. Wall tops are up-facing 1 m ribbons that look
 * drivable to the raster but cannot be driven; eroding with a clearance kernel
 * removes them while keeping real road.
 */
export function erodeNarrow(cells, W, H, radius = 2, maxDy = 0.6) {
  const out = new Map();
  for (const [key, layers] of cells) {
    const px = key % W, pz = (key - px) / W;
    const keep = [];
    for (const y of layers) {
      let ok = true;
      for (let dz = -radius; dz <= radius && ok; dz++) {
        for (let dx = -radius; dx <= radius && ok; dx++) {
          const nx = px + dx, nz = pz + dz;
          if (nx < 0 || nz < 0 || nx >= W || nz >= H) { ok = false; break; }
          const nl = cells.get(nz * W + nx);
          if (!nl) { ok = false; break; }
          let found = false;
          for (const ny of nl) if (Math.abs(ny - y) <= maxDy) { found = true; break; }
          if (!found) ok = false;
        }
      }
      if (ok) keep.push(y);
    }
    if (keep.length) out.set(key, keep);
  }
  return out;
}

const DIRS8 = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];

/**
 * Connected drivable components under a climbable-slope rule. A 5 m block face is a
 * wall, a ramp is a route, so separate components are surfaces that are only
 * reachable by jumping or dropping.
 */
export function computeComponents(grid, maxSlope = 0.7) {
  const { cell, W, H, cells } = grid;
  const labels = new Int32Array(W * H * LAYER_MULT).fill(-1);
  const info = [];
  let next = 0;
  for (const [key, layers] of cells) {
    for (let li = 0; li < layers.length; li++) {
      const startId = key * LAYER_MULT + li;
      if (labels[startId] !== -1) continue;
      const stack = [startId];
      labels[startId] = next;
      let size = 0;
      while (stack.length) {
        const id = stack.pop();
        size++;
        const k = id >> LAYER_SHIFT, l = id & LAYER_MASK;
        const px = k % W, pz = (k - px) / W;
        const y = cells.get(k)[l];
        for (const [dx, dz] of DIRS8) {
          const nx = px + dx, nz = pz + dz;
          if (nx < 0 || nz < 0 || nx >= W || nz >= H) continue;
          const nLayers = cells.get(nz * W + nx);
          if (!nLayers) continue;
          const horiz = cell * Math.hypot(dx, dz);
          for (let j = 0; j < nLayers.length; j++) {
            const nid = (nz * W + nx) * LAYER_MULT + j;
            if (labels[nid] !== -1 || Math.abs(nLayers[j] - y) > maxSlope * horiz) continue;
            labels[nid] = next;
            stack.push(nid);
          }
        }
      }
      info.push({ id: next, size });
      next++;
    }
  }
  return { labels, info };
}

/**
 * Edges across genuine gaps (jumps, drops, launch ramps) so a route can leave one
 * disconnected component and land on another the way the car actually would.
 */
export function buildAirLinks(grid, { maxGap = 26, minGap = 1.2, maxDrop = 9, maxRise = 4, riseMinRun = 8, penalty = 3.0, bucket = 8 } = {}) {
  const { cell, ox, oz, W, H, cells, components } = grid;
  const links = new Map();
  const buckets = new Map();
  const bkey = (bx, bz) => bx * 100000 + bz;

  const boundary = [];
  for (const [key, layers] of cells) {
    const px = key % W, pz = (key - px) / W;
    let open = false;
    for (const [dx, dz] of DIRS8) {
      const nx = px + dx, nz = pz + dz;
      if (nx < 0 || nz < 0 || nx >= W || nz >= H) { open = true; break; }
      if (!cells.has(nz * W + nx)) { open = true; break; }
    }
    if (!open) continue;
    for (let li = 0; li < layers.length; li++) {
      boundary.push({ id: key * LAYER_MULT + li, px, pz, y: layers[li], comp: components.labels[key * LAYER_MULT + li] });
    }
  }

  for (const b of boundary) {
    const bx = Math.floor((ox + (b.px + 0.5) * cell) / bucket);
    const bz = Math.floor((oz + (b.pz + 0.5) * cell) / bucket);
    const k = bkey(bx, bz);
    if (!buckets.has(k)) buckets.set(k, []);
    buckets.get(k).push(b);
  }

  const reach = Math.ceil(maxGap / bucket);
  for (const b of boundary) {
    const bx = Math.floor((ox + (b.px + 0.5) * cell) / bucket);
    const bz = Math.floor((oz + (b.pz + 0.5) * cell) / bucket);
    const best = new Map();
    for (let dz = -reach; dz <= reach; dz++) {
      for (let dx = -reach; dx <= reach; dx++) {
        const list = buckets.get(bkey(bx + dx, bz + dz));
        if (!list) continue;
        for (const o of list) {
          if (o.comp === b.comp) continue;
          const horiz = Math.hypot(o.px - b.px, o.pz - b.pz) * cell;
          if (horiz < minGap || horiz > maxGap) continue;
          const dy = o.y - b.y;
          if (dy < -maxDrop || dy > maxRise) continue;
          // a rising link must be a real launch: no free hops up a wall
          if (dy > 0.5 && horiz < riseMinRun) continue;
          const score = horiz + 2 * Math.abs(dy);
          const cur = best.get(o.comp);
          if (!cur || score < cur.score) best.set(o.comp, { id: o.id, horiz, dy, score });
        }
      }
    }
    for (const { id, horiz, dy } of best.values()) {
      const cost = penalty * Math.hypot(horiz, dy);
      if (!links.has(b.id)) links.set(b.id, []);
      links.get(b.id).push([id, cost]);
    }
  }
  return links;
}

class MinHeap {
  constructor(capacity = 1 << 16) {
    this.k = new Float64Array(capacity);
    this.v = new Int32Array(capacity);
    this.n = 0;
  }
  push(key, val) {
    if (this.n === this.k.length) {
      const k = new Float64Array(this.k.length * 2);
      k.set(this.k);
      this.k = k;
      const v = new Int32Array(this.v.length * 2);
      v.set(this.v);
      this.v = v;
    }
    let i = this.n++;
    this.k[i] = key;
    this.v[i] = val;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.k[p] <= this.k[i]) break;
      const tk = this.k[p], tv = this.v[p];
      this.k[p] = this.k[i]; this.v[p] = this.v[i];
      this.k[i] = tk; this.v[i] = tv;
      i = p;
    }
  }
  pop() {
    if (this.n === 0) return -1;
    const top = this.v[0];
    this.n--;
    if (this.n > 0) {
      this.k[0] = this.k[this.n];
      this.v[0] = this.v[this.n];
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < this.n && this.k[l] < this.k[m]) m = l;
        if (r < this.n && this.k[r] < this.k[m]) m = r;
        if (m === i) break;
        const tk = this.k[m], tv = this.v[m];
        this.k[m] = this.k[i]; this.v[m] = this.v[i];
        this.k[i] = tk; this.v[i] = tv;
        i = m;
      }
    }
    return top;
  }
}

/**
 * Shortest physically drivable route between two world points.
 * `maxSlope` is the climbable rise/run limit (0.7 ~= 35 degrees).
 */
export function planRoute(grid, from, to, { maxSlope = 0.7, heightPenalty = 2.5, anchorRadius = 14 } = {}) {
  const { cell, ox, oz, W, H, cells, airLinks, components } = grid;
  const nodeId = (key, layer) => key * LAYER_MULT + layer;
  const totalNodes = W * H * LAYER_MULT;
  const dist = new Float64Array(totalNodes).fill(Infinity);
  const prev = new Int32Array(totalNodes).fill(-1);
  const done = new Uint8Array(totalNodes);

  // Gate detectors float above the road, so anchor to the nearby cell that belongs to
  // the largest drivable component (the road network) at the closest sensible height.
  const sizeOf = components ? components.info.map((c) => c.size) : null;
  const nearestCell = (pt) => {
    const px = Math.floor((pt[0] - ox) / cell);
    const pz = Math.floor((pt[2] - oz) / cell);
    const radius = Math.max(4, Math.round(anchorRadius / cell));
    let best = null;
    for (let dz = -radius; dz <= radius; dz++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const cx = px + dx, cz = pz + dz;
        if (cx < 0 || cz < 0 || cx >= W || cz >= H) continue;
        const key = cz * W + cx;
        const layers = cells.get(key);
        if (!layers) continue;
        const horiz = Math.hypot(dx, dz) * cell;
        for (let k = 0; k < layers.length; k++) {
          const dy = Math.abs(layers[k] - pt[1]);
          if (dy > 6) continue;
          const comp = components ? components.labels[key * LAYER_MULT + k] : 0;
          const size = sizeOf ? sizeOf[comp] : 0;
          const score = -Math.log2(Math.max(1, size)) * 6 + horiz + dy * 1.5;
          if (!best || score < best.score) best = { key, layer: k, y: layers[k], score };
        }
      }
    }
    return best;
  };

  const src = nearestCell(from);
  const dst = nearestCell(to);
  if (!src || !dst) throw new Error("route planning: start or finish is not on a drivable cell");

  const heap = new MinHeap(totalNodes);
  const srcId = nodeId(src.key, src.layer);
  dist[srcId] = 0;
  heap.push(0, srcId);

  const DIRS = DIRS8;
  const relax = (fromId, toId, w) => {
    if (done[toId]) return;
    const nd = dist[fromId] + w;
    if (nd < dist[toId]) {
      dist[toId] = nd;
      prev[toId] = fromId;
      heap.push(nd, toId);
    }
  };
  while (heap.n > 0) {
    const id = heap.pop();
    if (done[id]) continue;
    done[id] = 1;
    if (id === nodeId(dst.key, dst.layer)) break;
    const key = id >> LAYER_SHIFT, layer = id & LAYER_MASK;
    const px = key % W, pz = (key - px) / W;
    const layers = cells.get(key);
    if (!layers || layer >= layers.length) continue;
    const y = layers[layer];
    for (const [dx, dz] of DIRS) {
      const nx = px + dx, nz = pz + dz;
      if (nx < 0 || nz < 0 || nx >= W || nz >= H) continue;
      const nkey = nz * W + nx;
      const nLayers = cells.get(nkey);
      if (!nLayers) continue;
      const horiz = cell * Math.hypot(dx, dz);
      for (let k = 0; k < nLayers.length; k++) {
        const dy = Math.abs(nLayers[k] - y);
        if (dy > maxSlope * horiz) continue;
        relax(id, nodeId(nkey, k), horiz + heightPenalty * dy);
      }
    }
    const air = airLinks && airLinks.get(id);
    if (air) for (const [toId, w] of air) relax(id, toId, w);
  }

  const dstId = nodeId(dst.key, dst.layer);
  if (!isFinite(dist[dstId])) throw new Error("route planning: no drivable route found");
  const raw = [];
  for (let cur = dstId; cur !== -1; cur = prev[cur]) {
    const key = cur >> LAYER_SHIFT, layer = cur & LAYER_MASK;
    const px = key % W, pz = (key - px) / W;
    raw.push([ox + (px + 0.5) * cell, cells.get(key)[layer], oz + (pz + 0.5) * cell]);
    if (cur === srcId) break;
  }
  raw.reverse();
  return { points: raw, cost: dist[dstId] };
}

function chaikin(points, passes = 1) {
  let pts = points;
  for (let p = 0; p < passes; p++) {
    const next = [pts[0]];
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      next.push([
        0.75 * a[0] + 0.25 * b[0],
        0.75 * a[1] + 0.25 * b[1],
        0.75 * a[2] + 0.25 * b[2],
      ]);
      next.push([
        0.25 * a[0] + 0.75 * b[0],
        0.25 * a[1] + 0.75 * b[1],
        0.25 * a[2] + 0.75 * b[2],
      ]);
    }
    next.push(pts[pts.length - 1]);
    pts = next;
  }
  return pts;
}

function resample(points, spacing) {
  const out = [points[0]];
  let carry = 0;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    const seg = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    if (seg < 1e-9) continue;
    let t = spacing - carry;
    while (t <= seg) {
      const frac = t / seg;
      out.push([
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
      ]);
      t += spacing;
    }
    carry = seg - (t - spacing);
  }
  const last = points[points.length - 1];
  const tail = out[out.length - 1];
  if (Math.hypot(last[0] - tail[0], last[1] - tail[1], last[2] - tail[2]) > spacing * 0.25) out.push(last);
  return out;
}

/** Snap a point onto the drivable surface directly below it. */
export function snapToSurface(raycaster, p, up = 3.0, down = 8.0) {
  const hit = raycaster.raycast(p[0], p[1] + up, p[2], 0, -1, 0, up + down);
  return hit >= 0 ? p[1] + up - hit : p[1];
}

/**
 * Full anchored route: start -> checkpoints (in order) -> finish, smoothed,
 * arc-length resampled, height-snapped, with arc positions of every gate.
 */
export function buildTrackPath(sim, track, raycaster, {
  cell = 1.0,
  spacing = 2.0,
  maxSlope = 0.7,
  gates = true,
  grid = null,
} = {}) {
  const g = grid || buildRoadGrid(sim, track, { cell });
  const vec = (p) => (Array.isArray(p) ? p : [p.x, p.y, p.z]);
  const anchors = [vec(track.startTransform.position)];
  if (gates) {
    for (const cp of track.checkpoints) anchors.push(vec(cp));
    for (const f of track.finishes) anchors.push(vec(f));
  } else if (track.finishes.length) {
    anchors.push(vec(track.finishes[0]));
  }

  let raw = [];
  for (let i = 0; i < anchors.length - 1; i++) {
    const seg = planRoute(g, anchors[i], anchors[i + 1], { maxSlope });
    raw.push(...(i === 0 ? seg.points : seg.points.slice(1)));
  }

  let pts = chaikin(raw, 1);
  pts = resample(pts, spacing);
  // Snap to the real surface only when it agrees with the routed height: over a jump
  // the straight-line interpolation can run a long way above or below the road.
  pts = pts.map((p) => {
    const snapped = snapToSurface(raycaster, p, 2.5, 6);
    return [p[0], Math.abs(snapped - p[1]) <= 2.0 ? snapped : p[1], p[2]];
  });
  // drop near-duplicate samples so arc length and curvature stay meaningful
  pts = pts.filter((p, i) => i === 0 || Math.hypot(
    p[0] - pts[i - 1][0], p[1] - pts[i - 1][1], p[2] - pts[i - 1][2]
  ) > 0.4);

  // keep the path from cutting across a step the car cannot climb
  for (let i = 1; i < pts.length; i++) {
    const dy = pts[i][1] - pts[i - 1][1];
    if (Math.abs(dy) > 1.2) pts[i][1] = pts[i - 1][1] + Math.sign(dy) * 1.2;
  }

  const n = pts.length;
  const curvature = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const a = pts[Math.max(0, i - 2)], b = pts[i], c = pts[Math.min(n - 1, i + 2)];
    const ax = b[0] - a[0], az = b[2] - a[2];
    const bx = c[0] - b[0], bz = c[2] - b[2];
    const la = Math.hypot(ax, az) || 1, lb = Math.hypot(bx, bz) || 1;
    const cross = (ax * bz - az * bx) / (la * lb);
    const ang = Math.asin(Math.max(-1, Math.min(1, cross)));
    const mid = Math.hypot((c[0] - a[0]), (c[2] - a[2])) || 1;
    curvature[i] = Math.abs(ang) / (mid / 2);
  }
  curvature[0] = curvature[1] || 0;
  curvature[n - 1] = curvature[n - 2] || 0;

  const widths = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1);
    const tx = pts[i1][0] - pts[i0][0], tz = pts[i1][2] - pts[i0][2];
    const tm = Math.hypot(tx, tz) || 1;
    const lx = -tz / tm, lz = tx / tm;
    widths[i * 2] = raycaster.raycast(pts[i][0], pts[i][1] + 0.6, pts[i][2], lx, 0, lz, 30);
    widths[i * 2 + 1] = raycaster.raycast(pts[i][0], pts[i][1] + 0.6, pts[i][2], -lx, 0, -lz, 30);
  }

  const nearestIndex = (p) => {
    let best = 0, bd = Infinity;
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(pts[i][0] - p[0], pts[i][2] - p[2]);
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  };

  const gateIdx = [];
  if (gates) {
    for (const cp of track.checkpoints) gateIdx.push(nearestIndex(vec(cp)));
    for (const f of track.finishes) gateIdx.push(nearestIndex(vec(f)));
  }

  return {
    track: null,
    spacing,
    points: pts,
    totalLength: (n - 1) * spacing,
    curvature: Array.from(curvature),
    widths: Array.from(widths),
    gateIndex: gateIdx,
    startForward: forwardVectorFromQuat(track.startTransform.quaternion),
    gridInfo: { cell: g.cell, W: g.W, H: g.H, tris: g.triCount, cells: g.cells.size },
  };
}
