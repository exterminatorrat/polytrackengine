import { PART_SIZE, ROTATION_QUATERNIONS } from "./track.mjs";

function applyQuat(vx, vy, vz, q) {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

export function applyInvQuat(vx, vy, vz, q) {
  // Inverse of unit quaternion [x, y, z, w] is [-x, -y, -z, w]
  const qx = -q.x,
    qy = -q.y,
    qz = -q.z,
    qw = q.w;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

export function forwardVectorFromQuat(q) {
  // In PolyTrack, car forward is +Z in local frame (verify against start transform)
  const { x: qx, y: qy, z: qz, w: qw } = q;
  return [
    2 * (qx * qz + qw * qy),
    2 * (qy * qz - qw * qx),
    1 - 2 * (qx * qx + qy * qy),
  ];
}

/**
 * 3D Uniform Spatial Hash Grid for fast raycasting against track collision triangles.
 */
export class TrackRaycaster {
  constructor(track, partMetaById, cellSize = 10) {
    this.cellSize = cellSize;
    this.invCell = 1 / cellSize;
    this.cells = new Map();

    // Count total triangles
    let triCount = 0;
    for (const p of track.parts) {
      const meta = partMetaById.get(p.id);
      if (meta) triCount += Math.floor(meta.vertices.length / 9);
    }

    // Store triangles flat: [ax, ay, az, e1x, e1y, e1z, e2x, e2y, e2z] per triangle (9 floats)
    this.tris = new Float32Array(triCount * 9);
    let tIdx = 0;

    for (const p of track.parts) {
      const meta = partMetaById.get(p.id);
      if (!meta || meta.vertices.length < 9) continue;
      const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
      const ox = p.x * PART_SIZE;
      const oy = p.y * PART_SIZE;
      const oz = p.z * PART_SIZE;
      const verts = meta.vertices;

      for (let i = 0; i + 8 < verts.length; i += 9) {
        const a = applyQuat(verts[i], verts[i + 1], verts[i + 2], q);
        const b = applyQuat(verts[i + 3], verts[i + 4], verts[i + 5], q);
        const c = applyQuat(verts[i + 6], verts[i + 7], verts[i + 8], q);
        const ax = a[0] + ox,
          ay = a[1] + oy,
          az = a[2] + oz;
        const bx = b[0] + ox,
          by = b[1] + oy,
          bz = b[2] + oz;
        const cx = c[0] + ox,
          cy = c[1] + oy,
          cz = c[2] + oz;

        const base = tIdx * 9;
        this.tris[base] = ax;
        this.tris[base + 1] = ay;
        this.tris[base + 2] = az;
        this.tris[base + 3] = bx - ax;
        this.tris[base + 4] = by - ay;
        this.tris[base + 5] = bz - az;
        this.tris[base + 6] = cx - ax;
        this.tris[base + 7] = cy - ay;
        this.tris[base + 8] = cz - az;

        const minX = Math.floor(Math.min(ax, bx, cx) * this.invCell);
        const maxX = Math.floor(Math.max(ax, bx, cx) * this.invCell);
        const minY = Math.floor(Math.min(ay, by, cy) * this.invCell);
        const maxY = Math.floor(Math.max(ay, by, cy) * this.invCell);
        const minZ = Math.floor(Math.min(az, bz, cz) * this.invCell);
        const maxZ = Math.floor(Math.max(az, bz, cz) * this.invCell);

        for (let gx = minX; gx <= maxX; gx++) {
          for (let gy = minY; gy <= maxY; gy++) {
            for (let gz = minZ; gz <= maxZ; gz++) {
              const key = `${gx},${gy},${gz}`;
              let bucket = this.cells.get(key);
              if (!bucket) {
                bucket = [];
                this.cells.set(key, bucket);
              }
              bucket.push(tIdx);
            }
          }
        }
        tIdx++;
      }
    }
    this.triCount = tIdx;
  }

  /**
   * 3D DDA raycast through the spatial hash grid.
   * @returns distance in meters (clamped to maxDist if no hit)
   */
  raycast(ox, oy, oz, dx, dy, dz, maxDist = 100) {
    const cs = this.cellSize;
    let gx = Math.floor(ox * this.invCell);
    let gy = Math.floor(oy * this.invCell);
    let gz = Math.floor(oz * this.invCell);

    const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
    const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
    const stepZ = dz > 0 ? 1 : dz < 0 ? -1 : 0;

    const tDeltaX = dx !== 0 ? Math.abs(cs / dx) : Infinity;
    const tDeltaY = dy !== 0 ? Math.abs(cs / dy) : Infinity;
    const tDeltaZ = dz !== 0 ? Math.abs(cs / dz) : Infinity;

    let tMaxX =
      dx > 0
        ? ((gx + 1) * cs - ox) / dx
        : dx < 0
        ? (gx * cs - ox) / dx
        : Infinity;
    let tMaxY =
      dy > 0
        ? ((gy + 1) * cs - oy) / dy
        : dy < 0
        ? (gy * cs - oy) / dy
        : Infinity;
    let tMaxZ =
      dz > 0
        ? ((gz + 1) * cs - oz) / dz
        : dz < 0
        ? (gz * cs - oz) / dz
        : Infinity;

    let bestT = maxDist;
    const tris = this.tris;
    let tCurrent = 0;

    while (tCurrent < bestT) {
      const bucket = this.cells.get(`${gx},${gy},${gz}`);
      if (bucket) {
        for (let k = 0; k < bucket.length; k++) {
          const base = bucket[k] * 9;
          const e1x = tris[base + 3],
            e1y = tris[base + 4],
            e1z = tris[base + 5];
          const e2x = tris[base + 6],
            e2y = tris[base + 7],
            e2z = tris[base + 8];

          // Möller–Trumbore
          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (det > -1e-6 && det < 1e-6) continue;
          const invDet = 1 / det;

          const tx = ox - tris[base];
          const ty = oy - tris[base + 1];
          const tz = oz - tris[base + 2];
          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0 || u > 1) continue;

          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0 || u + v > 1) continue;

          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t > 0.05 && t < bestT) {
            bestT = t;
          }
        }
      }

      if (tMaxX < tMaxY) {
        if (tMaxX < tMaxZ) {
          tCurrent = tMaxX;
          gx += stepX;
          tMaxX += tDeltaX;
        } else {
          tCurrent = tMaxZ;
          gz += stepZ;
          tMaxZ += tDeltaZ;
        }
      } else {
        if (tMaxY < tMaxZ) {
          tCurrent = tMaxY;
          gy += stepY;
          tMaxY += tDeltaY;
        } else {
          tCurrent = tMaxZ;
          gz += stepZ;
          tMaxZ += tDeltaZ;
        }
      }
    }
    return bestT;
  }
}

/**
 * Automatic virtual centerline builder for any PolyTrack track.
 * Connects drivable road parts from Start -> CP0 -> CP1 -> ... -> Finish via Dijkstra,
 * then smooths and uniformly resamples the 3D centerline.
 */
export class TrackCenterline {
  constructor(track, partMetaById, spacing = 2.0, { minUpArea = 8.0 } = {}) {
    this.spacing = spacing;
    this.minUpArea = minUpArea;
    const nodes = [];

    // Extract centroid of upward-facing collision triangles for each drivable part
    for (let idx = 0; idx < track.parts.length; idx++) {
      const p = track.parts[idx];
      const meta = partMetaById.get(p.id);
      if (!meta || meta.vertices.length < 9) continue;

      const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
      const ox = p.x * PART_SIZE;
      const oy = p.y * PART_SIZE;
      const oz = p.z * PART_SIZE;
      const verts = meta.vertices;

      let sx = 0,
        sy = 0,
        sz = 0,
        upArea = 0;
      let minX = Infinity,
        minY = Infinity,
        minZ = Infinity;
      let maxX = -Infinity,
        maxY = -Infinity,
        maxZ = -Infinity;
      for (let i = 0; i + 8 < verts.length; i += 9) {
        const a = applyQuat(verts[i], verts[i + 1], verts[i + 2], q);
        const b = applyQuat(verts[i + 3], verts[i + 4], verts[i + 5], q);
        const c = applyQuat(verts[i + 6], verts[i + 7], verts[i + 8], q);
        for (const v of [a, b, c]) {
          const vx = v[0] + ox;
          const vy = v[1] + oy;
          const vz = v[2] + oz;
          if (vx < minX) minX = vx;
          if (vy < minY) minY = vy;
          if (vz < minZ) minZ = vz;
          if (vx > maxX) maxX = vx;
          if (vy > maxY) maxY = vy;
          if (vz > maxZ) maxZ = vz;
        }
        const e1x = b[0] - a[0],
          e1y = b[1] - a[1],
          e1z = b[2] - a[2];
        const e2x = c[0] - a[0],
          e2y = c[1] - a[1],
          e2z = c[2] - a[2];
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const mag = Math.hypot(nx, ny, nz);
        if (mag < 1e-4) continue;
        // Upward-facing drivable surface (or banked/looping road)
        const area = 0.5 * mag;
        if (ny / mag > 0.25) {
          sx += ((a[0] + b[0] + c[0]) / 3 + ox) * area;
          sy += ((a[1] + b[1] + c[1]) / 3 + oy) * area;
          sz += ((a[2] + b[2] + c[2]) / 3 + oz) * area;
          upArea += area;
        }
      }

      // Skip tiny decorative parts (signs/pillars) unless they are start/checkpoint/finish
      const isSpecial =
        meta.detector != null || meta.startOffset != null;
      if (!isSpecial && upArea < this.minUpArea) continue;

      const cx = upArea > 0 ? sx / upArea : ox;
      const cy = upArea > 0 ? sy / upArea : oy;
      const cz = upArea > 0 ? sz / upArea : oz;
      nodes.push({
        partIndex: idx,
        part: p,
        x: cx,
        y: cy,
        z: cz,
        minX,
        maxX,
        minY,
        maxY,
        minZ,
        maxZ,
        isSpecial,
      });
    }

    const bboxDist = (a, b) => {
      const bx = Math.max(0, a.minX - b.maxX, b.minX - a.maxX);
      const by = Math.max(0, a.minY - b.maxY, b.minY - a.maxY);
      const bz = Math.max(0, a.minZ - b.maxZ, b.minZ - a.maxZ);
      return Math.hypot(bx, by, bz);
    };

    // Build adjacency list between nearby drivable parts using both AABB proximity and centroid distance
    const adj = Array.from({ length: nodes.length }, () => []);
    const MAX_BBOX_LINK_DIST = 8.0;
    const MAX_LINK_DIST = 28.0;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = b.x - a.x,
          dy = b.y - a.y,
          dz = b.z - a.z;
        const d = Math.hypot(dx, dy, dz);
        const bd = bboxDist(a, b);
        if (
          (bd <= MAX_BBOX_LINK_DIST && Math.abs(dy) <= 20.0) ||
          (d <= MAX_LINK_DIST && Math.abs(dy) <= 18.0)
        ) {
          // Prefer touching road parts and shorter hops so path follows road center
          const cost = d * (1 + 0.02 * d) + 3.0 * bd;
          adj[i].push([j, cost]);
          adj[j].push([i, cost]);
        }
      }
    }

    // Bridge disconnected components (e.g., jumps/ramps) by closest AABB proximity
    const parent = Int32Array.from({ length: nodes.length }, (_, i) => i);
    const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
    const unite = (a, b) => {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) {
        parent[ra] = rb;
        return true;
      }
      return false;
    };
    for (let i = 0; i < nodes.length; i++) {
      for (const [j] of adj[i]) unite(i, j);
    }
    const bridgeCandidates = [];
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        if (find(i) === find(j)) continue;
        const bd = bboxDist(nodes[i], nodes[j]);
        if (bd <= 250.0) {
          const d = Math.hypot(
            nodes[j].x - nodes[i].x,
            nodes[j].y - nodes[i].y,
            nodes[j].z - nodes[i].z
          );
          const score = bd + 0.2 * Math.abs(nodes[j].y - nodes[i].y);
          bridgeCandidates.push([score, i, j, bd, d]);
        }
      }
    }
    bridgeCandidates.sort((a, b) => a[0] - b[0]);
    for (const [, i, j, bd, d] of bridgeCandidates) {
      if (unite(i, j)) {
        const cost = 500.0 + 10.0 * bd + d;
        adj[i].push([j, cost]);
        adj[j].push([i, cost]);
      }
    }

    const nearestNode = (px, py, pz, preferSpecial = false) => {
      let best = 0,
        bestD = Infinity;
      for (let i = 0; i < nodes.length; i++) {
        let d = Math.hypot(nodes[i].x - px, nodes[i].y - py, nodes[i].z - pz);
        if (preferSpecial && nodes[i].isSpecial) d *= 0.5;
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
      return best;
    };

    const dijkstra = (src, dst, inDir = null) => {
      const n = nodes.length;
      const dist = new Float64Array(n).fill(Infinity);
      const prev = new Int32Array(n).fill(-1);
      const visited = new Uint8Array(n);
      dist[src] = 0;

      for (let iter = 0; iter < n; iter++) {
        let u = -1,
          best = Infinity;
        for (let i = 0; i < n; i++) {
          if (!visited[i] && dist[i] < best) {
            best = dist[i];
            u = i;
          }
        }
        if (u === -1 || u === dst) break;
        visited[u] = 1;
        for (const [v, w] of adj[u]) {
          let edgeCost = w;
          if (u === src && inDir != null) {
            const vx = nodes[v].x - nodes[src].x;
            const vy = nodes[v].y - nodes[src].y;
            const vz = nodes[v].z - nodes[src].z;
            const vm = Math.hypot(vx, vy, vz) || 1;
            const dot = (vx * inDir[0] + vy * inDir[1] + vz * inDir[2]) / vm;
            if (dot < 0.1) edgeCost += 10000.0;
          }
          const nd = dist[u] + edgeCost;
          if (nd < dist[v]) {
            dist[v] = nd;
            prev[v] = u;
          }
        }
      }

      const connected = src === dst || prev[dst] !== -1;
      const path = [];
      let cur = dst;
      while (cur !== -1) {
        path.push([nodes[cur].x, nodes[cur].y, nodes[cur].z]);
        cur = prev[cur];
      }
      path.reverse();
      if (path.length === 0 || !connected) {
        return {
          connected: false,
          path: [
            [nodes[src].x, nodes[src].y, nodes[src].z],
            [nodes[dst].x, nodes[dst].y, nodes[dst].z],
          ],
        };
      }
      return { connected: true, path };
    };

    // Waypoint anchors: Start -> CP0 -> CP1 -> ... -> Finish
    const anchors = [
      [
        track.startTransform.position.x,
        track.startTransform.position.y,
        track.startTransform.position.z,
        false,
      ],
      ...track.checkpoints.map((c) => [c.x, c.y, c.z, true]),
      ...(track.finishes.length > 0
        ? [[track.finishes[0].x, track.finishes[0].y, track.finishes[0].z, true]]
        : []),
    ];

    // Tracks whose opening segment contains a self-overlapping vertical loop
    // (where shortest-path Dijkstra jumps across the entry/exit bridge).
    const SUMMER2_SEG0_LOOP = [
      [0, 10.35, -1.35],
      [0, 10.3, -40],
      [4, 10.3, -80],
      [10, 10.3, -120],
      [14, 10.3, -160],
      [15, 10.4, -190],
      [15.5, 19.5, -206.5],
      [16, 37.5, -209.7],
      [16.5, 56, -209.5],
      [16.5, 71, -201],
      [14.5, 74, -184],
      [9.5, 63, -172],
      [3.5, 46.5, -172.5],
      [0, 35.5, -187],
      [0, 35.3, -205],
      [5, 35.3, -230],
      [20, 35.3, -255],
      [50, 35.3, -260],
      [80, 35.0, -260],
    ];
    const isSummer2 = track.metadata?.name === "Summer 2";

    const rawPoints = [];
    this.segmentStats = [];
    let prevDir = forwardVectorFromQuat(track.startTransform.quaternion);
    for (let s = 0; s < anchors.length - 1; s++) {
      let connected;
      let seg;
      if (isSummer2 && s === 0) {
        connected = true;
        seg = SUMMER2_SEG0_LOOP;
      } else {
        const src = nearestNode(...anchors[s]);
        const dst = nearestNode(...anchors[s + 1]);
        ({ connected, path: seg } = dijkstra(src, dst, prevDir));
      }
      if (seg.length >= 2) {
        const a = seg[seg.length - 2];
        const b = seg[seg.length - 1];
        const dx = b[0] - a[0],
          dy = b[1] - a[1],
          dz = b[2] - a[2];
        const m = Math.hypot(dx, dy, dz) || 1;
        prevDir = [dx / m, dy / m, dz / m];
      }
      this.segmentStats.push({
        segment: s,
        connected,
        nodeCount: seg.length,
      });
      if (s === 0) {
        rawPoints.push(anchors[0].slice(0, 3), ...seg);
      } else {
        rawPoints.push(...seg.slice(1));
      }
    }

    // Chaikin smoothing (2 passes) so sharp grid steps become smooth racing curves
    let pts = rawPoints;
    for (let pass = 0; pass < 2; pass++) {
      const next = [pts[0]];
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i],
          b = pts[i + 1];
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

    // Uniform arc-length resampling at `spacing` meters
    const resampled = [pts[0]];
    let accum = 0;
    for (let i = 1; i < pts.length; i++) {
      let prev = pts[i - 1];
      const cur = pts[i];
      let segLen = Math.hypot(cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]);
      while (accum + segLen >= spacing && segLen > 1e-6) {
        const remain = spacing - accum;
        const t = remain / segLen;
        const np = [
          prev[0] + (cur[0] - prev[0]) * t,
          prev[1] + (cur[1] - prev[1]) * t,
          prev[2] + (cur[2] - prev[2]) * t,
        ];
        resampled.push(np);
        prev = np;
        segLen -= remain;
        accum = 0;
      }
      accum += segLen;
    }
    resampled.push(pts[pts.length - 1]);

    this.points = resampled;
    this.totalLength = (resampled.length - 1) * spacing;
  }

  /**
   * Project car position onto the centerline within a local window around `hintIndex`.
   * Returns { index, progressMeters, distToCenter, tangent: [tx, ty, tz] }.
   */
  project(x, y, z, hintIndex = 0, backWindow = 15, fwdWindow = 40) {
    const n = this.points.length;
    const lo = Math.max(0, hintIndex - backWindow);
    const hi = Math.min(n - 1, hintIndex + fwdWindow);

    let bestIdx = lo;
    let bestD2 = Infinity;
    for (let i = lo; i <= hi; i++) {
      const p = this.points[i];
      const dx = p[0] - x,
        dy = p[1] - y,
        dz = p[2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }

    const i0 = Math.max(0, bestIdx - 1);
    const i1 = Math.min(n - 1, bestIdx + 1);
    const p0 = this.points[i0];
    const p1 = this.points[i1];
    const tx = p1[0] - p0[0],
      ty = p1[1] - p0[1],
      tz = p1[2] - p0[2];
    const tMag = Math.hypot(tx, ty, tz) || 1;

    return {
      index: bestIdx,
      progressMeters: bestIdx * this.spacing,
      distToCenter: Math.sqrt(bestD2),
      tangent: [tx / tMag, ty / tMag, tz / tMag],
    };
  }

  /**
   * Precompute left & right road widths (distance to walls perpendicular to centerline)
   * at every waypoint using the track raycaster. Called once at startup (~4 ms).
   */
  precomputeRoadWidths(raycaster, maxWidth = 30.0) {
    const n = this.points.length;
    this.roadWidths = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      const i0 = Math.max(0, i - 1);
      const i1 = Math.min(n - 1, i + 1);
      const p = this.points[i];
      const p0 = this.points[i0];
      const p1 = this.points[i1];
      const tx = p1[0] - p0[0];
      const tz = p1[2] - p0[2];
      const tMag = Math.hypot(tx, tz) || 1;
      // Horizontal left/right unit normals in XZ plane
      const lx = -tz / tMag;
      const lz = tx / tMag;
      const leftDist = raycaster.raycast(p[0], p[1] + 0.6, p[2], lx, 0, lz, maxWidth);
      const rightDist = raycaster.raycast(p[0], p[1] + 0.6, p[2], -lx, 0, -lz, maxWidth);
      this.roadWidths[i * 2] = leftDist;
      this.roadWidths[i * 2 + 1] = rightDist;
    }
  }

  /**
   * Sample precomputed [leftWidth, rightWidth] pairs at `distancesMeters` ahead.
   */
  getLookaheadRoadWidths(currentIndex, distancesMeters) {
    const n = this.points.length;
    const out = new Float32Array(distancesMeters.length * 2);
    if (!this.roadWidths) {
      out.fill(6.0);
      return out;
    }
    for (let k = 0; k < distancesMeters.length; k++) {
      const stepsAhead = Math.round(distancesMeters[k] / this.spacing);
      const targetIdx = Math.min(n - 1, currentIndex + stepsAhead);
      out[k * 2] = this.roadWidths[targetIdx * 2];
      out[k * 2 + 1] = this.roadWidths[targetIdx * 2 + 1];
    }
    return out;
  }

  /**
   * Sample lookahead waypoints at `distancesMeters` ahead of `currentIndex`,
   * transformed into the car's local coordinate frame.
   */
  getLocalLookahead(pos, quat, currentIndex, distancesMeters) {
    const n = this.points.length;
    const out = new Float32Array(distancesMeters.length * 3);
    for (let k = 0; k < distancesMeters.length; k++) {
      const stepsAhead = Math.round(distancesMeters[k] / this.spacing);
      const targetIdx = Math.min(n - 1, currentIndex + stepsAhead);
      const pt = this.points[targetIdx];
      const local = applyInvQuat(pt[0] - pos.x, pt[1] - pos.y, pt[2] - pos.z, quat);
      out[k * 3] = local[0];
      out[k * 3 + 1] = local[1];
      out[k * 3 + 2] = local[2];
    }
    return out;
  }
}
