import zlib from "node:zlib";

export const PART_SIZE = 5;

const BASE62_DECODE = new Int8Array(128).fill(-1);
{
  const alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  for (let i = 0; i < alpha.length; i++) {
    BASE62_DECODE[alpha.charCodeAt(i)] = i;
  }
}

function writeBits(out, bitOffset, bitCount, value, isLast) {
  const byteIndex = bitOffset >> 3;
  while (byteIndex >= out.length) out.push(0);
  const shift = bitOffset & 7;
  out[byteIndex] |= (value << shift) & 255;
  if (shift > 8 - bitCount && !isLast) {
    const nextIdx = byteIndex + 1;
    if (nextIdx >= out.length) out.push(0);
    out[nextIdx] |= value >> (8 - shift);
  }
}

export function decodeBase62(str) {
  let bitOffset = 0;
  const out = [];
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 128) return null;
    const val = BASE62_DECODE[code];
    if (val === -1) return null;
    const isLast = i === str.length - 1;
    if ((~val) & 30) {
      writeBits(out, bitOffset, 6, val, isLast);
      bitOffset += 6;
    } else {
      writeBits(out, bitOffset, 5, val, isLast);
      bitOffset += 5;
    }
  }
  return new Uint8Array(out);
}

const SQRT1_2 = 0.7071067811865475;
const SQRT1_2_HI = 0.7071067811865476;
const SQRT1_2_NEG = -0.7071067811865477;

export const ROTATION_QUATERNIONS = [
  [
    [0, 0, 0, 1],
    [0, SQRT1_2, 0, SQRT1_2_HI],
    [0, 1, 0, 0],
    [0, SQRT1_2_HI, 0, -SQRT1_2],
  ],
  [
    [0, 0, 1, 0],
    [SQRT1_2, 0, SQRT1_2_HI, 0],
    [1, 0, 0, 0],
    [SQRT1_2_HI, 0, -SQRT1_2, 0],
  ],
  [
    [0, 0, SQRT1_2_NEG, SQRT1_2],
    [0.5, 0.5, -0.5, 0.5],
    [SQRT1_2, -SQRT1_2_NEG, 0, 0],
    [0.5, 0.5, 0.5, -0.5],
  ],
  [
    [0, 0, SQRT1_2, SQRT1_2_HI],
    [0.5, -0.5, 0.5, 0.5],
    [SQRT1_2_HI, -SQRT1_2, 0, 0],
    [0.5, -0.5, -0.5, -0.5],
  ],
  [
    [SQRT1_2, 0, 0, SQRT1_2_HI],
    [0.5, 0.5, 0.5, 0.5],
    [0, SQRT1_2_HI, SQRT1_2, 0],
    [-0.5, 0.5, 0.5, -0.5],
  ],
  [
    [SQRT1_2_NEG, 0, 0, SQRT1_2],
    [-0.5, -0.5, 0.5, 0.5],
    [0, -SQRT1_2, -SQRT1_2_NEG, 0],
    [0.5, -0.5, 0.5, -0.5],
  ],
];

function quatMultiply(a, b) {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    ax * bw + aw * bx + ay * bz - az * by,
    ay * bw + aw * by + az * bx - ax * bz,
    az * bw + aw * bz + ax * by - ay * bx,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function applyQuatToVec3(v, q) {
  const [vx, vy, vz] = v;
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

export function parseTrackExportString(exportStr, partMetaById) {
  const cleaned = exportStr.replace(/\s+/g, "");
  if (!cleaned.startsWith("PolyTrack2")) {
    throw new Error("Only PolyTrack2 export strings are currently supported");
  }
  const outerBytes = decodeBase62(cleaned.slice(10));
  if (!outerBytes) throw new Error("Failed to base62-decode outer track payload");
  const innerStr = zlib.inflateSync(outerBytes).toString("utf8");
  const innerBytes = decodeBase62(innerStr);
  if (!innerBytes) throw new Error("Failed to base62-decode inner track payload");
  const data = new Uint8Array(zlib.inflateSync(innerBytes));

  let offset = 0;
  const nameLen = data[offset++];
  const name = new TextDecoder("utf-8").decode(data.subarray(offset, offset + nameLen));
  offset += nameLen;

  const authorLen = data[offset++];
  let author = null;
  if (authorLen > 0) {
    author = new TextDecoder("utf-8").decode(data.subarray(offset, offset + authorLen));
    offset += authorLen;
  }

  const hasDate = data[offset++];
  let lastModified = null;
  if (hasDate === 1) {
    const ts =
      (data[offset] |
        (data[offset + 1] << 8) |
        (data[offset + 2] << 16) |
        (data[offset + 3] << 24)) >>>
      0;
    offset += 4;
    lastModified = new Date(ts * 1000);
  }

  const environment = data[offset++];
  const sunDirection = data[offset++];
  const minX =
    data[offset] |
    (data[offset + 1] << 8) |
    (data[offset + 2] << 16) |
    (data[offset + 3] << 24);
  offset += 4;
  const minY =
    data[offset] |
    (data[offset + 1] << 8) |
    (data[offset + 2] << 16) |
    (data[offset + 3] << 24);
  offset += 4;
  const minZ =
    data[offset] |
    (data[offset + 1] << 8) |
    (data[offset + 2] << 16) |
    (data[offset + 3] << 24);
  offset += 4;

  const sizeBits = data[offset++];
  const bytesX = sizeBits & 3;
  const bytesY = (sizeBits >> 2) & 3;
  const bytesZ = (sizeBits >> 4) & 3;

  const parts = [];
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;
  let bMinX = Infinity,
    bMinY = Infinity,
    bMinZ = Infinity;

  while (offset < data.length) {
    const partId = data[offset++];
    const count =
      (data[offset] |
        (data[offset + 1] << 8) |
        (data[offset + 2] << 16) |
        (data[offset + 3] << 24)) >>>
      0;
    offset += 4;

    const meta = partMetaById.get(partId);
    const hasCheckpoint = meta?.detector?.type === 0;
    const hasStart = meta?.startOffset != null;

    for (let i = 0; i < count; i++) {
      let rx = 0;
      for (let b = 0; b < bytesX; b++) rx |= data[offset + b] << (8 * b);
      offset += bytesX;
      const x = rx + minX;

      let ry = 0;
      for (let b = 0; b < bytesY; b++) ry |= data[offset + b] << (8 * b);
      offset += bytesY;
      const y = ry + minY;

      let rz = 0;
      for (let b = 0; b < bytesZ; b++) rz |= data[offset + b] << (8 * b);
      offset += bytesZ;
      const z = rz + minZ;

      const rotByte = data[offset++];
      const rotation = rotByte & 3;
      const rotationAxis = (rotByte >> 2) & 7;
      const color = data[offset++];

      let checkpointOrder = null;
      if (hasCheckpoint) {
        checkpointOrder = data[offset] | (data[offset + 1] << 8);
        offset += 2;
      }

      let startOrder = null;
      if (hasStart) {
        startOrder =
          data[offset] |
          (data[offset + 1] << 8) |
          (data[offset + 2] << 16) |
          (data[offset + 3] << 24);
        offset += 4;
      }

      parts.push({
        id: partId,
        x,
        y,
        z,
        rotation,
        rotationAxis,
        color,
        checkpointOrder,
        startOrder,
      });

      if (x < bMinX) bMinX = x;
      if (y < bMinY) bMinY = y;
      if (z < bMinZ) bMinZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  }

  let bestStart = null;
  let bestStartOrder = -Infinity;
  for (const p of parts) {
    const meta = partMetaById.get(p.id);
    if (meta?.startOffset != null && p.startOrder != null && p.startOrder >= bestStartOrder) {
      bestStartOrder = p.startOrder;
      bestStart = { part: p, startOffset: meta.startOffset };
    }
  }
  if (!bestStart) {
    throw new Error(`Track "${name}" has no start part`);
  }

  const baseQuat = ROTATION_QUATERNIONS[bestStart.part.rotationAxis][bestStart.part.rotation];
  const startQuat = quatMultiply(baseQuat, [0, 1, 0, 0]);
  const rotatedOffset = applyQuatToVec3(bestStart.startOffset, startQuat);
  const startTransform = {
    position: {
      x: bestStart.part.x * PART_SIZE + rotatedOffset[0],
      y: bestStart.part.y * PART_SIZE + rotatedOffset[1],
      z: bestStart.part.z * PART_SIZE + rotatedOffset[2],
    },
    quaternion: {
      x: startQuat[0],
      y: startQuat[1],
      z: startQuat[2],
      w: startQuat[3],
    },
  };

  const checkpoints = parts
    .filter((p) => p.checkpointOrder != null)
    .sort((a, b) => a.checkpointOrder - b.checkpointOrder)
    .map((p) => ({
      order: p.checkpointOrder,
      x: p.x * PART_SIZE,
      y: p.y * PART_SIZE,
      z: p.z * PART_SIZE,
      part: p,
    }));

  const finishes = parts
    .filter((p) => partMetaById.get(p.id)?.detector?.type === 1)
    .map((p) => ({
      x: p.x * PART_SIZE,
      y: p.y * PART_SIZE,
      z: p.z * PART_SIZE,
      part: p,
    }));

  return {
    metadata: { name, author, lastModified, environment, sunDirection },
    parts,
    startTransform,
    checkpoints,
    finishes,
    bounds: {
      min: { x: bMinX, y: bMinY, z: bMinZ },
      max: { x: maxX, y: maxY, z: maxZ },
    },
  };
}
