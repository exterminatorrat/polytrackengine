import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { parseTrackExportString } from "./track.mjs";

const CAR_STATE_BUFFER_BYTES = 227;

/**
 * Load vendor/polytrack/<version>/init_payload.bin created by scripts/fetch_polytrack.mjs
 */
export function loadInitPayload(assetDir) {
  const payloadPath = path.join(assetDir, "init_payload.bin");
  const buf = fs.readFileSync(payloadPath);
  const metaLen = buf.readUInt32LE(0);
  const meta = JSON.parse(buf.subarray(4, 4 + metaLen).toString("utf8"));
  const pad = (4 - (metaLen % 4)) % 4;
  let byteOffset = 4 + metaLen + pad;

  const carCollisionShapeVertices = new Float32Array(
    buf.buffer,
    buf.byteOffset + byteOffset,
    meta.carCollisionVertexCount
  );
  byteOffset += meta.carCollisionVertexCount * 4;

  const trackParts = [];
  const partMetaById = new Map();
  for (const p of meta.trackParts) {
    const vertices = new Float32Array(buf.buffer, buf.byteOffset + byteOffset, p.vertexCount);
    byteOffset += p.vertexCount * 4;
    const partObj = {
      id: p.id,
      vertices,
      detector: p.detector,
      startOffset: p.startOffset,
    };
    trackParts.push(partObj);
    partMetaById.set(p.id, partObj);
  }

  return {
    version: meta.version,
    carMassOffset: meta.carMassOffset,
    carCollisionShapeVertices,
    trackParts,
    partMetaById,
  };
}

/**
 * Parse the 227-byte buffer written by PolyTrack's WASM updateCarModel().
 * Matches main.bundle.js module 3899 (VO) bit-for-bit.
 */
export function parseCarState(u8) {
  const carId = u8[0] | (u8[1] << 8) | (u8[2] << 16) | (u8[3] << 24);
  const dv = new DataView(u8.buffer, u8.byteOffset + 4, u8.byteLength - 4);
  const data = u8.subarray(4);
  let i = 0;

  const frames = data[i] | (data[i + 1] << 8) | (data[i + 2] << 16);
  i += 3;

  const speedKmh = dv.getFloat32(i, true);
  i += 4;

  const flags = data[i++];
  const hasStarted = !!(flags & 1);
  const hasFinished = !!(flags & 2);
  const hasCheckpointToRespawnAt = !!(flags & 4);
  const wheelContactFlags = [
    !!(flags & 8),
    !!(flags & 16),
    !!(flags & 32),
    !!(flags & 64),
  ];

  let finishFrames = null;
  if (hasFinished) {
    finishFrames = data[i] | (data[i + 1] << 8) | (data[i + 2] << 16);
    i += 3;
  }

  const nextCheckpointIndex = dv.getUint16(i, true);
  i += 2;

  const position = {
    x: dv.getFloat32(i, true),
    y: dv.getFloat32(i + 4, true),
    z: dv.getFloat32(i + 8, true),
  };
  i += 12;

  const quaternion = {
    x: dv.getFloat32(i, true),
    y: dv.getFloat32(i + 4, true),
    z: dv.getFloat32(i + 8, true),
    w: dv.getFloat32(i + 12, true),
  };
  i += 16;

  const numImpulses = data[i++];
  const collisionImpulses = new Array(numImpulses);
  for (let k = 0; k < numImpulses; k++) {
    collisionImpulses[k] = dv.getFloat32(i, true);
    i += 4;
  }

  const wheelContact = [null, null, null, null];
  for (let w = 0; w < 4; w++) {
    if (wheelContactFlags[w]) {
      wheelContact[w] = {
        position: {
          x: dv.getFloat32(i, true),
          y: dv.getFloat32(i + 4, true),
          z: dv.getFloat32(i + 8, true),
        },
        normal: {
          x: dv.getFloat32(i + 12, true),
          y: dv.getFloat32(i + 16, true),
          z: dv.getFloat32(i + 20, true),
        },
      };
      i += 24;
    }
  }

  const wheelSuspensionLength = [
    dv.getFloat32(i, true),
    dv.getFloat32(i + 4, true),
    dv.getFloat32(i + 8, true),
    dv.getFloat32(i + 12, true),
  ];
  i += 16;

  const wheelSuspensionVelocity = [
    dv.getFloat32(i, true),
    dv.getFloat32(i + 4, true),
    dv.getFloat32(i + 8, true),
    dv.getFloat32(i + 12, true),
  ];
  i += 16;

  const wheelDeltaRotation = [
    dv.getFloat32(i, true),
    dv.getFloat32(i + 4, true),
    dv.getFloat32(i + 8, true),
    dv.getFloat32(i + 12, true),
  ];
  i += 16;

  const wheelSkidInfo = [
    dv.getFloat32(i, true),
    dv.getFloat32(i + 4, true),
    dv.getFloat32(i + 8, true),
    dv.getFloat32(i + 12, true),
  ];
  i += 16;

  const steering = dv.getFloat32(i, true);
  i += 4;

  const ctrlByte = data[i++];
  const controls = {
    up: !!(ctrlByte & 1),
    right: !!(ctrlByte & 2),
    down: !!(ctrlByte & 4),
    left: !!(ctrlByte & 8),
    reset: !!(ctrlByte & 16),
  };
  const brakeLightEnabled = !!(ctrlByte & 32);

  return {
    carId,
    frames,
    speedKmh,
    hasStarted,
    hasFinished,
    finishFrames,
    nextCheckpointIndex,
    hasCheckpointToRespawnAt,
    position,
    quaternion,
    collisionImpulses,
    wheelContact,
    wheelSuspensionLength,
    wheelSuspensionVelocity,
    wheelDeltaRotation,
    wheelSkidInfo,
    steering,
    brakeLightEnabled,
    controls,
  };
}

export class PolyTrackSim {
  constructor(wasmModule, initPayload) {
    this.mod = wasmModule;
    this.initPayload = initPayload;
    this.partMetaById = initPayload.partMetaById;
    this.stateBufPtr = this.mod.ccall("malloc", "number", ["number"], [CAR_STATE_BUFFER_BYTES]);
    if (!this.stateBufPtr) {
      throw new Error("Failed to allocate car state buffer in WASM");
    }
    this.activeCars = new Map();
    this.nextCarId = 1;
  }

  static async create(assetDir = path.resolve("vendor/polytrack/0.6.3")) {
    const jsPath = path.join(assetDir, "lib/polytrack_physics.js");
    const wasmPath = path.join(assetDir, "polytrack_physics.wasm");
    const jsCode = fs.readFileSync(jsPath, "utf8");
    const wasmBinary = fs.readFileSync(wasmPath);

    const sandbox = {
      self: { location: { href: "file:///polytrack/" } },
      module: { exports: {} },
      exports: {},
      console,
      URL,
      Uint8Array,
      Int8Array,
      Int16Array,
      Uint16Array,
      Int32Array,
      Uint32Array,
      Float32Array,
      Float64Array,
      ArrayBuffer,
      DataView,
      WebAssembly,
      TextDecoder,
      TextEncoder,
      setTimeout,
      clearTimeout,
      performance,
    };
    sandbox.exports = sandbox.module.exports;
    vm.runInNewContext(jsCode, sandbox, { filename: jsPath });

    const factory = sandbox.module.exports;
    const mod = await factory({ wasmBinary });

    const initPayload = loadInitPayload(assetDir);

    // Initialize car collision shape
    const carVerts = initPayload.carCollisionShapeVertices;
    const carPtr = mod.ccall("malloc", "number", ["number"], [carVerts.byteLength]);
    mod.HEAPF32.set(carVerts, carPtr / 4);
    mod.ccall(
      "initializeCarCollisionShape",
      "void",
      ["number", "number", "number"],
      [initPayload.carMassOffset, carPtr, carVerts.length]
    );
    mod.ccall("free", "void", ["number"], [carPtr]);

    // Register all 186 track part collision shapes & detectors
    for (const part of initPayload.trackParts) {
      const ptr = mod.ccall("malloc", "number", ["number"], [part.vertices.byteLength]);
      mod.HEAPF32.set(part.vertices, ptr / 4);
      const det = part.detector;
      const so = part.startOffset;
      mod.ccall(
        "addTrackPartConfiguration",
        "void",
        [
          "number",
          "number",
          "number",
          "number",
          "number",
          "number",
          "number",
          "number",
          "number",
          "number",
          "boolean",
          "number",
          "number",
          "number",
        ],
        [
          part.id,
          ptr,
          part.vertices.length,
          det ? det.type : -1,
          det ? det.center[0] : 0,
          det ? det.center[1] : 0,
          det ? det.center[2] : 0,
          det ? det.size[0] : 0,
          det ? det.size[1] : 0,
          det ? det.size[2] : 0,
          so != null,
          so ? so[0] : 0,
          so ? so[1] : 0,
          so ? so[2] : 0,
        ]
      );
      mod.ccall("free", "void", ["number"], [ptr]);
    }

    return new PolyTrackSim(mod, initPayload);
  }

  testDeterminism() {
    return !!this.mod.ccall("testDeterminism", "boolean");
  }

  loadTrackFile(trackFilePath) {
    const raw = fs.readFileSync(trackFilePath, "utf8");
    return parseTrackExportString(raw, this.partMetaById);
  }

  loadTrackString(exportStr) {
    return parseTrackExportString(exportStr, this.partMetaById);
  }

  createCar(track, carId = null) {
    const id = carId ?? this.nextCarId++;
    if (this.activeCars.has(id)) {
      this.deleteCar(id);
    }

    const mod = this.mod;
    const mountainPtr = mod.ccall("malloc", "number", ["number"], [4]);
    const numParts = track.parts.length;
    const trackPtr = mod.ccall("malloc", "number", ["number"], [19 * numParts]);

    let off = trackPtr;
    const dv = new DataView(mod.HEAPU8.buffer);
    for (const p of track.parts) {
      dv.setUint8(off, p.id);
      off += 1;
      dv.setInt32(off, p.x, true);
      off += 4;
      dv.setInt32(off, p.y, true);
      off += 4;
      dv.setInt32(off, p.z, true);
      off += 4;
      dv.setUint8(off, p.rotation);
      off += 1;
      dv.setUint8(off, p.rotationAxis);
      off += 1;
      dv.setInt32(off, p.checkpointOrder ?? -1, true);
      off += 4;
    }

    const { position: pos, quaternion: quat } = track.startTransform;
    mod.ccall(
      "createCarModel",
      "void",
      [
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
        "number",
      ],
      [
        id,
        mountainPtr,
        0,
        0,
        0,
        0,
        trackPtr,
        numParts,
        pos.x,
        pos.y,
        pos.z,
        quat.x,
        quat.y,
        quat.z,
        quat.w,
      ]
    );

    mod.ccall("free", "void", ["number"], [mountainPtr]);
    mod.ccall("free", "void", ["number"], [trackPtr]);

    this.activeCars.set(id, track);
    return id;
  }

  deleteCar(carId) {
    if (this.activeCars.has(carId)) {
      this.mod.ccall("deleteCarModel", "void", ["number"], [carId]);
      this.activeCars.delete(carId);
    }
  }

  resetCar(carId) {
    const track = this.activeCars.get(carId);
    if (!track) throw new Error(`Unknown carId: ${carId}`);
    this.deleteCar(carId);
    return this.createCar(track, carId);
  }

  /**
   * Advance the simulation by `substeps` 1ms physics frames with the given controls.
   * Stops early if the car crosses the finish line or hits `maxFrames`.
   * Avoids allocating parsed JS state objects on intermediate ticks.
   */
  step(carId, controls, substeps = 1, maxFrames = 5999999) {
    const up = !!controls.up;
    const right = !!controls.right;
    const down = !!controls.down;
    const left = !!controls.left;
    const reset = !!controls.reset;

    let actualTicks = 0;
    let maxImpulse = 0;
    const ptr = this.stateBufPtr;

    for (let s = 0; s < substeps; s++) {
      this.mod.ccall(
        "updateCarModel",
        "void",
        ["number", "boolean", "boolean", "boolean", "boolean", "boolean", "number"],
        [carId, up, right, down, left, reset, ptr]
      );
      actualTicks++;

      const heap = this.mod.HEAPU8;
      // Byte layout after 4-byte carId: [frames:3][speedKmh:4][flags:1]
      const frames = heap[ptr + 4] | (heap[ptr + 5] << 8) | (heap[ptr + 6] << 16);
      const flags = heap[ptr + 11];
      const hasFinished = (flags & 2) !== 0;

      // Fast collision impulse peek: offset = 4 + 3 + 4 + 1 + (hasFinished?3:0) + 2 + 12 + 16 = 42 (+3)
      const impOff = ptr + (hasFinished ? 45 : 42);
      const numImp = heap[impOff];
      if (numImp > 0) {
        const dv = new DataView(heap.buffer, impOff + 1, numImp * 4);
        for (let k = 0; k < numImp; k++) {
          const val = dv.getFloat32(k * 4, true);
          if (val > maxImpulse) maxImpulse = val;
        }
      }

      if (hasFinished || frames >= maxFrames) {
        break;
      }
    }

    const raw = new Uint8Array(
      this.mod.HEAPU8.buffer,
      ptr,
      CAR_STATE_BUFFER_BYTES
    );
    const state = parseCarState(raw);
    state.actualTicks = actualTicks;
    state.maxImpulse = maxImpulse;
    return state;
  }

  /**
   * Bit-exact full WASM physics heap snapshot (~23 MB, ~6 ms).
   * Pairs with restore() (~1.5 ms, ~100x faster than replaying prefixes).
   */
  snapshot() {
    return this.mod.HEAPU8.slice();
  }

  /**
   * Restore a bit-exact full WASM heap snapshot created by snapshot().
   */
  restore(snap) {
    if (snap.byteLength !== this.mod.HEAPU8.byteLength) {
      throw new Error(
        `Snapshot size mismatch: expected ${this.mod.HEAPU8.byteLength}, got ${snap.byteLength}`
      );
    }
    this.mod.HEAPU8.set(snap);
  }

  /**
   * Sparse 32-bit word diff against `baseSnap` (~36-80 KB instead of 23 MB),
   * enabling hundreds of live physics states in RAM for fast beam search / MCTS.
   */
  snapshotDelta(baseSnap) {
    const cur = new Uint32Array(
      this.mod.HEAPU8.buffer,
      this.mod.HEAPU8.byteOffset,
      this.mod.HEAPU8.byteLength >>> 2
    );
    const base = new Uint32Array(
      baseSnap.buffer,
      baseSnap.byteOffset,
      baseSnap.byteLength >>> 2
    );
    const len = cur.length;
    let count = 0;
    for (let i = 0; i < len; i++) {
      if (cur[i] !== base[i]) count++;
    }
    const indices = new Uint32Array(count);
    const values = new Uint32Array(count);
    let k = 0;
    for (let i = 0; i < len; i++) {
      const v = cur[i];
      if (v !== base[i]) {
        indices[k] = i;
        values[k] = v;
        k++;
      }
    }
    return { indices, values };
  }

  /**
   * Restore a sparse delta snapshot relative to `baseSnap` (~1.5 ms, bit-exact).
   */
  restoreDelta(baseSnap, delta) {
    this.restore(baseSnap);
    if (!delta || delta.indices.length === 0) return;
    const cur = new Uint32Array(
      this.mod.HEAPU8.buffer,
      this.mod.HEAPU8.byteOffset,
      this.mod.HEAPU8.byteLength >>> 2
    );
    const { indices, values } = delta;
    for (let k = 0; k < indices.length; k++) {
      cur[indices[k]] = values[k];
    }
  }

  dispose() {
    for (const id of Array.from(this.activeCars.keys())) {
      this.deleteCar(id);
    }
    if (this.stateBufPtr) {
      this.mod.ccall("free", "void", ["number"], [this.stateBufPtr]);
      this.stateBufPtr = 0;
    }
  }
}
