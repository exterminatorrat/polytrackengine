from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

OBS_DIM = 91
NUM_ACTIONS = 12

_CMD_RESET = 1
_CMD_STEP = 2
_CMD_EXPORT_REPLAY = 3
_CMD_CLOSE = 4
_CMD_RESET_PREFIX = 5
_CMD_RESET_TOGGLES = 6

_RESET_BYTES = OBS_DIM * 4
_STEP_META_FMT = "<fiifffiI"  # reward, frames, finishFrames, speed, progress, maxProgress, cp, flags
_STEP_META_BYTES = struct.calcsize(_STEP_META_FMT)  # 32
_STEP_BYTES = _RESET_BYTES + _STEP_META_BYTES  # 304

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
_WORKER_SCRIPT = _REPO_ROOT / "sim/worker_server.mjs"


def _find_node() -> str:
    node = shutil.which("node")
    if node:
        return node
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("Could not locate `node` binary on PATH or /opt/homebrew/bin/node")


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Worker closed stdout unexpectedly (read {got}/{n} bytes)")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


class _NodeWorkerHandle:
    def __init__(
        self,
        track_path: str | Path,
        max_frames: int = 60000,
        wall_impulse_threshold: float | None = 20.0,
        time_penalty: float = 1.0,
        finish_time_bonus: float = 10.0,
        speed_bonus: float = 0.0,
    ):
        node_bin = _find_node()
        thresh_arg = (
            str(float(wall_impulse_threshold))
            if wall_impulse_threshold is not None and wall_impulse_threshold > 0
            else "none"
        )
        self.proc = subprocess.Popen(
            [
                node_bin,
                str(_WORKER_SCRIPT),
                str(track_path),
                str(max_frames),
                thresh_arg,
                str(float(time_penalty)),
                str(float(finish_time_bonus)),
                str(float(speed_bonus)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(_REPO_ROOT),
            bufsize=0,
        )

    def send_reset(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(struct.pack("<BBH", _CMD_RESET, 0, 0))
        self.proc.stdin.flush()

    def send_reset_prefix(self, actions: Sequence[int] | np.ndarray, substeps: int) -> None:
        assert self.proc.stdin is not None
        act_bytes = bytes(int(a) & 0xFF for a in actions)
        header = struct.pack("<BBHH", _CMD_RESET_PREFIX, 0, len(act_bytes), int(substeps))
        self.proc.stdin.write(header + act_bytes)
        self.proc.stdin.flush()

    def send_reset_toggles(self, toggles: dict[str, list[int]], until_frame: int) -> None:
        assert self.proc.stdin is not None
        payload = json.dumps({"toggles": toggles, "untilFrame": int(until_frame)}).encode("utf-8")
        header = struct.pack("<BBHI", _CMD_RESET_TOGGLES, 0, 0, len(payload))
        self.proc.stdin.write(header + payload)
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        assert self.proc.stdout is not None
        raw = _read_exact(self.proc.stdout, _RESET_BYTES)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def send_step(self, action: int, substeps: int) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(struct.pack("<BBH", _CMD_STEP, int(action), int(substeps)))
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.proc.stdout is not None
        raw = _read_exact(self.proc.stdout, _STEP_BYTES)
        obs = np.frombuffer(raw[:_RESET_BYTES], dtype=np.float32).copy()
        reward, frames, finish_frames, speed_kmh, progress, max_progress, cp, flags = struct.unpack(
            _STEP_META_FMT, raw[_RESET_BYTES:]
        )
        terminated = bool(flags & 1)
        truncated = bool(flags & 2)
        has_finished = bool(flags & 4)
        is_prefix = bool(flags & 8)
        info = {
            "frames": frames,
            "finish_frames": None if finish_frames < 0 else finish_frames,
            "speed_kmh": speed_kmh,
            "progress_m": progress,
            "max_progress_m": max_progress,
            "checkpoint": cp,
            "has_finished": has_finished,
            "is_prefix": is_prefix,
        }
        return obs, float(reward), terminated, truncated, info

    def export_replay(self) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<BBH", _CMD_EXPORT_REPLAY, 0, 0))
        self.proc.stdin.flush()
        (length,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return _read_exact(self.proc.stdout, length).decode("utf-8")

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(struct.pack("<BBH", _CMD_CLOSE, 0, 0))
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                self.proc.kill()
                self.proc.wait()


class PolyTrackEnv(gym.Env):
    """Single-worker Gymnasium environment backed by PolyTrack 0.6.3 headless WASM physics."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        track_path: str | Path = _DEFAULT_TRACK,
        substeps: int = 50,
        max_frames: int = 60000,
        wall_impulse_threshold: float | None = 20.0,
        time_penalty: float = 1.0,
        finish_time_bonus: float = 10.0,
        speed_bonus: float = 0.0,
    ):
        super().__init__()
        self.track_path = Path(track_path)
        self.substeps = int(substeps)
        self.max_frames = int(max_frames)
        self.wall_impulse_threshold = wall_impulse_threshold
        self.time_penalty = float(time_penalty)
        self.finish_time_bonus = float(finish_time_bonus)
        self.speed_bonus = float(speed_bonus)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self._worker = _NodeWorkerHandle(
            self.track_path,
            self.max_frames,
            self.wall_impulse_threshold,
            self.time_penalty,
            self.finish_time_bonus,
            self.speed_bonus,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._worker.send_reset()
        obs = self._worker.recv_reset()
        return obs, {}

    def reset_with_prefix(
        self, actions: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._worker.send_reset_prefix(actions, self.substeps)
        obs = self._worker.recv_reset()
        return obs, {"is_prefix": True}

    def reset_with_toggles(
        self, toggles: dict[str, list[int]], until_frame: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._worker.send_reset_toggles(toggles, until_frame)
        obs = self._worker.recv_reset()
        return obs, {"is_prefix": True}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._worker.send_step(int(action), self.substeps)
        return self._worker.recv_step()

    def export_replay(self) -> str:
        return self._worker.export_replay()

    def close(self) -> None:
        self._worker.close()


class PolyTrackVecEnv:
    """
    Fast parallel vectorized environment running N independent Node.js WASM workers.
    All N workers execute physics steps concurrently across CPU cores.
    Auto-resets finished/truncated environments and stores `final_info` + `final_replay`
    when an episode finishes.
    """

    def __init__(
        self,
        num_envs: int = 8,
        track_path: str | Path = _DEFAULT_TRACK,
        substeps: int = 50,
        max_frames: int = 60000,
        capture_finish_replay: bool = True,
        wall_impulse_threshold: float | None = 20.0,
        time_penalty: float = 1.0,
        finish_time_bonus: float = 10.0,
        speed_bonus: float = 0.0,
        fixed_prefix_toggles: tuple[dict[str, list[int]], int] | None = None,
    ):
        self.num_envs = int(num_envs)
        self.track_path = Path(track_path)
        self.substeps = int(substeps)
        self.max_frames = int(max_frames)
        self.capture_finish_replay = capture_finish_replay
        self.wall_impulse_threshold = wall_impulse_threshold
        self.time_penalty = float(time_penalty)
        self.finish_time_bonus = float(finish_time_bonus)
        self.speed_bonus = float(speed_bonus)
        self.fixed_prefix_toggles = fixed_prefix_toggles

        self.single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.single_action_space = spaces.Discrete(NUM_ACTIONS)
        self._workers = [
            _NodeWorkerHandle(
                self.track_path,
                self.max_frames,
                self.wall_impulse_threshold,
                self.time_penalty,
                self.finish_time_bonus,
                self.speed_bonus,
            )
            for _ in range(self.num_envs)
        ]
        self.is_prefix = np.zeros(self.num_envs, dtype=np.bool_)

    def reset(self) -> np.ndarray:
        self.is_prefix.fill(False)
        for w in self._workers:
            if self.fixed_prefix_toggles is not None:
                toggles, until_frame = self.fixed_prefix_toggles
                w.send_reset_toggles(toggles, until_frame)
            else:
                w.send_reset()
        obs = np.stack([w.recv_reset() for w in self._workers], axis=0)
        return obs

    def reset_with_prefix(
        self, env_idx: int, actions: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        self._workers[env_idx].send_reset_prefix(actions, self.substeps)
        self.is_prefix[env_idx] = True
        return self._workers[env_idx].recv_reset()

    def step(
        self,
        actions: np.ndarray | list[int],
        prefix_sampler: Callable[[int], Sequence[int] | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for w, act in zip(self._workers, actions):
            w.send_step(int(act), self.substeps)

        obs_list = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminateds = np.empty(self.num_envs, dtype=np.bool_)
        truncateds = np.empty(self.num_envs, dtype=np.bool_)
        infos: list[dict[str, Any]] = []

        reset_indices: list[int] = []
        for i, w in enumerate(self._workers):
            ob, rew, term, trunc, info = w.recv_step()
            info["is_prefix"] = bool(self.is_prefix[i])
            obs_list.append(ob)
            rewards[i] = rew
            terminateds[i] = term
            truncateds[i] = trunc
            if term or trunc:
                if term and self.capture_finish_replay and not self.is_prefix[i]:
                    info["replay"] = w.export_replay()
                reset_indices.append(i)
            infos.append(info)

        # Auto-reset done environments in parallel (with optional prefix curriculum)
        for i in reset_indices:
            if self.fixed_prefix_toggles is not None:
                toggles, until_frame = self.fixed_prefix_toggles
                self._workers[i].send_reset_toggles(toggles, until_frame)
                self.is_prefix[i] = False
                continue
            prefix_actions = prefix_sampler(i) if prefix_sampler is not None else None
            if prefix_actions is not None and len(prefix_actions) > 0:
                self._workers[i].send_reset_prefix(prefix_actions, self.substeps)
                self.is_prefix[i] = True
            else:
                self._workers[i].send_reset()
                self.is_prefix[i] = False
        for i in reset_indices:
            obs_list[i] = self._workers[i].recv_reset()

        return np.stack(obs_list, axis=0), rewards, terminateds, truncateds, infos

    def export_replay(self, env_idx: int) -> str:
        return self._workers[env_idx].export_replay()

    def close(self) -> None:
        for w in self._workers:
            w.close()
