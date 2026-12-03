from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from env.polytrack_env import _find_node

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
_BRUTEFORCE_WORKER = _REPO_ROOT / "sim/bruteforce_worker.mjs"

_CHANNELS = ("up", "right", "down", "left", "reset")
_ACTIVE_CHANNELS = ("left", "right", "up", "down")
_STEER_CHANNELS = ("left", "right")
_STEER_DRIFT_CHANNELS = ("left", "right", "down")

_COARSE_DELTAS = (-150, -50, -15, -4, -1, 1, 4, 15, 50, 150)
_FINE_DELTAS = (-25, -8, -2, -1, 1, 2, 8, 25)
_PULSE_DURATIONS = (15, 30, 50, 80, 120, 160)


def normalize_toggles(toggles: dict[str, list[int]]) -> dict[str, list[int]]:
    """Clamp, sort, and cancel zero-duration duplicate toggle frames."""
    out: dict[str, list[int]] = {}
    for ch in _CHANNELS:
        arr = sorted(max(0, round(v)) for v in toggles.get(ch, []))
        cleaned: list[int] = []
        for f in arr:
            if cleaned and cleaned[-1] == f:
                cleaned.pop()
            else:
                cleaned.append(f)
        out[ch] = cleaned
    return out


class BruteforceWorker:
    """Long-lived Node.js worker running sim/bruteforce_worker.mjs over stdio JSON."""

    def __init__(self, track_path: str | Path):
        node_bin = _find_node()
        self.proc = subprocess.Popen(
            [node_bin, str(_BRUTEFORCE_WORKER), str(track_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1,
            text=True,
        )

    def send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def recv(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("bruteforce_worker.mjs closed stdout unexpectedly")
        return json.loads(line)

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.send(payload)
        return self.recv()

    def decode(self, replay_str: str) -> dict[str, list[int]]:
        return self.rpc({"cmd": "decode", "replay": replay_str})["toggles"]

    def encode(self, toggles: dict[str, list[int]]) -> str:
        return self.rpc({"cmd": "encode", "toggles": toggles})["replay"]

    def analyze(self, replay_str: str, max_frames: int = 60000) -> dict[str, Any]:
        return self.rpc({"cmd": "analyze", "replay": replay_str, "maxFrames": int(max_frames)})

    def send_eval_segment(
        self,
        toggles: dict[str, list[int]],
        target_cp: int,
        max_frames: int,
        wall_impulse_threshold: float = 0.0,
    ) -> None:
        self.send(
            {
                "cmd": "eval_segment",
                "toggles": toggles,
                "targetCp": int(target_cp),
                "maxFrames": int(max_frames),
                "wallImpulseThreshold": float(wall_impulse_threshold),
            }
        )

    def eval_segment(
        self,
        toggles: dict[str, list[int]],
        target_cp: int,
        max_frames: int,
        wall_impulse_threshold: float = 0.0,
    ) -> dict[str, Any]:
        self.send_eval_segment(toggles, target_cp, max_frames, wall_impulse_threshold)
        return self.recv()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.rpc({"cmd": "close"})
                self.proc.wait(timeout=5)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait(timeout=5)


@dataclass
class _BeamCandidate:
    toggles: dict[str, list[int]]
    seg_frame: int
    seg_speed: float
    score: float
    baseline_cp_frame: int
    cut_frame: int
    checkpoint_events: list[dict[str, Any]]
    finish_frames: int | None = None


def _in_window_indices(arr: list[int], win_start: int, win_end: int) -> list[int]:
    return [i for i, f in enumerate(arr) if win_start <= f <= win_end]


def _in_window_pairs(arr: list[int], win_start: int, win_end: int) -> list[int]:
    pairs: list[int] = []
    for k in range(len(arr) // 2):
        t0, t1 = arr[2 * k], arr[2 * k + 1]
        if t1 >= win_start and t0 <= win_end:
            pairs.append(2 * k)
    return pairs


def _shift_toggle_in_bounds(val: int, delta: int, max_frame: int) -> int:
    return int(np.clip(val + delta, 0, max(0, max_frame - 1)))


def mutate_segment_toggles(
    toggles: dict[str, list[int]],
    win_start: int,
    win_end: int,
    max_frame: int,
    rng: np.random.Generator,
    fine_only: bool = False,
) -> dict[str, list[int]]:
    """Mutate toggles within [win_start, win_end] using TM-style multi-scale & TAS ops."""
    cand = copy.deepcopy(toggles)
    deltas = _FINE_DELTAS if fine_only else _COARSE_DELTAS

    # Collect channels that have toggles in the active window
    win_chs = [ch for ch in _ACTIVE_CHANNELS if _in_window_indices(cand[ch], win_start, win_end)]
    if not win_chs:
        win_chs = [ch for ch in _ACTIVE_CHANNELS if len(cand[ch]) > 0]
    if not win_chs:
        return cand

    op = int(rng.integers(0, 12 if not fine_only else 10))
    ch = win_chs[int(rng.integers(0, len(win_chs)))]
    arr = cand[ch]
    idxs = _in_window_indices(arr, win_start, win_end) or list(range(len(arr)))
    pairs = _in_window_pairs(arr, win_start, win_end)

    if op in (0, 1) or (op in (2, 3) and not pairs):
        # Single toggle shift
        idx = idxs[int(rng.integers(0, len(idxs)))]
        delta = int(deltas[int(rng.integers(0, len(deltas)))])
        arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)
    elif op == 2:
        # Shift a press/release pair together
        p = pairs[int(rng.integers(0, len(pairs)))]
        delta = int(deltas[int(rng.integers(0, len(deltas)))])
        arr[p] = _shift_toggle_in_bounds(arr[p], delta, max_frame)
        arr[p + 1] = _shift_toggle_in_bounds(arr[p + 1], delta, max_frame)
    elif op == 3:
        # Resize a press/release pair
        p = pairs[int(rng.integers(0, len(pairs)))]
        d1 = int(deltas[int(rng.integers(0, len(deltas)))])
        d2 = int(deltas[int(rng.integers(0, len(deltas)))])
        arr[p] = _shift_toggle_in_bounds(arr[p], d1, max_frame)
        arr[p + 1] = _shift_toggle_in_bounds(arr[p + 1], d2, max_frame)
    elif op == 4:
        # Multi-toggle cluster shift around an anchor in the window
        anchor_idx = idxs[int(rng.integers(0, len(idxs)))]
        center = arr[anchor_idx]
        radius = int(rng.integers(120, 700)) if not fine_only else int(rng.integers(80, 400))
        delta = int(deltas[int(rng.integers(0, len(deltas)))])
        for c in _ACTIVE_CHANNELS:
            for i, f in enumerate(cand[c]):
                if win_start <= f <= win_end and abs(f - center) <= radius:
                    cand[c][i] = _shift_toggle_in_bounds(f, delta, max_frame)
    elif op == 5:
        # Local multi-toggle jitter within the window
        anchor_idx = idxs[int(rng.integers(0, len(idxs)))]
        center = arr[anchor_idx]
        for c in _ACTIVE_CHANNELS:
            for i, f in enumerate(cand[c]):
                if win_start <= f <= win_end and abs(f - center) <= 600 and rng.random() < 0.5:
                    delta = int(deltas[int(rng.integers(0, len(deltas)))])
                    cand[c][i] = _shift_toggle_in_bounds(f, delta, max_frame)
    elif op == 6:
        # Full-send: delete brake (down) pulse or up-off (coast) gap in window
        down_pairs = _in_window_pairs(cand["down"], win_start, win_end)
        up_arr = cand["up"]
        up_gaps = [
            2 * k + 1
            for k in range((len(up_arr) - 1) // 2)
            if win_start <= up_arr[2 * k + 1] <= win_end
            and up_arr[2 * k + 2] - up_arr[2 * k + 1] <= 500
        ]
        if down_pairs and (not up_gaps or rng.random() < 0.5):
            p = down_pairs[int(rng.integers(0, len(down_pairs)))]
            del cand["down"][p : p + 2]
        elif up_gaps:
            g = up_gaps[int(rng.integers(0, len(up_gaps)))]
            del cand["up"][g : g + 2]
        else:
            idx = idxs[int(rng.integers(0, len(idxs)))]
            delta = int(deltas[int(rng.integers(0, len(deltas)))])
            arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)
    elif op == 7:
        # De-wiggle: delete a short (<180ms) left/right wiggle or bridge a tiny (<60ms) gap
        short_wiggles: list[tuple[str, int]] = []
        tiny_gaps: list[tuple[str, int]] = []
        for sc in _STEER_CHANNELS:
            s_arr = cand[sc]
            for k in range(len(s_arr) // 2):
                t0, t1 = s_arr[2 * k], s_arr[2 * k + 1]
                if t1 >= win_start and t0 <= win_end and (t1 - t0) < 180:
                    short_wiggles.append((sc, 2 * k))
            for k in range((len(s_arr) - 1) // 2):
                g0, g1 = s_arr[2 * k + 1], s_arr[2 * k + 2]
                if g1 >= win_start and g0 <= win_end and (g1 - g0) < 60:
                    tiny_gaps.append((sc, 2 * k + 1))
        if short_wiggles and (not tiny_gaps or rng.random() < 0.7):
            sc, p = short_wiggles[int(rng.integers(0, len(short_wiggles)))]
            del cand[sc][p : p + 2]
        elif tiny_gaps:
            sc, g = tiny_gaps[int(rng.integers(0, len(tiny_gaps)))]
            del cand[sc][g : g + 2]
        else:
            idx = idxs[int(rng.integers(0, len(idxs)))]
            delta = int(deltas[int(rng.integers(0, len(deltas)))])
            arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)
    elif op == 8:
        # Corner-cut: shift steer turn-in earlier (-40..-250ms)
        steer_pairs: list[tuple[str, int]] = []
        for sc in _STEER_CHANNELS:
            for p in _in_window_pairs(cand[sc], win_start, win_end):
                steer_pairs.append((sc, p))
        if steer_pairs:
            sc, p = steer_pairs[int(rng.integers(0, len(steer_pairs)))]
            shift = int(rng.integers(40, 251))
            cand[sc][p] = max(0, cand[sc][p] - shift)
        else:
            idx = idxs[int(rng.integers(0, len(idxs)))]
            delta = int(deltas[int(rng.integers(0, len(deltas)))])
            arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)
    elif op == 9:
        # Apex brake-tap drift: insert a 50-160ms down pulse during a steering turn
        steer_pairs = []
        for sc in _STEER_CHANNELS:
            for p in _in_window_pairs(cand[sc], win_start, win_end):
                s0, s1 = cand[sc][p], cand[sc][p + 1]
                if s1 > s0 + 20:
                    steer_pairs.append((sc, p))
        if steer_pairs:
            sc, p = steer_pairs[int(rng.integers(0, len(steer_pairs)))]
            s0, s1 = cand[sc][p], cand[sc][p + 1]
            t0 = int(rng.integers(s0, max(s0 + 1, s1 - 10)))
            dur = int(rng.integers(50, 161))
            t1 = min(max_frame - 1, t0 + dur)
            if t1 > t0:
                cand["down"].extend([t0, t1])
        else:
            idx = idxs[int(rng.integers(0, len(idxs)))]
            delta = int(deltas[int(rng.integers(0, len(deltas)))])
            arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)
    elif op == 10:
        # Insert a short steer/drift pulse in window
        pulse_ch = _STEER_DRIFT_CHANNELS[int(rng.integers(0, len(_STEER_DRIFT_CHANNELS)))]
        lo = max(0, win_start)
        hi = max(lo + 1, min(win_end, max_frame - 20))
        t0 = int(rng.integers(lo, hi))
        dur = int(_PULSE_DURATIONS[int(rng.integers(0, len(_PULSE_DURATIONS)))])
        t1 = min(max_frame - 1, t0 + dur)
        if t1 > t0:
            cand[pulse_ch].extend([t0, t1])
    else:
        # Delete a steer/drift pulse in window
        del_pairs: list[tuple[str, int]] = []
        for dc in _STEER_DRIFT_CHANNELS:
            for p in _in_window_pairs(cand[dc], win_start, win_end):
                del_pairs.append((dc, p))
        if del_pairs:
            dc, p = del_pairs[int(rng.integers(0, len(del_pairs)))]
            del cand[dc][p : p + 2]
        else:
            idx = idxs[int(rng.integers(0, len(idxs)))]
            delta = int(deltas[int(rng.integers(0, len(deltas)))])
            arr[idx] = _shift_toggle_in_bounds(arr[idx], delta, max_frame)

    return normalize_toggles(cand)


def _propagate_downstream(
    toggles: dict[str, list[int]],
    cut_frame: int,
    delta_t: int,
    max_frame: int,
) -> dict[str, list[int]]:
    """Shift all toggles strictly after cut_frame by delta_t to stay aligned with earlier CP."""
    if delta_t == 0:
        return normalize_toggles(toggles)
    out = copy.deepcopy(toggles)
    for ch in _CHANNELS:
        shifted: list[int] = []
        for f in out[ch]:
            if f > cut_frame:
                shifted.append(max(cut_frame + 1, min(max_frame, f + delta_t)))
            else:
                shifted.append(f)
        out[ch] = shifted
    return normalize_toggles(out)


def _select_pareto_beam(
    candidates: list[_BeamCandidate],
    beam_width: int,
) -> list[_BeamCandidate]:
    """Select up to beam_width diverse candidates keeping fastest time, max speed, and best score."""
    if not candidates:
        return []

    selected: list[_BeamCandidate] = []
    seen_keys: set[tuple[int, int]] = set()

    def _try_add(c: _BeamCandidate) -> bool:
        key = (c.seg_frame, round(c.seg_speed * 10))
        if key in seen_keys:
            return False
        seen_keys.add(key)
        selected.append(c)
        return True

    # 1. Always preserve pure fastest frame
    by_frame = sorted(candidates, key=lambda c: (c.seg_frame, -c.seg_speed))
    _try_add(by_frame[0])

    # 2. Preserve highest exit speed within +350ms of fastest frame
    if beam_width >= 2:
        fastest_frame = by_frame[0].seg_frame
        near_fastest = [c for c in candidates if c.seg_frame <= fastest_frame + 350]
        by_speed = sorted(near_fastest, key=lambda c: (-c.seg_speed, c.seg_frame))
        for c in by_speed:
            if _try_add(c):
                break

    # 3. Fill remaining beam slots by Pareto-aware score = frame - speed_weight * speedKmh
    by_score = sorted(candidates, key=lambda c: (c.score, c.seg_frame))
    for c in by_score:
        if len(selected) >= beam_width:
            break
        _try_add(c)

    return selected[:beam_width]


class _PolicyRestitcher:
    """Rolls out a trained PPO policy from an exact 1ms TAS toggle prefix to the finish."""

    def __init__(self, checkpoint_path: str | Path, track_path: str | Path, max_frames: int):
        import torch

        from env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv
        from train.model import ActorCritic, RunningMeanStd

        self._torch = torch
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.substeps = int(cfg.get("substeps", 30))
        self.model = ActorCritic(
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            use_layer_norm=bool(cfg.get("use_layer_norm", False)),
            activation=str(cfg.get("activation", "tanh")),
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.obs_rms = RunningMeanStd((OBS_DIM,))
        self.obs_rms.load_state_dict(ckpt["obs_rms"])
        self.env = PolyTrackEnv(
            track_path=track_path,
            substeps=self.substeps,
            max_frames=max_frames,
            wall_impulse_threshold=None,
        )

    def restitch_replays(
        self, toggles: dict[str, list[int]], until_frame: int, num_rollouts: int = 3
    ) -> list[str]:
        replays: list[str] = []
        temps = [0.0, 0.45, 0.75]
        for r_idx in range(max(1, num_rollouts)):
            temp = temps[r_idx] if r_idx < len(temps) else 0.75
            obs, _ = self.env.reset_with_toggles(toggles, until_frame)
            done = False
            finished = False
            while not done:
                norm_obs = self.obs_rms.normalize(obs)
                obs_t = self._torch.as_tensor(norm_obs, dtype=self._torch.float32).unsqueeze(0)
                with self._torch.no_grad():
                    logits = self.model.actor(obs_t)
                    if temp <= 0.0:
                        action = int(logits.argmax(dim=-1).item())
                    else:
                        dist = self._torch.distributions.Categorical(logits=logits / temp)
                        action = int(dist.sample().item())
                obs, _, term, trunc, info = self.env.step(action)
                done = term or trunc
                if info.get("has_finished"):
                    finished = True
            if finished:
                replays.append(self.env.export_replay())
        return replays

    def close(self) -> None:
        self.env.close()


def bruteforce_replay(
    replay_path: str | Path,
    track_path: str | Path = _DEFAULT_TRACK,
    output_path: str | Path | None = None,
    workers: int = 8,
    iters_per_seg: int = 1500,
    beam_width: int = 4,
    full_polish_iters: int = 2000,
    wall_impulse_threshold: float = 0.0,
    speed_weight: float = 1.5,
    seed: int = 42,
    max_frames: int = 60000,
    policy_path: str | Path | None = None,
    policy_rollouts: int = 3,
    coord_passes: int = 0,
    repair_iters: int = 0,
) -> dict[str, Any]:
    """Run multi-core segment-by-segment beam search + full-track 1ms polish on a replay."""
    num_workers = max(1, int(workers))
    beam_w = max(1, int(beam_width))
    replay_p = Path(replay_path)
    replay_str = replay_p.read_text(encoding="utf-8").strip()
    out_p = (
        Path(output_path)
        if output_path is not None
        else replay_p.with_name(f"{replay_p.stem}_bruteforced.replay")
    )

    rng = np.random.default_rng(seed)
    pool = [BruteforceWorker(track_path) for _ in range(num_workers)]
    lead = pool[0]
    restitcher = (
        _PolicyRestitcher(policy_path, track_path, max_frames)
        if policy_path is not None
        else None
    )

    try:
        base_analysis = lead.analyze(replay_str, max_frames=max_frames)
        if not base_analysis.get("hasFinished") or base_analysis.get("finishFrames") is None:
            raise ValueError(f"Input replay {replay_p} does not finish the track")

        initial_frames = int(base_analysis["finishFrames"])
        base_toggles = normalize_toggles(base_analysis["toggles"])
        base_cps: list[dict[str, Any]] = base_analysis["checkpointEvents"]
        num_cp = len(base_cps)

        best_full_frames = initial_frames
        best_full_toggles = copy.deepcopy(base_toggles)

        cp_summary = ", ".join(
            f"CP{e['cp']}={e['frame']}ms ({e['speedKmh']:.1f}km/h)" for e in base_cps
        )
        print(
            f"Seed finish: {initial_frames / 1000:.3f}s ({initial_frames} frames) | "
            f"{cp_summary} [workers={num_workers}, beam={beam_w}]"
        )

        # Initialize beam with the seed replay
        current_beam: list[_BeamCandidate] = [
            _BeamCandidate(
                toggles=copy.deepcopy(base_toggles),
                seg_frame=0,
                seg_speed=0.0,
                score=0.0,
                baseline_cp_frame=0,
                cut_frame=0,
                checkpoint_events=base_cps,
                finish_frames=initial_frames,
            )
        ]

        segment_stats: list[dict[str, Any]] = []

        # Stage 1: Segment-by-Segment Beam Search (s = 0..num_cp)
        for seg_idx in range(num_cp + 1):
            is_finish_seg = seg_idx == num_cp
            target_cp = -1 if is_finish_seg else seg_idx
            seg_label = (
                f"CP{seg_idx - 1}->Finish"
                if is_finish_seg
                else ("Start->CP0" if seg_idx == 0 else f"CP{seg_idx - 1}->CP{seg_idx}")
            )

            # Seed segment beam from current_beam's own checkpoint timings
            seg_beam: list[_BeamCandidate] = []
            for parent in current_beam:
                if seg_idx == 0:
                    p_start = 0
                elif seg_idx - 1 < len(parent.checkpoint_events):
                    p_start = int(parent.checkpoint_events[seg_idx - 1]["frame"])
                else:
                    continue

                if is_finish_seg:
                    p_end = int(parent.finish_frames or best_full_frames)
                elif seg_idx < len(parent.checkpoint_events):
                    p_end = int(parent.checkpoint_events[seg_idx]["frame"])
                else:
                    continue

                seg_beam.append(
                    _BeamCandidate(
                        toggles=copy.deepcopy(parent.toggles),
                        seg_frame=p_end,
                        seg_speed=(
                            float(parent.checkpoint_events[seg_idx]["speedKmh"])
                            if not is_finish_seg and seg_idx < len(parent.checkpoint_events)
                            else 0.0
                        ),
                        score=float(p_end),
                        baseline_cp_frame=p_end,
                        cut_frame=p_end + 200,
                        checkpoint_events=parent.checkpoint_events,
                        finish_frames=parent.finish_frames,
                    )
                )

            if not seg_beam:
                continue

            # Recompute initial score with speed_weight
            for c in seg_beam:
                c.score = c.seg_frame - speed_weight * c.seg_speed

            seed_seg_best_frame = min(c.seg_frame for c in seg_beam)
            best_seg_frame = seed_seg_best_frame

            num_batches = math.ceil(max(0, iters_per_seg) / num_workers)
            for _batch in range(num_batches):
                cands: list[tuple[_BeamCandidate, dict[str, list[int]]]] = []
                eval_max_frames = best_seg_frame + 1200
                for _w_idx in range(num_workers):
                    # Bias toward top of beam
                    p_idx = int(min(len(seg_beam) - 1, abs(rng.normal(0, 0.7))))
                    parent = seg_beam[p_idx]
                    p_start = (
                        0
                        if seg_idx == 0
                        else int(parent.checkpoint_events[seg_idx - 1]["frame"])
                    )
                    win_start = max(0, p_start - 300)
                    win_end = parent.baseline_cp_frame + 200
                    mutated = mutate_segment_toggles(
                        parent.toggles,
                        win_start=win_start,
                        win_end=win_end,
                        max_frame=max_frames,
                        rng=rng,
                        fine_only=False,
                    )
                    cands.append((parent, mutated))

                for w, (_, mutated) in zip(pool, cands):
                    w.send_eval_segment(
                        mutated,
                        target_cp=target_cp,
                        max_frames=eval_max_frames,
                        wall_impulse_threshold=wall_impulse_threshold,
                    )
                results = [w.recv() for w in pool]

                new_hits: list[_BeamCandidate] = []
                for (parent, mutated), res in zip(cands, results):
                    if not res.get("reached"):
                        continue
                    f_hit = int(res["frame"])
                    spd = float(res["speedKmh"])
                    sc = f_hit - speed_weight * spd
                    new_hits.append(
                        _BeamCandidate(
                            toggles=mutated,
                            seg_frame=f_hit,
                            seg_speed=spd,
                            score=sc,
                            baseline_cp_frame=parent.baseline_cp_frame,
                            cut_frame=parent.cut_frame,
                            checkpoint_events=parent.checkpoint_events,
                            finish_frames=parent.finish_frames,
                        )
                    )
                    best_seg_frame = min(best_seg_frame, f_hit)

                if new_hits:
                    seg_beam = _select_pareto_beam(seg_beam + new_hits, beam_w)

            # Propagate winning segment prefixes into full track and verify via analyze
            propagated_payloads: list[dict[str, list[int]]] = []
            for c in seg_beam:
                delta_t = c.seg_frame - c.baseline_cp_frame
                for extra_dt in (0, -40, 40) if (not is_finish_seg and delta_t != 0) else (0,):
                    prop = _propagate_downstream(
                        c.toggles,
                        cut_frame=c.cut_frame,
                        delta_t=delta_t + extra_dt,
                        max_frame=max_frames,
                    )
                    propagated_payloads.append(prop)

            verified_beam: list[_BeamCandidate] = []
            for idx_start in range(0, len(propagated_payloads), num_workers):
                chunk = propagated_payloads[idx_start : idx_start + num_workers]
                for w, prop in zip(pool, chunk):
                    w.send({"cmd": "encode", "toggles": prop})
                enc_replays = [w.recv()["replay"] for w in pool[: len(chunk)]]
                for w, rep in zip(pool, enc_replays):
                    w.send({"cmd": "analyze", "replay": rep, "maxFrames": max_frames})
                analyses = [w.recv() for w in pool[: len(chunk)]]

                for prop, ana in zip(chunk, analyses):
                    if ana.get("hasFinished") and ana.get("finishFrames") is not None:
                        ff = int(ana["finishFrames"])
                        cps = ana["checkpointEvents"]
                        if ff < best_full_frames:
                            best_full_frames = ff
                            best_full_toggles = copy.deepcopy(prop)
                        verified_beam.append(
                            _BeamCandidate(
                                toggles=prop,
                                seg_frame=ff,
                                seg_speed=float(ana.get("maxSpeedKmh", 0.0)),
                                score=float(ff),
                                baseline_cp_frame=ff,
                                cut_frame=ff,
                                checkpoint_events=cps,
                                finish_frames=ff,
                            )
                        )

            # Policy-guided re-stitching from faster checkpoint states
            if restitcher is not None and not is_finish_seg:
                stitched_replays: list[str] = []
                for c in seg_beam:
                    stitched_replays.extend(
                        restitcher.restitch_replays(
                            c.toggles, until_frame=c.seg_frame, num_rollouts=policy_rollouts
                        )
                    )
                for idx_start in range(0, len(stitched_replays), num_workers):
                    chunk_rep = stitched_replays[idx_start : idx_start + num_workers]
                    for w, rep in zip(pool, chunk_rep):
                        w.send({"cmd": "analyze", "replay": rep, "maxFrames": max_frames})
                    analyses = [w.recv() for w in pool[: len(chunk_rep)]]
                    for ana in analyses:
                        if ana.get("hasFinished") and ana.get("finishFrames") is not None:
                            ff = int(ana["finishFrames"])
                            cps = ana["checkpointEvents"]
                            prop = normalize_toggles(ana["toggles"])
                            if ff < best_full_frames:
                                best_full_frames = ff
                                best_full_toggles = copy.deepcopy(prop)
                            verified_beam.append(
                                _BeamCandidate(
                                    toggles=prop,
                                    seg_frame=ff,
                                    seg_speed=float(ana.get("maxSpeedKmh", 0.0)),
                                    score=float(ff),
                                    baseline_cp_frame=ff,
                                    cut_frame=ff,
                                    checkpoint_events=cps,
                                    finish_frames=ff,
                                )
                            )

            # Local Transition Repair: when a segment improved, actively mutate the post-CP
            # window so faster/different-angle checkpoint arrivals re-stitch into full finishes!
            if repair_iters > 0 and not is_finish_seg:
                improved_cands = [c for c in seg_beam if c.seg_frame < c.baseline_cp_frame][:3]
                repair_batches = math.ceil(repair_iters / num_workers)
                for c in improved_cands:
                    delta_t = c.seg_frame - c.baseline_cp_frame
                    seed_prop = _propagate_downstream(
                        c.toggles,
                        cut_frame=c.cut_frame,
                        delta_t=delta_t,
                        max_frame=max_frames,
                    )
                    rep_parent = seed_prop
                    rep_best_ff: int | None = None
                    rep_win_start = max(0, c.seg_frame - 200)
                    rep_win_end = min(max_frames, best_full_frames + 300)
                    for _rb in range(repair_batches):
                        cands_r = [
                            mutate_segment_toggles(
                                rep_parent,
                                win_start=rep_win_start,
                                win_end=rep_win_end,
                                max_frame=max_frames,
                                rng=rng,
                                fine_only=False,
                            )
                            for _ in range(num_workers)
                        ]
                        for w, cand in zip(pool, cands_r):
                            w.send_eval_segment(
                                cand,
                                target_cp=-1,
                                max_frames=best_full_frames + 400,
                                wall_impulse_threshold=wall_impulse_threshold,
                            )
                        res_r = [w.recv() for w in pool]
                        for cand, r in zip(cands_r, res_r):
                            if r.get("hasFinished") and r.get("finishFrames") is not None:
                                ff = int(r["finishFrames"])
                                if rep_best_ff is None or ff < rep_best_ff:
                                    rep_best_ff = ff
                                    rep_parent = cand
                    if rep_best_ff is not None:
                        ana = lead.analyze(lead.encode(rep_parent), max_frames=max_frames)
                        if ana.get("hasFinished") and ana.get("finishFrames") is not None:
                            ff = int(ana["finishFrames"])
                            cps = ana["checkpointEvents"]
                            prop = normalize_toggles(ana["toggles"])
                            if ff < best_full_frames:
                                best_full_frames = ff
                                best_full_toggles = copy.deepcopy(prop)
                            verified_beam.append(
                                _BeamCandidate(
                                    toggles=prop,
                                    seg_frame=ff,
                                    seg_speed=float(ana.get("maxSpeedKmh", 0.0)),
                                    score=float(ff),
                                    baseline_cp_frame=ff,
                                    cut_frame=ff,
                                    checkpoint_events=cps,
                                    finish_frames=ff,
                                )
                            )

            if verified_beam:
                # Elitism: always retain previous beam elites so beam never regresses
                combined_beam = verified_beam + current_beam
                combined_beam.sort(key=lambda c: c.finish_frames or max_frames)
                current_beam = combined_beam[:beam_w]
            # else: keep previous current_beam so we never lose a finished line

            seg_saved = seed_seg_best_frame - best_seg_frame
            if not is_finish_seg and seg_beam:
                fastest_seg = min(seg_beam, key=lambda c: c.seg_frame)
                seg_path = out_p.with_name(f"{out_p.stem}_seg{seg_idx}_{fastest_seg.seg_frame}ms.replay")
                seg_path.parent.mkdir(parents=True, exist_ok=True)
                seg_path.write_text(lead.encode(fastest_seg.toggles), encoding="utf-8")
            segment_stats.append(
                {
                    "segment": seg_label,
                    "before_frame": seed_seg_best_frame,
                    "after_frame": best_seg_frame,
                    "seg_saved_ms": seg_saved,
                    "best_full_frames": best_full_frames,
                }
            )
            print(
                f"  [Seg {seg_idx} {seg_label}] "
                f"{seed_seg_best_frame}ms -> {best_seg_frame}ms (-{seg_saved}ms) | "
                f"Verified full PB: {best_full_frames / 1000:.3f}s"
            )

        # Stage 2: Full-Track 1ms Fine Polish
        pre_polish_frames = best_full_frames
        polish_batches = math.ceil(max(0, full_polish_iters) / num_workers)
        for _batch in range(polish_batches):
            cands_p = [
                mutate_segment_toggles(
                    best_full_toggles,
                    win_start=0,
                    win_end=best_full_frames,
                    max_frame=best_full_frames + 500,
                    rng=rng,
                    fine_only=True,
                )
                for _ in range(num_workers)
            ]
            for w, cand in zip(pool, cands_p):
                w.send_eval_segment(
                    cand,
                    target_cp=-1,
                    max_frames=best_full_frames,
                    wall_impulse_threshold=wall_impulse_threshold,
                )
            results = [w.recv() for w in pool]

            for cand, res in zip(cands_p, results):
                if res.get("hasFinished") and res.get("finishFrames") is not None:
                    ff = int(res["finishFrames"])
                    if ff < best_full_frames:
                        best_full_frames = ff
                        best_full_toggles = cand

        polish_saved = pre_polish_frames - best_full_frames
        print(
            f"  [Stage 2 Polish] {pre_polish_frames / 1000:.3f}s -> "
            f"{best_full_frames / 1000:.3f}s (-{polish_saved}ms)"
        )

        # Stage 3: Deterministic De-Chatter + Multi-Scale Coordinate Descent Sweep
        coord_saved = 0
        if coord_passes > 0:
            pre_coord = best_full_frames

            def _eval_batch(cands_list: list[dict[str, list[int]]]) -> list[dict[str, Any]]:
                out_res: list[dict[str, Any]] = []
                for s_i in range(0, len(cands_list), num_workers):
                    ch_c = cands_list[s_i : s_i + num_workers]
                    for w, c in zip(pool, ch_c):
                        w.send_eval_segment(
                            c,
                            target_cp=-1,
                            max_frames=best_full_frames,
                            wall_impulse_threshold=wall_impulse_threshold,
                        )
                    out_res.extend(w.recv() for w in pool[: len(ch_c)])
                return out_res

            # 3a. De-chatter pass: try deleting every short pulse (<160ms) in left/right/down
            for ch_name in ("down", "left", "right"):
                idx_pair = 0
                while idx_pair + 1 < len(best_full_toggles[ch_name]):
                    arr = best_full_toggles[ch_name]
                    if arr[idx_pair + 1] - arr[idx_pair] <= 180:
                        cand = copy.deepcopy(best_full_toggles)
                        del cand[ch_name][idx_pair : idx_pair + 2]
                        cand = normalize_toggles(cand)
                        res = _eval_batch([cand])[0]
                        if res.get("hasFinished") and res.get("finishFrames") is not None:
                            ff = int(res["finishFrames"])
                            if ff <= best_full_frames:
                                best_full_frames = ff
                                best_full_toggles = cand
                                continue
                    idx_pair += 2

            # 3b. Multi-scale coordinate descent over every toggle in active channels
            schedules = [
                [-60, -30, -15, -7, 7, 15, 30, 60],
                [-12, -6, -3, -1, 1, 3, 6, 12],
                [-4, -2, -1, 1, 2, 4],
            ]
            for pass_i in range(coord_passes):
                deltas_pass = schedules[min(pass_i, len(schedules) - 1)]
                pass_start = best_full_frames
                for ch_name in ("right", "left", "up", "down"):
                    t_i = 0
                    while t_i < len(best_full_toggles[ch_name]):
                        orig_f = best_full_toggles[ch_name][t_i]
                        if orig_f > best_full_frames:
                            break
                        cands_coord: list[dict[str, list[int]]] = []
                        for d in deltas_pass:
                            nf = _shift_toggle_in_bounds(orig_f, d, best_full_frames + 200)
                            if nf == orig_f:
                                continue
                            cand = copy.deepcopy(best_full_toggles)
                            cand[ch_name][t_i] = nf
                            cands_coord.append(normalize_toggles(cand))
                        if cands_coord:
                            res_list = _eval_batch(cands_coord)
                            best_cand_ff = best_full_frames
                            best_cand_tog = None
                            for cand, res in zip(cands_coord, res_list):
                                if res.get("hasFinished") and res.get("finishFrames") is not None:
                                    ff = int(res["finishFrames"])
                                    if ff < best_cand_ff:
                                        best_cand_ff = ff
                                        best_cand_tog = cand
                            if best_cand_tog is not None:
                                best_full_frames = best_cand_ff
                                best_full_toggles = best_cand_tog
                        t_i += 1
                print(
                    f"  [Stage 3 Coord Pass {pass_i + 1}/{coord_passes}] "
                    f"{pass_start / 1000:.3f}s -> {best_full_frames / 1000:.3f}s "
                    f"(-{pass_start - best_full_frames}ms)"
                )
                if best_full_frames == pass_start and pass_i >= 1:
                    break
            coord_saved = pre_coord - best_full_frames

        total_saved = initial_frames - best_full_frames
        print(
            f"Total bruteforce result: {initial_frames / 1000:.3f}s -> "
            f"{best_full_frames / 1000:.3f}s (saved {total_saved}ms)"
        )

        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(lead.encode(best_full_toggles), encoding="utf-8")

        return {
            "initial_finish_frames": initial_frames,
            "best_finish_frames": best_full_frames,
            "improved_ms": total_saved,
            "polish_saved_ms": polish_saved,
            "coord_saved_ms": coord_saved,
            "segments": segment_stats,
            "output_path": str(out_p),
        }
    finally:
        if restitcher is not None:
            restitcher.close()
        for w in pool:
            w.close()


def main() -> None:
    p = argparse.ArgumentParser(
        description="8-core Segment-by-Segment 1ms TAS Bruteforce Optimizer for PolyTrack"
    )
    p.add_argument("input_replay", help="Path to input finished .replay file")
    p.add_argument("--output", default=None, help="Output .replay path")
    p.add_argument("--track", default=str(_DEFAULT_TRACK), help="Path to .track file")
    p.add_argument("--workers", type=int, default=8, help="Number of parallel Node workers")
    p.add_argument("--iters-per-seg", type=int, default=1500, help="Evaluations per segment")
    p.add_argument("--beam-width", type=int, default=4, help="Beam width per segment")
    p.add_argument(
        "--full-polish-iters", type=int, default=2000, help="Stage 2 full-track fine polish evals"
    )
    p.add_argument(
        "--wall-impulse-threshold",
        type=float,
        default=0.0,
        help="Reject runs with collision impulse >= threshold (0 = disabled)",
    )
    p.add_argument(
        "--speed-weight",
        type=float,
        default=1.5,
        help="Pareto speed weight in score = frame - speed_weight * speedKmh",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, default=60000)
    p.add_argument(
        "--policy",
        default=None,
        help="Optional PPO checkpoint (.pt) for policy-guided segment re-stitching",
    )
    p.add_argument(
        "--policy-rollouts",
        type=int,
        default=3,
        help="Rollouts per beam candidate when --policy is provided",
    )
    p.add_argument(
        "--coord-passes",
        type=int,
        default=0,
        help="Stage 3 deterministic de-chatter + multi-scale coordinate descent passes",
    )
    p.add_argument(
        "--repair-iters",
        type=int,
        default=0,
        help="Post-checkpoint transition repair evals per improved segment candidate",
    )
    args = p.parse_args()

    bruteforce_replay(
        replay_path=args.input_replay,
        track_path=args.track,
        output_path=args.output,
        workers=args.workers,
        iters_per_seg=args.iters_per_seg,
        beam_width=args.beam_width,
        full_polish_iters=args.full_polish_iters,
        wall_impulse_threshold=args.wall_impulse_threshold,
        speed_weight=args.speed_weight,
        seed=args.seed,
        max_frames=args.max_frames,
        policy_path=args.policy,
        policy_rollouts=args.policy_rollouts,
        coord_passes=args.coord_passes,
        repair_iters=args.repair_iters,
    )


if __name__ == "__main__":
    main()
