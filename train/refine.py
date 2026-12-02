from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from env.polytrack_env import _find_node

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
_REFINE_WORKER = _REPO_ROOT / "sim/refine_worker.mjs"

_CHANNELS = ("left", "right", "up", "down")
_STEER_DRIFT_CHANNELS = ("left", "right", "down")
_DELTAS = (-150, -50, -15, -3, 3, 15, 50, 150)
_PULSE_DURATIONS = (10, 20, 35, 50, 80, 120)


def _normalize_toggles(toggles: dict[str, list[int]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for ch in ("up", "right", "down", "left", "reset"):
        arr = sorted(max(0, round(v)) for v in toggles.get(ch, []))
        cleaned: list[int] = []
        for f in arr:
            if cleaned and cleaned[-1] == f:
                cleaned.pop()
            else:
                cleaned.append(f)
        out[ch] = cleaned
    return out


class _RefineWorker:
    def __init__(self, track_path: str | Path):
        node_bin = _find_node()
        self.proc = subprocess.Popen(
            [node_bin, str(_REFINE_WORKER), str(track_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1,
            text=True,
        )

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("refine_worker.mjs closed stdout unexpectedly")
        return json.loads(line)

    def decode(self, replay_str: str) -> dict[str, list[int]]:
        return self._rpc({"cmd": "decode", "replay": replay_str})["toggles"]

    def encode(self, toggles: dict[str, list[int]]) -> str:
        return self._rpc({"cmd": "encode", "toggles": toggles})["replay"]

    def send_eval(self, toggles: dict[str, list[int]], max_frames: int) -> None:
        assert self.proc.stdin is not None
        payload = {"cmd": "eval", "toggles": toggles, "maxFrames": int(max_frames)}
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def recv_eval(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("refine_worker.mjs closed stdout unexpectedly")
        return json.loads(line)

    def eval_toggles(self, toggles: dict[str, list[int]], max_frames: int) -> dict[str, Any]:
        self.send_eval(toggles, max_frames)
        return self.recv_eval()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._rpc({"cmd": "close"})
                self.proc.wait(timeout=5)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait(timeout=5)


def _mutate_toggles(
    toggles: dict[str, list[int]],
    max_frame: int,
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    cand = copy.deepcopy(toggles)
    non_empty = [ch for ch in _CHANNELS if len(cand[ch]) > 0]
    if not non_empty:
        return cand

    op = int(rng.integers(0, 11))
    ch = non_empty[int(rng.integers(0, len(non_empty)))]
    arr = cand[ch]

    if op == 0 or (op in (1, 2) and len(arr) < 2):
        # Single toggle shift (coarse/medium/fine: ±150, ±50, ±15, ±3ms)
        idx = int(rng.integers(0, len(arr)))
        delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
        arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))
    elif op == 1:
        # Shift a press/release window together
        pair_idx = int(rng.integers(0, len(arr) // 2)) * 2
        delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
        arr[pair_idx] = int(np.clip(arr[pair_idx] + delta, 0, max_frame - 1))
        arr[pair_idx + 1] = int(np.clip(arr[pair_idx + 1] + delta, 0, max_frame - 1))
    elif op == 2:
        # Resize a press/release window
        pair_idx = int(rng.integers(0, len(arr) // 2)) * 2
        d1 = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
        d2 = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
        arr[pair_idx] = int(np.clip(arr[pair_idx] + d1, 0, max_frame - 1))
        arr[pair_idx + 1] = int(np.clip(arr[pair_idx + 1] + d2, 0, max_frame - 1))
    elif op == 3:
        # Multi-toggle simultaneous shift (move entire corner entry/exit earlier or later)
        anchor_ch = non_empty[int(rng.integers(0, len(non_empty)))]
        anchor_idx = int(rng.integers(0, len(cand[anchor_ch])))
        center = cand[anchor_ch][anchor_idx]
        radius = int(rng.integers(250, 1201))
        delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
        for c in non_empty:
            for i, f in enumerate(cand[c]):
                if abs(f - center) <= radius:
                    cand[c][i] = int(np.clip(f + delta, 0, max_frame - 1))
    elif op == 4:
        # Multi-toggle local jitter within a 1000ms window
        anchor_ch = non_empty[int(rng.integers(0, len(non_empty)))]
        anchor_idx = int(rng.integers(0, len(cand[anchor_ch])))
        center = cand[anchor_ch][anchor_idx]
        for c in non_empty:
            for i, f in enumerate(cand[c]):
                if abs(f - center) <= 1000 and rng.random() < 0.5:
                    delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
                    cand[c][i] = int(np.clip(f + delta, 0, max_frame - 1))
    elif op == 5:
        # Insert a short steer/drift pulse
        pulse_ch = _STEER_DRIFT_CHANNELS[int(rng.integers(0, len(_STEER_DRIFT_CHANNELS)))]
        t0 = int(rng.integers(0, max(1, max_frame - 20)))
        dur = int(_PULSE_DURATIONS[int(rng.integers(0, len(_PULSE_DURATIONS)))])
        t1 = min(max_frame - 1, t0 + dur)
        if t1 > t0:
            cand[pulse_ch].extend([t0, t1])
    elif op == 6:
        # Delete a steer/drift pulse (if any channel has a pair)
        deletable = [c for c in _STEER_DRIFT_CHANNELS if len(cand[c]) >= 2]
        if deletable:
            del_ch = deletable[int(rng.integers(0, len(deletable)))]
            pair_idx = int(rng.integers(0, len(cand[del_ch]) // 2)) * 2
            del cand[del_ch][pair_idx : pair_idx + 2]
        else:
            idx = int(rng.integers(0, len(arr)))
            delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
            arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))
    elif op == 7:
        # Full-send: delete a down (brake) pulse or an up-off (coast) gap
        up_gaps = [
            2 * k + 1
            for k in range((len(cand["up"]) - 1) // 2)
            if cand["up"][2 * k + 2] - cand["up"][2 * k + 1] <= 500
        ]
        if len(cand["down"]) >= 2 and (not up_gaps or rng.random() < 0.5):
            pair_idx = int(rng.integers(0, len(cand["down"]) // 2)) * 2
            del cand["down"][pair_idx : pair_idx + 2]
        elif up_gaps:
            gap_idx = up_gaps[int(rng.integers(0, len(up_gaps)))]
            del cand["up"][gap_idx : gap_idx + 2]
        else:
            idx = int(rng.integers(0, len(arr)))
            delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
            arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))
    elif op == 8:
        # De-wiggle: delete a short (<150ms) left/right steering wiggle pulse
        short_wiggles: list[tuple[str, int]] = []
        for sc in ("left", "right"):
            s_arr = cand[sc]
            for k in range(len(s_arr) // 2):
                if s_arr[2 * k + 1] - s_arr[2 * k] < 150:
                    short_wiggles.append((sc, 2 * k))
        if short_wiggles:
            sc, pair_idx = short_wiggles[int(rng.integers(0, len(short_wiggles)))]
            del cand[sc][pair_idx : pair_idx + 2]
        else:
            idx = int(rng.integers(0, len(arr)))
            delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
            arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))
    elif op == 9:
        # Corner-cutting (a): earlier turn-in + sharper apex cut (shift left/right start earlier 40-250ms)
        steer_chs = [sc for sc in ("left", "right") if len(cand[sc]) >= 2]
        if steer_chs:
            sc = steer_chs[int(rng.integers(0, len(steer_chs)))]
            pair_idx = int(rng.integers(0, len(cand[sc]) // 2)) * 2
            shift = int(rng.integers(40, 251))
            cand[sc][pair_idx] = max(0, cand[sc][pair_idx] - shift)
        else:
            idx = int(rng.integers(0, len(arr)))
            delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
            arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))
    else:
        # Corner-cutting (b): insert brief 50-180ms brake-tap drift (down) during a steer turn
        steer_chs = [sc for sc in ("left", "right") if len(cand[sc]) >= 2]
        if steer_chs:
            sc = steer_chs[int(rng.integers(0, len(steer_chs)))]
            pair_idx = int(rng.integers(0, len(cand[sc]) // 2)) * 2
            s0, s1 = cand[sc][pair_idx], cand[sc][pair_idx + 1]
            if s1 > s0 + 20:
                t0 = int(rng.integers(s0, max(s0 + 1, s1 - 10)))
                dur = int(rng.integers(50, 181))
                t1 = min(max_frame - 1, t0 + dur)
                if t1 > t0:
                    cand["down"].extend([t0, t1])
        else:
            idx = int(rng.integers(0, len(arr)))
            delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
            arr[idx] = int(np.clip(arr[idx] + delta, 0, max_frame - 1))

    return _normalize_toggles(cand)


def refine_replay(
    replay_path: str | Path,
    track_path: str | Path = _DEFAULT_TRACK,
    output_path: str | Path | None = None,
    iterations: int = 100,
    seed: int = 42,
    max_frames: int = 60000,
    workers: int = 1,
) -> dict[str, Any]:
    num_workers = max(1, int(workers))
    replay_p = Path(replay_path)
    replay_str = replay_p.read_text(encoding="utf-8").strip()
    out_p = Path(output_path) if output_path else replay_p.with_name(f"{replay_p.stem}_refined.replay")

    rng = np.random.default_rng(seed)
    worker_pool = [_RefineWorker(track_path) for _ in range(num_workers)]
    lead_worker = worker_pool[0]
    try:
        best_toggles = _normalize_toggles(lead_worker.decode(replay_str))
        base_res = lead_worker.eval_toggles(best_toggles, max_frames=max_frames)
        if not base_res.get("hasFinished") or base_res.get("finishFrames") is None:
            raise ValueError(f"Input replay {replay_p} does not finish the track")

        initial_frames = int(base_res["finishFrames"])
        best_frames = initial_frames
        print(
            f"Baseline finish: {best_frames / 1000:.3f}s ({best_frames} frames) "
            f"[workers={num_workers}, iters={iterations}]"
        )

        for it in range(1, iterations + 1):
            cands = [_mutate_toggles(best_toggles, best_frames, rng) for _ in range(num_workers)]
            for w, cand in zip(worker_pool, cands):
                w.send_eval(cand, max_frames=best_frames)
            results = [w.recv_eval() for w in worker_pool]

            round_best_ff = best_frames
            round_best_cand: dict[str, list[int]] | None = None
            for cand, res in zip(cands, results):
                if res.get("hasFinished") and res.get("finishFrames") is not None:
                    ff = int(res["finishFrames"])
                    if ff < round_best_ff:
                        round_best_ff = ff
                        round_best_cand = cand

            if round_best_cand is not None:
                diff = best_frames - round_best_ff
                best_frames = round_best_ff
                best_toggles = round_best_cand
                print(
                    f"  [iter {it:4d}/{iterations}] ★ Improved PB: "
                    f"{best_frames / 1000:.3f}s (-{diff}ms)"
                )

        improved_ms = initial_frames - best_frames
        if improved_ms > 0 or output_path is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(lead_worker.encode(best_toggles), encoding="utf-8")

        return {
            "initial_finish_frames": initial_frames,
            "best_finish_frames": best_frames,
            "improved_ms": improved_ms,
            "output_path": str(out_p) if (improved_ms > 0 or output_path is not None) else None,
        }
    finally:
        for w in worker_pool:
            w.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Refine a finished PolyTrack replay for faster time")
    p.add_argument("--replay", required=True, help="Path to input .replay file")
    p.add_argument("--track", default=str(_DEFAULT_TRACK), help="Path to .track file")
    p.add_argument("--output", default=None, help="Output .replay path (default: <stem>_refined.replay)")
    p.add_argument("--iterations", "--iters", type=int, default=200, dest="iterations")
    p.add_argument("--workers", type=int, default=1, help="Number of parallel refine_worker.mjs processes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, default=60000)
    args = p.parse_args()

    res = refine_replay(
        replay_path=args.replay,
        track_path=args.track,
        output_path=args.output,
        iterations=args.iterations,
        seed=args.seed,
        max_frames=args.max_frames,
        workers=args.workers,
    )
    print(
        f"Refinement done: {res['initial_finish_frames'] / 1000:.3f}s -> "
        f"{res['best_finish_frames'] / 1000:.3f}s (saved {res['improved_ms']}ms)"
    )


if __name__ == "__main__":
    main()
