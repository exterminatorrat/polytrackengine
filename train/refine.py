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
_DELTAS = (-200, -100, -50, -25, -10, -5, 5, 10, 25, 50, 100, 200)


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

    def eval_toggles(self, toggles: dict[str, list[int]], max_frames: int) -> dict[str, Any]:
        return self._rpc({"cmd": "eval", "toggles": toggles, "maxFrames": int(max_frames)})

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

    op = int(rng.integers(0, 4))
    ch = non_empty[int(rng.integers(0, len(non_empty)))]
    arr = cand[ch]

    if op == 0 or len(arr) < 2:
        # Single toggle shift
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
    else:
        # Multi-toggle local burst within a 1000ms window
        anchor_ch = non_empty[int(rng.integers(0, len(non_empty)))]
        anchor_idx = int(rng.integers(0, len(cand[anchor_ch])))
        center = cand[anchor_ch][anchor_idx]
        for c in non_empty:
            for i, f in enumerate(cand[c]):
                if abs(f - center) <= 1000 and rng.random() < 0.5:
                    delta = int(_DELTAS[int(rng.integers(0, len(_DELTAS)))])
                    cand[c][i] = int(np.clip(f + delta, 0, max_frame - 1))

    return cand


def refine_replay(
    replay_path: str | Path,
    track_path: str | Path = _DEFAULT_TRACK,
    output_path: str | Path | None = None,
    iterations: int = 100,
    seed: int = 42,
    max_frames: int = 60000,
) -> dict[str, Any]:
    replay_p = Path(replay_path)
    replay_str = replay_p.read_text(encoding="utf-8").strip()
    out_p = Path(output_path) if output_path else replay_p.with_name(f"{replay_p.stem}_refined.replay")

    rng = np.random.default_rng(seed)
    worker = _RefineWorker(track_path)
    try:
        best_toggles = worker.decode(replay_str)
        base_res = worker.eval_toggles(best_toggles, max_frames=max_frames)
        if not base_res.get("hasFinished") or base_res.get("finishFrames") is None:
            raise ValueError(f"Input replay {replay_p} does not finish the track")

        initial_frames = int(base_res["finishFrames"])
        best_frames = initial_frames
        print(f"Baseline finish: {best_frames / 1000:.3f}s ({best_frames} frames)")

        for it in range(1, iterations + 1):
            cand = _mutate_toggles(best_toggles, best_frames, rng)
            res = worker.eval_toggles(cand, max_frames=best_frames)
            if res.get("hasFinished") and res.get("finishFrames") is not None:
                ff = int(res["finishFrames"])
                if ff < best_frames:
                    diff = best_frames - ff
                    best_frames = ff
                    best_toggles = cand
                    print(
                        f"  [iter {it:4d}/{iterations}] ★ Improved PB: "
                        f"{best_frames / 1000:.3f}s (-{diff}ms)"
                    )

        improved_ms = initial_frames - best_frames
        if improved_ms > 0 or output_path is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(worker.encode(best_toggles), encoding="utf-8")

        return {
            "initial_finish_frames": initial_frames,
            "best_finish_frames": best_frames,
            "improved_ms": improved_ms,
            "output_path": str(out_p) if (improved_ms > 0 or output_path is not None) else None,
        }
    finally:
        worker.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Refine a finished PolyTrack replay for faster time")
    p.add_argument("--replay", required=True, help="Path to input .replay file")
    p.add_argument("--track", default=str(_DEFAULT_TRACK), help="Path to .track file")
    p.add_argument("--output", default=None, help="Output .replay path (default: <stem>_refined.replay)")
    p.add_argument("--iterations", type=int, default=200)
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
    )
    print(
        f"Refinement done: {res['initial_finish_frames'] / 1000:.3f}s -> "
        f"{res['best_finish_frames'] / 1000:.3f}s (saved {res['improved_ms']}ms)"
    )


if __name__ == "__main__":
    main()
