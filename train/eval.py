from __future__ import annotations

import argparse
from pathlib import Path

import torch

from env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv
from train.model import ActorCritic, RunningMeanStd


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    track_path: str | Path | None = None,
    replay_out: str | Path | None = None,
    substeps: int | None = None,
    max_frames: int | None = None,
    wall_impulse_threshold: float | None = None,
    no_wall_kill: bool = False,
) -> dict[str, object]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    hidden_dim = int(cfg.get("hidden_dim", 256))
    use_layer_norm = bool(cfg.get("use_layer_norm", False))
    activation = str(cfg.get("activation", "tanh"))
    resolved_track = track_path or cfg.get("track")
    resolved_substeps = substeps or int(cfg.get("substeps", 50))
    resolved_max_frames = max_frames or int(cfg.get("max_frames", 60000))
    if no_wall_kill:
        resolved_wall_thresh: float | None = None
    elif wall_impulse_threshold is not None:
        resolved_wall_thresh = wall_impulse_threshold
    else:
        cfg_thresh = cfg.get("wall_impulse_threshold", 20.0)
        resolved_wall_thresh = float(cfg_thresh) if cfg_thresh is not None else 20.0

    model = ActorCritic(
        OBS_DIM,
        NUM_ACTIONS,
        hidden_dim=hidden_dim,
        use_layer_norm=use_layer_norm,
        activation=activation,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    obs_rms = RunningMeanStd((OBS_DIM,))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    env = PolyTrackEnv(
        track_path=resolved_track,
        substeps=resolved_substeps,
        max_frames=resolved_max_frames,
        wall_impulse_threshold=resolved_wall_thresh,
    )
    try:
        raw_obs, _ = env.reset()
        total_reward = 0.0
        max_speed = 0.0
        steps = 0
        last_info: dict[str, object] = {}

        while True:
            norm_obs = torch.as_tensor(obs_rms.normalize(raw_obs)).unsqueeze(0)
            with torch.no_grad():
                action = int(model.get_greedy_action(norm_obs).item())
            raw_obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            max_speed = max(max_speed, float(info["speed_kmh"]))
            steps += 1
            last_info = info
            if term or trunc:
                break

        replay_str = env.export_replay()
        if replay_out:
            out_path = Path(replay_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(replay_str, encoding="utf-8")

        result = {
            "steps": steps,
            "frames": last_info.get("frames", 0),
            "has_finished": bool(last_info.get("has_finished", False)),
            "finish_frames": last_info.get("finish_frames", None),
            "max_progress_m": float(last_info.get("max_progress_m", 0.0)),
            "checkpoint": int(last_info.get("checkpoint", 0)),
            "max_speed_kmh": max_speed,
            "total_reward": total_reward,
            "replay": replay_str,
        }
        return result
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained PolyTrack checkpoint greedily")
    p.add_argument("checkpoint", help="Path to .pt checkpoint")
    p.add_argument("--track", default=None)
    p.add_argument("--replay-out", default=None)
    p.add_argument("--no-wall-kill", action="store_true", help="Disable border-hit insta-death during eval")
    args = p.parse_args()

    res = evaluate_checkpoint(
        args.checkpoint,
        track_path=args.track,
        replay_out=args.replay_out,
        no_wall_kill=args.no_wall_kill,
    )
    fin = f"{res['finish_frames'] / 1000:.3f}s" if res["finish_frames"] is not None else "DNF"
    print(
        f"Eval: finish={fin} | max_prog={res['max_progress_m']:.1f}m | "
        f"cp={res['checkpoint']} | max_speed={res['max_speed_kmh']:.1f} km/h | "
        f"return={res['total_reward']:.1f} | replay_len={len(res['replay'])}"
    )


if __name__ == "__main__":
    main()
