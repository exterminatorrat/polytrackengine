from pathlib import Path

import pytest

from train.bruteforce import BruteforceWorker, bruteforce_replay

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
_CANDIDATE_REPLAYS = (
    _REPO_ROOT / "runs/summer1_wr_v2/replays/pb_24.141s_step1830448.replay",
    _REPO_ROOT / "runs/summer1_wr/eval_refined.replay",
)


def _find_seed_replay() -> Path | None:
    for p in _CANDIDATE_REPLAYS:
        if p.exists():
            return p
    return None


def test_analyze_and_eval_segment_early_stop():
    seed_replay = _find_seed_replay()
    if seed_replay is None:
        pytest.skip("No seed replay found for bruteforce worker test")

    replay_str = seed_replay.read_text(encoding="utf-8").strip()
    worker = BruteforceWorker(_DEFAULT_TRACK)
    try:
        ana = worker.analyze(replay_str, max_frames=60000)
        assert ana["hasFinished"] is True
        assert isinstance(ana["finishFrames"], int) and ana["finishFrames"] > 0
        cps = ana["checkpointEvents"]
        assert len(cps) >= 1
        assert cps[0]["cp"] == 0
        assert 0 < cps[0]["frame"] < ana["finishFrames"]
        assert cps[0]["speedKmh"] > 0
        assert set(cps[0]["pos"].keys()) == {"x", "y", "z"}
        assert set(cps[0]["quat"].keys()) == {"x", "y", "z", "w"}

        seg0 = worker.eval_segment(
            ana["toggles"],
            target_cp=0,
            max_frames=ana["finishFrames"],
            wall_impulse_threshold=0.0,
        )
        assert seg0["reached"] is True
        assert seg0["frame"] == cps[0]["frame"]
        assert seg0["hasFinished"] is False
        assert seg0["frame"] < ana["finishFrames"]
    finally:
        worker.close()


def test_bruteforce_replay_smoke(tmp_path: Path):
    seed_replay = _find_seed_replay()
    if seed_replay is None:
        pytest.skip("No seed replay found for bruteforce smoke test")

    out_path = tmp_path / "smoke_out.replay"
    res = bruteforce_replay(
        replay_path=seed_replay,
        track_path=_DEFAULT_TRACK,
        output_path=out_path,
        workers=2,
        iters_per_seg=16,
        beam_width=2,
        full_polish_iters=16,
        seed=42,
    )
    assert res["best_finish_frames"] <= res["initial_finish_frames"]
    assert out_path.exists()

    worker = BruteforceWorker(_DEFAULT_TRACK)
    try:
        out_ana = worker.analyze(out_path.read_text(encoding="utf-8").strip())
        assert out_ana["hasFinished"] is True
        assert out_ana["finishFrames"] == res["best_finish_frames"]
    finally:
        worker.close()
