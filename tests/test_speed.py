import numpy as np

from sports.common.speed import SpeedConfig, SpeedTracker, draw_sprints

FPS = 30


def _run(path_xy, ids=None, tracker=None):
    tracker = tracker or SpeedTracker(SpeedConfig(threshold_kmh=20))
    out = []
    for f, xy in enumerate(path_xy):
        ids_ = ids[f] if ids is not None else [7]
        kmh, sp = tracker.update(f / FPS, ids_, np.array([xy]), np.array([[100 + f, 200]]))
        out.append((kmh[0], sp[0]))
    return out, tracker


def test_sprint_is_shown_and_jitter_is_not():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 1 / FPS)
    # 3 s at 25 km/h (6.94 m/s) with 30 cm of detector jitter
    run = np.column_stack([10 + 6.94 * t, np.full_like(t, 30)]) + rng.normal(0, 0.3, (len(t), 2))
    out, _ = _run(run)
    kmh = np.array([o[0] for o in out[-30:]])
    assert np.all(np.abs(kmh - 25) < 3)
    assert out[-1][1]
    assert not out[10][1]          # not yet: needs ~1 s of history
    # standing still with the same jitter: never a sprint
    still = np.column_stack([np.full_like(t, 40), np.full_like(t, 20)]) + rng.normal(0, 0.3, (len(t), 2))
    out, _ = _run(still)
    assert not any(o[1] for o in out)


def test_id_switch_jump_is_not_a_sprint():
    t = np.arange(0, 3, 1 / FPS)
    # walking at 5 km/h, then the ID jumps 15 m to another player and walks on
    xy = np.column_stack([20 + 1.4 * t, np.full_like(t, 30)])
    xy[45:, 0] += 15
    out, _ = _run(xy)
    assert not any(o[1] for o in out)
    assert all(not np.isfinite(o[0]) or o[0] < 10 for o in out)


def test_draw_sprints_draws_label():
    frame = np.zeros((360, 640, 3), np.uint8)
    tr = SpeedTracker()
    t = np.arange(0, 2, 1 / FPS)
    for f, tk in enumerate(t):
        kmh, sp = tr.update(tk, [3], np.array([[10 + 7 * tk, 30]]), np.array([[100 + 2 * f, 200]]))
    out = draw_sprints(frame.copy(), [3], np.array([[220, 200]]), kmh, sp, tr)
    assert sp[0] and out.sum() > 0


def test_trail_colour_follows_speed_band():
    from sports.common.speed import BAND_COLORS, speed_band
    assert [speed_band(v) for v in (21, 24, 26, 28, 31, np.nan)] == [0, 1, 1, 2, 2, 0]
    # accelerates from 18 to 32 km/h in 2 s: the trail ends red, with yellow and orange behind it
    tr = SpeedTracker(SpeedConfig(threshold_kmh=20, trail_s=2.0))
    t = np.arange(0, 3, 1 / FPS)
    v = np.interp(t, [0, 1, 3], [18, 18, 32]) / 3.6
    x = 10 + np.concatenate([[0], np.cumsum(v[1:] * np.diff(t))])
    for f, tk in enumerate(t):
        kmh, sp = tr.update(tk, [5], np.array([[x[f], 30]]), np.array([[50 + 3 * f, 200]]))
    assert sp[0] and speed_band(kmh[0]) == 2
    bands = {speed_band(k) for k in tr.trail_kmh(5)}
    assert bands == {0, 1, 2}
    frame = draw_sprints(np.zeros((360, 640, 3), np.uint8), [5], np.array([[320, 200]]), kmh, sp, tr)
    for c in BAND_COLORS:
        assert (frame == np.array(c, np.uint8)).all(axis=2).any()
