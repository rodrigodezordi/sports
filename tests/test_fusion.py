import numpy as np

from sports.common.fusion import estimate_sync, fuse

L, W = 105.0, 68.0


def _match(seed=0, seconds=60, hz=5):
    """22 players and a ball moving smoothly; returns positions per sample time."""
    rng = np.random.default_rng(seed)
    n = 22
    t = np.arange(0, seconds, 1 / hz)
    start = np.column_stack([rng.uniform(10, 95, n), rng.uniform(5, 63, n)])
    phase = rng.uniform(0, 2 * np.pi, (n, 2))
    amp = rng.uniform(3, 12, (n, 2))
    freq = rng.uniform(0.02, 0.08, (n, 2))
    xy = start[None] + amp[None] * np.sin(2 * np.pi * freq[None] * t[:, None, None] + phase[None])
    ball = np.column_stack([52 + 35 * np.sin(2 * np.pi * 0.03 * t), 34 + 20 * np.sin(2 * np.pi * 0.05 * t)])
    teams = np.array([0] * 11 + [1] * 11)
    return t, xy, ball, teams


def _dados(t, xy, ball, teams, ids, keep=None, noise=0.0, rng=None, team_swap=False, ball_every=1):
    out = []
    for k, tk in enumerate(t):
        p = []
        for i in range(xy.shape[1]):
            if keep is not None and not keep(xy[k, i]):
                continue
            x, y = xy[k, i] + (rng.normal(0, noise, 2) if noise else 0)
            tm = int(teams[i]) if not team_swap else 1 - int(teams[i])
            p.append([int(ids[i]), tm, round(float(x), 1), round(float(y), 1), 0])
        b = [round(float(ball[k, 0]), 1), round(float(ball[k, 1]), 1)] if k % ball_every == 0 else None
        out.append({"t": round(float(tk), 2), "p": p, "b": b})
    return out


def _bola(t, ball, fps, every=1):
    return [{"frame": int(round(tk * fps)), "t": float(tk), "x_m": float(ball[k, 0]), "y_m": float(ball[k, 1]),
             "owner_id": None, "owner_team": None, "owner_dist_m": None}
            for k, tk in enumerate(t) if k % every == 0]


def test_sync_finds_offset_mirroring_and_team_swap():
    rng = np.random.default_rng(1)
    t, xy, ball, teams = _match(seconds=80)
    main = _dados(t, xy, ball, teams, ids=np.arange(22), noise=0.8, rng=rng)
    # aux camera: starts 12.4 s later in the match, sees only one half, teams swapped, pitch mirrored
    off = 12.4
    sel = t >= off
    t_aux = t[sel] - off
    xy_aux = xy[sel].copy()
    xy_aux[..., 0] = L - xy_aux[..., 0]
    xy_aux[..., 1] = W - xy_aux[..., 1]
    aux = _dados(t_aux, xy_aux, ball[sel], teams, ids=np.arange(100, 122), noise=0.4, rng=rng,
                 keep=lambda p: p[0] > 45, team_swap=True)
    s = estimate_sync(main, aux, L, W, search_s=(-30, 30))
    assert abs(s.offset_s - off) <= 0.1
    assert s.flip_x and s.flip_y
    assert s.team_map[0] == 1 and s.team_map[1] == 0
    assert s.confident


def test_fuse_uses_aux_ball_and_keeps_main_ids():
    rng = np.random.default_rng(2)
    t, xy, ball, teams = _match(seconds=30)
    fps = 30.0
    main = _dados(t, xy, ball, teams, ids=np.arange(22), noise=1.0, rng=rng,
                  keep=lambda p: p[1] > 8)   # main camera misses the near touchline
    # main camera sees the ball rarely and badly; aux camera sees it well
    bad = ball + rng.normal(0, 4, ball.shape)
    bola_main = _bola(t, bad, fps, every=3)
    aux = _dados(t - 5.0, xy, ball, teams, ids=np.arange(500, 522), noise=0.2, rng=rng)
    bola_aux = _bola(t - 5.0, ball, fps)
    s = estimate_sync(main, aux, L, W, search_s=(-10, 10))
    assert abs(s.offset_s - 5.0) <= 0.1
    dados, bola, info = fuse(main, bola_main, aux, bola_aux, s, fps, L, W)
    main_ids = set(range(22))
    # every main ID is still there; aux players matched to them did not create new IDs
    ids = {r[0] for q in dados for r in q["p"]}
    assert main_ids <= ids
    extra = ids - main_ids
    # only the players the main camera missed (near touchline) come from the aux camera
    assert all(i >= 10_000_000 for i in extra)
    assert info["jogadores_combinados"] > 0
    # the ball is the aux one where both exist
    k = 30
    b = min(bola, key=lambda b: abs(b["t"] - t[k]))
    assert b.get("camera") == 2 and abs(b["t"] - t[k]) <= 0.1
    assert np.hypot(b["x_m"] - ball[k, 0], b["y_m"] - ball[k, 1]) < 1.0
    # no main-camera ball left where the aux camera sees it
    assert not any(b.get("camera") != 2 and 0 <= b["t"] <= 24 for b in bola)
