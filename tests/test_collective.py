import numpy as np
import pytest

from sports.common import collective as C


def _square(cx, cy, side=10.0):
    h = side / 2
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def test_linear_metrics_of_a_square():
    xy = _square(50, 34)
    opp = xy + [0, 3]
    m = C.team_metrics(xy, opp, own_goal_x=0.0)
    assert m["cx"] == pytest.approx(50) and m["cy"] == pytest.approx(34)
    assert m["length"] == pytest.approx(10) and m["width"] == pytest.approx(10)
    assert m["lw_ratio"] == pytest.approx(1)
    assert m["area"] == pytest.approx(100)
    assert m["stretch_index"] == pytest.approx(np.hypot(5, 5))
    # 4 sides of 10 and 2 diagonals of 10*sqrt(2): sqrt(4*100 + 2*200)
    assert m["team_spread"] == pytest.approx(np.sqrt(800))
    assert m["separateness"] == pytest.approx(4 * 3)
    assert m["individual_area"] == pytest.approx(25)


def test_collinear_and_small_teams():
    assert C.convex_hull_area(np.array([[0, 0], [1, 1], [2, 2]], float)) == 0.0
    assert np.isnan(C.convex_hull_area(np.array([[0, 0], [1, 1]], float)))


def test_sectors_follow_own_goal():
    xy = np.array([[10, 30], [12, 40], [30, 30], [32, 40], [50, 30], [52, 40]], float)
    dm, df, mf = C.sector_distances(xy, own_goal_x=0.0)
    assert dm == pytest.approx(20) and mf == pytest.approx(20) and df == pytest.approx(40)


def test_voronoi_halves():
    v = C.VoronoiGrid(100, 60, 1.0)
    s0, s1 = v.shares(np.array([[25.0, 30.0]]), np.array([[75.0, 30.0]]))
    assert s0 == pytest.approx(0.5) and s1 == pytest.approx(0.5)


def _dados(n=200, dt=0.2):
    out = []
    for k in range(n):
        t = k * dt
        shift = 5 * np.sin(t)
        p = [[i, 0, 20 + 5 * i + shift, 10 + 6 * i, 0] for i in range(8)]
        p += [[100 + i, 1, 50 + 5 * i + shift, 12 + 6 * i, 0] for i in range(8)]
        p += [[50, 0, 2.0, 34.0, 1], [150, 1, 103.0, 34.0, 1], [99, 3, 52.0, 30.0, 0]]
        if k % 50 == 0:   # some frames with few visible players
            p = p[:3] + p[8:11]
        out.append({"t": t, "p": p, "b": None})
    return out


def test_frame_metrics_and_summary():
    dados = _dados()
    cfg = C.CollectiveConfig()
    assert C.own_goal_sides(dados, cfg) == {0: 0.0, 1: 105.0}
    rows = C.frame_metrics(dados, cfg)
    assert len(rows) == len(dados)
    assert np.isnan(rows[0]["area_0"]) and np.isnan(rows[0]["centroid_dist"])
    assert rows[1]["n_0"] == 8  # goalkeeper left out
    assert rows[1]["centroid_dist"] == pytest.approx(np.hypot(30, 2), abs=1e-6)
    assert rows[1]["voronoi_share_0"] + rows[1]["voronoi_share_1"] == pytest.approx(1)
    s = C.summarize(rows)
    assert s["area_0"]["valid"] == len(dados) - 4
    assert s["length_0"]["mean"] == pytest.approx(35)


def test_entropies():
    rng = np.random.default_rng(0)
    regular = np.sin(np.linspace(0, 20 * np.pi, 300))
    noise = rng.normal(size=300)
    assert C.sample_entropy(regular) < C.sample_entropy(noise)
    assert C.approximate_entropy(regular) < C.approximate_entropy(noise)
    assert C.shannon_entropy(np.ones(50)) == 0.0
    assert C.shannon_entropy(np.arange(1000), bins=8) == pytest.approx(3, abs=1e-6)


def test_windowed_entropies_skip_long_gaps():
    t = np.arange(0, 200, 0.2)
    x = np.sin(t)
    x[500:520] = np.nan    # 4 s gap: splits the series
    rows = C.windowed_entropies(t, x, C.CollectiveConfig(entropy_window_s=30))
    assert len(rows) == 6   # 100 s + 96 s pieces -> 3 + 3 windows
    assert all(r["t1"] < 100 or r["t0"] > 103 for r in rows)


def test_relative_phase():
    t = np.arange(0, 120, 0.2)
    a, b = np.sin(t), np.sin(t - np.pi / 2)
    _, ph, s = C.relative_phase_series(t, a, a.copy())
    assert s["in_phase_pct"] == pytest.approx(100)
    _, ph, s = C.relative_phase_series(t, a, b)
    assert s["circular_mean_deg"] == pytest.approx(90, abs=5)
    assert s["coupling"] > 0.9
