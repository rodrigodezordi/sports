import numpy as np
import pytest

from sports.annotators.dashboard import MatchDashboard
from sports.common.match_stats import MatchTimeline, pitch_control_grid

FPS = 25


def _match():
    """Player 1 (team 0) passes to player 2 (team 0), who loses it to player 3 (team 1)."""
    holders = [(1, 0, (30.0, 30.0)), (2, 0, (50.0, 30.0)), (3, 1, (70.0, 40.0))]
    bola, dados = [], []
    f = 0
    for pid, team, xy in holders:
        for _ in range(FPS):   # 1 s on each player
            bola.append(dict(frame=f, t=f / FPS, x_m=xy[0] + 0.5, y_m=xy[1], owner_id=pid,
                             owner_team=team, owner_dist_m=0.5))
            f += 1
        for k in range(10):    # ball travelling, nobody close
            bola.append(dict(frame=f, t=f / FPS, x_m=xy[0] + 2 * k, y_m=xy[1], owner_id=pid,
                             owner_team=team, owner_dist_m=5.0))
            f += 1
    for n in range(0, f, 5):
        t = n / FPS
        dados.append({"t": t, "p": [[1, 0, 30.0 + t, 30.0, 0], [2, 0, 50.0, 30.0, 0],
                                    [3, 1, 70.0, 40.0, 0], [4, 1, 90.0, 34.0, 1], [9, 3, 52.0, 20.0, 0]],
                      "b": None})
    return dados, bola


def test_passes_and_possession():
    dados, bola = _match()
    tl = MatchTimeline(dados, bola, 105, 68, shots=[{"t": 3.5, "team": 1, "on_target": True}])
    assert [(p["from"], p["to"], p["completed"]) for p in tl.passes] == [(1, 2, True), (2, 3, False)]
    st = tl.stats_at(tl.t_end)
    assert st["passes"] == [2, 0] and st["passes_ok"] == [1, 0]
    assert st["shots"] == [0, 1] and st["on_target"] == [0, 1]
    assert tl.stats_at(1.0)["passes"] == [0, 0]
    p0, p1, _ = tl.possession_at(tl.t_end)
    assert p0 == pytest.approx(2 * 100 / 3, abs=6) and p0 + p1 == pytest.approx(100)
    assert tl.possession_at(0.5)[2] == 0


def test_interpolation_and_distance():
    dados, bola = _match()
    tl = MatchTimeline(dados, bola, 105, 68)
    ids, tm, xy, _ = tl.players_at(0.1)
    assert xy[list(ids).index(1), 0] == pytest.approx(30.1, abs=1e-6)
    assert tl.stats_at(tl.t_end)["distance_km"][0] == pytest.approx(tl.t[-1] / 1000, rel=0.05)


def test_pitch_control_symmetry():
    xy0, xy1 = np.array([[30.0, 34.0]]), np.array([[75.0, 34.0]])
    v = np.zeros((1, 2))
    p = pitch_control_grid(xy0, v, xy1, v, 105, 68)
    assert p.shape == (68, 105)
    assert p[:, :40].mean() > 0.95 and p[:, 65:].mean() < 0.05
    assert p.mean() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("layout", ["abaixo", "sobre"])
def test_render(layout):
    dados, bola = _match()
    tl = MatchTimeline(dados, bola, 105, 68, goals=[(2.0, 0)])
    d = MatchDashboard(tl, 640, 360, layout=layout)
    frame = np.full((360, 640, 3), 90, np.uint8)
    for t in (0.0, 1.3, 2.0, tl.t_end):
        out = d.render(frame, t)
        assert out.shape == (d.out_h, d.out_w, 3)
    assert d.out_h == (360 + d.band_h if layout == "abaixo" else 360) and d.out_h % 2 == 0


def test_final_third_entries():
    # team 0 lines up on the left (attacks the right goal); one of its players carries
    # the ball from x = 50 to x = 92, back to 40, to x = 75 (short of the last of 4 equal
    # strips, x = 78.75) and in again: two entries
    dados = [{"t": t / 5, "p": [[1, 0, 20.0, 30.0, 0], [2, 0, 30.0, 40.0, 0], [3, 1, 80.0, 30.0, 0],
                                [4, 1, 90.0, 40.0, 0]], "b": None} for t in range(0, 5 * 30)]
    xs = np.r_[np.linspace(50, 92, 5 * FPS), np.linspace(92, 40, 5 * FPS), np.linspace(40, 75, 5 * FPS),
               np.linspace(75, 40, 5 * FPS), np.linspace(40, 95, 5 * FPS)]
    bola = [dict(frame=f, t=f / FPS, x_m=float(x), y_m=34.0, owner_id=2, owner_team=0, owner_dist_m=0.5)
            for f, x in enumerate(xs)]
    tl = MatchTimeline(dados, bola, 105, 68)
    assert [e["team"] for e in tl.final_third] == [0, 0]
    assert tl.final_third[0]["x"] == pytest.approx(78.75, abs=1.0)
    assert tl.zone_lines_m() == pytest.approx([26.25, 52.5, 78.75])
    assert tl.final_third[1]["t"] > 20
    assert tl.stats_at(tl.final_third[0]["t"] - 0.1)["final_third"] == [0, 0]
    assert tl.stats_at(tl.ball_t[-1])["final_third"] == [2, 0]
    assert tl.last_event(tl.final_third[1]["t"] + 1)["kind"] == "final_third"
