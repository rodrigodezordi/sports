"""
Métricas a partir das tabelas gravadas pelo rastreamento. Só pandas/numpy:
roda sem GPU e sem o vídeo, inclusive fora do Colab.

Tabelas de entrada:
    posicoes: frame, t, tracker_id, role ("jogador"/"goleiro"/"arbitro"),
              team (0/1, -1 = árbitro), x_m, y_m
    bola:     frame, t, x_m, y_m, owner_id, owner_team, owner_dist_m
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sports.common.shots import ShotDetectorConfig, detect_shots
from sports.pipeline.config import PipelineConfig

PEOPLE = ("jogador", "goleiro")


def team_of_ids(positions: pd.DataFrame) -> Dict[int, int]:
    """Team of each id = the one it got in most frames (fixes classifier "blinks")."""
    p = positions[positions.team.isin([0, 1])]
    if p.empty:
        return {}
    vote = p.groupby("tracker_id")["team"].agg(lambda s: int(s.value_counts().idxmax()))
    return {int(k): int(v) for k, v in vote.items()}


def clean_positions(positions: pd.DataFrame, length_m: float, width_m: float,
                    cfg: Optional[PipelineConfig] = None) -> pd.DataFrame:
    """
    Players and goalkeepers only, with:
    - points projected outside the pitch (2 m margin) removed;
    - the team of each id fixed by majority vote;
    - ids seen for less than `min_rastro_seg` dropped (noise, people crossing);
    - smoothed coordinates `x_s`, `y_s` (rolling median of `suavizar_seg`).
    """
    cfg = cfg or PipelineConfig()
    cols = list(positions.columns) + ["x_s", "y_s"]
    df = positions[positions.role.isin(PEOPLE)
                   & positions.x_m.between(-2, length_m + 2)
                   & positions.y_m.between(-2, width_m + 2)].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["team"] = df.tracker_id.map(team_of_ids(df)).fillna(-1).astype(int)
    df = df[df.team >= 0]
    span = df.groupby("tracker_id").t.agg(lambda s: s.max() - s.min())
    df = df[df.tracker_id.isin(span[span >= cfg.min_rastro_seg].index)]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.sort_values(["tracker_id", "frame"])
    dt = float(df.groupby("tracker_id").t.diff().median() or 0.1)
    win = max(1, int(round(cfg.suavizar_seg / max(dt, 1e-3))))
    for c in ("x", "y"):
        df[c + "_s"] = (df.groupby("tracker_id")[c + "_m"]
                        .transform(lambda s: s.rolling(win, center=True, min_periods=1).median()))
    return df.reset_index(drop=True)


def player_stats(people: pd.DataFrame, cfg: Optional[PipelineConfig] = None,
                 speed_window_s: float = 0.5) -> pd.DataFrame:
    """
    Per id: visible time, distance, metres per minute, mean and top speed (95th
    percentile) and sprints. Jumps faster than `vel_max_ms` (id swaps, bad
    calibration) and gaps longer than 1 s do not count.
    """
    cfg = cfg or PipelineConfig()
    cols = ["tracker_id", "team", "tempo_visivel_s", "distancia_m", "m_por_min",
            "vel_media_kmh", "vel_max_kmh", "sprints"]
    if people.empty:
        return pd.DataFrame(columns=cols)
    p = people.sort_values(["tracker_id", "frame"]).copy()
    g = p.groupby("tracker_id")
    p["dt"] = g.t.diff()
    p["dist"] = np.hypot(g.x_s.diff(), g.y_s.diff())
    dt_med = float(p.dt.median() or 0.1)
    k = max(1, int(round(speed_window_s / max(dt_med, 1e-3))))
    dtk = g.t.diff(k)
    p["speed"] = np.hypot(g.x_s.diff(k), g.y_s.diff(k)) / dtk
    p.loc[(p.dist / p.dt > cfg.vel_max_ms) | (p.dt > 1.0), "dist"] = np.nan
    p.loc[(p.speed > cfg.vel_max_ms) | (dtk > 1.5 * k * dt_med + 0.5), "speed"] = np.nan
    p.loc[p.dt > 1.0, "dt"] = np.nan

    sprint_ms = cfg.sprint_kmh / 3.6
    def sprints(s: pd.Series) -> int:
        fast = (s > sprint_ms).to_numpy()
        return int((fast & ~np.r_[False, fast[:-1]]).sum())   # starts of fast stretches

    stats = (p.groupby(["tracker_id", "team"])
              .agg(tempo_visivel_s=("dt", "sum"), distancia_m=("dist", "sum"),
                   vel_media_kmh=("speed", "mean"),
                   vel_max_kmh=("speed", lambda s: s.quantile(0.95) if s.notna().any() else np.nan),
                   sprints=("speed", sprints))
              .reset_index())
    stats[["vel_media_kmh", "vel_max_kmh"]] *= 3.6
    stats["m_por_min"] = stats.distancia_m / (stats.tempo_visivel_s / 60).replace(0, np.nan)
    return stats[cols].round(1).sort_values("distancia_m", ascending=False).reset_index(drop=True)


def possession(ball: pd.DataFrame, team_of: Dict[int, int], radius_m: float = 2.5) -> List[Optional[int]]:
    """% of the frames with a player within `radius_m` of the ball, per team."""
    if ball.empty:
        return [None, None]
    b = ball.dropna(subset=["owner_id"])
    b = b[b.owner_dist_m.astype(float) <= radius_m]
    teams = b.owner_id.astype(int).map(team_of).fillna(b.owner_team).astype(int)
    n0, n1 = int((teams == 0).sum()), int((teams == 1).sum())
    total = n0 + n1
    return [round(100 * n0 / total), round(100 * n1 / total)] if total else [None, None]


def average_positions(people: pd.DataFrame) -> pd.DataFrame:
    """Average position of each id (the tactical shape)."""
    if people.empty:
        return pd.DataFrame(columns=["tracker_id", "team", "x", "y", "n"])
    return (people.groupby(["tracker_id", "team"])
                  .agg(x=("x_s", "mean"), y=("y_s", "mean"), n=("x_s", "size"))
                  .reset_index().round(1))


def team_shape(people: pd.DataFrame) -> pd.DataFrame:
    """Per team, averaged over time: width, depth and centre of the block."""
    if people.empty:
        return pd.DataFrame(columns=["team", "largura_m", "profundidade_m", "centro_x", "centro_y"])
    g = people.groupby(["frame", "team"])
    per_frame = pd.DataFrame({
        "largura_m": g.y_s.max() - g.y_s.min(),
        "profundidade_m": g.x_s.max() - g.x_s.min(),
        "centro_x": g.x_s.mean(), "centro_y": g.y_s.mean(), "n": g.size()}).reset_index()
    per_frame = per_frame[per_frame.n >= 3]
    return per_frame.groupby("team")[["largura_m", "profundidade_m", "centro_x", "centro_y"]] \
        .mean().round(1).reset_index()


def heatmap(people: pd.DataFrame, length_m: float, width_m: float, cell_m: float = 3.0,
            team: Optional[int] = None, tracker_id: Optional[int] = None) -> np.ndarray:
    """Share of time per cell (rows = y, columns = x), summing to 1."""
    d = people
    if team is not None:
        d = d[d.team == team]
    if tracker_id is not None:
        d = d[d.tracker_id == tracker_id]
    nx, ny = max(1, int(round(length_m / cell_m))), max(1, int(round(width_m / cell_m)))
    h, _, _ = np.histogram2d(d.y_s, d.x_s, bins=[ny, nx], range=[[0, width_m], [0, length_m]])
    return h / h.sum() if h.sum() else h


SHOT_RESULT = {"on_target": "na direção do gol", "off_target": "para fora"}


def shots(ball: pd.DataFrame, fps: float, length_m: float, width_m: float,
          team_of: Dict[int, int], config: Optional[ShotDetectorConfig] = None) -> pd.DataFrame:
    """Finalizações, com as colunas em português."""
    log = ball.to_dict("records")
    s = detect_shots(log, fps, length_m, width_m, team_of=team_of, config=config)
    s = s.rename(columns={"player_id": "id", "goal": "gol", "team": "time", "distance_m": "distancia_m",
                          "angle_deg": "angulo_graus", "ball_speed_kmh": "vel_bola_kmh",
                          "outcome": "resultado"})
    s["resultado"] = s["resultado"].map(SHOT_RESULT)
    s["gol"] = s["gol"].map({"left": "esquerdo", "right": "direito"})
    return s


@dataclass
class Analysis:
    people: pd.DataFrame
    team_of: Dict[int, int]
    stats: pd.DataFrame
    possession: List[Optional[int]]
    avg_positions: pd.DataFrame
    shape: pd.DataFrame
    shots: pd.DataFrame
    summary: dict = field(default_factory=dict)


def analyze(positions: pd.DataFrame, ball: pd.DataFrame, fps: float, length_m: float, width_m: float,
            cfg: Optional[PipelineConfig] = None,
            shot_config: Optional[ShotDetectorConfig] = None) -> Analysis:
    """
    Todas as métricas de uma vez.

    Args:
        fps: Quadros por segundo do vídeo original (os `frame` das tabelas são
            índices do vídeo original).
    """
    cfg = cfg or PipelineConfig()
    people = clean_positions(positions, length_m, width_m, cfg)
    team_of = team_of_ids(positions[positions.role.isin(PEOPLE)])
    stats = player_stats(people, cfg)
    pos = possession(ball, team_of, cfg.raio_posse_m)
    avg = average_positions(people)
    shape = team_shape(people)
    # ball frames are every `pular_quadros` frames of the original video
    sh = shots(ball, fps, length_m, width_m, team_of, shot_config)

    def team_mean(k):
        d = people[people.team == k]
        return [round(float(d.x_s.mean()), 1), round(float(d.y_s.mean()), 1)] if len(d) else None

    summary = {
        "posse": pos,
        "posicaoMedia": [team_mean(0), team_mean(1)],
        "distancia": {str(int(r.tracker_id)): int(round(r.distancia_m)) for r in stats.head(40).itertuples()},
        "timeDoId": {str(k): v for k, v in team_of.items()},
        "jogadores": stats.where(stats.notna(), None).to_dict("records"),
        "formato": shape.to_dict("records"),
        "finalizacoes": sh.where(sh.notna(), None).to_dict("records"),
    }
    return Analysis(people, team_of, stats, pos, avg, shape, sh, summary)
