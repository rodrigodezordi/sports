"""
Figuras do relatório (matplotlib), todas em metros, com o gol da esquerda em
x = 0 e a lateral de cima em y = 0, como no radar.
"""
import os
from typing import List, Optional

import numpy as np
import pandas as pd

from sports.configs.soccer import SoccerPitchConfiguration
from sports.pipeline.analytics import heatmap


def _plt():
    import matplotlib
    if not os.environ.get("DISPLAY") and "ipykernel" not in __import__("sys").modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_pitch_mpl(config: SoccerPitchConfiguration, ax=None):
    plt = _plt()
    ax = ax or plt.gca()
    L, W = config.length / 100, config.width / 100
    v = np.array(config.vertices) / 100
    for a, b in config.edges:
        ax.plot(*v[[a - 1, b - 1]].T, color="white", lw=1.2, zorder=2)
    ax.add_patch(plt.Circle((L / 2, W / 2), config.centre_circle_radius / 100,
                            fill=False, color="white", lw=1.2, zorder=2))
    ax.set_facecolor("#2e7d32")
    ax.set_xlim(-2, L + 2)
    ax.set_ylim(W + 2, -2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def _save(fig, path: Optional[str]):
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def team_heatmaps(people: pd.DataFrame, config: SoccerPitchConfiguration, colors: List[str],
                  path: Optional[str] = None):
    plt = _plt()
    L, W = config.length / 100, config.width / 100
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for team, ax in zip((0, 1), axes):
        draw_pitch_mpl(config, ax)
        h = heatmap(people, L, W, 3.0, team=team)
        if h.sum():
            ax.imshow(np.where(h > 0, h, np.nan), extent=(0, L, W, 0), cmap="magma", alpha=0.75, zorder=1)
        ax.set_title(f"Time {team}: ocupação do campo", color=colors[team])
    fig.tight_layout()
    return _save(fig, path)


def player_heatmap(people: pd.DataFrame, tracker_id: int, config: SoccerPitchConfiguration,
                   path: Optional[str] = None):
    plt = _plt()
    L, W = config.length / 100, config.width / 100
    fig = plt.figure(figsize=(9, 5.5))
    ax = draw_pitch_mpl(config, fig.gca())
    d = people[people.tracker_id == tracker_id]
    h = heatmap(people, L, W, 2.0, tracker_id=tracker_id)
    if h.sum():
        ax.imshow(np.where(h > 0, h, np.nan), extent=(0, L, W, 0), cmap="inferno", alpha=0.8, zorder=1)
    ax.plot(d.x_s, d.y_s, color="white", lw=0.6, alpha=0.5, zorder=3)
    team = int(d.team.iat[0]) if len(d) else "?"
    ax.set_title(f"Jogador #{tracker_id} (time {team})")
    return _save(fig, path)


def average_positions(avg: pd.DataFrame, config: SoccerPitchConfiguration, colors: List[str],
                      path: Optional[str] = None, min_points: int = 1):
    plt = _plt()
    fig = plt.figure(figsize=(10, 6))
    ax = draw_pitch_mpl(config, fig.gca())
    a_all = avg[avg.n >= min_points]
    for team in (0, 1):
        a = a_all[a_all.team == team]
        ax.scatter(a.x, a.y, s=260, c=colors[team], edgecolors="black", zorder=4, label=f"Time {team}")
        for r in a.itertuples():
            ax.text(r.x, r.y, int(r.tracker_id), ha="center", va="center", fontsize=7, zorder=5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    ax.set_title("Posição média de cada ID")
    return _save(fig, path)


def shot_map(shots: pd.DataFrame, config: SoccerPitchConfiguration, colors: List[str],
             path: Optional[str] = None):
    plt = _plt()
    L, W = config.length / 100, config.width / 100
    fig = plt.figure(figsize=(11, 6.5))
    ax = draw_pitch_mpl(config, fig.gca())
    for team in (0, 1):
        for res, marker in (("na direção do gol", "o"), ("para fora", "X")):
            s = shots[(shots.time == team) & (shots.resultado == res)]
            ax.scatter(s.x, s.y, s=90 + 3 * s.vel_bola_kmh.astype(float), c=colors[team], marker=marker,
                       edgecolors="black", zorder=5, label=f"Time {team}: {res} ({len(s)})")
            for r in s.itertuples():
                ax.annotate("", xy=(0 if r.gol == "esquerdo" else L, W / 2), xytext=(r.x, r.y),
                            arrowprops=dict(arrowstyle="->", color=colors[team], alpha=0.5))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    ax.set_title("Finalizações (tamanho = velocidade da bola)")
    return _save(fig, path)
