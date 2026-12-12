"""
Arquivo para a aba Tático do Soccer Scouting (o mesmo formato "football-ai",
versão 1, que o notebook já gerava) e as tabelas em CSV.
"""
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from sports.pipeline.config import PipelineConfig


def app_frames(positions: pd.DataFrame, ball: pd.DataFrame, team_of: Dict[int, int],
               data_per_s: float, length_m: float, width_m: float, margin_m: float = 0.5) -> List[dict]:
    """
    One entry every 1/`data_per_s` s: {"t", "p": [[id, time, x, y, goleiro]], "b": [x, y] | None}.
    In the app, time 3 = referee. Teams use the majority vote of each id.
    """
    if positions.empty:
        return []
    pos = positions[positions.x_m.between(-margin_m, length_m + margin_m)
                    & positions.y_m.between(-margin_m, width_m + margin_m)]
    frames = np.sort(positions.frame.unique())
    t_of = positions.groupby("frame").t.first()
    bins = np.floor(t_of.loc[frames].to_numpy() * data_per_s + 1e-6)
    keep = frames[np.r_[True, bins[1:] != bins[:-1]]]
    by_frame = dict(tuple(pos[pos.frame.isin(keep)].groupby("frame")))
    ball_at = {} if ball.empty else ball.groupby("frame")[["x_m", "y_m"]].first().to_dict("index")
    out = []
    for f in keep:
        rows = []
        d = by_frame.get(f)
        if d is not None:
            for r in d.itertuples():
                if r.role == "arbitro":
                    team = 3
                else:
                    team = team_of.get(int(r.tracker_id), int(r.team))
                rows.append([int(r.tracker_id), int(team), round(float(r.x_m), 1), round(float(r.y_m), 1),
                             1 if r.role == "goleiro" else 0])
        b = ball_at.get(f)
        out.append({"t": round(float(t_of.loc[f]), 2), "p": rows,
                    "b": None if b is None else [round(float(b["x_m"]), 1), round(float(b["y_m"]), 1)]})
    return out


def write_app_json(path: str, cfg: PipelineConfig, video: str, length_m: float, width_m: float,
                   frames: List[dict], summary: dict) -> str:
    data = {"tipo": "football-ai", "versao": 1, "jogo": cfg.nome_jogo, "video": os.path.basename(video),
            "fps": cfg.dados_por_seg, "inicio": cfg.inicio_seg,
            "campo": {"comprimento": round(length_m, 1), "largura": round(width_m, 1)},
            "times": [{"id": 0, "cor": cfg.cores[0]}, {"id": 1, "cor": cfg.cores[1]}],
            "frames": frames, "resumo": _clean(summary)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"), ensure_ascii=False, default=_json_default)
    return path


def _clean(o):
    """NaN -> None, so the file is valid JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)
