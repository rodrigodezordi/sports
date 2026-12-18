"""
Two cameras of the same match: find the time offset between them and merge
their positions on the 2D pitch.

Each camera is analysed on its own (same notebook, same pitch size), which
gives, in pitch metres:

* `dados`: position samples, ``{"t": s, "p": [[id, team, x, y, gk], ...],
  "b": [x, y] or None}`` (team 0/1, 3 = referee);
* `bola_log`: the ball on every analysed frame, ``{"frame", "t", "x_m", "y_m",
  "owner_id", "owner_team", "owner_dist_m"}``.

`estimate_sync` slides the second camera in time (and tries the pitch
mirrored, in case one analysis came out with the sides swapped) until its
players fall on top of the players of the main camera. Players are compared
without their teams, because "team 0" of one analysis can be "team 1" of the
other; the team correspondence is read afterwards from the matched players.

`fuse` brings the second camera into the time base of the main one and:

* replaces the ball by the second camera's ball whenever that one sees it (a
  closer, TV-like camera sees the ball much better than a wide one);
* moves each matched player to a weighted mean of the two positions;
* adds players that only the second camera sees.

The main camera keeps its IDs, so its video, panels and stats stay valid.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

REFEREE = 3


@dataclass
class SyncResult:
    """`t_main = t_aux + offset_s`, after mirroring the aux pitch if flagged."""
    offset_s: float
    flip_x: bool
    flip_y: bool
    team_map: Dict[int, int]
    score: float
    matched: int
    second_best: float = 0.0
    curve: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        """Clear peak with enough matched players."""
        return self.matched >= 30 and self.score >= 1.3 * max(self.second_best, 1e-6)


def _frames(dados: Sequence[Dict]):
    out = []
    for q in sorted(dados, key=lambda q: q["t"]):
        p = q.get("p") or []
        xy = np.array([[r[2], r[3]] for r in p], float).reshape(-1, 2)
        tm = np.array([r[1] for r in p], int)
        ids = np.array([r[0] for r in p], int)
        out.append((float(q["t"]), ids, tm, xy))
    return out


def _mirror(xy: np.ndarray, flip_x: bool, flip_y: bool, length_m: float, width_m: float) -> np.ndarray:
    xy = xy.copy()
    if flip_x:
        xy[..., 0] = length_m - xy[..., 0]
    if flip_y:
        xy[..., 1] = width_m - xy[..., 1]
    return xy


def _pairs(t_main: np.ndarray, t_aux: np.ndarray, offset: float, tol: float):
    """Index pairs (i_main, j_aux) with |t_main - (t_aux + offset)| <= tol."""
    shifted = t_aux + offset
    j = np.searchsorted(shifted, t_main)
    out = []
    for i, jj in enumerate(j):
        best = None
        for k in (jj - 1, jj):
            if 0 <= k < len(shifted):
                d = abs(shifted[k] - t_main[i])
                if d <= tol and (best is None or d < best[0]):
                    best = (d, k)
        if best is not None:
            out.append((i, best[1]))
    return out


def _agreement(main, aux, pairs, flip_x, flip_y, length_m, width_m, radius_m):
    """Sum over aux players of max(0, 1 - d/radius) to the nearest main player."""
    s, n = 0.0, 0
    for i, j in pairs:
        a_xy, m_xy = aux[j][3], main[i][3]
        if not len(a_xy) or not len(m_xy):
            continue
        a_xy = _mirror(a_xy, flip_x, flip_y, length_m, width_m)
        d = np.sqrt(((a_xy[:, None, :] - m_xy[None, :, :]) ** 2).sum(-1)).min(1)
        s += float(np.clip(1 - d / radius_m, 0, None).sum())
        n += int((d < radius_m).sum())
    return s, n


def estimate_sync(dados_main: Sequence[Dict], dados_aux: Sequence[Dict], length_m: float, width_m: float,
                  search_s: Optional[Tuple[float, float]] = None, coarse_step_s: float = 0.4,
                  fine_step_s: float = 0.04, radius_m: float = 3.0,
                  try_mirror: bool = True) -> SyncResult:
    """
    Time offset (and mirroring) that puts the aux camera's players on top of the main camera's.

    Args:
        dados_main, dados_aux: Position samples of each camera.
        length_m, width_m: Pitch size (the same for both analyses).
        search_s: Offsets tried, in seconds (`t_main = t_aux + offset`). None = every offset
            where the two recordings overlap by at least 10 s.
        coarse_step_s, fine_step_s: Step of the coarse search and of the refinement around its peak.
        radius_m: Players closer than this count as the same player.
        try_mirror: Also try the aux pitch mirrored (x, y or both).

    Returns:
        SyncResult with the offset, mirroring, team correspondence and the
        agreement score (higher is better) of the best and second-best peaks.
    """
    main, aux = _frames(dados_main), _frames(dados_aux)
    if not main or not aux:
        raise ValueError("sem posições numa das câmeras")
    t_main = np.array([f[0] for f in main])
    t_aux = np.array([f[0] for f in aux])
    dt_main = float(np.median(np.diff(t_main))) if len(t_main) > 1 else 0.2
    tol = max(0.5 * dt_main, 0.5 * coarse_step_s)
    if search_s is None:
        search_s = (t_main[0] - t_aux[-1] + 10.0, t_main[-1] - t_aux[0] - 10.0)
    flips = [(False, False), (True, True), (True, False), (False, True)] if try_mirror else [(False, False)]

    def score(off, fx, fy, tol_):
        return _agreement(main, aux, _pairs(t_main, t_aux, off, tol_), fx, fy, length_m, width_m, radius_m)

    curve = []
    for fx, fy in flips:
        for off in np.arange(search_s[0], search_s[1] + 1e-9, coarse_step_s):
            s, _ = score(off, fx, fy, tol)
            curve.append((float(off), fx, fy, s))
    curve.sort(key=lambda c: -c[3])
    off0, fx, fy, _ = curve[0]
    # second peak: best score at least 3 s away from the first (or with another mirroring)
    second = next((c[3] for c in curve[1:] if abs(c[0] - off0) > 3.0 or (c[1], c[2]) != (fx, fy)), 0.0)

    fine_tol = max(0.5 * dt_main, fine_step_s)
    best = (-1.0, off0, 0)
    for off in np.arange(off0 - coarse_step_s, off0 + coarse_step_s + 1e-9, fine_step_s):
        s, n = score(off, fx, fy, fine_tol)
        if s > best[0]:
            best = (s, float(off), n)
    s_best, offset, n_best = best
    # scale the second peak to the fine tolerance so they compare fairly
    s_coarse_here, _ = score(off0, fx, fy, tol)
    second_scaled = second * (s_best / s_coarse_here) if s_coarse_here > 0 else second

    team_map = _team_map(main, aux, t_main, t_aux, offset, fx, fy, length_m, width_m, fine_tol, radius_m)
    own_curve = [(c[0], c[3]) for c in sorted(curve, key=lambda c: c[0]) if (c[1], c[2]) == (fx, fy)]
    return SyncResult(offset_s=round(offset, 3), flip_x=fx, flip_y=fy, team_map=team_map,
                      score=s_best, matched=n_best, second_best=second_scaled, curve=own_curve)


def _match(a_xy, a_tm, m_xy, m_tm, radius_m, team_map=None):
    """Hungarian matching of aux to main players within radius (same team when team_map is given)."""
    if not len(a_xy) or not len(m_xy):
        return []
    d = np.sqrt(((a_xy[:, None, :] - m_xy[None, :, :]) ** 2).sum(-1))
    if team_map is not None:
        mapped = np.array([team_map.get(int(t), int(t)) for t in a_tm])
        d = np.where(mapped[:, None] == m_tm[None, :], d, 1e6)
    big = 1e6
    cost = np.where(d <= radius_m, d, big)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j), float(d[i, j])) for i, j in zip(r, c) if cost[i, j] < big]


def _team_map(main, aux, t_main, t_aux, offset, fx, fy, length_m, width_m, tol, radius_m) -> Dict[int, int]:
    votes = Counter()
    for i, j in _pairs(t_main, t_aux, offset, tol):
        a_xy = _mirror(aux[j][3], fx, fy, length_m, width_m)
        for ka, km, _ in _match(a_xy, aux[j][2], main[i][3], main[i][2], radius_m):
            ta, tm = int(aux[j][2][ka]), int(main[i][2][km])
            if ta in (0, 1) and tm in (0, 1):
                votes[(ta, tm)] += 1
    same = votes[(0, 0)] + votes[(1, 1)]
    swap = votes[(0, 1)] + votes[(1, 0)]
    m = {0: 1, 1: 0} if swap > same else {0: 0, 1: 1}
    m[REFEREE] = REFEREE
    return m


def fuse(dados_main: Sequence[Dict], bola_main: Sequence[Dict], dados_aux: Sequence[Dict],
         bola_aux: Sequence[Dict], sync: SyncResult, fps_main: float, length_m: float, width_m: float,
         radius_m: float = 2.5, aux_weight: float = 0.5, add_unmatched: bool = True,
         ball_from_aux: bool = True, id_offset: int = 10_000_000):
    """
    Merge the aux camera into the main camera's data (time base, IDs and video of the main camera).

    Args:
        dados_main, bola_main: Main camera (its video gets the panels).
        dados_aux, bola_aux: Second camera of the same match.
        sync: Result of `estimate_sync`.
        fps_main: Frame rate of the main video (to number the aux ball frames).
        length_m, width_m: Pitch size.
        radius_m: Aux and main players closer than this (same team) are the same player.
        aux_weight: Weight of the aux position for matched players (0 = keep main, 1 = take aux).
        add_unmatched: Add aux players with no main player within `radius_m` (any team).
        ball_from_aux: Use the aux ball whenever the aux camera sees it.
        id_offset: Added to aux IDs that have no main ID.

    Returns:
        (dados, bola_log, info) with info = counts of what came from each camera.
    """
    off, fx, fy, tmap = sync.offset_s, sync.flip_x, sync.flip_y, sync.team_map

    def aux_team(t):
        return tmap.get(int(t), int(t))

    main_sorted = sorted(dados_main, key=lambda q: q["t"])
    aux_sorted = sorted(dados_aux, key=lambda q: q["t"])
    main, aux = _frames(main_sorted), _frames(aux_sorted)
    t_main = np.array([f[0] for f in main])
    t_aux = np.array([f[0] for f in aux])
    dt = float(np.median(np.diff(t_main))) if len(t_main) > 1 else 0.2
    pairs = dict(_pairs(t_main, t_aux, off, 0.5 * dt + 1e-6))

    link_votes: Dict[int, Counter] = defaultdict(Counter)   # aux id -> main ids it matched
    info = Counter()
    out_dados = []
    for i, q in enumerate(main_sorted):
        p = [list(r) for r in (q.get("p") or [])]
        b = q.get("b")
        j = pairs.get(i)
        if j is not None:
            qa = aux_sorted[j]
            pa = qa.get("p") or []
            a_xy = _mirror(np.array([[r[2], r[3]] for r in pa], float).reshape(-1, 2), fx, fy, length_m, width_m)
            a_tm = np.array([r[1] for r in pa], int)
            m_xy = np.array([[r[2], r[3]] for r in p], float).reshape(-1, 2)
            m_tm = np.array([r[1] for r in p], int)
            matches = _match(a_xy, a_tm, m_xy, m_tm, radius_m, tmap)
            used = set()
            for ka, km, _ in matches:
                used.add(ka)
                link_votes[int(pa[ka][0])][int(p[km][0])] += 1
                x = (1 - aux_weight) * p[km][2] + aux_weight * a_xy[ka, 0]
                y = (1 - aux_weight) * p[km][3] + aux_weight * a_xy[ka, 1]
                p[km][2], p[km][3] = round(float(x), 1), round(float(y), 1)
                info["jogadores_combinados"] += 1
            if add_unmatched:
                for ka, r in enumerate(pa):
                    if ka in used:
                        continue
                    if len(m_xy) and np.sqrt(((m_xy - a_xy[ka]) ** 2).sum(1)).min() < radius_m:
                        continue
                    p.append([id_offset + int(r[0]), aux_team(r[1]), round(float(a_xy[ka, 0]), 1),
                              round(float(a_xy[ka, 1]), 1), r[4] if len(r) > 4 else 0])
                    info["jogadores_so_na_camera_2"] += 1
            if ball_from_aux and qa.get("b") is not None:
                bxy = _mirror(np.array(qa["b"], float), fx, fy, length_m, width_m)
                b = [round(float(bxy[0]), 1), round(float(bxy[1]), 1)]
        out_dados.append({**q, "p": p, "b": b})

    link = {a: c.most_common(1)[0][0] for a, c in link_votes.items()}
    ball, info_b = _fuse_ball(bola_main, bola_aux, off, fx, fy, fps_main, length_m, width_m,
                              link, aux_team, id_offset, ball_from_aux)
    info.update(info_b)
    return out_dados, ball, dict(info)


def _fuse_ball(bola_main, bola_aux, off, fx, fy, fps_main, length_m, width_m, link, aux_team, id_offset,
               ball_from_aux, hold_s=0.3):
    """
    Aux ball wherever the aux camera sees it; main ball only where the aux camera has no ball within
    `hold_s` (mixing the two estimates frame by frame would make the ball jump between them).
    """
    info = Counter()
    main = sorted((dict(b) for b in bola_main), key=lambda b: b["t"])
    if not ball_from_aux or not bola_aux:
        info["bola_camera_1"] = len(main)
        return main, info
    aux = []
    for b in bola_aux:
        t = float(b["t"]) + off
        if t < 0:
            continue
        xy = _mirror(np.array([b["x_m"], b["y_m"]], float), fx, fy, length_m, width_m)
        oid = b.get("owner_id")
        if oid is not None:
            oid = link.get(int(oid), id_offset + int(oid))
        ot = b.get("owner_team")
        aux.append({"frame": int(round(t * fps_main)), "t": round(t, 4), "x_m": float(xy[0]),
                    "y_m": float(xy[1]), "owner_id": oid, "owner_team": None if ot is None else aux_team(ot),
                    "owner_dist_m": b.get("owner_dist_m"), "camera": 2})
    aux.sort(key=lambda b: b["t"])
    t_aux = np.array([b["t"] for b in aux])
    kept = []
    for b in main:
        k = np.searchsorted(t_aux, b["t"])
        near = min((abs(t_aux[kk] - b["t"]) for kk in (k - 1, k) if 0 <= kk < len(t_aux)), default=np.inf)
        if near > hold_s:
            kept.append(b)
        else:
            info["bola_trocada_pela_camera_2"] += 1
    info["bola_camera_1"] = len(kept)
    info["bola_camera_2"] = len(aux)
    by_frame = {b["frame"]: b for b in kept}
    by_frame.update({b["frame"]: b for b in aux})
    return sorted(by_frame.values(), key=lambda b: b["t"]), info
