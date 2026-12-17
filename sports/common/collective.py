"""
Collective tactical metrics from positional data, following the DataGoal toolbox
(Bedo et al., 2026, Proc IMechE Part P, doi:10.1177/17543371261455525).

Input is the pipeline export (`dados`: `{"t", "p": [[id, team, x, y, is_goalkeeper], ...]}`,
pitch metres, team 0/1, 3 = referee). Only metrics that work frame by frame with
two teams are here, because the tracker IDs are not stable over a whole match:

Linear (per frame and per team)
    centroid (Frencken et al., 2011), distance between centroids (Low et al., 2019),
    length and width (Duarte et al., 2013), length/width ratio (Silva et al., 2014),
    effective playing area = convex hull (Moura et al., 2012), stretch index
    (Low et al., 2019), team spread = Frobenius norm of the distance matrix
    (Moura et al., 2012), team separateness = sum of each player's distance to the
    nearest opponent (Moura et al., 2012), individual playing area = length x width
    / players (Zubillaga et al., 2013), distance between sectors (Low et al., 2019)
    and the share of the pitch closest to each team (Voronoi, Fonseca et al., 2012).

Non-linear (on the time series of a metric)
    approximate entropy and sample entropy (Richman & Moorman, 2000), Shannon
    entropy, and the relative phase between two series with the Hilbert transform
    (Palut & Zanone, 2005).

A single camera does not see the whole pitch, so a frame only counts for a team
when at least `min_players` of its outfield players are visible.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import hilbert
from scipy.spatial import ConvexHull, QhullError, cKDTree


@dataclass
class CollectiveConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    min_players: int = 7                # outfield players of a team visible to use the frame
    include_goalkeepers: bool = False   # DataGoal / literature: outfield players only
    voronoi_grid_m: float = 1.0
    max_gap_s: float = 2.0              # non-linear: shorter gaps are interpolated
    entropy_window_s: float = 60.0      # ApEn / SampEn / Shannon on windows of this length
    entropy_m: int = 2
    entropy_r: float = 0.2              # tolerance = r x std of the window
    shannon_bins: int = 10
    in_phase_deg: float = 30.0          # |relative phase| below this = in phase


TEAM_METRICS = ("n", "cx", "cy", "length", "width", "lw_ratio", "area", "stretch_index",
                "team_spread", "separateness", "individual_area",
                "sector_dm", "sector_df", "sector_mf", "voronoi_share")
FRAME_METRICS = ("centroid_dist",)


# ---------------------------------------------------------------- linear, one team

def centroid(xy: np.ndarray) -> np.ndarray:
    return xy.mean(axis=0)


def convex_hull_area(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return float("nan")
    try:
        return float(ConvexHull(xy).volume)   # in 2D, volume = area
    except QhullError:                        # collinear points
        return 0.0


def stretch_index(xy: np.ndarray) -> float:
    return float(np.hypot(*(xy - centroid(xy)).T).mean())


def team_spread(xy: np.ndarray) -> float:
    """Frobenius norm of the distance matrix (each pair counted once)."""
    d = xy[:, None, :] - xy[None, :, :]
    return float(np.sqrt((d ** 2).sum() / 2))


def separateness(xy: np.ndarray, opp: np.ndarray) -> float:
    if len(opp) == 0:
        return float("nan")
    return float(cKDTree(opp).query(xy)[0].sum())


def sector_distances(xy: np.ndarray, own_goal_x: float) -> Tuple[float, float, float]:
    """Players split in 3 lines by distance to their own goal line (no positions known).
    Returns centroid distances defence-midfield, defence-forwards, midfield-forwards."""
    if len(xy) < 3:
        return (float("nan"),) * 3
    order = np.argsort(np.abs(xy[:, 0] - own_goal_x))
    d, m, f = (centroid(xy[g]) for g in np.array_split(order, 3))
    return float(np.hypot(*(d - m))), float(np.hypot(*(d - f))), float(np.hypot(*(m - f)))


def team_metrics(xy: np.ndarray, opp: np.ndarray, own_goal_x: float) -> Dict[str, float]:
    c = centroid(xy)
    length = float(np.ptp(xy[:, 0]))
    width = float(np.ptp(xy[:, 1]))
    dm, df, mf = sector_distances(xy, own_goal_x)
    return dict(n=len(xy), cx=float(c[0]), cy=float(c[1]), length=length, width=width,
                lw_ratio=length / width if width > 0 else float("nan"),
                area=convex_hull_area(xy), stretch_index=stretch_index(xy),
                team_spread=team_spread(xy), separateness=separateness(xy, opp),
                individual_area=length * width / len(xy),
                sector_dm=dm, sector_df=df, sector_mf=mf)


class VoronoiGrid:
    """Share of the pitch closer to each team (Voronoi cells, rasterised and clipped to the pitch)."""

    def __init__(self, length: float, width: float, step: float = 1.0):
        xs = np.arange(step / 2, length, step)
        ys = np.arange(step / 2, width, step)
        gx, gy = np.meshgrid(xs, ys)
        self.cells = np.column_stack([gx.ravel(), gy.ravel()])

    def shares(self, xy0: np.ndarray, xy1: np.ndarray) -> Tuple[float, float]:
        pts = np.vstack([xy0, xy1])
        team = np.r_[np.zeros(len(xy0)), np.ones(len(xy1))]
        nearest = cKDTree(pts).query(self.cells)[1]
        s1 = float(team[nearest].mean())
        return 1 - s1, s1


# ---------------------------------------------------------------- whole match

def _split_frame(q, include_gk: bool):
    out = {0: [], 1: []}
    gks = {0: [], 1: []}
    for r in q["p"]:
        team = int(r[1])
        if team not in (0, 1):
            continue
        gk = len(r) > 4 and bool(r[4])
        if gk:
            gks[team].append(r[2:4])
        if include_gk or not gk:
            out[team].append(r[2:4])
    return ({k: np.asarray(v, float).reshape(-1, 2) for k, v in out.items()},
            {k: np.asarray(v, float).reshape(-1, 2) for k, v in gks.items()})


def own_goal_sides(dados, cfg: CollectiveConfig) -> Dict[int, float]:
    """x of the goal line each team defends: from its goalkeeper if he was seen, else
    the team whose players are on average further left defends x = 0. One value for
    the whole export (split the export at half-time)."""
    gk_x = {0: [], 1: []}
    all_x = {0: [], 1: []}
    for q in dados:
        out, gks = _split_frame(q, True)
        for k in (0, 1):
            gk_x[k] += list(gks[k][:, 0])
            all_x[k] += list(out[k][:, 0])
    def side(k):
        xs = gk_x[k] if len(gk_x[k]) >= 10 else all_x[k]
        return np.mean(xs) if xs else np.nan
    s0, s1 = side(0), side(1)
    if np.isnan(s0) or np.isnan(s1):
        left0 = (s0 if not np.isnan(s0) else cfg.pitch_length_m - s1) < cfg.pitch_length_m / 2
    else:
        left0 = s0 <= s1
    return {0: 0.0 if left0 else cfg.pitch_length_m, 1: cfg.pitch_length_m if left0 else 0.0}


def frame_metrics(dados, cfg: Optional[CollectiveConfig] = None) -> List[Dict[str, float]]:
    """One row per sample: `t`, `<metric>_<team>` for each team metric, `centroid_dist`.
    A team's values are NaN in frames where fewer than `min_players` of it are visible."""
    cfg = cfg or CollectiveConfig()
    goals = own_goal_sides(dados, cfg)
    vor = VoronoiGrid(cfg.pitch_length_m, cfg.pitch_width_m, cfg.voronoi_grid_m)
    rows = []
    for q in dados:
        out, _ = _split_frame(q, cfg.include_goalkeepers)
        row = {"t": float(q["t"])}
        ok = {k: len(out[k]) >= cfg.min_players for k in (0, 1)}
        for k in (0, 1):
            m = team_metrics(out[k], out[1 - k], goals[k]) if ok[k] else {}
            for name in TEAM_METRICS:
                row[f"{name}_{k}"] = m.get(name, float("nan"))
            row[f"n_{k}"] = len(out[k])
        if ok[0] and ok[1]:
            row["voronoi_share_0"], row["voronoi_share_1"] = vor.shares(out[0], out[1])
            row["centroid_dist"] = float(np.hypot(row["cx_0"] - row["cx_1"], row["cy_0"] - row["cy_1"]))
        else:
            row["centroid_dist"] = float("nan")
        rows.append(row)
    return rows


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """mean, median, std, min, max and valid samples of every column, as DataGoal exports."""
    out = {}
    for col in rows[0]:
        if col == "t":
            continue
        v = np.asarray([r[col] for r in rows], float)
        v = v[~np.isnan(v)]
        out[col] = dict(mean=float(v.mean()) if len(v) else np.nan,
                        median=float(np.median(v)) if len(v) else np.nan,
                        std=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                        min=float(v.min()) if len(v) else np.nan,
                        max=float(v.max()) if len(v) else np.nan,
                        valid=int(len(v)), total=len(rows))
    return out


# ---------------------------------------------------------------- non-linear

def approximate_entropy(x: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """ApEn (Pincus 1991 / Richman & Moorman 2000); tolerance = r x std(x)."""
    x = np.asarray(x, float)
    n = len(x)
    if n <= m + 1:
        return float("nan")
    tol = r * x.std()

    def phi(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)
        d = np.abs(emb[:, None, :] - emb[None, :, :]).max(axis=2)
        c = (d <= tol).mean(axis=1)
        return np.log(c).mean()
    return float(phi(m) - phi(m + 1))


def sample_entropy(x: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """SampEn: -ln(A/B), A/B = pairs (no self-matches) of length m+1 / m within r x std."""
    x = np.asarray(x, float)
    n = len(x)
    if n <= m + 1:
        return float("nan")
    tol = r * x.std()

    def count(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        d = np.abs(emb[:, None, :] - emb[None, :, :]).max(axis=2)
        return ((d <= tol).sum() - len(emb)) / 2
    a, b = count(m + 1), count(m)
    if a == 0 or b == 0:
        return float("nan")
    return float(-np.log(a / b))


def shannon_entropy(x: np.ndarray, bins: int = 10) -> float:
    """Shannon entropy (bits) of the histogram of the series."""
    x = np.asarray(x, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0
    p = np.histogram(x, bins=bins)[0] / len(x)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def valid_segments(t: np.ndarray, x: np.ndarray, max_gap_s: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Pieces of the series without long gaps; NaN gaps up to `max_gap_s` are interpolated."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if not ok.any():
        return []
    idx = np.flatnonzero(ok)
    segs, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if t[b] - t[a] > max_gap_s:
            segs.append((start, a))
            start = b
    segs.append((start, idx[-1]))
    out = []
    for a, b in segs:
        tt = t[a:b + 1]
        xx = x[a:b + 1].copy()
        bad = np.isnan(xx)
        if bad.any():
            xx[bad] = np.interp(tt[bad], tt[~bad], xx[~bad])
        out.append((tt, xx))
    return out


def windowed_entropies(t, x, cfg: Optional[CollectiveConfig] = None) -> List[Dict[str, float]]:
    """ApEn, SampEn and Shannon on consecutive windows of `entropy_window_s` without long gaps."""
    cfg = cfg or CollectiveConfig()
    rows = []
    for tt, xx in valid_segments(t, x, cfg.max_gap_s):
        dt = np.median(np.diff(tt)) if len(tt) > 1 else 1.0
        w = max(int(round(cfg.entropy_window_s / dt)), cfg.entropy_m + 2)
        for a in range(0, len(xx) - w + 1, w):
            seg = xx[a:a + w]
            rows.append(dict(t0=float(tt[a]), t1=float(tt[a + w - 1]),
                             apen=approximate_entropy(seg, cfg.entropy_m, cfg.entropy_r),
                             sampen=sample_entropy(seg, cfg.entropy_m, cfg.entropy_r),
                             shannon=shannon_entropy(seg, cfg.shannon_bins)))
    return rows


def relative_phase(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Relative phase (degrees, -180..180) between two series via the Hilbert transform
    of each centred series."""
    p1 = np.angle(hilbert(np.asarray(x1, float) - np.mean(x1)))
    p2 = np.angle(hilbert(np.asarray(x2, float) - np.mean(x2)))
    return np.degrees(np.angle(np.exp(1j * (p1 - p2))))


def relative_phase_series(t, x1, x2, cfg: Optional[CollectiveConfig] = None):
    """Relative phase on every gap-free piece where both series exist.
    Returns (t, phase_deg) and a summary: circular mean, mean |phase| and % of time in phase."""
    cfg = cfg or CollectiveConfig()
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    both = np.where(np.isnan(x1) | np.isnan(x2), np.nan, 0.0)
    ts, ph = [], []
    for tt, _ in valid_segments(t, both, cfg.max_gap_s):
        if len(tt) < 10:
            continue
        sel = np.isin(np.asarray(t, float), tt)
        a = valid_segments(np.asarray(t)[sel], x1[sel], np.inf)[0][1]
        b = valid_segments(np.asarray(t)[sel], x2[sel], np.inf)[0][1]
        ts.append(tt)
        ph.append(relative_phase(a, b))
    if not ph:
        return np.zeros(0), np.zeros(0), dict(circular_mean_deg=np.nan, mean_abs_deg=np.nan, in_phase_pct=np.nan)
    t_all, p_all = np.concatenate(ts), np.concatenate(ph)
    z = np.exp(1j * np.radians(p_all)).mean()
    return t_all, p_all, dict(circular_mean_deg=float(np.degrees(np.angle(z))),
                              coupling=float(np.abs(z)),
                              mean_abs_deg=float(np.abs(p_all).mean()),
                              in_phase_pct=float(100 * (np.abs(p_all) <= cfg.in_phase_deg).mean()))
