"""
Smoothing of pitch positions, speed and distance per tracked player.

A detector's box jitters by a few pixels from frame to frame, which far from
the camera is tens of centimetres on the pitch. Summing the raw steps between
positions turns that jitter into extra metres run, and speeds measured on raw
steps are noisy. A Savitzky-Golay filter of about 1 s (order 2) removes the
jitter but keeps sprints and changes of direction, and its derivative gives the
velocity directly.

The filter runs separately on each continuous run of a track: a gap in time,
or a step too fast for a person (usually an ID swap), starts a new run, so two
players are never blended together.
"""
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def _runs(t: np.ndarray, x: np.ndarray, y: np.ndarray,
          max_gap_s: float, max_step_speed_ms: float) -> np.ndarray:
    """Run number per sample (samples sorted by time)."""
    dt = np.diff(t)
    step = np.hypot(np.diff(x), np.diff(y))
    with np.errstate(divide="ignore", invalid="ignore"):
        too_fast = step / np.where(dt > 0, dt, np.nan) > max_step_speed_ms
    breaks = (dt > max_gap_s) | (dt <= 0) | too_fast
    return np.r_[0, np.cumsum(breaks)]


def _smooth_run(t: np.ndarray, x: np.ndarray, y: np.ndarray,
                window_s: float, polyorder: int):
    """Smoothed x, y and vx, vy (m/s) for one run sampled about evenly."""
    n = len(t)
    nan = np.full(n, np.nan)
    if n < 2:
        return x, y, nan, nan
    dt = float(np.median(np.diff(t)))
    window = int(round(window_s / dt)) | 1          # odd number of samples
    window = min(window, n if n % 2 else n - 1)
    if window <= polyorder:
        vx = np.gradient(x, t)
        vy = np.gradient(y, t)
        return x, y, vx, vy
    xs = savgol_filter(x, window, polyorder)
    ys = savgol_filter(y, window, polyorder)
    vx = savgol_filter(x, window, polyorder, deriv=1, delta=dt)
    vy = savgol_filter(y, window, polyorder, deriv=1, delta=dt)
    return xs, ys, vx, vy


def smooth_tracks(
    df: pd.DataFrame,
    id_col: str = "id",
    t_col: str = "t",
    x_col: str = "x",
    y_col: str = "y",
    window_s: float = 1.0,
    polyorder: int = 2,
    max_gap_s: float = 1.0,
    max_step_speed_ms: float = 12.0,
    max_speed_ms: float = 12.0
) -> pd.DataFrame:
    """
    Smooths each track's pitch positions and adds its velocity.

    Args:
        df: One row per track and sample: id, time (s), x, y (m).
        window_s: Filter length in seconds (1 s, as in SoccerMap on
            SoccerTrack v2: shorter leaves jitter, longer blunts sprints).
        polyorder: Polynomial order of the filter.
        max_gap_s: A longer gap in a track starts a new run.
        max_step_speed_ms: A raw step faster than this starts a new run
            (usually an ID swap or a bad detection).
        max_speed_ms: Smoothed speeds above this are kept as NaN.

    Returns:
        A copy sorted by id and time, with x, y replaced by the smoothed
        values, `x_raw`, `y_raw` keeping the originals, and `vx`, `vy`,
        `speed` (m/s), `run` (continuous run number within the id).
    """
    out = df.sort_values([id_col, t_col], kind="stable").reset_index(drop=True).copy()
    out["x_raw"], out["y_raw"] = out[x_col].astype(float), out[y_col].astype(float)
    n = len(out)
    xs, ys, vx, vy = (np.full(n, np.nan) for _ in range(4))
    run_col = np.zeros(n, dtype=int)
    for _, idx in out.groupby(id_col, sort=False).indices.items():
        t = out[t_col].to_numpy(float)[idx]
        x = out["x_raw"].to_numpy()[idx]
        y = out["y_raw"].to_numpy()[idx]
        runs = _runs(t, x, y, max_gap_s, max_step_speed_ms)
        run_col[idx] = runs
        for r in np.unique(runs):
            m = runs == r
            sx, sy, svx, svy = _smooth_run(t[m], x[m], y[m], window_s, polyorder)
            xs[idx[m]], ys[idx[m]], vx[idx[m]], vy[idx[m]] = sx, sy, svx, svy
    speed = np.hypot(vx, vy)
    bad = speed > max_speed_ms
    vx[bad] = vy[bad] = speed[bad] = np.nan
    out[x_col], out[y_col] = xs, ys
    out["vx"], out["vy"], out["speed"], out["run"] = vx, vy, speed, run_col
    return out


def distance_by_track(
    smoothed: pd.DataFrame,
    id_col: str = "id",
    t_col: str = "t",
    max_gap_s: Optional[float] = 1.0
) -> pd.Series:
    """
    Metres covered per id: smoothed speed times the time to the next sample,
    within a run (output of `smooth_tracks`). Samples with no valid speed add
    nothing.
    """
    s = smoothed.sort_values([id_col, t_col], kind="stable")
    same_run = (s[id_col].eq(s[id_col].shift(-1)) & s["run"].eq(s["run"].shift(-1)))
    dt = (s[t_col].shift(-1) - s[t_col]).where(same_run)
    if max_gap_s is not None:
        dt = dt.where(dt <= max_gap_s)
    return (s["speed"] * dt).fillna(0).groupby(s[id_col]).sum()
