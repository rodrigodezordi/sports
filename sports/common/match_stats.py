"""
Match timeline for the video dashboard: possession, passes, pitch control,
momentum and distance, all as functions of the video time.

The pipeline exports positions in pitch metres a few times per second
(`dados`: `{"t", "p": [[id, team, x, y, is_goalkeeper], ...], "b": [x, y] | None}`,
team 0/1, 3 = referee) and the ball on every analysed frame (`bola_log`:
`{"frame", "t", "x_m", "y_m", "owner_id", "owner_team", "owner_dist_m"}`).
`MatchTimeline` turns that into series that can be read at any time `t`, so a
dashboard drawn on frame `t` only shows what has happened up to that moment.

Everything is an estimate from one camera: possession is "the ball is within a
couple of metres of a player", a pass is the ball going from one player in
possession to another, and pitch control is a simple time-to-reach model.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TimelineConfig:
    possession_radius_m: float = 2.5   # ball this close to a player = his team has it
    possession_hold_s: float = 5.0     # last team in possession keeps it while the ball is loose
    pass_min_frames: int = 3           # frames on the same player to count as a touch
    pass_max_gap_s: float = 3.0        # longer between touches = not a pass
    pass_min_dist_m: float = 3.0       # shorter = probably an ID swap, not a pass
    reaction_s: float = 0.7            # pitch control: players keep running this long
    max_speed_ms: float = 5.0          # then run at this speed to the point
    control_sigma_s: float = 0.45      # uncertainty of the arrival time (logistic)
    grid_m: float = 1.0                # pitch control grid cell
    momentum_bins: int = 120           # bars in the momentum chart
    momentum_window_s: Optional[float] = None   # None = adapts to the length of the video
    max_step_speed_ms: float = 11.0    # distance: faster steps are ID swaps, ignored
    # the pitch split in `pitch_zones` equal vertical strips; the final third is the last strip
    # (4 strips = 3 lines, the last one 26.25 m from the goal line on a 105 m pitch).
    # `final_third_line_m` (metres from the goal line) overrides it; both None = `final_third_frac`
    pitch_zones: Optional[int] = 4
    final_third_line_m: Optional[float] = None
    final_third_frac: float = 2 / 3
    final_third_rearm_m: float = 7.0     # a new entry only after the ball came back this far behind the line
    final_third_min_gap_s: float = 3.0


def _team_frames(dados):
    """Arrays per sample: ids, teams, xy (only teams 0/1 and the referee)."""
    out = []
    for q in dados:
        p = q["p"]
        if p:
            a = np.asarray([r[:4] for r in p], dtype=float)
            g = np.asarray([r[4] if len(r) > 4 else 0 for r in p], dtype=int)
            out.append((a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2:4], g))
        else:
            out.append((np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int)))
    return out


def pitch_control_grid(xy0: np.ndarray, v0: np.ndarray, xy1: np.ndarray, v1: np.ndarray,
                       length_m: float, width_m: float,
                       config: Optional[TimelineConfig] = None) -> np.ndarray:
    """
    Probability that team 0 controls each cell of the pitch.

    Each player keeps his velocity for `reaction_s`, then runs straight at
    `max_speed_ms`; a team arrives at a cell with its fastest player, and the
    difference of arrival times goes through a logistic (Spearman's model
    without the ball flight).

    Returns:
        Array (rows = y, cols = x) on a `grid_m` grid, values 0..1.
    """
    c = config or TimelineConfig()
    xs = np.arange(c.grid_m / 2, length_m, c.grid_m)
    ys = np.arange(c.grid_m / 2, width_m, c.grid_m)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.stack([gx.ravel(), gy.ravel()], 1)

    def arrival(xy, v):
        if not len(xy):
            return np.full(len(cells), np.inf)
        start = xy + np.nan_to_num(v) * c.reaction_s
        d = np.linalg.norm(cells[:, None, :] - start[None, :, :], axis=2)
        return c.reaction_s + d.min(axis=1) / c.max_speed_ms

    t0, t1 = arrival(xy0, v0), arrival(xy1, v1)
    if np.isinf(t0).all() and np.isinf(t1).all():
        return np.full(gx.shape, 0.5)
    k = np.pi / (np.sqrt(3) * c.control_sigma_s)
    with np.errstate(over="ignore", invalid="ignore"):
        p = 1.0 / (1.0 + np.exp(-k * (t1 - t0)))
    p = np.where(np.isinf(t0) & ~np.isinf(t1), 0.0, p)
    p = np.where(np.isinf(t1) & ~np.isinf(t0), 1.0, p)
    return np.nan_to_num(p, nan=0.5).reshape(gx.shape)


class MatchTimeline:
    """
    Stats of the match as functions of the video time.

    Args:
        dados: Position samples (see module docstring), with teams already
            fixed per ID and positions smoothed, as the notebook leaves them.
        bola_log: Ball on every analysed frame.
        length_m, width_m: Pitch size.
        team_of: Final team of each tracker ID (overrides `owner_team`).
        shots: Iterable of dicts with `t`, `team` and `on_target` (bool).
        goals: Iterable of `(t, team)` for the scoreboard (typed by hand).
    """

    def __init__(self, dados: Sequence[Dict], bola_log: Sequence[Dict],
                 length_m: float, width_m: float,
                 team_of: Optional[Dict[int, int]] = None,
                 shots: Iterable[Dict] = (), goals: Iterable[Tuple[float, int]] = (),
                 config: Optional[TimelineConfig] = None):
        self.config = c = config or TimelineConfig()
        self.length_m, self.width_m = float(length_m), float(width_m)
        team_of = {int(k): int(v) for k, v in (team_of or {}).items()}
        dados = sorted(dados, key=lambda q: q["t"])
        self.t = np.asarray([q["t"] for q in dados], dtype=float)
        self.frames = _team_frames(dados)
        self.t_start = float(self.t[0]) if len(self.t) else 0.0
        self.t_end = float(self.t[-1]) if len(self.t) else 0.0

        self._velocities()
        self._ball(bola_log, team_of)
        self._passes()
        self.shots = sorted(({"t": float(s["t"]), "team": int(s["team"]), "on_target": bool(s["on_target"])}
                             for s in shots if s.get("team") in (0, 1)), key=lambda s: s["t"])
        self.goals = sorted((float(t), int(tm)) for t, tm in goals)
        self._distance()
        self._control_share()
        self._momentum()
        self._final_third()

    # ---------- positions ----------
    def _velocities(self):
        """Velocity (m/s) of each player in each sample, from the previous sample."""
        self.vel = []
        prev: Dict[int, Tuple[float, np.ndarray]] = {}
        for t, (ids, _, xy, _) in zip(self.t, self.frames):
            v = np.full((len(ids), 2), np.nan)
            for k, i in enumerate(ids):
                if i in prev:
                    dt = t - prev[i][0]
                    if 0 < dt <= 0.6:
                        step = (xy[k] - prev[i][1]) / dt
                        if np.hypot(*step) < self.config.max_step_speed_ms:
                            v[k] = step
            self.vel.append(v)
            prev.update({int(i): (t, xy[k]) for k, i in enumerate(ids)})

    def sample_index(self, t: float) -> int:
        """Index of the last sample at or before `t` (0 if before the first)."""
        return int(max(0, np.searchsorted(self.t, t, side="right") - 1))

    def players_at(self, t: float, max_gap_s: float = 0.6):
        """
        Players at time `t`, interpolated between the two samples around it.

        Returns:
            (ids, teams, xy, is_goalkeeper)
        """
        if not len(self.t):
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int)
        i = self.sample_index(t)
        ids, tm, xy, gk = self.frames[i]
        if i + 1 >= len(self.t) or t <= self.t[i]:
            return ids, tm, xy, gk
        t0, t1 = self.t[i], self.t[i + 1]
        if t1 - t0 > max_gap_s:
            return ids, tm, xy, gk
        a = (t - t0) / (t1 - t0)
        ids1, _, xy1, _ = self.frames[i + 1]
        nxt = {int(k): n for n, k in enumerate(ids1)}
        out = xy.copy()
        for n, k in enumerate(ids):
            j = nxt.get(int(k))
            if j is not None:
                out[n] = (1 - a) * xy[n] + a * xy1[j]
        return ids, tm, out, gk

    # ---------- ball and possession ----------
    def _ball(self, bola_log, team_of):
        c = self.config
        log = sorted(bola_log, key=lambda b: b["t"])
        self.ball_t = np.asarray([b["t"] for b in log], dtype=float)
        self.ball_xy = np.asarray([[b["x_m"], b["y_m"]] for b in log], dtype=float).reshape(-1, 2)
        owner, team = [], []
        for b in log:
            oid, d = b.get("owner_id"), b.get("owner_dist_m")
            if oid is None or d is None or d > c.possession_radius_m:
                owner.append(-1); team.append(-1); continue
            tm = team_of.get(int(oid), b.get("owner_team"))
            owner.append(int(oid)); team.append(int(tm) if tm in (0, 1) else -1)
        self.ball_owner = np.asarray(owner, int)
        self.ball_team = np.asarray(team, int)

        # team in possession: the last team close to the ball, for up to possession_hold_s
        poss = np.full(len(log), -1)
        last_t, last_team = -np.inf, -1
        for k, (t, tm) in enumerate(zip(self.ball_t, self.ball_team)):
            if tm >= 0:
                last_t, last_team = t, tm
            if t - last_t <= c.possession_hold_s:
                poss[k] = last_team
        self.ball_poss = poss
        # cumulative time each team had the ball (frame-weighted)
        dt = np.diff(self.ball_t, append=self.ball_t[-1] if len(self.ball_t) else 0)
        dt = np.clip(dt, 0, 0.5)
        self._poss_cum = np.stack([np.cumsum(np.where(poss == k, dt, 0)) for k in (0, 1)], 1) \
            if len(poss) else np.zeros((0, 2))

    def ball_at(self, t: float, max_age_s: float = 0.5) -> Optional[np.ndarray]:
        """Ball position at `t` (linear between frames), None if not seen recently."""
        if not len(self.ball_t):
            return None
        k = int(np.searchsorted(self.ball_t, t, side="right") - 1)
        if k < 0 or t - self.ball_t[k] > max_age_s:
            return None
        if k + 1 < len(self.ball_t) and self.ball_t[k + 1] - self.ball_t[k] <= max_age_s:
            a = (t - self.ball_t[k]) / (self.ball_t[k + 1] - self.ball_t[k])
            return (1 - a) * self.ball_xy[k] + a * self.ball_xy[k + 1]
        return self.ball_xy[k]

    def ball_trail(self, t: float, seconds: float = 1.0) -> np.ndarray:
        """Ball positions seen in the last `seconds` before `t`."""
        a = np.searchsorted(self.ball_t, t - seconds)
        b = np.searchsorted(self.ball_t, t, side="right")
        return self.ball_xy[a:b]

    def possession_at(self, t: float) -> Tuple[Optional[float], Optional[float], int]:
        """(% team 0, % team 1, team with the ball now or -1) up to time `t`."""
        k = int(np.searchsorted(self.ball_t, t, side="right") - 1)
        if k < 0:
            return None, None, -1
        a, b = self._poss_cum[k]
        now = int(self.ball_poss[k]) if t - self.ball_t[k] <= 1.0 else -1
        if a + b <= 0:
            return None, None, now
        return 100 * a / (a + b), 100 * b / (a + b), now

    # ---------- passes ----------
    def _passes(self):
        """
        Touches = runs of at least `pass_min_frames` frames on the same player.
        Between two touches of different players: same team = completed pass,
        other team = pass lost (includes tackles and interceptions).
        """
        c = self.config
        touches = []   # (t_start, t_end, owner, team, xy_start, xy_end)
        k, n = 0, len(self.ball_owner)
        while k < n:
            o = self.ball_owner[k]
            j = k
            while j + 1 < n and self.ball_owner[j + 1] == o and self.ball_t[j + 1] - self.ball_t[j] < 0.5:
                j += 1
            if o >= 0 and self.ball_team[k] >= 0 and j - k + 1 >= c.pass_min_frames:
                touches.append((self.ball_t[k], self.ball_t[j], int(o), int(self.ball_team[k]),
                                self.ball_xy[k], self.ball_xy[j]))
            k = j + 1
        self.passes = []
        for a, b in zip(touches, touches[1:]):
            if a[2] == b[2] or b[0] - a[1] > c.pass_max_gap_s:
                continue
            if np.hypot(*(b[4] - a[5])) < c.pass_min_dist_m:
                continue
            self.passes.append({"t": float(b[0]), "team": a[3], "completed": a[3] == b[3],
                                "from": a[2], "to": b[2]})
        self._pass_t = np.asarray([p["t"] for p in self.passes], float)

    # ---------- distance ----------
    def _distance(self):
        c = self.config
        cum = np.zeros((len(self.t), 2))
        prev: Dict[int, Tuple[float, np.ndarray]] = {}
        tot = np.zeros(2)
        for n, (t, (ids, tm, xy, _)) in enumerate(zip(self.t, self.frames)):
            for k, i in enumerate(ids):
                if tm[k] in (0, 1) and int(i) in prev:
                    dt = t - prev[int(i)][0]
                    d = float(np.hypot(*(xy[k] - prev[int(i)][1])))
                    if 0 < dt < 1.5 and d / dt < c.max_step_speed_ms:
                        tot[tm[k]] += d
                prev[int(i)] = (t, xy[k])
            cum[n] = tot
        self._dist_cum = cum

    # ---------- pitch control ----------
    def control_grid(self, i: int) -> np.ndarray:
        """Pitch control grid (team 0 probability) of sample `i`."""
        ids, tm, xy, _ = self.frames[i]
        v = self.vel[i]
        m0, m1 = tm == 0, tm == 1
        return pitch_control_grid(xy[m0], v[m0], xy[m1], v[m1], self.length_m, self.width_m, self.config)

    def _control_share(self):
        """Share of the pitch controlled by team 0 in each sample (coarse 3 m grid, fast)."""
        coarse = TimelineConfig(**{**self.config.__dict__, "grid_m": 3.0})
        share = np.full(len(self.t), np.nan)
        for n, ((ids, tm, xy, _), v) in enumerate(zip(self.frames, self.vel)):
            m0, m1 = tm == 0, tm == 1
            if m0.any() and m1.any():
                share[n] = pitch_control_grid(xy[m0], v[m0], xy[m1], v[m1],
                                              self.length_m, self.width_m, coarse).mean()
        self.control_share = share

    def control_at(self, t: float, history_s: float = 60.0):
        """(share of team 0 now in 0..1 or nan, times, shares of the last `history_s`)."""
        i = self.sample_index(t)
        a = np.searchsorted(self.t, t - history_s)
        return self.control_share[i] if len(self.t) else np.nan, self.t[a:i + 1], self.control_share[a:i + 1]

    # ---------- momentum ----------
    def _momentum(self):
        """
        Momentum = who is pushing: + when team 0 has the ball deep in the
        opponent half (weight grows towards the goal), - for team 1, plus a
        spike for each shot; averaged in bars along the video.
        """
        c = self.config
        dur = max(self.t_end - self.t_start, 1.0)
        nb = max(10, c.momentum_bins)
        self.momentum_edges = np.linspace(self.t_start, self.t_end if self.t_end > self.t_start else self.t_start + 1, nb + 1)
        self._team0_left = np.full(len(self.ball_t), True)
        if not len(self.ball_t):
            self.momentum = np.zeros(nb)
            return
        # attacking direction of each team from where its players are (rolling, so half time swaps)
        win = c.momentum_window_s or float(np.clip(dur / 40, 10, 180))
        mean_x = np.full((len(self.t), 2), np.nan)
        for n, (ids, tm, xy, _) in enumerate(self.frames):
            for k in (0, 1):
                if (tm == k).any():
                    mean_x[n, k] = xy[tm == k, 0].mean()
        team0_left = np.full(len(self.ball_t), True)
        for kb, tb in enumerate(self.ball_t):
            a, b = np.searchsorted(self.t, [tb - win * 2, tb + win * 2])
            mx = np.nanmean(mean_x[a:b], axis=0) if b > a else np.array([np.nan, np.nan])
            team0_left[kb] = not (mx[0] > mx[1])   # nan -> keep left
        self._team0_left = team0_left
        depth = self.ball_xy[:, 0] / self.length_m           # 0 = left goal, 1 = right goal
        val = np.zeros(len(self.ball_t))
        for k, sign in ((0, 1.0), (1, -1.0)):
            attacks_right = team0_left if k == 0 else ~team0_left
            prog = np.where(attacks_right, depth, 1 - depth)
            val += np.where(self.ball_poss == k, sign * (0.2 + prog ** 2), 0)
        bins = np.clip(np.searchsorted(self.momentum_edges, self.ball_t, side="right") - 1, 0, nb - 1)
        s = np.bincount(bins, weights=val, minlength=nb)
        cnt = np.bincount(bins, minlength=nb)
        mom = np.divide(s, cnt, out=np.zeros(nb), where=cnt > 0)
        for sh in self.shots:
            b = int(np.clip(np.searchsorted(self.momentum_edges, sh["t"], side="right") - 1, 0, nb - 1))
            mom[b] += 0.6 if sh["team"] == 0 else -0.6
        # light smoothing over neighbouring bars, then scale to -1..1
        mom = np.convolve(mom, [0.25, 0.5, 0.25], mode="same")
        peak = np.abs(mom).max()
        self.momentum = mom / peak if peak > 0 else mom

    # ---------- final third ----------
    def _final_third(self):
        """
        Entry into the final third: a player of the team has the ball (within
        `possession_radius_m`) in the last of the `pitch_zones` equal strips
        towards the goal it attacks (or past `final_third_line_m`).
        Another entry of the same team only counts after the ball went back
        `final_third_rearm_m` behind the line or the other team had it.
        """
        c = self.config
        self.final_third = []
        if not len(self.ball_t):
            self._ft_t = np.zeros(0)
            return
        line = self.final_third_depth()
        rearm = line - c.final_third_rearm_m / self.length_m
        depth = self.ball_xy[:, 0] / self.length_m
        armed, last = [True, True], [-np.inf, -np.inf]
        for i, t in enumerate(self.ball_t):
            for k in (0, 1):
                right = self._team0_left[i] if k == 0 else not self._team0_left[i]
                prog = depth[i] if right else 1 - depth[i]
                if prog < rearm or self.ball_team[i] == 1 - k:
                    armed[k] = True
                if (armed[k] and self.ball_team[i] == k and prog >= line
                        and t - last[k] >= c.final_third_min_gap_s):
                    self.final_third.append({"t": float(t), "team": k, "x": float(self.ball_xy[i, 0]),
                                             "y": float(self.ball_xy[i, 1])})
                    armed[k], last[k] = False, t
        self._ft_t = np.asarray([e["t"] for e in self.final_third], float)

    def final_third_depth(self) -> float:
        """Share of the pitch, from a team's own goal line, where its final third starts."""
        m = self.config.final_third_line_m
        if m is not None:
            return float(np.clip(1 - m / self.length_m, 0.5, 1.0))
        if self.config.pitch_zones:
            return 1 - 1 / self.config.pitch_zones
        return float(self.config.final_third_frac)

    def zone_lines_m(self) -> List[float]:
        """x (metres) of the lines drawn on the 2D map: the zone borders, or the final-third lines."""
        if self.config.final_third_line_m is None and self.config.pitch_zones:
            n = self.config.pitch_zones
            return [self.length_m * i / n for i in range(1, n)]
        ft = self.final_third_depth() * self.length_m
        return [self.length_m - ft, ft]

    def attack_right_at(self, t: float, team: int) -> bool:
        """Whether `team` attacks the goal at x = length at time `t`."""
        if not len(self.ball_t):
            return team == 0
        k = int(np.clip(np.searchsorted(self.ball_t, t), 0, len(self.ball_t) - 1))
        return bool(self._team0_left[k]) if team == 0 else not bool(self._team0_left[k])

    # ---------- counters ----------
    def stats_at(self, t: float) -> Dict[str, List[float]]:
        """Counters per team up to time `t`."""
        out = {"shots": [0, 0], "on_target": [0, 0], "passes": [0, 0], "passes_ok": [0, 0],
               "distance_km": [0.0, 0.0], "goals": [0, 0], "final_third": [0, 0]}
        for s in self.shots:
            if s["t"] > t:
                break
            out["shots"][s["team"]] += 1
            out["on_target"][s["team"]] += int(s["on_target"])
        for p in self.passes[:int(np.searchsorted(self._pass_t, t, side="right"))]:
            out["passes"][p["team"]] += 1
            out["passes_ok"][p["team"]] += int(p["completed"])
        for e in self.final_third[:int(np.searchsorted(self._ft_t, t, side="right"))]:
            out["final_third"][e["team"]] += 1
        for gt, tm in self.goals:
            if gt <= t and tm in (0, 1):
                out["goals"][tm] += 1
        if len(self.t):
            d = self._dist_cum[self.sample_index(t)] if t >= self.t[0] else np.zeros(2)
            out["distance_km"] = [float(d[0]) / 1000, float(d[1]) / 1000]
        return out

    def last_event(self, t: float, within_s: float = 2.5) -> Optional[Dict]:
        """Most recent goal, shot or final-third entry in the last `within_s` seconds (in that priority)."""
        ev = [{"t": s["t"], "team": s["team"], "kind": "shot_on" if s["on_target"] else "shot_off"} for s in self.shots]
        ev += [{"t": g, "team": tm, "kind": "goal"} for g, tm in self.goals]
        ev += [{"t": e["t"], "team": e["team"], "kind": "final_third"} for e in self.final_third]
        ev = [e for e in ev if t - within_s <= e["t"] <= t]
        rank = {"goal": 2, "shot_on": 1, "shot_off": 1, "final_third": 0}
        return max(ev, key=lambda e: (rank[e["kind"]], e["t"])) if ev else None
