"""
Who is who on the pitch, decided per tracked ID instead of per frame.

The player detector tells players, goalkeepers and referees apart, but from a
wide stand camera it often calls the referee a player (he then gets a team
colour), the assistant referee on the touchline a player, a ball boy behind the
line a player, and a white pitch mark (the penalty spot) the ball. These
helpers fix that with what the video shows over time:

* `KitColors`: the shirt colours of the two teams *and* of the referees
  (learned from the crops the model marks as referee with high confidence).
  A shirt closer to the referee colour than to either team is a referee vote.
* `RoleResolver`: keeps, for each ID, the share of frames the model called it
  referee / goalkeeper, the share of referee-coloured shirts, and where on the
  pitch it has been. An ID that stays outside the lines is the assistant
  referee if it wears the referee kit, otherwise a ball boy / staff member and
  is hidden.
* `GoalkeeperSides`: a goalkeeper belongs to the team that defends his goal.
  Which goal each team defends comes from where its players are on average over
  the last minutes (it follows the change of ends at half time).
* `BallFilter`: drops ball detections on the penalty spots and on the centre
  spot when no player is near, and any "ball" that stays still on the same spot
  with nobody around (a pitch mark, a cone).
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from sports.common.team_color import shirt_color

PLAYER, GOALKEEPER, REFEREE, HIDDEN = 0, 1, 2, -1


TEAM_KIT, REFEREE_KIT, OTHER_KIT = 0, 1, 2


class KitColors:
    """
    Shirt colours of team 0, team 1 and the referees.

    Team membership uses the full shirt colour (as `ColorTeamClassifier`). The referee
    test uses only the hue (Lab a/b): under floodlights a fluorescent yellow referee shirt
    is as bright as a white team shirt, and only its tint tells them apart. A shirt counts
    as the referee's when, seen from *each* team colour, it has gone more than `reach` of the
    way towards the referee colour (and not off sideways). The assistant referees, whose
    shirts look more lime or paler depending on where they stand, are caught the same way.

    Example:
        ```python
        kits = KitColors().fit(player_crops, referee_crops)
        kit = kits.classify(crops)      # TEAM_KIT, REFEREE_KIT or OTHER_KIT for each crop
        ```
    """

    def __init__(self, brightness_weight: float = 0.5, reach: float = 0.5, min_separation: float = 4.0) -> None:
        self.brightness_weight = brightness_weight
        self.reach = reach
        self.min_separation = min_separation
        self.teams: Optional[np.ndarray] = None       # 2 x 3, Lab with L * brightness_weight
        self.team_radius = np.inf
        self.referee: Optional[np.ndarray] = None     # Lab a/b of the referee shirt

    @staticmethod
    def lab(crops: Sequence[np.ndarray]) -> np.ndarray:
        rows = []
        for crop in crops:
            c = shirt_color(crop)
            rows.append(np.full(3, np.nan) if c is None else c)
        return np.array(rows, dtype=np.float32).reshape(-1, 3)

    def features(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        f = self.lab(crops)
        f[:, 0] *= self.brightness_weight
        return f

    def fit(self, player_crops: Sequence[np.ndarray], referee_crops: Sequence[np.ndarray],
            team_centers: Optional[np.ndarray] = None) -> "KitColors":
        """
        Args:
            player_crops: Crops of outfield players (both teams).
            referee_crops: Crops the model marked as referee with high confidence (a ball boy the
                model also calls referee is tolerated: a trimmed median ignores him).
            team_centers: Team colours already learned (`ColorTeamClassifier.cluster_model.cluster_centers_`,
                same features); if None they are clustered here from `player_crops`.
        """
        f = self.features(player_crops)
        f = f[~np.isnan(f).any(axis=1)]
        if team_centers is not None:
            self.teams = np.asarray(team_centers, np.float32).reshape(2, 3)
        else:
            from sklearn.cluster import KMeans
            if len(f) < 2:
                raise ValueError("not enough player crops to learn the team colours")
            self.teams = KMeans(2, n_init=10, random_state=0).fit(f).cluster_centers_.astype(np.float32)
        if len(f):
            d = np.linalg.norm(f[:, None] - self.teams[None], axis=2).min(axis=1)
            self.team_radius = float(2 * np.percentile(d, 90))
        r = self.lab(referee_crops)[:, 1:]
        r = r[~np.isnan(r).any(axis=1)]
        self.referee = None
        if len(r) >= 3:
            ref = np.median(r, axis=0)
            d = np.linalg.norm(r - ref, axis=1)
            ref = np.median(r[d <= np.median(d)], axis=0)      # trimmed: drops the ball boy
            if np.linalg.norm(self.teams[:, 1:] - ref, axis=1).min() >= self.min_separation:
                self.referee = ref.astype(np.float32)
        return self

    def classify(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """TEAM_KIT, REFEREE_KIT or OTHER_KIT (neither team nor referee: ball boy, staff, goalkeeper)."""
        n = len(crops)
        out = np.full(n, TEAM_KIT, int)
        if self.teams is None or n == 0:
            return out
        lab = self.lab(crops)
        ok = ~np.isnan(lab).any(axis=1)
        if not ok.any():
            return out
        f = lab[ok].copy()
        f[:, 0] *= self.brightness_weight
        dt = np.linalg.norm(f[:, None] - self.teams[None], axis=2).min(axis=1)
        k = np.where(dt > self.team_radius, OTHER_KIT, TEAM_KIT)
        if self.referee is not None:
            x = lab[ok][:, 1:]
            reach = np.full(len(x), np.inf)
            for c in self.teams[:, 1:]:
                d = self.referee - c
                t = (x - c) @ d / float(d @ d)
                perp = np.linalg.norm(x - c - t[:, None] * d[None], axis=1)
                t = np.where(perp < max(float(np.linalg.norm(d)), 8.0), t, -1.0)
                reach = np.minimum(reach, t)
            k = np.where(reach > self.reach, REFEREE_KIT, k)
        out[ok] = k
        return out

    def referee_votes(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return self.classify(crops) == REFEREE_KIT

    def state(self):
        return dict(teams=self.teams, team_radius=self.team_radius, referee=self.referee,
                    brightness_weight=self.brightness_weight, reach=self.reach, min_separation=self.min_separation)

    @classmethod
    def from_state(cls, s) -> "KitColors":
        k = cls(s["brightness_weight"], s["reach"], s["min_separation"])
        k.teams, k.team_radius, k.referee = s["teams"], s["team_radius"], s["referee"]
        return k


def inside_distance(xy_m: np.ndarray, length_m: float, width_m: float) -> np.ndarray:
    """Signed distance (m) to the nearest pitch line: positive inside, negative outside."""
    xy = np.asarray(xy_m, float).reshape(-1, 2)
    dx = np.minimum(xy[:, 0], length_m - xy[:, 0])
    dy = np.minimum(xy[:, 1], width_m - xy[:, 1])
    out = np.minimum(dx, dy)
    # outside past a corner: distance to the corner
    both = (dx < 0) & (dy < 0)
    out[both] = -np.hypot(dx[both], dy[both])
    return out


@dataclass
class RoleConfig:
    referee_model_share: float = 0.4   # model said "referee" in this share of frames
    referee_color_share: float = 0.5   # shirt was referee-coloured in this share of frames
    not_referee_color: float = 0.1     # called referee by the model but referee-coloured less than this: ball boy
    other_share: float = 0.5           # shirt was neither team nor referee in this share of frames
    goalkeeper_share: float = 0.15     # model said "goalkeeper" in this share of frames
    min_frames: int = 3                # before this, the current frame decides
    outside_window_s: float = 8.0      # positions kept to decide "outside the lines"
    outside_min_s: float = 0.5         # positions needed before deciding
    outside_m: float = 0.5             # median position this far beyond a line = outside
    near_line_m: float = 3.0           # an odd-coloured person this close to a line is staff, not a player
    referees: bool = True              # False: training without referee, everyone is a player


class RoleResolver:
    """
    Role of each tracked ID: PLAYER, GOALKEEPER, REFEREE (referee and assistant referees) or HIDDEN
    (ball boy, staff, substitute: not drawn and not in the data).

    Per ID, over its whole life:
      * goalkeeper if the model called it goalkeeper in `goalkeeper_share` of the frames;
      * referee if its shirt had the referee colour in `referee_color_share` of the frames, or the
        model called it referee in `referee_model_share` of the frames;
      * hidden if the model called it referee but the shirt (almost) never had the referee colour
        (the ball boy behind the line, whom the model takes for a referee because his clothes are
        neither team's), if it wears an odd colour and stays near or beyond a line, or if it stays
        outside the lines and is not a referee (assistant referees are kept).

    `referee_kit`: True when the referee colour was learned (`KitColors.referee is not None`);
    without it the model's votes alone decide who is a referee.

    Example:
        ```python
        roles = RoleResolver(RoleConfig(), length_m=105, width_m=68)
        role = roles.update(t, det.tracker_id, det.class_id, kits.classify(crops), xy_m)
        ```
    """

    def __init__(self, config: Optional[RoleConfig] = None, length_m: float = 105.0, width_m: float = 68.0,
                 goalkeeper_class: int = 1, referee_class: int = 3, referee_kit: bool = False) -> None:
        self.config = config or RoleConfig()
        self.referee_kit = referee_kit
        self.length_m, self.width_m = length_m, width_m
        self.gk_class, self.ref_class = goalkeeper_class, referee_class
        self.n: Dict[int, int] = defaultdict(int)
        self.n_ref_model: Dict[int, int] = defaultdict(int)
        self.n_ref_color: Dict[int, int] = defaultdict(int)
        self.n_other: Dict[int, int] = defaultdict(int)
        self.n_gk: Dict[int, int] = defaultdict(int)
        self.inside: Dict[int, deque] = defaultdict(deque)   # id -> (t, signed distance to the lines)

    def _median_inside(self, tid: int) -> Optional[float]:
        h = self.inside.get(int(tid))
        if not h or h[-1][0] - h[0][0] < self.config.outside_min_s:
            return None
        return float(np.median([d for _, d in h]))

    def outside(self, tid: int) -> Optional[bool]:
        """True/False once the ID has enough positions, else None."""
        m = self._median_inside(tid)
        return None if m is None else m < -self.config.outside_m

    def update(self, t: float, tracker_ids: Sequence[int], model_class: Sequence[int],
               kit: Optional[Sequence[int]] = None, xy_m: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Args:
            t: Time of the frame (s).
            tracker_ids, model_class: ID and detector class of each detection.
            kit: `KitColors.classify` of each detection (None = shirt colour not used).
            xy_m: Pitch position (m) of each detection, or None without calibration.
        """
        c = self.config
        n = len(tracker_ids)
        roles = np.full(n, PLAYER, int)
        kit = np.full(n, -1) if kit is None else np.asarray(kit)
        dist = None if xy_m is None or n == 0 else inside_distance(xy_m, self.length_m, self.width_m)
        for k, tid in enumerate(tracker_ids):
            tid = int(tid)
            cls = int(model_class[k])
            self.n[tid] += 1
            self.n_ref_model[tid] += int(cls == self.ref_class)
            self.n_ref_color[tid] += int(kit[k] == REFEREE_KIT)
            self.n_other[tid] += int(kit[k] == OTHER_KIT)
            self.n_gk[tid] += int(cls == self.gk_class)
            if dist is not None:
                h = self.inside[tid]
                h.append((t, float(dist[k])))
                while h and t - h[0][0] > c.outside_window_s:
                    h.popleft()
            m = self.n[tid]
            if m >= c.min_frames:
                ref_m, ref_c = self.n_ref_model[tid] / m, self.n_ref_color[tid] / m
                other, gk = self.n_other[tid] / m, self.n_gk[tid] / m
            else:
                ref_m, ref_c = float(cls == self.ref_class), float(kit[k] == REFEREE_KIT)
                other, gk = float(kit[k] == OTHER_KIT), float(cls == self.gk_class)
            ins = self._median_inside(tid)
            if ins is None and dist is not None:
                ins = float(dist[k])
            role = PLAYER
            if gk >= c.goalkeeper_share and ref_m < c.referee_model_share:
                role = GOALKEEPER
            elif not c.referees:
                role = PLAYER
            elif ref_c >= c.referee_color_share:
                role = REFEREE
            elif ref_m >= c.referee_model_share:
                # the model says referee but the shirt is not the referee's: ball boy, staff
                odd = other >= c.other_share or (self.referee_kit and m >= c.min_frames and ref_c < c.not_referee_color)
                role = HIDDEN if odd else REFEREE
            elif other >= c.other_share and ins is not None and ins < c.near_line_m:
                role = HIDDEN       # odd colour on or beyond the line: staff, substitute
            if role in (PLAYER, GOALKEEPER) and ins is not None and ins < -c.outside_m:
                role = HIDDEN       # stays outside the lines and is not a referee
            roles[k] = role
        return roles


class GoalkeeperSides:
    """
    Team of each goalkeeper from the goal he is near: each team defends the goal on the side
    where its outfield players have been on average over the last `tau_s` seconds.

    Example:
        ```python
        sides = GoalkeeperSides(length_m=105)
        sides.update(t, xy_team0, xy_team1)
        teams = sides.team_of(goalkeepers_xy)     # 0/1, or -1 while unknown
        ```
    """

    def __init__(self, length_m: float = 105.0, tau_s: float = 120.0, min_s: float = 3.0) -> None:
        self.length_m = length_m
        self.tau_s = tau_s
        self.min_s = min_s
        self.mean_x = [None, None]
        self.t0: Optional[float] = None
        self.t_last: Optional[float] = None

    def update(self, t: float, xy_team0: Optional[np.ndarray], xy_team1: Optional[np.ndarray]) -> None:
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        a = 1.0 - np.exp(-dt / self.tau_s) if dt > 0 else 0.05
        for k, xy in enumerate((xy_team0, xy_team1)):
            if xy is None or len(xy) < 3:
                continue
            x = float(np.median(np.asarray(xy, float).reshape(-1, 2)[:, 0]))
            self.mean_x[k] = x if self.mean_x[k] is None else (1 - a) * self.mean_x[k] + a * x

    def known(self) -> bool:
        return (None not in self.mean_x and self.t_last is not None and self.t_last - self.t0 >= self.min_s
                and abs(self.mean_x[0] - self.mean_x[1]) > 0.5)

    def team_of(self, goalkeepers_xy_m: np.ndarray) -> np.ndarray:
        """Team (0/1) of each goalkeeper, or -1 while the sides are unknown."""
        xy = np.asarray(goalkeepers_xy_m, float).reshape(-1, 2)
        if not self.known():
            return np.full(len(xy), -1, int)
        left_team = 0 if self.mean_x[0] < self.mean_x[1] else 1
        return np.where(xy[:, 0] < self.length_m / 2, left_team, 1 - left_team).astype(int)


@dataclass
class BallFilterConfig:
    spot_radius_m: float = 1.2      # a "ball" this close to the penalty/centre spot...
    player_near_m: float = 2.5      # ...with no player this close is the pitch mark
    still_s: float = 1.0            # a "ball" seen again after this long...
    still_m: float = 1.5            # ...within this distance, with nobody near, is a mark / cone
    memory_s: float = 4.0           # candidates remembered this long for the "still" test
    outside_m: float = 3.0          # a "ball" this far beyond the lines is not in play (lights, stands)
    penalty_spot_m: float = 11.0


class BallFilter:
    """
    Drops ball detections that are pitch marks or things off the pitch.

    A white mark (penalty spot, centre spot) or a cone looks like the ball to the detector.
    It never moves and nobody is next to it, and it comes back to the same place every time it
    is detected. Positions are measured on the pitch, so camera pans do not matter; the
    places found are remembered (`marks`), so a mark seen again later is dropped at once.
    The calibration may be a few metres off at the far end of the pitch, so the nominal
    spot positions are only one of the tests.

    Example:
        ```python
        balls = BallFilter(length_m=105, width_m=68)
        ok = balls.keep(t, ball_xy_m, players_xy_m)
        ```
    """

    def __init__(self, config: Optional[BallFilterConfig] = None, length_m: float = 105.0,
                 width_m: float = 68.0) -> None:
        self.config = config or BallFilterConfig()
        c = self.config
        self.length_m, self.width_m = length_m, width_m
        self.spots = np.array([[c.penalty_spot_m, width_m / 2], [length_m - c.penalty_spot_m, width_m / 2],
                               [length_m / 2, width_m / 2]], float)
        self.seen: List[tuple] = []     # (t, x, y) of recent candidates with nobody near
        self.marks: List[np.ndarray] = []

    def keep(self, t: float, ball_xy_m: np.ndarray, players_xy_m: Optional[np.ndarray]) -> np.ndarray:
        """True for each ball candidate that may be the ball."""
        c = self.config
        b = np.asarray(ball_xy_m, float).reshape(-1, 2)
        if not len(b):
            return np.zeros(0, bool)
        if players_xy_m is not None and len(players_xy_m):
            p = np.asarray(players_xy_m, float).reshape(-1, 2)
            near = np.linalg.norm(b[:, None] - p[None], axis=2).min(axis=1) < c.player_near_m
        else:
            near = np.zeros(len(b), bool)
        off = inside_distance(b, self.length_m, self.width_m) < -c.outside_m
        on_spot = np.linalg.norm(b[:, None] - self.spots[None], axis=2).min(axis=1) < c.spot_radius_m
        self.seen = [s for s in self.seen if t - s[0] <= c.memory_s]
        mark = np.zeros(len(b), bool)
        for k, (x, y) in enumerate(b):
            if near[k] or off[k]:
                continue
            for m in self.marks:
                if np.hypot(m[0] - x, m[1] - y) < c.still_m:
                    m[:] = (x, y)           # follows the slow drift of the calibration
                    mark[k] = True
                    break
            if not mark[k]:
                if any(t - s[0] >= c.still_s and np.hypot(s[1] - x, s[2] - y) < c.still_m for s in self.seen):
                    mark[k] = True
                    self.marks.append(np.array([x, y], float))
            self.seen.append((t, float(x), float(y)))
        return ~(off | ((on_spot | mark) & ~near))
