"""
Running speed of each tracked player, measured while the video is analysed, to
mark sprints on the video ("23 km/h" and a short trail on the player).

The speed comes from the player's position on the pitch (metres), not from
pixels, so zoom and distance do not change it. Three things keep the detector
jitter and the tracker's ID switches from showing up as fake sprints:

* the velocity is the slope of a straight line fitted to the last `window_s`
  seconds of positions (not the step between two frames);
* a jump larger than `max_jump_m` between two consecutive positions of an ID
  (ID passed to another player, calibration glitch) restarts its history;
* speeds above `max_kmh` (faster than any player) are ignored, and a sprint is
  only shown after `min_duration_s` above `threshold_kmh`, and keeps showing
  until the speed drops below `threshold_kmh - hysteresis_kmh`.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass
class SpeedConfig:
    threshold_kmh: float = 20.0
    window_s: float = 1.0
    min_span_s: float = 0.6
    min_points: int = 4
    max_jump_m: float = 2.0
    max_kmh: float = 37.0
    min_duration_s: float = 0.3
    hysteresis_kmh: float = 2.0
    trail_s: float = 0.7


class SpeedTracker:
    """
    Example:
        ```python
        speeds = SpeedTracker(SpeedConfig(threshold_kmh=20))
        kmh, sprinting = speeds.update(t, tracker_ids, xy_m, anchors_px)
        ```
    """

    def __init__(self, config: Optional[SpeedConfig] = None):
        self.config = config or SpeedConfig()
        self.hist: Dict[int, deque] = defaultdict(deque)      # id -> (t, x, y)
        self.trail: Dict[int, deque] = defaultdict(deque)     # id -> (t, px, py)
        self.above_since: Dict[int, float] = {}
        self.on: Dict[int, bool] = defaultdict(bool)

    def reset(self) -> None:
        self.__init__(self.config)

    def _speed(self, h) -> float:
        c = self.config
        if len(h) < c.min_points or h[-1][0] - h[0][0] < c.min_span_s:
            return np.nan
        a = np.asarray(h, float)
        t = a[:, 0] - a[:, 0].mean()
        den = float((t ** 2).sum())
        if den <= 0:
            return np.nan
        vx = float((t * (a[:, 1] - a[:, 1].mean())).sum() / den)
        vy = float((t * (a[:, 2] - a[:, 2].mean())).sum() / den)
        return 3.6 * float(np.hypot(vx, vy))

    def update(self, t: float, tracker_ids: Sequence[int], xy_m: Optional[np.ndarray],
               anchors_px: Optional[np.ndarray] = None):
        """
        Add the positions of one frame.

        Args:
            t: Time of the frame (s).
            tracker_ids: ID of each detection.
            xy_m: Pitch position of each detection in metres (None when the frame has no calibration).
            anchors_px: Image position (feet) of each detection, for the trail.

        Returns:
            (kmh, sprinting): speed of each detection (nan if unknown) and whether it is shown as a sprint.
        """
        c = self.config
        n = len(tracker_ids)
        kmh = np.full(n, np.nan)
        sprint = np.zeros(n, bool)
        for k, tid in enumerate(tracker_ids):
            tid = int(tid)
            if anchors_px is not None:
                tr = self.trail[tid]
                tr.append((t, float(anchors_px[k][0]), float(anchors_px[k][1])))
                while tr and t - tr[0][0] > c.trail_s:
                    tr.popleft()
            if xy_m is None:
                continue
            x, y = float(xy_m[k][0]), float(xy_m[k][1])
            h = self.hist[tid]
            if h and (np.hypot(x - h[-1][1], y - h[-1][2]) > c.max_jump_m or t - h[-1][0] > 0.5):
                h.clear()
                self.on[tid] = False
                self.above_since.pop(tid, None)
            h.append((t, x, y))
            while h and t - h[0][0] > c.window_s:
                h.popleft()
            v = self._speed(h)
            if not np.isfinite(v) or v > c.max_kmh:
                self.on[tid] = False
                self.above_since.pop(tid, None)
                continue
            kmh[k] = v
            if v >= c.threshold_kmh:
                start = self.above_since.setdefault(tid, t)
                if t - start >= c.min_duration_s:
                    self.on[tid] = True
            else:
                self.above_since.pop(tid, None)
                if v < c.threshold_kmh - c.hysteresis_kmh:
                    self.on[tid] = False
            sprint[k] = self.on[tid]
        return kmh, sprint

    def trail_px(self, tid: int) -> np.ndarray:
        """Recent image positions of an ID (oldest first), for drawing its trail."""
        return np.asarray([(px, py) for _, px, py in self.trail.get(int(tid), ())], float).reshape(-1, 2)


def draw_sprints(frame: np.ndarray, tracker_ids, anchors_px, kmh, sprint, tracker: SpeedTracker,
                 color=(0, 215, 255), text_color=(20, 20, 20)) -> np.ndarray:
    """Draw a fading trail behind each sprinting player and a "NN km/h" tag above the feet."""
    import cv2
    out = frame
    h = frame.shape[0]
    scale = max(0.5, h / 1440)
    for tid, (px, py), v, on in zip(tracker_ids, anchors_px, kmh, sprint):
        if not on or not np.isfinite(v):
            continue
        tr = tracker.trail_px(tid)
        for i in range(1, len(tr)):
            w = max(1, int(round(1 + 3 * i / len(tr))))
            cv2.line(out, tuple(np.round(tr[i - 1]).astype(int)), tuple(np.round(tr[i]).astype(int)), color, w,
                     cv2.LINE_AA)
        label = f"{v:.0f} km/h"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x0, y0 = int(px) - tw // 2 - 3, int(py) + 6
        cv2.rectangle(out, (x0, y0), (x0 + tw + 6, y0 + th + base + 4), color, -1)
        cv2.putText(out, label, (x0 + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 1, cv2.LINE_AA)
    return out
