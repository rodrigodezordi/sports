import numpy as np
import pandas as pd
import supervision as sv

from sports.common.smooth import distance_by_track, smooth_tracks
from sports.common.tracking import CameraMotionTracker, warp_boxes


def _jogger(rng, n=150, rate=5.0, speed=4.0, noise=0.3, pid=1, t0=0.0):
    t = t0 + np.arange(n) / rate
    x = 10 + speed * (t - t0) + rng.normal(0, noise, n)
    y = 30 + rng.normal(0, noise, n)
    return pd.DataFrame({"id": pid, "t": t, "x": x, "y": y})


def test_smoothing_removes_jitter_from_distance():
    rng = np.random.default_rng(0)
    df = _jogger(rng)                       # 4 m/s for 29.8 s = 119.2 m
    truth = 4.0 * (df.t.iat[-1] - df.t.iat[0])
    raw = np.hypot(np.diff(df.x), np.diff(df.y)).sum()
    s = smooth_tracks(df)
    smooth = distance_by_track(s).loc[1]
    assert raw > 1.1 * truth                # jitter inflates the raw sum
    assert abs(smooth - truth) / truth < 0.06
    assert abs(np.nanmedian(s.speed) - 4.0) < 0.3


def test_id_swap_starts_a_new_run():
    rng = np.random.default_rng(1)
    a = _jogger(rng, n=50, noise=0.05)
    b = _jogger(rng, n=50, noise=0.05, t0=10.0)
    b["y"] += 30                             # same id, 30 m to the side: a swap
    s = smooth_tracks(pd.concat([a, b]))
    assert s.run.nunique() == 2
    assert np.nanmax(s.speed) < 6            # the jump is not a sprint
    d = distance_by_track(s).loc[1]
    assert d < 4.0 * 20 * 1.1


def test_warp_boxes_follows_homography():
    h = np.array([[2.0, 0, 10], [0, 2.0, -5], [0, 0, 1]])
    out = warp_boxes(np.array([[0, 0, 10, 20]], np.float32), h)
    assert np.allclose(out, [[10, -5, 30, 35]])


def _frame(players_ref, pan_px):
    """Detections of players standing still while the camera pans pan_px."""
    xyxy = np.array([[x - 10 + pan_px, y - 30, x + 10 + pan_px, y] for x, y in players_ref], np.float32)
    return sv.Detections(xyxy=xyxy, confidence=np.full(len(xyxy), 0.9),
                         class_id=np.zeros(len(xyxy), int))


PANS = np.cumsum([0, 0, 0, 0, 60, 70, -50, 80, 0, -70, 90, 60, 0, -80, 70, 50, -60, 0, 80, 70])


def _ids_over_pan(compensate):
    players = [(100, 200), (300, 210), (500, 190)]
    tracker = CameraMotionTracker(sv.ByteTrack(frame_rate=25, minimum_consecutive_frames=1))
    seen = []
    for k in range(20):
        pan = PANS[k]                        # jerky hand-held pan
        h = np.array([[1, 0, -pan], [0, 1, 0], [0, 0, 1]], float)  # frame -> reference
        det = tracker.update_with_detections(_frame(players, pan), h if compensate else None)
        assert len(det) == 0 or det.xyxy[:, 0].min() >= pan - 10   # boxes back in frame pixels
        seen.append(tuple(sorted(det.tracker_id.tolist())))
    return seen


def test_camera_motion_keeps_ids_through_a_pan():
    with_comp = _ids_over_pan(True)
    assert len(set(with_comp[2:])) == 1 and len(with_comp[-1]) == 3
    without = _ids_over_pan(False)
    assert len({i for ids in without for i in ids}) > 3   # plain ByteTrack loses them
