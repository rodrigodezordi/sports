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


def _world(seed=3, size=(700, 2400)):
    import cv2
    rng = np.random.default_rng(seed)
    img = (rng.random((size[0] // 6, size[1] // 6, 3)) * 255).astype(np.uint8)
    img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (3, 3), 0)   # grass, stands, trees: plenty of corners


def test_frame_motion_follows_a_pan():
    from sports.common.tracking import FrameMotionEstimator
    world = _world()
    est = FrameMotionEstimator(width=640)
    pans = np.cumsum([0] + [25, 40, -15, 60, 30, 0, -45, 50] * 3)
    for p in pans:
        frame = np.ascontiguousarray(world[50:530, p + 100:p + 100 + 960])
        h = est.update(frame)
    # a background point seen in the last frame maps back to where it was in the first
    pt = h @ [400.0, 200.0, 1.0]
    assert np.allclose(pt[:2] / pt[2], [400 + pans[-1], 200], atol=3)


def test_measured_camera_motion_keeps_ids():
    from sports.common.tracking import FrameMotionEstimator
    world = _world()
    players = [(750, 300), (900, 320), (1050, 290), (1150, 310)]   # world pixels, standing still, always in view
    # hand-held pan: up to 60 px per frame, changing direction (a smooth pan is easier)
    jerky = np.cumsum([0, 0, 0, 0, 40, 60, -30, 50, 0, -45, 60, 40, 0, -50, 45, 35, -40, 0, 55, 50])

    def run(motion):
        tracker = CameraMotionTracker(sv.ByteTrack(frame_rate=25, minimum_consecutive_frames=1), motion)
        ids = set()
        for p in jerky:
            x0 = 200 + p
            frame = np.ascontiguousarray(world[0:600, x0:x0 + 1000])
            det = _frame([(x - x0, y) for x, y in players], 0)
            out = tracker.update_with_detections(det, frame=frame)
            ids |= set(out.tracker_id.tolist())
        return ids

    assert len(run(FrameMotionEstimator(width=640))) == 4
    assert len(run(None)) > 4


def test_team_voter_ignores_blinks_but_follows_a_swap():
    from sports.common.team_vote import TeamVoter
    v = TeamVoter(window=20, switch_share=0.7, min_votes=8)
    seq = [0] * 30 + [1, 1] + [0] * 10           # two bad frames: stays 0
    assert set(v.update([7] * len(seq), seq)) == {0}
    out = v.update([7] * 30, [1] * 30)           # ID swap: now a player of team 1
    assert out[0] == 0 and out[-1] == 1 and v.switches == 1
    w = TeamVoter()
    first = w.update([9] * 12, [1] + [0] * 11)   # wrong first vote corrected quickly
    assert first[0] == 1 and first[-1] == 0


def test_weak_boxes_continue_a_player_but_never_start_one():
    # why the notebook now detects down to CONFIANCA_RASTREIO = 0.1
    tracker = CameraMotionTracker(sv.ByteTrack(track_activation_threshold=0.25, frame_rate=25,
                                               minimum_consecutive_frames=1))
    ids = []
    for k in range(30):
        conf = 0.6 if k < 10 else 0.15                    # walks into the shade
        xyxy = np.array([[100 + 2 * k, 100, 120 + 2 * k, 160],   # tracked player
                         [400, 100, 420, 160]], np.float32)      # faint blob, never strong
        det = sv.Detections(xyxy=xyxy, confidence=np.array([conf, 0.15]), class_id=np.zeros(2, int))
        out = tracker.update_with_detections(det)
        ids.append(out.tracker_id.tolist())
    assert all(i == ids[0] for i in ids) and len(ids[0]) == 1
