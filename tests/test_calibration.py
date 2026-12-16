import cv2
import numpy as np

from sports.common.calibration import points_well_spread
from sports.configs.soccer import SoccerPitchConfiguration

V = np.array(SoccerPitchConfiguration().vertices, dtype=float)


def test_rejects_points_on_one_line():
    # only the halfway line (vertices 14-17) is visible
    assert not points_well_spread(V[[13, 14, 15, 16]])


def test_accepts_halfway_line_plus_centre_circle():
    assert points_well_spread(V[[13, 14, 15, 16, 30, 31]])


def test_needs_four_points():
    assert not points_well_spread(V[[0, 5, 24]])


def test_calibrator_drops_misplaced_keypoints():
    import supervision as sv
    from sports.common.calibration import PitchCalibrator
    from sports.configs.soccer import SoccerPitchConfiguration
    cfg = SoccerPitchConfiguration()
    v = np.array(cfg.vertices, np.float32)
    h = np.array([[0.08, 0.01, 100], [0.0, 0.07, 200], [0.0, 0.00002, 1]])   # pitch cm -> pixels
    px = cv2.perspectiveTransform(v.reshape(-1, 1, 2), h).reshape(-1, 2)
    conf = np.zeros((1, len(v)), np.float32)
    conf[0, :16] = 0.9
    px_bad = px.copy()
    px_bad[[2, 3]] = px[[6, 7]]   # two points of the penalty box put on the 6-yard box
    kp = sv.KeyPoints(xy=px_bad[None], confidence=conf)
    vt = PitchCalibrator(cfg).compute(kp)
    err = np.linalg.norm(vt.transform_points(px[:16]) - v[:16], axis=1)
    assert np.median(err) < 5 and err.max() < 50   # cm
    loose = PitchCalibrator(cfg, ransac_threshold=None).compute(kp)
    assert np.max(np.linalg.norm(loose.transform_points(px[:16]) - v[:16], axis=1)) > 100
