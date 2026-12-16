import cv2
import numpy as np

from sports.common.camera import CameraTracker
from sports.common.team_color import ColorTeamClassifier


def _scene(seed=0, size=(480, 640)):
    rng = np.random.default_rng(seed)
    img = (rng.random((size[0] // 8, size[1] // 8, 3)) * 255).astype(np.uint8)
    img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_tracker_follows_pan_and_zoom():
    ref = _scene()
    to_pitch = np.diag([10.0, 10.0, 1.0])  # 1 px of the reference = 10 cm
    tracker = CameraTracker(ref, to_pitch)
    # the camera pans right and zooms in a little: frame = M @ reference
    m = np.array([[1.1, 0.0, -40.0], [0.0, 1.1, -10.0], [0.0, 0.0, 1.0]])
    frame = cv2.warpPerspective(ref, m, (640, 480))
    vt = tracker.update(frame)
    assert vt is not None
    p_frame = np.array([[320.0, 240.0]], np.float32)
    expected = (np.linalg.inv(m) @ [320, 240, 1])[:2] * 10
    assert np.allclose(vt.transform_points(p_frame)[0], expected, atol=15)  # within 1.5 px


def test_tracker_reuses_last_good_then_gives_up():
    ref = _scene()
    tracker = CameraTracker(ref, np.eye(3), max_age=2)
    assert tracker.update(ref) is not None
    blank = np.zeros_like(ref)
    assert tracker.update(blank) is not None
    assert tracker.update(blank) is not None
    assert tracker.update(blank) is None


def _player(shirt_bgr, grass=(60, 160, 70), rng=None):
    crop = np.full((40, 16, 3), grass, np.uint8)
    crop[6:20, 3:13] = shirt_bgr
    crop[20:34, 4:12] = (30, 30, 30)
    if rng is not None:
        crop = np.clip(crop + rng.normal(0, 6, crop.shape), 0, 255).astype(np.uint8)
    return crop


def test_color_teams_split_and_referee_is_far():
    rng = np.random.default_rng(1)
    red = [_player((40, 40, 190), rng=rng) for _ in range(20)]
    green = [_player((80, 110, 20), rng=rng) for _ in range(20)]
    clf = ColorTeamClassifier().fit(red + green)
    pr, pg = clf.predict(red), clf.predict(green)
    assert len(set(pr)) == 1 and len(set(pg)) == 1 and pr[0] != pg[0]
    referee = [_player((200, 120, 40))]  # blue shirt
    assert clf.distance(referee)[0] > clf.threshold
    assert (clf.distance(red) < clf.threshold).all()


def test_tracker_exposes_last_frame_to_reference():
    ref = _scene()
    tracker = CameraTracker(ref, np.eye(3), max_age=1)
    m = np.array([[1.0, 0.0, -30.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tracker.update(cv2.warpPerspective(ref, m, (640, 480)))
    h = tracker.frame_to_reference_last
    assert h is not None
    p = (h @ [100.0, 100.0, 1.0])
    assert np.allclose(p[:2] / p[2], [130, 100], atol=1.5)  # frame pixel -> reference pixel
    blank = np.zeros_like(ref)
    tracker.update(blank)
    assert tracker.frame_to_reference_last is not None
    tracker.update(blank)
    assert tracker.frame_to_reference_last is None


def test_tracker_with_several_references_for_a_panning_camera(tmp_path):
    # two views of a wide scene that do not overlap, each with its own calibration
    wide = _scene(seed=3, size=(480, 1400))
    left, right = wide[:, :640].copy(), wide[:, 760:].copy()
    to_pitch_left = np.diag([10.0, 10.0, 1.0])
    to_pitch_right = np.array([[10.0, 0, 7600.0], [0, 10.0, 0], [0, 0, 1.0]])  # starts 760 px further
    tracker = CameraTracker(left, to_pitch_left, extra_references=[(right, to_pitch_right)])
    m = np.array([[1.0, 0.0, -20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for view, x0 in ((right, 760), (left, 0)):
        vt = tracker.update(cv2.warpPerspective(view, m, (640, 480)))
        assert vt is not None
        got = vt.transform_points(np.array([[300.0, 200.0]], np.float32))[0]
        assert np.allclose(got, [(x0 + 320) * 10, 2000], atol=20)
    # saved and loaded back with every reference
    from sports.common.camera import save_calibration
    arq = str(tmp_path / "veo.json")
    save_calibration(arq, left, to_pitch_left, 105, 68, extra_references=[(right, to_pitch_right)])
    again = CameraTracker.from_file(arq)
    assert len(again.references) == 2
    assert again.update(cv2.warpPerspective(right, m, (640, 480))) is not None
