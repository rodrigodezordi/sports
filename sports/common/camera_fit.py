"""
Fits a fixed camera to pitch lines marked by hand on a reference image.

The points file has, in reference-image pixels, a few points on each visible
line (they do not need to be corners):

    linha_lateral_perto   the touchline closest to the camera
    linha_do_meio         the halfway line
    circulo_central       points on the centre circle
    area_frente_direita   front line of the right penalty box (optional)
    meia_lua_direita      points on the right penalty arc (optional)
    ignorar_px            rectangles [x0, y0, x1, y1] with fixed on-screen text

The fit uses a pinhole camera (focal length, rotation, position) and also
estimates the pitch width (from the centre circle) and length (from the penalty
box), unless the real measures are given.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

CIRCLE_R = 9.15


@dataclass
class CameraFit:
    homography: np.ndarray   # reference pixels -> pitch cm (SoccerPitchConfiguration axes)
    length_m: float
    width_m: float
    rms_px: float
    max_px: float


def fit_camera(
    points: Dict,
    image_size: Tuple[int, int],
    length_m: Optional[float] = None,
    width_m: Optional[float] = None
) -> CameraFit:
    """
    Args:
        points: Parsed points file (see module docstring).
        image_size: (height, width) of the reference image.
        length_m, width_m: Real pitch measures. None = estimate from the lines.
    """
    import cv2
    from scipy.optimize import least_squares

    h_img, w_img = image_size
    get = lambda k: np.array(points.get(k, []), float).reshape(-1, 2)  # noqa: E731
    near, half, circ = get("linha_lateral_perto"), get("linha_do_meio"), get("circulo_central")
    front, darc = get("area_frente_direita"), get("meia_lua_direita")

    # world: origin on the near touchline, on the halfway line; X to the LEFT of
    # the image, Y into the pitch (far touchline at Y = width)
    def camera(p):
        f, rx, ry, rz, tx, ty, tz = p[:7]
        k = np.array([[f, 0, w_img / 2], [0, f, h_img / 2], [0, 0, 1]])
        r, _ = cv2.Rodrigues(np.array([rx, ry, rz]))
        return k, r, np.array([tx, ty, tz])

    def proj(p, xy):
        k, r, t = camera(p)
        cam = (r @ np.c_[xy, np.zeros(len(xy))].T).T + t
        uv = (k @ cam.T).T
        return uv[:, :2] / uv[:, 2:3]

    def gap(meas, curve):
        if not len(meas):
            return np.zeros(0)
        return np.linalg.norm(meas[:, None] - curve[None], axis=2).min(1)

    def dims(q):
        return (length_m if length_m else q[8]), (width_m if width_m else q[7])

    def residuals(q):
        length, width = dims(q)
        s = np.linspace(-60, 60, 400)
        ang = np.linspace(0, 2 * np.pi, 720)
        out = [gap(near, proj(q, np.c_[s, np.zeros_like(s)])),
               gap(half, proj(q, np.c_[np.zeros(200), np.linspace(0, width, 200)])),
               gap(circ, proj(q, np.c_[CIRCLE_R * np.cos(ang), width / 2 + CIRCLE_R * np.sin(ang)]))]
        xf = -(length / 2 - 16.5)
        out.append(gap(front, proj(q, np.c_[np.full(200, xf),
                                            np.linspace(width / 2 - 20.16, width / 2 + 20.16, 200)])))
        arc = np.c_[-(length / 2 - 11) + CIRCLE_R * np.cos(ang), width / 2 + CIRCLE_R * np.sin(ang)]
        out.append(gap(darc, proj(q, arc[arc[:, 0] > xf])))
        return np.concatenate(out)

    def look_at(cam_x, f0, w0):
        c = np.array([cam_x, -20.0, -8.0])
        z = np.array([0.0, 35.0, 0.0]) - c
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, -1.0])
        x /= np.linalg.norm(x)
        r = np.vstack([x, np.cross(z, x), z])
        rv, _ = cv2.Rodrigues(r)
        return np.r_[f0, rv.ravel(), -r @ c, w0]

    def solve(fun, starts):
        best = None
        for q0 in starts:
            try:
                sol = least_squares(fun, q0, method="lm", max_nfev=3000)
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        if best is None:
            raise ValueError("camera fit failed: mark more points on the lines")
        return best

    # 1st: near touchline, halfway line and circle only (camera pose and width)
    n_basic = len(near) + len(half) + len(circ)
    basic = lambda q8: residuals(np.r_[q8, 105.0])[:n_basic]  # noqa: E731
    stage1 = solve(basic, [look_at(cx, f0, 68.0) for cx in (0, 10, 20, 30) for f0 in (600, 900, 1300)])
    # 2nd: everything, including the penalty box (length)
    best = solve(residuals, [np.r_[stage1.x, l0] for l0 in (95.0, 100.0, 105.0, 110.0)])
    q = best.x
    length, width = dims(q)
    err = residuals(q)

    k, r, t = camera(q)
    img_to_world = np.linalg.inv(k @ np.c_[r[:, 0], r[:, 1], t])
    # to SoccerPitchConfiguration coordinates (cm): x from 0 (goal on the left of
    # the image) to the length, y from 0 (far touchline, top of the radar) to the width
    to_cfg = np.array([[-100, 0, length * 50], [0, -100, width * 100], [0, 0, 1.0]])
    h = to_cfg @ img_to_world
    return CameraFit(h / h[2, 2], float(length), float(width),
                     float(np.sqrt(np.mean(err ** 2))), float(err.max()))


def calibrate_from_points(
    points_path: str,
    image_path: str,
    out_path: str,
    length_m: Optional[float] = None,
    width_m: Optional[float] = None
) -> CameraFit:
    """Fits the camera and writes the calibration JSON read by `CameraTracker`."""
    import json

    import cv2

    from sports.common.camera import save_calibration

    with open(points_path, encoding="utf-8") as fh:
        pts = json.load(fh)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    fit = fit_camera(pts, img.shape[:2], length_m, width_m)
    save_calibration(out_path, img, fit.homography, fit.length_m, fit.width_m,
                     ignore=pts.get("ignorar_px", []), description=pts.get("descricao", ""))
    return fit
