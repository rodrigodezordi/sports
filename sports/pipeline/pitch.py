"""
Where the image -> pitch calibration comes from, for each frame.

Two sources, with the same `update(frame)` / `compute(frame)` interface:
- `CameraTracker` (fixed camera calibrated once on a reference image);
- `KeypointSource` (the pitch keypoint model + `PitchCalibrator`).
Both are wrapped by `Oriented`, which flips the pitch if asked.
"""
import json
import os
import shutil
import urllib.request
from typing import Callable, Optional, Tuple

import numpy as np

from sports.common.calibration import PitchCalibrator
from sports.common.camera import CameraTracker
from sports.configs.soccer import SoccerPitchConfiguration


class Oriented:
    """Applies the left/right and top/bottom flips to every projected point."""

    def __init__(self, vt, config: SoccerPitchConfiguration, flip_x: bool, flip_y: bool) -> None:
        self.vt, self.config, self.flip_x, self.flip_y = vt, config, flip_x, flip_y

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if not len(pts):
            return pts
        xy = np.array(self.vt.transform_points(pts), dtype=np.float32).reshape(-1, 2)
        if self.flip_x:
            xy[:, 0] = self.config.length - xy[:, 0]
        if self.flip_y:
            xy[:, 1] = self.config.width - xy[:, 1]
        return xy


class KeypointSource:
    def __init__(self, keypoints: Callable, config: SoccerPitchConfiguration, max_age: int) -> None:
        self.keypoints = keypoints
        self.calibrator = PitchCalibrator(config, confidence_threshold=0.5, max_age=max_age)

    def update(self, frame):
        return self.calibrator.update(self.keypoints(frame))

    def compute(self, frame):
        return self.calibrator.compute(self.keypoints(frame))

    def reset(self) -> None:
        self.calibrator.reset()


class PitchSource:
    """Per-frame calibration, oriented, from either source."""

    def __init__(self, source, config: SoccerPitchConfiguration, flip_x=False, flip_y=False) -> None:
        self.source, self.config, self.flip_x, self.flip_y = source, config, flip_x, flip_y

    def _wrap(self, vt):
        return None if vt is None else Oriented(vt, self.config, self.flip_x, self.flip_y)

    def update(self, frame):
        return self._wrap(self.source.update(frame))

    def compute(self, frame):
        return self._wrap(self.source.compute(frame))

    def reset(self) -> None:
        self.source.reset()


def _fetch(src: str, folder: str) -> str:
    """Copies or downloads `src` into `folder` and returns the local path."""
    dst = os.path.join(folder, os.path.basename(src))
    if src.startswith(("http://", "https://")):
        urllib.request.urlretrieve(src, dst)
    elif os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst)
    return dst


def load_camera_calibration(
    src: str,
    cache_folder: str,
    length_m: Optional[float] = None,
    width_m: Optional[float] = None,
    max_age: int = 30
) -> Tuple[CameraTracker, SoccerPitchConfiguration, str]:
    """
    Loads a fixed-camera calibration (local path or URL). When the pitch
    measures differ from the file's, refits the camera with them from the
    `pontos_<name>.json` file next to it.

    Returns:
        (camera tracker, pitch configuration, message for the user)
    """
    os.makedirs(cache_folder, exist_ok=True)
    base = src.rsplit("/", 1)[0] if "://" in src else os.path.dirname(os.path.abspath(src))
    join = (lambda n: base + "/" + n) if "://" in src else (lambda n: os.path.join(base, n))
    path = _fetch(src, cache_folder)
    with open(path, encoding="utf-8") as fh:
        cal = json.load(fh)
    image = _fetch(join(cal["imagem"]), cache_folder)
    msg = f"calibração da câmera: campo de {cal['comprimento_m']:.0f} x {cal['largura_m']:.0f} m"
    if length_m and width_m and (abs(cal["comprimento_m"] - length_m) > 0.05
                                 or abs(cal["largura_m"] - width_m) > 0.05):
        from sports.common.camera_fit import calibrate_from_points
        points = _fetch(join("pontos_" + os.path.basename(src)), cache_folder)
        fit = calibrate_from_points(points, image, path, length_m, width_m)
        msg = (f"câmera recalibrada para {fit.length_m:.0f} x {fit.width_m:.0f} m "
               f"(erro médio {fit.rms_px:.1f} px)")
    tracker = CameraTracker.from_file(path, max_age=max_age)
    config = SoccerPitchConfiguration(length=int(round(tracker.pitch_length_m * 100)),
                                      width=int(round(tracker.pitch_width_m * 100)))
    return tracker, config, msg
