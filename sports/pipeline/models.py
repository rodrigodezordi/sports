"""
YOLOv8 models from roboflow/sports (players/ball/referees and pitch keypoints),
run with PyTorch through ultralytics. Imported lazily so the analysis part of
the pipeline works without torch.
"""
import logging
import os
import subprocess
from typing import Dict, Optional

import supervision as sv

BALL_ID, GOALKEEPER_ID, PLAYER_ID, REFEREE_ID = 0, 1, 2, 3

# the same Google Drive files as examples/soccer/setup.sh
WEIGHTS: Dict[str, str] = {
    "football-player-detection.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-pitch-detection.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
}


def download_weights(folder: str) -> Dict[str, str]:
    """Downloads the weights once into `folder` and returns their paths."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for name, gid in WEIGHTS.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            subprocess.run(["gdown", "-q", "-O", path, f"https://drive.google.com/uc?id={gid}"],
                           check=True)
        paths[name] = path
    return paths


def default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class YoloDetector:
    """
    `detect(frame)` -> sv.Detections with class ids BALL/GOALKEEPER/PLAYER/REFEREE;
    `keypoints(frame)` -> sv.KeyPoints with the 32 pitch points.
    """

    def __init__(self, weights_folder: str, confidence: float = 0.3, image_size: int = 1280,
                 device: Optional[str] = None, load_pitch: bool = True) -> None:
        from ultralytics import YOLO
        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        paths = download_weights(weights_folder)
        self.device = device or default_device()
        self.half = self.device == "cuda"
        self.confidence = confidence
        self.image_size = image_size
        self.players = YOLO(paths["football-player-detection.pt"])
        self.pitch = YOLO(paths["football-pitch-detection.pt"]) if load_pitch else None

    def detect(self, frame) -> sv.Detections:
        r = self.players(frame, imgsz=self.image_size, conf=self.confidence,
                         device=self.device, half=self.half, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    def keypoints(self, frame) -> sv.KeyPoints:
        r = self.pitch(frame, device=self.device, half=self.half, verbose=False)[0]
        return sv.KeyPoints.from_ultralytics(r)
