"""
Player tracking that is not thrown off by a panning or zooming camera.

ByteTrack matches boxes from one frame to the next by overlap (IoU) and a
constant-velocity Kalman filter, in image pixels. When the camera beside a
training pitch pans or zooms, every player jumps across the image at once:
the predicted boxes stop overlapping the new ones and IDs are lost or swapped.

`CameraMotionTracker` moves each box into the pixels of the calibration's
reference image first (with the frame -> reference homography that
`CameraTracker` already computes), tracks there, and hands back the original
boxes. In the reference image a player who stands still stays still, whatever
the camera does.
"""
from typing import Optional

import cv2
import numpy as np
import numpy.typing as npt
import supervision as sv

ORIGINAL_XYXY = "xyxy_imagem"


def warp_boxes(
    xyxy: npt.NDArray[np.float32], h: npt.NDArray[np.float64]
) -> npt.NDArray[np.float32]:
    """
    Boxes (n, 4) x0, y0, x1, y1 through homography `h`: each box becomes the
    axis-aligned box around its four warped corners.
    """
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    if not len(xyxy):
        return xyxy.astype(np.float32)
    x0, y0, x1, y1 = xyxy.T
    corners = np.stack([np.c_[x0, y0], np.c_[x1, y0], np.c_[x1, y1], np.c_[x0, y1]], 1)
    warped = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), np.asarray(h, np.float64))
    warped = warped.reshape(-1, 4, 2)
    return np.c_[warped.min(1), warped.max(1)].astype(np.float32)


class CameraMotionTracker:
    """
    `sv.ByteTrack` run in reference-image pixels instead of frame pixels.

    Example:
        ```python
        cam = CameraTracker.from_file("calibracao.json")
        tracker = CameraMotionTracker(sv.ByteTrack(frame_rate=25))
        for frame in frames:
            cam.update(frame)
            detections = tracker.update_with_detections(
                detections, cam.frame_to_reference_last)
        ```
    """

    def __init__(self, tracker: sv.ByteTrack) -> None:
        self.tracker = tracker
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        self._h: Optional[np.ndarray] = None

    def update_with_detections(
        self,
        detections: sv.Detections,
        frame_to_reference: Optional[npt.NDArray[np.float64]] = None
    ) -> sv.Detections:
        """
        Args:
            detections: Boxes in this frame's pixels.
            frame_to_reference: 3x3 homography from this frame to the reference
                image. None reuses the last one given (the camera is assumed
                not to have moved); with none ever given, plain ByteTrack.

        Returns:
            The tracked detections with `tracker_id`, boxes in frame pixels.
        """
        if frame_to_reference is not None:
            self._h = np.asarray(frame_to_reference, dtype=np.float64)
        if self._h is None or not len(detections):
            return self.tracker.update_with_detections(detections)
        moved = detections.select(slice(None)) if hasattr(detections, "select") else detections[:]
        moved.data = dict(moved.data)
        moved.data[ORIGINAL_XYXY] = detections.xyxy.copy()
        moved.xyxy = warp_boxes(detections.xyxy, self._h)
        tracked = self.tracker.update_with_detections(moved)
        if len(tracked) and ORIGINAL_XYXY in tracked.data:
            tracked.xyxy = np.asarray(tracked.data[ORIGINAL_XYXY], dtype=np.float32)
            del tracked.data[ORIGINAL_XYXY]
        return tracked
