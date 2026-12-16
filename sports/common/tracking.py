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

Without a calibration of that camera (another venue, a Veo or hand-held
camera), `FrameMotionEstimator` measures the camera movement itself, from the
background between consecutive frames (sparse optical flow, as BoT-SORT does),
and chains it into a frame -> first-frame transform.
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


class FrameMotionEstimator:
    """
    Camera movement between consecutive frames, measured on the background.

    Corners are tracked from the previous frame with Lucas-Kanade optical flow,
    away from the detected people (they move on their own), and a similarity
    transform (shift, zoom, small rotation) is fitted with RANSAC. The steps are
    chained, so `update` returns the transform from the current frame to the
    first one: a still player keeps the same coordinates while the camera pans.
    A similarity, not a full homography, so a long pan cannot blow up the
    perspective; drift over minutes does not matter, because the tracker only
    compares neighbouring frames.
    """

    def __init__(self, width: int = 960, max_corners: int = 600,
                 min_points: int = 15, box_margin: float = 0.15) -> None:
        self.width = width
        self.max_corners = max_corners
        self.min_points = min_points
        self.box_margin = box_margin
        self.reset()

    def reset(self) -> None:
        self._prev = None
        self._to_first = np.eye(3)
        self.ok = True                  # False when the last step could not be measured

    def _mask(self, shape, xyxy, scale) -> np.ndarray:
        mask = np.full(shape, 255, np.uint8)
        for x0, y0, x1, y1 in np.asarray(xyxy, float).reshape(-1, 4) * scale:
            mx, my = (x1 - x0) * self.box_margin, (y1 - y0) * self.box_margin
            mask[max(0, int(y0 - my)):max(0, int(y1 + my)), max(0, int(x0 - mx)):max(0, int(x1 + mx))] = 0
        return mask

    def update(self, frame: np.ndarray,
               xyxy: Optional[npt.NDArray[np.float32]] = None) -> np.ndarray:
        """
        Args:
            frame: BGR frame.
            xyxy: Boxes of the people in this frame (left out of the measure).

        Returns:
            3x3 transform from this frame's pixels to the first frame's pixels.
        """
        scale = self.width / frame.shape[1]
        small = cv2.resize(frame, (self.width, int(round(frame.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mask = self._mask(gray.shape, xyxy if xyxy is not None else [], scale)
        if self._prev is not None:
            prev_gray, prev_mask = self._prev
            step = self._step(prev_gray, prev_mask, gray)   # current -> previous, small pixels
            self.ok = step is not None
            if step is not None:
                s = np.diag([scale, scale, 1.0])
                self._to_first = self._to_first @ np.linalg.inv(s) @ step @ s
        self._prev = (gray, mask)
        return self._to_first.copy()

    def _step(self, prev: np.ndarray, prev_mask: np.ndarray,
              cur: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(prev, self.max_corners, 0.01, 8, mask=prev_mask)
        if pts is None or len(pts) < self.min_points:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(31, 31), maxLevel=5)
        ok = status.reshape(-1) == 1
        if ok.sum() < self.min_points:
            return None
        m, inliers = cv2.estimateAffinePartial2D(nxt[ok], pts[ok], method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0)
        if m is None or inliers is None or inliers.sum() < self.min_points:
            return None
        return np.vstack([m, [0.0, 0.0, 1.0]])


class CameraMotionTracker:
    """
    `sv.ByteTrack` run in reference-image pixels instead of frame pixels.

    Example:
        ```python
        # any camera: the movement is measured from the video itself
        tracker = CameraMotionTracker(sv.ByteTrack(frame_rate=25), FrameMotionEstimator())
        for frame in frames:
            detections = tracker.update_with_detections(detections, frame=frame)

        # calibrated fixed camera: reuse its homography to the reference image
        tracker = CameraMotionTracker(sv.ByteTrack(frame_rate=25))
        detections = tracker.update_with_detections(detections, cam.frame_to_reference_last)
        ```
    """

    def __init__(self, tracker: sv.ByteTrack,
                 motion: Optional[FrameMotionEstimator] = None) -> None:
        self.tracker = tracker
        self.motion = motion
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        if self.motion is not None:
            self.motion.reset()
        self._h: Optional[np.ndarray] = None

    def update_with_detections(
        self,
        detections: sv.Detections,
        frame_to_reference: Optional[npt.NDArray[np.float64]] = None,
        frame: Optional[np.ndarray] = None
    ) -> sv.Detections:
        """
        Args:
            detections: Boxes in this frame's pixels.
            frame_to_reference: 3x3 homography from this frame to the reference
                image. None reuses the last one given (the camera is assumed
                not to have moved); with none ever given, plain ByteTrack.
            frame: The BGR frame. With a `FrameMotionEstimator`, the camera
                movement is measured on it and `frame_to_reference` is ignored.

        Returns:
            The tracked detections with `tracker_id`, boxes in frame pixels.
        """
        if self.motion is not None and frame is not None:
            frame_to_reference = self.motion.update(frame, detections.xyxy)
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
