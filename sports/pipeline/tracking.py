"""
Per-frame analysis: detect -> track -> team -> project onto the pitch, and the
annotated frame with the tactical radar. Detection and calibration are passed
in, so the same code runs with the YOLO models or with test doubles.
"""
import collections
import subprocess
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import supervision as sv

from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.configs.soccer import SoccerPitchConfiguration
from sports.pipeline.config import PipelineConfig
from sports.pipeline.models import BALL_ID, GOALKEEPER_ID, PLAYER_ID, REFEREE_ID

ROLE_PLAYER, ROLE_GOALKEEPER, ROLE_REFEREE = "jogador", "goleiro", "arbitro"


@dataclass
class FrameResult:
    people: sv.Detections            # class_id: 0/1 = team, 2 = referee
    roles: List[str]
    ball: sv.Detections
    people_xy: Optional[np.ndarray]  # pitch cm, one row per person
    ball_xy: Optional[np.ndarray]    # pitch cm of the most confident ball


def resolve_goalkeepers_team_id(players: sv.Detections, goalkeepers: sv.Detections) -> np.ndarray:
    """From the tutorial: a goalkeeper belongs to the team whose players are closer on average."""
    if not len(goalkeepers):
        return np.array([], int)
    teams = set(players.class_id.tolist()) if len(players) else set()
    if len(teams) < 2:
        return np.full(len(goalkeepers), next(iter(teams)) if teams else 0, int)
    gk = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    pl = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    c0 = pl[players.class_id == 0].mean(axis=0)
    c1 = pl[players.class_id == 1].mean(axis=0)
    return np.array([0 if np.linalg.norm(g - c0) < np.linalg.norm(g - c1) else 1 for g in gk], int)


def on_pitch_mask(det: sv.Detections, vt, pitch: SoccerPitchConfiguration, cfg: PipelineConfig) -> np.ndarray:
    """True for detections whose feet are on the pitch (bench, crowd and staff are left out)."""
    if not cfg.ignorar_fora_do_campo or vt is None or not len(det):
        return np.ones(len(det), bool)
    xy = vt.transform_points(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)) / 100
    m, L, W = cfg.margem_m, pitch.length / 100, pitch.width / 100
    return (xy[:, 0] >= -m) & (xy[:, 0] <= L + m) & (xy[:, 1] >= -m) & (xy[:, 1] <= W + m)


class FrameAnalyzer:
    def __init__(self, cfg: PipelineConfig, detect, team_classifier,
                 pitch: SoccerPitchConfiguration, fps: float, id_offset: int = 0) -> None:
        """
        Args:
            detect: frame -> sv.Detections with BALL/GOALKEEPER/PLAYER/REFEREE ids.
            team_classifier: `ColorTeamClassifier` or `TeamClassifier`, already fitted.
            fps: Frame rate of the analysed frames (after `pular_quadros`).
            id_offset: Added to tracker ids, so ids from a resumed run never clash.
        """
        self.cfg, self.detect, self.teams, self.pitch = cfg, detect, team_classifier, pitch
        self.id_offset = id_offset
        # 3 s memory: a player hidden behind another comes back with the same id
        self.tracker = sv.ByteTrack(frame_rate=max(1, int(round(fps))),
                                    lost_track_buffer=int(3 * fps), minimum_consecutive_frames=3)
        self.votes = collections.defaultdict(collections.Counter)

    def on_pitch(self, det: sv.Detections, vt) -> np.ndarray:
        return on_pitch_mask(det, vt, self.pitch, self.cfg)

    def player_teams(self, frame, players: sv.Detections) -> np.ndarray:
        """Classifies only ids with few votes; the others keep their majority team."""
        if not len(players):
            return np.array([], int)
        new = [k for k, tid in enumerate(players.tracker_id)
               if sum(self.votes[tid].values()) < self.cfg.classificar_id_vezes]
        if new:
            pred = self.teams.predict([sv.crop_image(frame, players.xyxy[k]) for k in new])
            for k, t in zip(new, pred):
                self.votes[players.tracker_id[k]][int(t)] += 1
        return np.array([self.votes[tid].most_common(1)[0][0] for tid in players.tracker_id], int)

    def process(self, frame: np.ndarray, vt) -> FrameResult:
        detections = self.detect(frame)
        ball = detections[detections.class_id == BALL_ID]
        ball.xyxy = sv.pad_boxes(xyxy=ball.xyxy, px=10)
        people = detections[detections.class_id != BALL_ID]
        people = people.with_nms(threshold=0.5, class_agnostic=True)
        people = people[self.on_pitch(people, vt)]
        people = self.tracker.update_with_detections(detections=people)
        people.tracker_id = people.tracker_id + self.id_offset

        goalkeepers = people[people.class_id == GOALKEEPER_ID]
        players = people[people.class_id == PLAYER_ID]
        referees = people[people.class_id == REFEREE_ID]
        if len(referees) and (not self.cfg.tem_arbitro or self.cfg.times_por == "cor"):
            # a "referee" wearing a team shirt (or a session without referee) is a player
            if not self.cfg.tem_arbitro:
                flip = np.ones(len(referees), bool)
            else:
                flip = self.teams.distance([sv.crop_image(frame, b) for b in referees.xyxy]) \
                    < self.teams.threshold
            if flip.any():
                moved = referees[flip]
                moved.class_id = np.full(len(moved), PLAYER_ID)
                players = sv.Detections.merge([players, moved])
                referees = referees[~flip]
        players.class_id = self.player_teams(frame, players)
        goalkeepers.class_id = resolve_goalkeepers_team_id(players, goalkeepers)
        referees.class_id = np.full(len(referees), 2)
        roles = [ROLE_PLAYER] * len(players) + [ROLE_GOALKEEPER] * len(goalkeepers) \
            + [ROLE_REFEREE] * len(referees)
        people = sv.Detections.merge([players, goalkeepers, referees])
        people.class_id = np.asarray(people.class_id, int)

        people_xy = ball_xy = None
        if vt is not None:
            if len(people):
                people_xy = vt.transform_points(people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            if len(ball):
                xy = vt.transform_points(ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                ball_xy = xy[int(np.argmax(ball.confidence))] if ball.confidence is not None else xy[0]
        return FrameResult(people, roles, ball, people_xy, ball_xy)


def position_rows(r: FrameResult, frame_idx: int, t: float, pitch: SoccerPitchConfiguration,
                  margin_m: float) -> List[dict]:
    if r.people_xy is None:
        return []
    L, W = pitch.length / 100, pitch.width / 100
    rows = []
    for tid, team, role, (x, y) in zip(r.people.tracker_id, r.people.class_id, r.roles, r.people_xy / 100):
        if -margin_m <= x <= L + margin_m and -margin_m <= y <= W + margin_m:
            rows.append(dict(frame=frame_idx, t=round(t, 3), tracker_id=int(tid), role=role,
                             team=int(team) if team in (0, 1) else -1,
                             x_m=round(float(x), 2), y_m=round(float(y), 2)))
    return rows


def ball_row(r: FrameResult, frame_idx: int, t: float) -> Optional[dict]:
    """Ball position and the nearest outfield player/goalkeeper (for possession and shots)."""
    if r.ball_xy is None:
        return None
    bxy = r.ball_xy / 100
    owner = (None, None, None)
    if r.people_xy is not None:
        m = np.isin(r.people.class_id, [0, 1])
        if m.any():
            d = np.hypot(*(r.people_xy[m] / 100 - bxy).T)
            k = int(np.argmin(d))
            owner = (int(r.people.tracker_id[m][k]), int(r.people.class_id[m][k]), round(float(d[k]), 2))
    return dict(frame=frame_idx, t=round(t, 3), x_m=round(float(bxy[0]), 2), y_m=round(float(bxy[1]), 2),
                owner_id=owner[0], owner_team=owner[1], owner_dist_m=owner[2])


class Renderer:
    """Annotated frame with ellipses, ids, the ball and the radar in a corner."""

    def __init__(self, cfg: PipelineConfig, pitch: SoccerPitchConfiguration) -> None:
        self.cfg, self.pitch = cfg, pitch
        palette = sv.ColorPalette.from_hex(cfg.cores)
        self.ellipse = sv.EllipseAnnotator(color=palette, thickness=2)
        self.label = sv.LabelAnnotator(color=palette, text_color=sv.Color.from_hex("#000000"),
                                       text_position=sv.Position.BOTTOM_CENTER)
        self.triangle = sv.TriangleAnnotator(color=sv.Color.from_hex("#FFD700"), base=20, height=17)

    def radar(self, r: FrameResult) -> np.ndarray:
        pitch = self.pitch
        radar = draw_pitch(config=pitch, padding=50, scale=0.1)
        if r.ball_xy is not None:
            radar = draw_points_on_pitch(config=pitch, xy=np.array([r.ball_xy]), face_color=sv.Color.WHITE,
                                         edge_color=sv.Color.BLACK, radius=10, padding=50, scale=0.1,
                                         pitch=radar)
        if r.people_xy is not None:
            for k in (0, 1, 2):
                pts = r.people_xy[r.people.class_id == k]
                if len(pts):
                    radar = draw_points_on_pitch(config=pitch, xy=pts, face_color=sv.Color.from_hex(self.cfg.cores[k]),
                                                 edge_color=sv.Color.BLACK, radius=16, padding=50, scale=0.1,
                                                 pitch=radar)
        # the 3 lines of the 4 zones
        bottom = 50 + int(pitch.width * 0.1)
        for zx in (pitch.length // 4, pitch.length // 2, 3 * pitch.length // 4):
            px = int(50 + zx * 0.1)
            for y0 in range(50, bottom, 24):
                cv2.line(radar, (px, y0), (px, min(y0 + 14, bottom)), (79, 213, 255), 3)
        return radar

    def __call__(self, frame: np.ndarray, r: FrameResult) -> np.ndarray:
        out = frame.copy()
        if len(r.people):
            out = self.ellipse.annotate(scene=out, detections=r.people)
            out = self.label.annotate(scene=out, detections=r.people,
                                      labels=[f"#{t}" for t in r.people.tracker_id])
        if len(r.ball):
            out = self.triangle.annotate(scene=out, detections=r.ball)
        if r.people_xy is None and r.ball_xy is None:
            return out
        h, w = out.shape[:2]
        radar = sv.resize_image(self.radar(r), (int(w * self.cfg.radar_tamanho), h), keep_aspect_ratio=True)
        rh, rw = radar.shape[:2]
        rx = 10 if self.cfg.radar_canto == "esquerda" else w - rw - 10
        return sv.draw_image(out, radar, opacity=0.85, rect=sv.Rect(x=rx, y=10, width=rw, height=rh))


class H264Writer:
    """Writes frames with ffmpeg/libx264 (much sharper than OpenCV's mp4v)."""

    def __init__(self, path: str, width: int, height: int, fps: float, crf: int = 20) -> None:
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def write_frame(self, frame: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg falhou ao gravar o vídeo marcado")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
