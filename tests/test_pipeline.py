import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import supervision as sv

from sports.common.camera import HomographyTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from sports.pipeline import Pipeline, PipelineConfig, build_report
from sports.pipeline import analytics, export
from sports.pipeline.__main__ import main as cli
from sports.pipeline.models import BALL_ID, PLAYER_ID, REFEREE_ID

HERE = os.path.dirname(__file__)
CAL = os.path.join(HERE, "..", "examples", "soccer", "calibracao")


# ------------------------------------------------------------------ analytics
def _positions(hz=10, secs=10):
    rows = []
    for k in range(int(hz * secs)):
        t = k / hz
        rows.append(dict(frame=k * 3, t=t, tracker_id=1, role="jogador", team=0, x_m=10 + 5 * t, y_m=20))
        # id 2 stands still; one "blink" of the classifier puts it in team 0
        rows.append(dict(frame=k * 3, t=t, tracker_id=2, role="jogador", team=0 if k == 5 else 1,
                         x_m=60, y_m=40))
        rows.append(dict(frame=k * 3, t=t, tracker_id=9, role="arbitro", team=-1, x_m=50, y_m=30))
    rows.append(dict(frame=0, t=0, tracker_id=3, role="jogador", team=1, x_m=5, y_m=5))  # 1 frame: noise
    return pd.DataFrame(rows)


def test_clean_positions_votes_team_and_drops_noise():
    people = analytics.clean_positions(_positions(), 105, 68)
    assert set(people.tracker_id) == {1, 2}            # referee and 1-frame id left out
    assert (people[people.tracker_id == 2].team == 1).all()


def test_player_stats_distance_and_speed():
    stats = analytics.player_stats(analytics.clean_positions(_positions(), 105, 68)).set_index("tracker_id")
    assert stats.loc[1, "distancia_m"] == pytest.approx(49.5, abs=1.5)   # 5 m/s for 9.9 s
    assert stats.loc[1, "vel_media_kmh"] == pytest.approx(18, abs=0.5)
    assert stats.loc[2, "distancia_m"] == pytest.approx(0, abs=0.1)
    assert stats.loc[1, "sprints"] == 0


def test_speed_jumps_are_ignored():
    p = _positions()
    p.loc[(p.tracker_id == 1) & (p.t >= 5), "x_m"] += 30      # id swap: 30 m jump
    stats = analytics.player_stats(analytics.clean_positions(p, 105, 68)).set_index("tracker_id")
    assert stats.loc[1, "distancia_m"] < 52
    assert stats.loc[1, "vel_max_kmh"] < 40


def test_possession_uses_majority_team():
    ball = pd.DataFrame([dict(frame=f, t=f / 30, x_m=0, y_m=0, owner_id=2 if f < 30 else 1,
                              owner_team=0, owner_dist_m=1.0) for f in range(40)])
    assert analytics.possession(ball, {1: 0, 2: 1}) == [25, 75]


def test_app_frames_sampling_and_format():
    p = _positions()
    ball = pd.DataFrame([dict(frame=0, t=0, x_m=1.23, y_m=4.56)])
    frames = export.app_frames(p, ball, {1: 0, 2: 1}, 5, 105, 68)
    assert len(frames) == 50                          # 10 s at 5 per s
    assert frames[0]["b"] == [1.2, 4.6] and frames[1]["b"] is None
    ids = {r[0]: r for r in frames[0]["p"]}
    assert ids[9][1] == 3 and ids[2][1] == 1 and ids[1][4] == 0


# ------------------------------------------------------------ camera fitting
def test_camera_fit_matches_saved_calibration():
    from sports.common.camera_fit import fit_camera
    pts = json.load(open(os.path.join(CAL, "pontos_campo_treino.json"), encoding="utf-8"))
    saved = json.load(open(os.path.join(CAL, "campo_treino.json"), encoding="utf-8"))
    img = cv2.imread(os.path.join(CAL, saved["imagem"]))
    fit = fit_camera(pts, img.shape[:2], saved["comprimento_m"], saved["largura_m"])
    probe = np.array([[300, 600], [640, 450], [1000, 400]], np.float32)
    a = HomographyTransformer(fit.homography).transform_points(probe)
    b = HomographyTransformer(np.array(saved["homografia_px_para_cm"])).transform_points(probe)
    assert np.abs(a - b).max() < 50                   # within 50 cm


# ----------------------------------------------------------- end to end (fake)
FPS, W_PX, H_PX, SCALE = 25, 640, 360, 10.0       # 1 px = 10 cm -> pitch 64 x 36 m


def _players(f):
    """Two red and two white players moving, a referee in yellow and the ball."""
    t = f / FPS
    red = [(100 + 20 * t, 100), (150, 250 - 10 * t)]
    white = [(450 - 15 * t, 120), (500, 260)]
    return red, white, (320, 180), (105 + 20 * t, 95)


def _draw(f):
    img = np.full((H_PX, W_PX, 3), (60, 160, 70), np.uint8)
    red, white, ref, ball = _players(f)
    for (x, y), c in [(p, (40, 40, 220)) for p in red] + [(p, (240, 240, 240)) for p in white] + [(ref, (0, 220, 255))]:
        cv2.rectangle(img, (int(x - 6), int(y - 30)), (int(x + 6), int(y)), c, -1)
    cv2.circle(img, (int(ball[0]), int(ball[1])), 3, (255, 255, 255), -1)
    return img


class FakeDetector:
    def detect(self, frame):
        # the frame index is encoded in the top-left pixel by the test video
        f = int(round(frame[4:36, 4:36].mean() / 2))
        red, white, ref, ball = _players(f)
        boxes, cls = [], []
        for x, y in red + white:
            boxes.append([x - 6, y - 30, x + 6, y]); cls.append(PLAYER_ID)
        boxes.append([ref[0] - 6, ref[1] - 30, ref[0] + 6, ref[1]]); cls.append(REFEREE_ID)
        boxes.append([ball[0] - 3, ball[1] - 3, ball[0] + 3, ball[1] + 3]); cls.append(BALL_ID)
        return sv.Detections(xyxy=np.array(boxes, np.float32), class_id=np.array(cls),
                             confidence=np.full(len(cls), 0.9, np.float32))


class FixedCamera:
    def __init__(self):
        self.vt = HomographyTransformer(np.diag([SCALE, SCALE, 1.0]))

    def update(self, frame):
        return self.vt

    compute = update

    def reset(self):
        pass


@pytest.fixture()
def video(tmp_path):
    path = str(tmp_path / "treino.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_PX, H_PX))
    for f in range(4 * FPS):
        img = _draw(f)
        img[:40, :40] = 2 * f   # frame index, for the fake detector
        out.write(img)
    out.release()
    return path


def _pipeline(video, out, **kw):
    cfg = PipelineConfig(nome_jogo="Teste", bloco_seg=2, recortes_chutes=False, **kw)
    return Pipeline(video, out, cfg, detector=FakeDetector(), pitch_source=FixedCamera(),
                    pitch_config=SoccerPitchConfiguration(length=6400, width=3600,
                                                          penalty_box_width=2000, penalty_box_length=1000,
                                                          goal_box_width=900, goal_box_length=300,
                                                          centre_circle_radius=400, penalty_spot_distance=600),
                    log=lambda m: None)


def test_end_to_end_with_fake_models(video, tmp_path):
    out = str(tmp_path / "resultado")
    res = _pipeline(video, out).run()
    for key in ("soccer_scouting", "metricas_jogadores.csv", "heatmap_times.png", "posicao_media.png",
                "video_marcado"):
        assert os.path.exists(res.files[key]), key
    a = res.analysis
    assert len(a.stats) == 4
    teams = a.people.groupby("tracker_id").team.first()
    xs = a.people.groupby("tracker_id").x_m.first()
    assert teams[xs < 32].nunique() == 1 and teams[xs > 32].nunique() == 1
    assert teams[xs < 32].iat[0] != teams[xs > 32].iat[0]
    # the "referee" in yellow stays a referee; possession goes to the red player near the ball
    pos = pd.read_csv(res.files["posicoes.csv"])
    assert (pos.role == "arbitro").any()
    red_team = int(teams[xs < 32].iat[0])
    assert a.possession[red_team] == 100
    data = json.load(open(res.files["soccer_scouting"], encoding="utf-8"))
    assert data["tipo"] == "football-ai" and len(data["frames"]) == 20   # 4 s at 5 per s
    speed = a.stats.set_index("tracker_id").vel_media_kmh
    assert speed.max() == pytest.approx(7.2, abs=1.0)                    # 20 px/s = 2 m/s


def test_resume_skips_finished_blocks(video, tmp_path):
    out = str(tmp_path / "resultado")
    _pipeline(video, out, gerar_video=False).track()
    done = sorted(f for f in os.listdir(os.path.join(out, "blocos")) if f.endswith(".json"))
    assert done == ["bloco_000.json", "bloco_001.json"]
    first = os.path.getmtime(os.path.join(out, "blocos", "bloco_000.json"))
    os.remove(os.path.join(out, "blocos", "bloco_001.json"))       # as if the connection dropped
    p = _pipeline(video, out, gerar_video=False)
    p.track()
    assert os.path.getmtime(os.path.join(out, "blocos", "bloco_000.json")) == first
    b1 = pd.read_csv(os.path.join(out, "blocos", "bloco_001_posicoes.csv.gz"))
    assert b1.tracker_id.min() >= 100000                            # new ids after resuming
    res = build_report(out, log=lambda m: None)
    assert len(res.analysis.stats) >= 4


def test_cli_report_and_settings(video, tmp_path, capsys):
    out = str(tmp_path / "resultado")
    _pipeline(video, out, gerar_video=False).track()
    assert cli(["relatorio", out]) == 0
    assert "soccer_scouting" in capsys.readouterr().out
    assert cli(["ajustes"]) == 0
    assert json.loads(capsys.readouterr().out)["calibracao"] == "camera_fixa"
    with pytest.raises(ValueError):
        PipelineConfig.from_dict({"nao_existe": 1})
