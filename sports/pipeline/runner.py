"""
O pipeline de ponta a ponta:

    vídeo -> times -> rastreamento em blocos (retomável) -> métricas -> arquivos

    from sports.pipeline import PipelineConfig, run_pipeline
    resultado = run_pipeline("jogo.mp4", "resultados/meu-jogo", PipelineConfig(nome_jogo="Meu jogo"))

Cada bloco de `bloco_seg` segundos fica salvo em <saida>/blocos assim que
termina. Rodando de novo com a mesma pasta, os blocos prontos são pulados.
"""
import glob
import json
import os
import pickle
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import supervision as sv

from sports.configs.soccer import SoccerPitchConfiguration
from sports.pipeline import analytics, export, plots
from sports.pipeline.config import PipelineConfig
from sports.pipeline.models import PLAYER_ID
from sports.pipeline.pitch import KeypointSource, PitchSource, load_camera_calibration
from sports.pipeline.tracking import (FrameAnalyzer, H264Writer, Renderer, ball_row,
                                      on_pitch_mask, position_rows)

META = "pipeline.json"
POS_COLS = ["frame", "t", "tracker_id", "role", "team", "x_m", "y_m"]
BALL_COLS = ["frame", "t", "x_m", "y_m", "owner_id", "owner_team", "owner_dist_m"]


def _tqdm(it, **kw):
    try:
        from tqdm.auto import tqdm
        return tqdm(it, **kw)
    except ImportError:
        return it


@dataclass
class PipelineResult:
    folder: str
    analysis: analytics.Analysis
    files: Dict[str, str] = field(default_factory=dict)


class Pipeline:
    """
    Args:
        video: Caminho do vídeo.
        out_dir: Pasta de resultados (e dos blocos, para retomar).
        detector: Objeto com `detect(frame)` e, para `calibracao="modelo"`,
            `keypoints(frame)`. Padrão: `YoloDetector` (baixa os pesos).
        pitch_source / pitch_config: Calibração por quadro e geometria do
            campo. Padrão: conforme `cfg.calibracao`.
        team_classifier: Classificador já treinado (senão é treinado aqui).
        weights_folder: Onde guardar os pesos YOLO (padrão: <out_dir>/../modelos).
    """

    def __init__(self, video: str, out_dir: str, cfg: Optional[PipelineConfig] = None,
                 detector=None, pitch_source=None, pitch_config: Optional[SoccerPitchConfiguration] = None,
                 team_classifier=None, weights_folder: Optional[str] = None,
                 log: Callable[[str], None] = print) -> None:
        self.cfg = cfg or PipelineConfig()
        self.cfg.validate()
        if not os.path.exists(video):
            raise FileNotFoundError(f"não achei o vídeo em {video}")
        self.video, self.out = video, out_dir
        self.blocks_dir = os.path.join(out_dir, "blocos")
        os.makedirs(self.blocks_dir, exist_ok=True)
        self.log = log
        self.weights_folder = weights_folder or os.path.join(os.path.dirname(os.path.abspath(out_dir)), "modelos")
        self.info = sv.VideoInfo.from_video_path(video)
        self.fps = float(self.info.fps)
        self.f0 = int(self.cfg.inicio_seg * self.fps)
        self.f1 = min(int(self.cfg.fim_seg * self.fps), self.info.total_frames) if self.cfg.fim_seg \
            else self.info.total_frames
        self.fps_an = self.fps / self.cfg.pular_quadros
        self._detector = detector
        self.team_classifier = team_classifier
        self.pitch_config = pitch_config
        self.pitch_source = pitch_source
        if pitch_source is None:
            self._build_pitch_source()
        elif self.pitch_config is None:
            raise ValueError("passe pitch_config junto com pitch_source")

    # ----------------------------------------------------------------- setup
    @property
    def detector(self):
        if self._detector is None:
            from sports.pipeline.models import YoloDetector
            self._detector = YoloDetector(self.weights_folder, self.cfg.confianca, self.cfg.tamanho_imagem,
                                          load_pitch=self.cfg.calibracao == "modelo")
            self.log(f"modelos rodando em: {self._detector.device.upper()}")
        return self._detector

    def _build_pitch_source(self) -> None:
        cfg = self.cfg
        if cfg.calibracao == "camera_fixa":
            tracker, self.pitch_config, msg = load_camera_calibration(
                cfg.arq_calibracao, os.path.join(self.out, "calibracao"), cfg.comprimento_m, cfg.largura_m)
            self.log(msg)
            source = tracker
        else:
            self.pitch_config = SoccerPitchConfiguration()
            source = KeypointSource(lambda f: self.detector.keypoints(f), self.pitch_config,
                                    max_age=max(1, round(self.fps_an / cfg.calibrar_a_cada)))
        self.pitch_source = PitchSource(source, self.pitch_config, cfg.inverter_lados, cfg.inverter_cima_baixo)

    @property
    def length_m(self) -> float:
        return self.pitch_config.length / 100

    @property
    def width_m(self) -> float:
        return self.pitch_config.width / 100

    # ----------------------------------------------------------------- teams
    def fit_teams(self):
        """Aprende os uniformes uma vez e guarda em times_<método>.pkl (a retomada usa os mesmos)."""
        if self.team_classifier is not None:
            return self.team_classifier
        cfg = self.cfg
        if cfg.times_por == "cor":
            from sports.common.team_color import ColorTeamClassifier
            clf = ColorTeamClassifier()
        else:
            from sports.common.team import TeamClassifier
            from sports.pipeline.models import default_device
            clf = TeamClassifier(device=default_device(), verbose=False)
        path = os.path.join(self.out, f"times_{cfg.times_por}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                clf.reducer, clf.cluster_model, clf.threshold = pickle.load(fh)
            self.log(f"uniformes carregados de {path}")
        else:
            crops = []
            frames = sv.get_video_frames_generator(self.video, start=self.f0, end=self.f1, stride=30)
            for frame in _tqdm(frames, desc="aprendendo os uniformes"):
                d = self.detector.detect(frame)
                d = d[d.class_id == PLAYER_ID]
                d = d[on_pitch_mask(d, self.pitch_source.compute(frame), self.pitch_config, cfg)]
                crops += [sv.crop_image(frame, xyxy) for xyxy in d.xyxy]
            if len(crops) < 2:
                raise RuntimeError("nenhum jogador encontrado para aprender os uniformes; confira o vídeo e a calibração")
            clf.fit(crops)
            with open(path, "wb") as fh:
                pickle.dump((getattr(clf, "reducer", None), clf.cluster_model, getattr(clf, "threshold", None)), fh)
            self.log(f"recortes usados: {len(crops)} · por time: {np.bincount(clf.predict(crops), minlength=2).tolist()}")
        self.team_classifier = clf
        return clf

    # -------------------------------------------------------------- tracking
    def blocks(self) -> List[tuple]:
        size = max(1, int(self.cfg.bloco_seg * self.fps))
        return [(b0, min(b0 + size, self.f1)) for b0 in range(self.f0, self.f1, size)]

    def _block_paths(self, n: int) -> Dict[str, str]:
        base = os.path.join(self.blocks_dir, f"bloco_{n:03d}")
        return {"done": base + ".json", "pos": base + "_posicoes.csv.gz",
                "ball": base + "_bola.csv.gz", "video": base + ".mp4"}

    def _analyze_block(self, analyzer: FrameAnalyzer, renderer: Optional[Renderer], b0: int, b1: int, paths):
        cfg, stride = self.cfg, self.cfg.pular_quadros
        rec_step = max(1, int(round(self.fps_an / cfg.posicoes_por_seg)))
        pos_rows, ball_rows = [], []
        sink = H264Writer(paths["video"], self.info.width, self.info.height, self.fps_an,
                          cfg.qualidade_video) if renderer else None
        vt = None
        try:
            gen = sv.get_video_frames_generator(self.video, start=b0, end=b1, stride=stride)
            total = (b1 - b0 + stride - 1) // stride
            for j, frame in enumerate(_tqdm(gen, total=total, leave=False,
                                            desc=f"{b0 / self.fps:.0f}-{b1 / self.fps:.0f}s")):
                f_idx, t = b0 + j * stride, (b0 + j * stride) / self.fps
                if j % cfg.calibrar_a_cada == 0:
                    vt = self.pitch_source.update(frame)
                r = analyzer.process(frame, vt)
                if sink:
                    sink.write_frame(renderer(frame, r))
                b = ball_row(r, f_idx, t)
                if b:
                    ball_rows.append(b)
                if j % rec_step == 0:
                    pos_rows += position_rows(r, f_idx, t, self.pitch_config, cfg.margem_m)
        finally:
            if sink:
                sink.close()
        pd.DataFrame(pos_rows, columns=POS_COLS).to_csv(paths["pos"], index=False)
        pd.DataFrame(ball_rows, columns=BALL_COLS).to_csv(paths["ball"], index=False)
        tmp = paths["done"] + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"inicio": b0, "fim": b1, "posicoes": len(pos_rows), "bola": len(ball_rows)}, fh)
        os.replace(tmp, paths["done"])   # only counts as done once everything is written

    def track(self) -> None:
        self.fit_teams()
        self._write_meta()
        renderer = Renderer(self.cfg, self.pitch_config) if self.cfg.gerar_video else None
        analyzer = None
        blocks = self.blocks()
        for n, (b0, b1) in enumerate(_tqdm(blocks, desc="blocos")):
            paths = self._block_paths(n)
            if os.path.exists(paths["done"]):
                continue
            if analyzer is None:   # ids from a new session never clash with earlier blocks
                analyzer = FrameAnalyzer(self.cfg, self.detector.detect, self.team_classifier,
                                         self.pitch_config, self.fps_an, id_offset=n * 100000)
            self._analyze_block(analyzer, renderer, b0, b1, paths)
        if self.cfg.gerar_video:
            parts = [self._block_paths(n)["video"] for n in range(len(blocks))]
            if all(os.path.exists(p) for p in parts):
                _concat(parts, os.path.join(self.out, "jogo_marcado.mp4"), self.blocks_dir)

    def _write_meta(self) -> None:
        with open(os.path.join(self.out, META), "w", encoding="utf-8") as fh:
            json.dump({"video": os.path.abspath(self.video), "fps": self.fps,
                       "comprimento_m": self.length_m, "largura_m": self.width_m,
                       "ajustes": self.cfg.to_dict()}, fh, indent=1, ensure_ascii=False)

    # ---------------------------------------------------------------- report
    def report(self) -> PipelineResult:
        return build_report(self.out, self.cfg, video=self.video)

    def run(self) -> PipelineResult:
        self.track()
        return self.report()


def _concat(parts: List[str], out: str, workdir: str) -> None:
    lista = os.path.join(workdir, "lista.txt")
    with open(lista, "w") as fh:
        fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lista, "-c", "copy", out], check=True)


def load_tables(out_dir: str):
    """Joins the finished blocks: (positions, ball)."""
    blocks = sorted(glob.glob(os.path.join(out_dir, "blocos", "bloco_*.json")))
    pos, ball = [], []
    for b in blocks:
        base = b[:-len(".json")]
        pos.append(pd.read_csv(base + "_posicoes.csv.gz"))
        ball.append(pd.read_csv(base + "_bola.csv.gz"))
    positions = pd.concat(pos, ignore_index=True) if pos else pd.DataFrame(columns=POS_COLS)
    ball_df = pd.concat(ball, ignore_index=True) if ball else pd.DataFrame(columns=BALL_COLS)
    return positions, ball_df


def build_report(out_dir: str, cfg: Optional[PipelineConfig] = None, video: Optional[str] = None,
                 shot_config=None, log: Callable[[str], None] = print) -> PipelineResult:
    """
    Métricas, figuras, CSVs e o arquivo do Soccer Scouting a partir dos blocos
    já gravados. Não precisa de GPU: dá para refazer só o relatório mudando os
    ajustes de análise (por exemplo `vel_max_ms` ou `ShotDetectorConfig`).
    """
    with open(os.path.join(out_dir, META), encoding="utf-8") as fh:
        meta = json.load(fh)
    cfg = cfg or PipelineConfig.from_dict(meta["ajustes"])
    video = video or meta["video"]
    fps, L, W = meta["fps"], meta["comprimento_m"], meta["largura_m"]
    pitch = SoccerPitchConfiguration(length=int(round(L * 100)), width=int(round(W * 100)))
    positions, ball = load_tables(out_dir)
    a = analytics.analyze(positions, ball, fps, L, W, cfg, shot_config)

    files = {}
    def path(name):
        files[name] = os.path.join(out_dir, name)
        return files[name]

    positions.to_csv(path("posicoes.csv"), index=False)
    ball.to_csv(path("bola.csv"), index=False)
    a.stats.to_csv(path("metricas_jogadores.csv"), index=False)
    a.shape.to_csv(path("formato_times.csv"), index=False)
    a.shots.to_csv(path("finalizacoes.csv"), index=False)

    plt = plots._plt()
    for name, fn in (("heatmap_times.png", lambda p: plots.team_heatmaps(a.people, pitch, cfg.cores, p)),
                     ("posicao_media.png", lambda p: plots.average_positions(
                         a.avg_positions, pitch, cfg.cores, p, min_points=int(cfg.posicoes_por_seg * 10))),
                     ("mapa_finalizacoes.png", lambda p: plots.shot_map(a.shots, pitch, cfg.cores, p))):
        if name == "mapa_finalizacoes.png" and a.shots.empty:
            continue
        plt.close(fn(path(name)))

    frames = export.app_frames(positions, ball, a.team_of, cfg.dados_por_seg, L, W, cfg.margem_m)
    files["soccer_scouting"] = export.write_app_json(
        os.path.join(out_dir, f"football-ai-{cfg.slug()}.json"), cfg, video, L, W, frames, a.summary)

    if cfg.recortes_chutes and len(a.shots) and os.path.exists(video):
        for n, r in a.shots.reset_index(drop=True).iterrows():
            files[f"chute_{n + 1:02d}"] = shot_clip(video, fps, int(r.frame),
                                                    os.path.join(out_dir, f"chute_{n + 1:02d}_t{r.t:.0f}s.mp4"))
    marked = os.path.join(out_dir, "jogo_marcado.mp4")
    if os.path.exists(marked):
        files["video_marcado"] = marked
    log(f"{len(a.stats)} jogadores · posse {a.possession} · {len(a.shots)} finalizações · pasta {out_dir}")
    return PipelineResult(out_dir, a, files)


def shot_clip(video: str, fps: float, frame: int, out: str, before_s: float = 1, after_s: float = 2) -> str:
    """3 s of the original video around a shot, to check it by eye."""
    info = sv.VideoInfo.from_video_path(video)
    with H264Writer(out, info.width, info.height, fps) as sink:
        for fr in sv.get_video_frames_generator(video, start=max(0, int(frame - before_s * fps)),
                                                end=int(frame + after_s * fps)):
            sink.write_frame(fr)
    return out


def run_pipeline(video: str, out_dir: str, cfg: Optional[PipelineConfig] = None, **kwargs) -> PipelineResult:
    """Atalho para `Pipeline(video, out_dir, cfg, **kwargs).run()`."""
    return Pipeline(video, out_dir, cfg, **kwargs).run()
