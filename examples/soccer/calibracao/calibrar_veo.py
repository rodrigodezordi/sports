"""
Calibra uma câmera Veo (ou qualquer câmera parada num ponto que gira e dá zoom
para acompanhar a jogada) e grava o arquivo com várias imagens de referência
que o notebook usa (ARQ_CALIBRACAO).

Uso:
    python calibrar_veo.py video.mp4 pontos_veo.json saida.json [--comprimento 105 --largura 68]

Como funciona:
1. Tira um quadro a cada 2 s do vídeo (ffmpeg, -vf fps=1/2: quadro k = segundo 2k).
2. Liga todos os quadros entre si pelo fundo (arquibancada, árvores, placas): como a
   câmera só gira em torno do próprio centro, cada quadro é uma rotação + zoom dos
   outros (ajuste em bloco do módulo de panorama do OpenCV).
3. Com os pontos das linhas marcados em alguns quadros (pontos_veo.json), acha a
   posição da câmera (x, y, altura) e a direção do campo. Uma linha marcada num quadro
   ajuda a calibrar todos os outros.
4. Grava ~12 quadros de referência cobrindo o giro da câmera, cada um com sua
   homografia imagem -> campo.

pontos_veo.json, em pixels dos quadros do passo 1 (1920 x 1080):
    {"quadros": {"90": {"linha_do_meio": [[x, y], ...], "circulo_central": [...]},
                 "25": {"lateral_perto": [...], "escanteio_esquerdo_perto": [[x, y]]}}}
Linhas aceitas: lateral_perto, lateral_longe, linha_do_meio, circulo_central,
linha_de_fundo_esquerda, linha_de_fundo_direita, e os pontos meio_lateral_longe,
escanteio_esquerdo_perto, escanteio_direito_perto. "Esquerda" e "direita" são como se
vê da câmera. Também aceita "ignorar_px" (retângulos fixos na tela, ex.: o logo da Veo).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from sports.common.camera import save_calibration  # noqa: E402

CIRCLE_R = 9.15


def keyframes(video, folder):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", "fps=1/2", "-start_number", "0",
                    os.path.join(folder, "k%03d.png")], check=True)
    return sorted(glob.glob(os.path.join(folder, "k*.png")))


def panorama(files, ignore, scale=0.5):
    """Rotation and focal of every frame, all in one common frame (pano)."""
    sift = cv2.SIFT_create(2500)
    feats = []
    for f in files:
        im = cv2.resize(cv2.imread(f), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        m = np.full(im.shape[:2], 255, np.uint8)
        for x0, y0, x1, y1 in ignore:
            m[int(y0 * scale):int(y1 * scale), int(x0 * scale):int(x1 * scale)] = 0
        feats.append(cv2.detail.computeImageFeatures2(sift, im, m))
    matcher = cv2.detail_BestOf2NearestRangeMatcher(range_width=6, try_use_gpu=False, match_conf=0.4)
    pairs = matcher.apply2(feats)
    matcher.collectGarbage()
    ok, cams = cv2.detail_HomographyBasedEstimator().apply(feats, pairs, None)
    for c in cams:
        c.R = c.R.astype(np.float32)
    ba = cv2.detail_BundleAdjusterRay()
    ba.setConfThresh(0.8)
    ok, cams = ba.apply(feats, pairs, cams)
    if not ok:
        raise RuntimeError("não consegui ligar os quadros entre si")
    return [(c.focal / scale, np.asarray(c.R, float)) for c in cams]


def kmat(f, w=1920, h=1080):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


class Model:
    """Pitch metres (x along the length, y = 0 far touchline, z up) -> pixels of each frame."""

    def __init__(self, cams):
        self.P = np.stack([kmat(f) @ r.T for f, r in cams])   # pano direction -> pixel

    @staticmethod
    def rot(rv):
        return cv2.Rodrigues(np.asarray(rv, float))[0]

    def project(self, q, k, xy):
        c, rw = q[:3], self.rot(q[3:6])
        v = np.c_[xy, np.zeros(len(xy))] - c
        u = (self.P[k] @ (v @ rw).T).T
        z = u[:, 2]
        return u[z > 0, :2] / z[z > 0, None]

    def image_to_pitch(self, q, k, f, r, length, width):
        """Homography pixel -> pitch (cm, as SoccerPitchConfiguration; image right = +x)."""
        c, rw = q[:3], self.rot(q[3:6])
        uu, vv = np.meshgrid(np.linspace(0, 1919, 24), np.linspace(0, 1079, 14))
        px = np.c_[uu.ravel(), vv.ravel(), np.ones(uu.size)]
        d = (rw @ r @ np.linalg.inv(kmat(f)) @ px.T).T
        down = d[:, 2] < -1e-3
        s = -c[2] / d[down, 2]
        g = c[:2] + d[down, :2] * s[:, None]
        keep = (np.abs(g[:, 0] - length / 2) < 200) & (np.abs(g[:, 1] - width / 2) < 200)
        if keep.sum() < 8:
            return None
        cfg = np.c_[(length - g[keep, 0]) * 100, g[keep, 1] * 100]   # espelha x: direita da imagem = +x
        h, _ = cv2.findHomography(px[down][keep, :2], cfg, 0)
        return h / h[2, 2]

    def axis_yaw(self, q, r):
        d = self.rot(q[3:6]) @ r @ np.array([0, 0, 1.0])
        return float(np.degrees(np.arctan2(d[1], d[0])))


def curve(kind, length, width):
    t = np.linspace(0, 1, 1500)
    a = t * 2 * np.pi
    return {
        "lateral_perto": np.c_[-5 + t * (length + 10), np.full_like(t, width)],
        "lateral_longe": np.c_[-5 + t * (length + 10), np.zeros_like(t)],
        "linha_do_meio": np.c_[np.full_like(t, length / 2), t * width],
        "circulo_central": np.c_[length / 2 + CIRCLE_R * np.cos(a), width / 2 + CIRCLE_R * np.sin(a)],
        # vista da câmera (no lado de y = largura, olhando para y = 0): esquerda = x maior
        "linha_de_fundo_esquerda": np.c_[np.full_like(t, length), t * width],
        "linha_de_fundo_direita": np.c_[np.zeros_like(t), t * width],
        "meio_lateral_longe": np.array([[length / 2, 0.0]]),
        "escanteio_esquerdo_perto": np.array([[length, width]]),
        "escanteio_direito_perto": np.array([[0.0, width]]),
    }[kind]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("pontos")
    ap.add_argument("saida")
    ap.add_argument("--comprimento", type=float, default=105.0)
    ap.add_argument("--largura", type=float, default=68.0)
    ap.add_argument("--referencias", type=int, default=12)
    a = ap.parse_args()
    pts = json.load(open(a.pontos, encoding="utf-8"))
    ignore = pts.get("ignorar_px", [])
    L, W = a.comprimento, a.largura

    with tempfile.TemporaryDirectory() as tmp:
        files = keyframes(a.video, tmp)
        print(len(files), "quadros; ligando os quadros entre si...")
        cams = panorama(files, ignore)
        model = Model(cams)
        obs = [(int(k), kind, np.asarray(p, float)) for k, lines in pts["quadros"].items()
               for kind, ps in lines.items() for p in ps]
        curves = {kind: curve(kind, L, W) for kind in {o[1] for o in obs}}

        def resid(q):
            out, cache = [], {}
            for k, kind, u in obs:
                if (k, kind) not in cache:
                    cache[k, kind] = model.project(q, k, curves[kind])
                uv = cache[k, kind]
                out.append(np.min(np.linalg.norm(uv - u, axis=1)) if len(uv) else 300.0)
            return np.array(out)

        # partida: câmera atrás da lateral de perto, no meio, olhando para o centro do campo
        best = None
        k0 = next(k for k, kind, _ in obs if kind == "linha_do_meio")
        f0, r0 = cams[k0]
        for dist in (2, 6, 12, 25):
            for h in (5, 10, 16, 25):
                c = np.array([L / 2, W + dist, h])
                ray = r0 @ np.linalg.inv(kmat(f0)) @ np.array([960, 540, 1.0])
                ray /= np.linalg.norm(ray)
                tgt = np.array([L / 2, W / 2, 0]) - c
                tgt /= np.linalg.norm(tgt)
                for sign in (1, -1):
                    up_p = r0 @ np.array([0, -1.0, 0])
                    up_w = np.array([0, 0, 1.0]) * sign
                    fp = np.c_[ray, up_p, np.cross(ray, up_p)]
                    fw = np.c_[tgt, up_w - tgt * (up_w @ tgt), np.cross(tgt, up_w - tgt * (up_w @ tgt))]
                    fw /= np.linalg.norm(fw, axis=0)
                    rw = fw @ np.linalg.inv(fp)
                    u_, _, vt_ = np.linalg.svd(rw)
                    q0 = np.r_[c, cv2.Rodrigues(u_ @ vt_)[0].ravel()]
                    try:
                        sol = least_squares(resid, q0, loss="soft_l1", f_scale=4, diff_step=1e-5,
                                            x_scale=np.r_[1, 1, 1, .01, .01, .01])
                    except ValueError:
                        continue
                    e = resid(sol.x)
                    if best is None or np.median(e) < np.median(best[1]):
                        best = (sol.x, e)
        q, e = best
        print(f"erro: mediana {np.median(e):.1f} px, 90% abaixo de {np.percentile(e, 90):.1f} px")
        print(f"câmera em x = {q[0]:.1f} m, a {q[1] - W:.1f} m da lateral de perto, {q[2]:.1f} m de altura")

        # referências: quadros espalhados pelo giro da câmera
        yaws = np.array([model.axis_yaw(q, r) for _, r in cams])
        alvo = np.linspace(yaws.min(), yaws.max(), a.referencias)
        escolhidos = []
        for y in alvo:
            k = int(np.argmin(np.abs(yaws - y)))
            if k not in escolhidos:
                escolhidos.append(k)
        k_meio = int(np.argmin(np.abs(yaws - np.median(yaws))))
        escolhidos = [k_meio] + [k for k in escolhidos if k != k_meio]
        refs = []
        for k in escolhidos:
            h = model.image_to_pitch(q, k, *cams[k], L, W)
            if h is not None:
                refs.append((cv2.imread(files[k]), h, k))
        print("referências: quadros", [k for _, _, k in refs])
        save_calibration(a.saida, refs[0][0], refs[0][1], L, W, ignore=ignore,
                         description=pts.get("descricao", ""),
                         extra_references=[(img, h) for img, h, _ in refs[1:]])
        np.save(os.path.splitext(a.saida)[0] + "_camera.npy", np.r_[q, L, W])
        print("gravado em", a.saida)


if __name__ == "__main__":
    main()
