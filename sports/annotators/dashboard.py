"""
Video dashboard: panels of possession, pitch control, stats, momentum and a 2D
minimap, drawn next to (below) or over each frame of the match video.

    timeline = MatchTimeline(dados, bola_log, 105, 68, team_of=..., shots=...)
    painel = MatchDashboard(timeline, width, height, team_names=("Azul", "Rosa"))
    out = painel.render(frame, t)        # t = time of the frame in the video (s)

Everything is drawn with OpenCV and Pillow (for text with accents). The cards
only change when a new position sample arrives (a few times per second), so
they are cached and only the minimap is redrawn on every frame.
"""
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sports.common.match_stats import MatchTimeline
from sports.configs.soccer import SoccerPitchConfiguration

BG = (32, 19, 11)            # BGR, dark navy
CARD = (58, 38, 24)
CARD_EDGE = (92, 66, 46)
TEXT = (245, 245, 245)
MUTED = (175, 160, 150)
PITCH_BG = (70, 60, 52)
PITCH_LINE = (215, 215, 215)


def _hex_bgr(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return b, g, r


@lru_cache(maxsize=64)
def _font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:   # matplotlib ships DejaVu Sans
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")), size)
    except Exception:
        try:
            return ImageFont.load_default(size)
        except TypeError:
            return ImageFont.load_default()


class _Text:
    """Collects text while the shapes are drawn with OpenCV, then writes it all with Pillow."""

    def __init__(self):
        self.items = []

    def add(self, xy, s, size, color=TEXT, bold=False, anchor="la"):
        self.items.append((xy, str(s), int(size), color, bold, anchor))

    def draw(self, img: np.ndarray) -> np.ndarray:
        if not self.items:
            return img
        pil = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        for (x, y), s, size, (b, g, r), bold, anchor in self.items:
            d.text((int(x), int(y)), s, font=_font(max(6, size), bold), fill=(r, g, b), anchor=anchor)
        return np.asarray(pil)[:, :, ::-1].copy()


def _card(img, x, y, w, h, title=None, text=None, fs=14):
    cv2.rectangle(img, (x, y), (x + w, y + h), CARD, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), CARD_EDGE, 1, cv2.LINE_AA)
    if title and text is not None:
        text.add((x + int(fs * 0.9), y + int(fs * 0.7)), title, fs, MUTED, bold=True)


def _fmt_clock(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 60:02d}:{t % 60:02d}"


class MatchDashboard:
    """
    Draws the dashboard on each frame.

    Args:
        timeline: The match stats (`MatchTimeline`).
        frame_w, frame_h: Size of the video frames.
        pitch: Pitch configuration (cm), for the minimap lines.
        team_names, team_colors: Names and hex colours of teams 0 and 1.
        referee_color: Hex colour of the referee on the minimap.
        layout: "abaixo" (panels in a band under the video, nothing covered) or
            "sobre" (cards over the bottom of the video, same size as the video).
        show_score: Show goals on the scoreboard (default: only if goals were given).
        clock_offset_s: Subtracted from `t` on the clock (e.g. the kick-off time).
        show_ids: Write the tracker ID next to each player on the minimap.
    """

    def __init__(self, timeline: MatchTimeline, frame_w: int, frame_h: int,
                 pitch: Optional[SoccerPitchConfiguration] = None,
                 team_names: Sequence[str] = ("Time A", "Time B"),
                 team_colors: Sequence[str] = ("#00BFFF", "#FF1493"),
                 referee_color: str = "#FFD700", layout: str = "abaixo",
                 show_score: Optional[bool] = None, clock_offset_s: float = 0.0,
                 show_ids: bool = False):
        if layout not in ("abaixo", "sobre"):
            raise ValueError('layout deve ser "abaixo" ou "sobre"')
        self.tl = timeline
        self.w, self.h = int(frame_w), int(frame_h)
        self.pitch = pitch or SoccerPitchConfiguration(length=int(round(timeline.length_m * 100)),
                                                        width=int(round(timeline.width_m * 100)))
        self.names = [str(n) for n in team_names]
        self.cols = [_hex_bgr(c) for c in team_colors]
        self.ref_col = _hex_bgr(referee_color)
        self.layout = layout
        self.show_score = bool(timeline.goals) if show_score is None else show_score
        self.clock_offset_s = clock_offset_s
        self.show_ids = show_ids

        band_frac = 0.40 if layout == "abaixo" else 0.34
        self.band_h = int(round(self.h * band_frac / 2)) * 2
        self.out_w = self.w
        self.out_h = self.h + self.band_h if layout == "abaixo" else self.h
        self.u = min(self.w / 1920, self.band_h / 432)     # unit: 1 at 1920 x 1080 "abaixo"
        self._geometry()
        self._pitch_base = self._draw_pitch_base()
        self._cards_key, self._cards = None, None
        self._control_key, self._control_img = None, None
        self._score_key, self._score = None, None

    # ---------- layout ----------
    def _geometry(self):
        W, H, u = self.w, self.band_h, self.u
        m = max(6, int(12 * u))
        mini_w = int(W * 0.39)
        left_w = W - mini_w - 3 * m
        row1_h = int((H - 3 * m) * 0.56)
        row2_h = H - 3 * m - row1_h
        cw = (left_w - 2 * m) // 3
        self.r_poss = (m, m, cw, row1_h)
        self.r_ctrl = (2 * m + cw, m, cw, row1_h)
        self.r_stats = (3 * m + 2 * cw, m, left_w - 2 * cw - 2 * m, row1_h)
        self.r_mom = (m, 2 * m + row1_h, left_w, row2_h)
        self.r_mini = (2 * m + left_w, m, mini_w, H - 2 * m)
        # pitch inside the minimap card
        x, y, w, h = self.r_mini
        title_h = int(30 * u)
        side = int(64 * u)          # room for the control % on each side
        L, Wd = self.tl.length_m, self.tl.width_m
        sc = min((w - 2 * side) / (L + 4), (h - title_h - 2 * m) / (Wd + 4))
        pw, ph = int(sc * (L + 4)), int(sc * (Wd + 4))
        self.pitch_scale = sc
        self.pitch_rect = (x + (w - pw) // 2, y + title_h + (h - title_h - ph) // 2, pw, ph)
        self.fs = max(9, int(15 * u))   # small font size

    def _to_px(self, xy: np.ndarray) -> np.ndarray:
        """Pitch metres -> pixels inside the minimap image (pitch_rect size)."""
        return (np.asarray(xy, float).reshape(-1, 2) + 2) * self.pitch_scale

    # ---------- minimap ----------
    def _draw_pitch_base(self) -> np.ndarray:
        _, _, pw, ph = self.pitch_rect
        img = np.full((ph, pw, 3), PITCH_BG, np.uint8)
        return img

    def _pitch_lines(self, img):
        sc, lw = self.pitch_scale, max(1, int(round(1.6 * self.u)))
        v = np.asarray(self.pitch.vertices, float) / 100
        for a, b in self.pitch.edges:
            p1, p2 = self._to_px(v[a - 1])[0], self._to_px(v[b - 1])[0]
            cv2.line(img, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), PITCH_LINE, lw, cv2.LINE_AA)
        L, Wd = self.tl.length_m, self.tl.width_m
        c = self._to_px([L / 2, Wd / 2])[0].astype(int)
        cv2.circle(img, tuple(c), int(self.pitch.centre_circle_radius / 100 * sc), PITCH_LINE, lw, cv2.LINE_AA)
        cv2.circle(img, tuple(c), max(2, lw + 1), PITCH_LINE, -1, cv2.LINE_AA)
        for px in (self.pitch.penalty_spot_distance / 100, L - self.pitch.penalty_spot_distance / 100):
            cv2.circle(img, tuple(self._to_px([px, Wd / 2])[0].astype(int)), max(2, lw + 1), PITCH_LINE, -1, cv2.LINE_AA)
        # the final-third lines (dashed), for the final-third entries
        ft = self.tl.final_third_depth() * L
        for xt in (L - ft, ft):
            for y0 in np.arange(0, Wd, 2.0):
                p1 = self._to_px([xt, y0])[0].astype(int)
                p2 = self._to_px([xt, min(y0 + 1.0, Wd)])[0].astype(int)
                cv2.line(img, tuple(p1), tuple(p2), (150, 150, 150), max(1, lw - 1), cv2.LINE_AA)
        # goals
        gw = 7.32 / 2
        for gx, d in ((0, -1.2), (L, 1.2)):
            p1 = self._to_px([gx, Wd / 2 - gw])[0].astype(int)
            p2 = self._to_px([gx + d, Wd / 2 + gw])[0].astype(int)
            cv2.rectangle(img, tuple(p1), tuple(p2), PITCH_LINE, lw, cv2.LINE_AA)
        return img

    def _control_layer(self, i: int) -> np.ndarray:
        if self._control_key == i:
            return self._control_img
        img = self._pitch_base.copy()
        ids, tm, xy, _ = self.tl.frames[i]
        if (tm == 0).any() and (tm == 1).any():
            p = self.tl.control_grid(i).astype(np.float32)
            x0, y0 = self._to_px([0, 0])[0].astype(int)
            x1, y1 = self._to_px([self.tl.length_m, self.tl.width_m])[0].astype(int)
            pr = cv2.resize(p, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)[..., None]
            c0 = np.asarray(self.cols[0], np.float32)
            c1 = np.asarray(self.cols[1], np.float32)
            col = pr * c0 + (1 - pr) * c1
            alpha = 0.12 + 0.38 * np.abs(2 * pr - 1)
            roi = img[y0:y1, x0:x1].astype(np.float32)
            img[y0:y1, x0:x1] = (roi * (1 - alpha) + col * alpha).astype(np.uint8)
        img = self._pitch_lines(img)
        self._control_key, self._control_img = i, img
        return img

    def _minimap(self, t: float, i: int) -> np.ndarray:
        img = self._control_layer(i).copy()
        u = self.u
        r = max(3, int(7 * u))
        ids, tm, xy, gk = self.tl.players_at(t)
        pts = np.round(self._to_px(xy)).astype(int) if len(xy) else np.zeros((0, 2), int)
        for k in np.argsort(tm == 3)[::-1]:          # referee first, players on top
            p = tuple(pts[k])
            col = self.cols[tm[k]] if tm[k] in (0, 1) else self.ref_col
            rr = r if tm[k] in (0, 1) else max(2, int(r * 0.7))
            cv2.circle(img, p, rr + 1, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(img, p, rr, col, -1, cv2.LINE_AA)
            if gk[k]:
                cv2.circle(img, p, rr + max(2, int(3 * u)), col, max(1, int(1.5 * u)), cv2.LINE_AA)
            if self.show_ids:
                cv2.putText(img, str(ids[k]), (p[0] + rr + 1, p[1] - rr), cv2.FONT_HERSHEY_SIMPLEX,
                            0.32 * u + 0.1, TEXT, 1, cv2.LINE_AA)
        trail = self.tl.ball_trail(t, 0.8)
        if len(trail) > 1 and np.hypot(*np.diff(trail, axis=0).T).max() < 4:   # no line across a jump
            tp = np.round(self._to_px(trail)).astype(np.int32)
            cv2.polylines(img, [tp], False, (230, 230, 230), max(1, int(1.5 * u)), cv2.LINE_AA)
        b = self.tl.ball_at(t)
        if b is not None:
            p = tuple(np.round(self._to_px(b)[0]).astype(int))
            cv2.circle(img, p, max(3, int(5.5 * u)) + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, p, max(3, int(5.5 * u)), (255, 255, 255), -1, cv2.LINE_AA)
        return img

    # ---------- cards ----------
    def _draw_cards(self, t: float, i: int) -> np.ndarray:
        band = np.full((self.band_h, self.w, 3), BG, np.uint8)
        tx = _Text()
        u, fs = self.u, self.fs
        big = int(40 * u)
        c0, c1 = self.cols

        # possession
        x, y, w, h = self.r_poss
        _card(band, x, y, w, h, "POSSE DE BOLA", tx, fs)
        p0, p1, now = self.tl.possession_at(t)
        pad = int(14 * u)
        tx.add((x + pad, y + int(h * 0.42)), "-" if p0 is None else f"{p0:.0f}%", big, c0, True, "lm")
        tx.add((x + w - pad, y + int(h * 0.42)), "-" if p1 is None else f"{p1:.0f}%", big, c1, True, "rm")
        by, bh = y + int(h * 0.64), max(4, int(9 * u))
        bw = w - 2 * pad
        cv2.rectangle(band, (x + pad, by), (x + pad + bw, by + bh), CARD_EDGE, -1)
        if p0 is not None:
            s = int(bw * p0 / 100)
            cv2.rectangle(band, (x + pad, by), (x + pad + s, by + bh), c0, -1)
            cv2.rectangle(band, (x + pad + s, by), (x + pad + bw, by + bh), c1, -1)
        if now in (0, 1):
            cy = y + int(h * 0.84)
            cv2.circle(band, (x + pad + int(5 * u), cy), max(3, int(5 * u)), self.cols[now], -1, cv2.LINE_AA)
            tx.add((x + pad + int(16 * u), cy), f"{self.names[now]} com a bola", fs, TEXT, False, "lm")
        else:
            tx.add((x + pad, y + int(h * 0.84)), "Bola sem dono", fs, MUTED, False, "lm")

        # pitch control
        x, y, w, h = self.r_ctrl
        _card(band, x, y, w, h, "CONTROLE DO CAMPO", tx, fs)
        share, ts, ss = self.tl.control_at(t, 60.0)
        ok = share == share
        tx.add((x + pad, y + int(h * 0.36)), f"{100 * share:.0f}%" if ok else "-", big, c0, True, "lm")
        tx.add((x + w - pad, y + int(h * 0.36)), f"{100 * (1 - share):.0f}%" if ok else "-", big, c1, True, "rm")
        gx0, gx1 = x + pad, x + w - pad
        gy0, gy1 = y + int(h * 0.55), y + h - pad
        m = ss == ss
        if m.sum() >= 2:
            tsm, ssm = ts[m], np.clip(ss[m], 0, 1)
            span = max(ts[-1] - ts[0], 1e-6) if len(ts) > 1 else 1.0
            px = gx0 + (tsm - ts[0]) / span * (gx1 - gx0) if len(ts) > 1 else np.full(len(tsm), gx0)
            # stretch around 50% so small changes are visible: 30%..70% fills the chart
            py = gy1 - (np.clip((ssm - 0.3) / 0.4, 0, 1)) * (gy1 - gy0)
            poly = np.stack([px, py], 1).astype(np.int32)
            cv2.rectangle(band, (gx0, gy0), (gx1, gy1), tuple(int(v * 0.45) for v in c1), -1)
            fill = np.vstack([poly, [[int(px[-1]), gy1], [int(px[0]), gy1]]]).astype(np.int32)
            cv2.fillPoly(band, [fill], tuple(int(v * 0.55) for v in c0), cv2.LINE_AA)
            cv2.polylines(band, [poly], False, c0, max(1, int(2 * u)), cv2.LINE_AA)
            ym = gy1 - (gy1 - gy0) // 2
            cv2.line(band, (gx0, ym), (gx1, ym), MUTED, 1, cv2.LINE_AA)
        tx.add((gx1, gy0 - int(4 * u)), "último minuto", max(8, int(fs * 0.8)), MUTED, False, "rd")

        # stats
        x, y, w, h = self.r_stats
        _card(band, x, y, w, h, "ESTATÍSTICAS", tx, fs)
        st = self.tl.stats_at(t)

        def acc(k):
            n = st["passes"][k]
            return f"{100 * st['passes_ok'][k] / n:.0f}%" if n else "-"
        rows = [("Finalizações", st["shots"][0], st["shots"][1]),
                ("Na direção do gol", st["on_target"][0], st["on_target"][1]),
                ("Entradas no último terço", st["final_third"][0], st["final_third"][1]),
                ("Passes certos", st["passes_ok"][0], st["passes_ok"][1]),
                ("Precisão de passe", acc(0), acc(1)),
                ("Distância (km)", f"{st['distance_km'][0]:.1f}", f"{st['distance_km'][1]:.1f}")]
        top = y + int(fs * 2.4)
        step = (h - (top - y) - pad // 2) / len(rows)
        for n, (lab, a, b) in enumerate(rows):
            cy = int(top + step * (n + 0.5))
            tx.add((x + pad, cy), a, int(fs * 1.15), c0, True, "lm")
            tx.add((x + w // 2, cy), lab, fs, MUTED, False, "mm")
            tx.add((x + w - pad, cy), b, int(fs * 1.15), c1, True, "rm")

        # momentum
        x, y, w, h = self.r_mom
        _card(band, x, y, w, h, "MOMENTUM", tx, fs)
        tx.add((x + w - pad, y + int(fs * 0.7)), f"▲ {self.names[0]}   ▼ {self.names[1]}", fs, MUTED, False, "ra")
        gx0, gx1 = x + pad, x + w - pad
        gy0, gy1 = y + int(fs * 2.4), y + h - int(fs * 1.9)
        mid = (gy0 + gy1) // 2
        half = (gy1 - gy0) / 2
        edges, mom = self.tl.momentum_edges, self.tl.momentum
        t0, t1 = edges[0], edges[-1]

        def X(tt):
            return int(gx0 + (tt - t0) / max(t1 - t0, 1e-6) * (gx1 - gx0))
        cv2.line(band, (gx0, mid), (gx1, mid), CARD_EDGE, 1)
        for k, v in enumerate(mom):
            if edges[k] > t:
                break
            xa, xb = X(edges[k]) + 1, max(X(edges[k]) + 1, X(min(edges[k + 1], t)) - 1)
            hh = int(abs(v) * half)
            if hh == 0:
                continue
            col = c0 if v > 0 else c1
            ya, yb = (mid - hh, mid) if v > 0 else (mid, mid + hh)
            cv2.rectangle(band, (xa, ya), (xb, yb), col, -1)
        for s in self.tl.shots:
            if s["t"] > t:
                break
            sx = X(s["t"])
            k = s["team"]
            tri = np.array([[sx, gy0 - 2], [sx - 5, gy0 - 10], [sx + 5, gy0 - 10]]) if k == 0 else \
                np.array([[sx, gy1 + 2], [sx - 5, gy1 + 10], [sx + 5, gy1 + 10]])
            cv2.fillPoly(band, [tri.astype(np.int32)], self.cols[k], cv2.LINE_AA)
        cx = X(min(max(t, t0), t1))
        cv2.line(band, (cx, gy0), (cx, gy1), TEXT, max(1, int(1.5 * u)), cv2.LINE_AA)
        # minute ticks
        dur = t1 - t0
        step_s = next((s for s in (5, 10, 15, 30, 60, 120, 300, 600, 900) if dur / s <= 10), 1800)
        tt = np.ceil(t0 / step_s) * step_s
        while tt <= t1:
            if X(tt) - gx0 > 3 * fs:
                tx.add((X(tt), gy1 + int(fs * 0.35)), _fmt_clock(tt - self.clock_offset_s), max(8, int(fs * 0.75)), MUTED, False, "ma")
            tt += step_s

        # minimap card frame and titles
        x, y, w, h = self.r_mini
        _card(band, x, y, w, h, "MAPA 2D · CONTROLE DO CAMPO", tx, fs)
        px, py, pw, ph = self.pitch_rect
        if ok:
            tx.add((px - int(10 * u), py + ph // 2), f"{100 * share:.0f}%", int(fs * 1.4), c0, True, "rm")
            tx.add((px + pw + int(10 * u), py + ph // 2), f"{100 * (1 - share):.0f}%", int(fs * 1.4), c1, True, "lm")
        return tx.draw(band)

    # ---------- scoreboard ----------
    def _scoreboard(self, t: float) -> np.ndarray:
        st = self.tl.stats_at(t) if self.show_score else None
        ev = self.tl.last_event(t)
        key = (int(t), None if st is None else tuple(st["goals"]), None if ev is None else (ev["t"], ev["kind"]))
        if key == self._score_key:
            return self._score
        u = self.w / 1920
        fs = max(10, int(22 * u))
        h1 = int(fs * 2.0)
        score = f"{st['goals'][0]} - {st['goals'][1]}" if st else "x"
        f_b, f_r = _font(fs, True), _font(fs, False)
        w_names = [f_b.getlength(n.upper()) for n in self.names]
        w_score, w_clock = f_b.getlength(score), f_r.getlength("00:00")
        chip = int(fs * 0.5)
        gap = int(fs * 0.7)
        w1 = int(gap + chip + gap // 2 + w_names[0] + gap + w_score + gap + w_names[1] + gap // 2 + chip + 2 * gap + w_clock + gap)
        h = h1 + (int(fs * 1.7) if ev else 0)
        img = np.zeros((h, w1, 3), np.uint8)
        img[:h1] = BG
        tx = _Text()
        x = gap
        cv2.rectangle(img, (x, h1 // 2 - chip), (x + chip, h1 // 2 + chip), self.cols[0], -1)
        x += chip + gap // 2
        tx.add((x, h1 // 2), self.names[0].upper(), fs, TEXT, True, "lm"); x += w_names[0] + gap
        tx.add((x, h1 // 2), score, fs, TEXT, True, "lm"); x += w_score + gap
        tx.add((x, h1 // 2), self.names[1].upper(), fs, TEXT, True, "lm"); x += w_names[1] + gap // 2
        cv2.rectangle(img, (int(x), h1 // 2 - chip), (int(x) + chip, h1 // 2 + chip), self.cols[1], -1)
        x += chip + gap
        cv2.line(img, (int(x), int(h1 * 0.25)), (int(x), int(h1 * 0.75)), CARD_EDGE, 1)
        x += gap
        tx.add((x, h1 // 2), _fmt_clock(t - self.clock_offset_s), fs, MUTED, False, "lm")
        if ev:
            label = {"goal": "GOL", "shot_on": "Finalização na direção do gol", "shot_off": "Finalização para fora",
                     "final_third": "Entrada no último terço"}[ev["kind"]]
            col = self.cols[ev["team"]]
            img[h1:] = CARD
            cv2.rectangle(img, (0, h1), (max(3, int(5 * u)), h - 1), col, -1)
            tx.add((gap, h1 + (h - h1) // 2), f"{label} · {self.names[ev['team']]}", int(fs * 0.8), TEXT, True, "lm")
        img = tx.draw(img)
        self._score_key, self._score = key, img
        return img

    # ---------- compose ----------
    def render(self, frame: np.ndarray, t: float) -> np.ndarray:
        """Frame (BGR, frame_w x frame_h) at video time `t` -> frame with the dashboard."""
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h))
        i = self.tl.sample_index(t)
        if self._cards_key != i:
            self._cards, self._cards_key = self._draw_cards(t, i), i
        band = self._cards.copy()
        px, py, pw, ph = self.pitch_rect
        band[py:py + ph, px:px + pw] = self._minimap(t, i)

        if self.layout == "abaixo":
            out = np.empty((self.out_h, self.out_w, 3), np.uint8)
            out[:self.h] = frame
            out[self.h:] = band
            video = out[:self.h]
        else:
            out = frame.copy()
            roi = out[self.h - self.band_h:]
            for x, y, w, h in (self.r_poss, self.r_ctrl, self.r_stats, self.r_mom, self.r_mini):
                r_ = roi[y:y + h + 1, x:x + w + 1]
                cv2.addWeighted(r_, 0.15, band[y:y + h + 1, x:x + w + 1], 0.85, 0, dst=r_)
            video = out

        sb = self._scoreboard(t)
        m = int(16 * self.w / 1920)
        h, w = sb.shape[:2]
        h, w = min(h, video.shape[0] - m), min(w, video.shape[1] - m)
        roi = video[m:m + h, m:m + w]
        sbc = sb[:h, :w]
        cv2.addWeighted(roi, 0.12, sbc, 0.88, 0, dst=roi)
        return out
