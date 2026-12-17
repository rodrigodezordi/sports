"""
Métricas coletivas do DataGoal (Bedo et al., 2026) a partir do JSON que o notebook exporta
(`football-ai-<jogo>.json`). Não precisa de GPU: usa só as posições em metros.

    python examples/soccer/metricas_coletivas.py football-ai-jogo.json saida/ --times "Casa,Visitante"

Gera em `saida/`:
    metricas_por_quadro.csv   uma linha a cada amostra (0,2 s), colunas <métrica>_<time>
    resumo.csv                média, mediana, desvio, mínimo, máximo e amostras válidas
    entropias.csv             ApEn, SampEn e Shannon por janela de 1 min (centroide, área, stretch index)
    fase_relativa.csv         fase relativa entre os centroides dos dois times, por amostra
    painel_metricas.png       evolução das métricas lineares ao longo do jogo
    fase_relativa.png         distribuição da fase relativa (sincronia entre os times)

Se o vídeo tiver os dois tempos, rode cada tempo separado (`--de` / `--ate`, em segundos),
porque os times trocam de lado no intervalo.
"""
import argparse
import csv
import json
import os

import sys

import numpy as np

try:
    from sports.common import collective as C
except ImportError:   # rodando direto do repositório, sem instalar o pacote
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from sports.common import collective as C

COR = ["#257de0", "#f47230"]   # cores validadas para daltonismo (azul, laranja)

NOMES = {
    "n": "jogadores visíveis", "cx": "centroide x (m)", "cy": "centroide y (m)",
    "length": "comprimento (m)", "width": "largura (m)", "lw_ratio": "razão comprimento/largura",
    "area": "área efetiva de jogo (m²)", "stretch_index": "stretch index (m)",
    "team_spread": "team spread (m)", "separateness": "team separateness (m)",
    "individual_area": "área individual de jogo (m²)", "sector_dm": "distância defesa-meio (m)",
    "sector_df": "distância defesa-ataque (m)", "sector_mf": "distância meio-ataque (m)",
    "voronoi_share": "campo dominado, Voronoi (%)", "centroid_dist": "distância entre centroides (m)",
}


def _salvar_csv(caminho, linhas, campos=None):
    campos = campos or list(linhas[0].keys())
    with open(caminho, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for r in linhas:
            w.writerow({k: ("" if isinstance(v, float) and np.isnan(v) else
                            round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def _media_movel(t, x, janela_s):
    """Média móvel centrada ignorando NaN (quadros com poucos jogadores visíveis)."""
    t = np.asarray(t)
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    ok = ~np.isnan(x)
    cs = np.r_[0, np.cumsum(np.where(ok, x, 0))]
    cn = np.r_[0, np.cumsum(ok)]
    a = np.searchsorted(t, t - janela_s / 2)
    b = np.searchsorted(t, t + janela_s / 2, side="right")
    n = cn[b] - cn[a]
    m = n >= max(1, 0.3 * np.median(b - a))
    out[m] = (cs[b] - cs[a])[m] / n[m]
    return out


def painel(rows, nomes_times, caminho, janela_s=60.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in rows]) / 60
    tsec = t * 60
    metricas = ["area", "length", "width", "stretch_index", "voronoi_share", "sector_df"]
    fig, eixos = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, m in zip(eixos.ravel(), metricas):
        for k in (0, 1):
            y = np.array([r[f"{m}_{k}"] for r in rows], float)
            ax.plot(t, _media_movel(tsec, y, janela_s), color=COR[k], lw=2, label=nomes_times[k])
        ax.set_title(NOMES[m], loc="left", fontsize=11, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=9)
    for ax in eixos[-1]:
        ax.set_xlabel("tempo do vídeo (min)", color="#666666")
    eixos[0, 0].legend(frameon=False, fontsize=10)
    fig.suptitle(f"Métricas coletivas (média móvel de {janela_s:.0f} s)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_fase(fases, caminho, em_fase_deg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, len(fases), figsize=(6 * len(fases), 4), sharey=True)
    eixos = np.atleast_1d(eixos)
    for ax, (titulo, (ph, s)) in zip(eixos, fases.items()):
        if len(ph):
            ax.hist(ph, bins=np.arange(-180, 181, 15), color=COR[0], edgecolor="white", linewidth=2,
                    weights=np.full(len(ph), 100 / len(ph)))
            ax.axvspan(-em_fase_deg, em_fase_deg, color="#e6e6e6", zorder=0)
            ax.text(0.02, 0.95, f"em fase (±{em_fase_deg:.0f}°): {s['in_phase_pct']:.0f}% do tempo\n"
                    f"fase média: {s['circular_mean_deg']:.0f}°  acoplamento: {s['coupling']:.2f}",
                    transform=ax.transAxes, va="top", fontsize=9, color="#191919")
        ax.set_title(titulo, loc="left", fontsize=11)
        ax.set_xlabel("fase relativa (graus)", color="#666666")
        ax.set_xticks(range(-180, 181, 90))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    eixos[0].set_ylabel("% do tempo", color="#666666")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("saida")
    ap.add_argument("--times", default="Time A,Time B", help="nomes dos times 0 e 1, separados por vírgula")
    ap.add_argument("--min-jogadores", type=int, default=7,
                    help="jogadores de linha visíveis para o quadro contar (padrão 7)")
    ap.add_argument("--com-goleiro", action="store_true", help="inclui o goleiro nas métricas")
    ap.add_argument("--de", type=float, default=None, help="início do trecho (s do vídeo)")
    ap.add_argument("--ate", type=float, default=None, help="fim do trecho (s do vídeo)")
    ap.add_argument("--sem-graficos", action="store_true")
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as fh:
        dados = json.load(fh)
    frames = dados["frames"] if isinstance(dados, dict) else dados
    frames = [q for q in frames if (a.de is None or q["t"] >= a.de) and (a.ate is None or q["t"] <= a.ate)]
    campo = dados.get("campo", {}) if isinstance(dados, dict) else {}
    cfg = C.CollectiveConfig(pitch_length_m=campo.get("comprimento", 105.0),
                             pitch_width_m=campo.get("largura", 68.0),
                             min_players=a.min_jogadores, include_goalkeepers=a.com_goleiro)
    nomes_times = [s.strip() for s in a.times.split(",")][:2]
    os.makedirs(a.saida, exist_ok=True)

    rows = C.frame_metrics(frames, cfg)
    for r in rows:   # fração do campo -> %
        for k in (0, 1):
            r[f"voronoi_share_{k}"] *= 100
    _salvar_csv(os.path.join(a.saida, "metricas_por_quadro.csv"), rows)

    resumo = C.summarize(rows)
    linhas = []
    for col, s in resumo.items():
        base, _, k = col.rpartition("_")
        if col == "centroid_dist":
            base, nome_time = col, "os dois"
        else:
            nome_time = nomes_times[int(k)]
        linhas.append(dict(metrica=NOMES.get(base, base), time=nome_time, **s))
    _salvar_csv(os.path.join(a.saida, "resumo.csv"), linhas)

    t = np.array([r["t"] for r in rows])
    ent = []
    for k in (0, 1):
        for m in ("cx", "cy", "area", "stretch_index"):
            for w in C.windowed_entropies(t, [r[f"{m}_{k}"] for r in rows], cfg):
                ent.append(dict(time=nomes_times[k], serie=NOMES[m], **w))
    if ent:
        _salvar_csv(os.path.join(a.saida, "entropias.csv"), ent)

    fases = {}
    fase_linhas = {}
    for eixo, nome in (("cx", "longitudinal (x)"), ("cy", "lateral (y)")):
        tt, ph, s = C.relative_phase_series(t, [r[f"{eixo}_0"] for r in rows],
                                            [r[f"{eixo}_1"] for r in rows], cfg)
        fases[f"Centroides, eixo {nome}"] = (ph, s)
        for ti, p in zip(tt, ph):
            fase_linhas.setdefault(round(float(ti), 2), {})[f"fase_{eixo}_graus"] = float(p)
    if fase_linhas:
        _salvar_csv(os.path.join(a.saida, "fase_relativa.csv"),
                    [dict(t=ti, **v) for ti, v in sorted(fase_linhas.items())],
                    ["t", "fase_cx_graus", "fase_cy_graus"])

    if not a.sem_graficos:
        painel(rows, nomes_times, os.path.join(a.saida, "painel_metricas.png"))
        grafico_fase(fases, os.path.join(a.saida, "fase_relativa.png"), cfg.in_phase_deg)

    validos = resumo["centroid_dist"]["valid"]
    print(f"{len(rows)} amostras, {validos} com os dois times visíveis ({100 * validos / max(1, len(rows)):.0f}%).")
    for col in ("area", "length", "width", "stretch_index", "voronoi_share"):
        print(f"{NOMES[col]:32s}" + "".join(f"  {nomes_times[k]}: {resumo[f'{col}_{k}']['mean']:.1f}"
                                            for k in (0, 1)))
    for nome, (_, s) in fases.items():
        print(f"{nome}: em fase {s['in_phase_pct']:.0f}% do tempo")
    print("Arquivos em", a.saida)


if __name__ == "__main__":
    main()
