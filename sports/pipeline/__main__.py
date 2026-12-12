"""
Linha de comando do pipeline.

    # análise completa (precisa de GPU para ficar rápido)
    python -m sports.pipeline analisar jogo.mp4 --saida resultados/meu-jogo --nome "Meu jogo"

    # refaz só métricas, figuras e o arquivo do Soccer Scouting (sem GPU)
    python -m sports.pipeline relatorio resultados/meu-jogo

    # grava os ajustes padrão num arquivo para editar
    python -m sports.pipeline ajustes > ajustes.json
"""
import argparse
import json
import sys

from sports.pipeline.config import PipelineConfig


def _config(a) -> PipelineConfig:
    base = {}
    if a.ajustes:   # only the keys in the file, so --rapido still applies to the others
        with open(a.ajustes, encoding="utf-8") as fh:
            base = json.load(fh)
    if a.rapido:
        base = {"pular_quadros": 2, "calibrar_a_cada": 5, "classificar_id_vezes": 5, **base}
    for key, val in (("nome_jogo", a.nome), ("inicio_seg", a.inicio), ("fim_seg", a.fim)):
        if val is not None:
            base[key] = val
    if a.sem_video:
        base["gerar_video"] = False
    return PipelineConfig.from_dict(base)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sports.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analisar", help="rastreia o vídeo e gera todos os resultados")
    an.add_argument("video")
    an.add_argument("--saida", required=True, help="pasta de resultados (a mesma pasta retoma a análise)")
    an.add_argument("--ajustes", help="arquivo JSON com os ajustes (veja o comando 'ajustes')")
    an.add_argument("--nome")
    an.add_argument("--inicio", type=float)
    an.add_argument("--fim", type=float)
    an.add_argument("--sem-video", action="store_true", help="só os dados, sem o vídeo marcado")
    an.add_argument("--rapido", action="store_true", help="~4x mais rápido, com menos qualidade")
    an.add_argument("--modelos", help="pasta dos pesos YOLO (padrão: <saida>/../modelos)")

    rel = sub.add_parser("relatorio", help="refaz métricas e arquivos a partir dos blocos já gravados")
    rel.add_argument("pasta")
    rel.add_argument("--ajustes", help="ajustes de análise diferentes dos usados no rastreamento")

    sub.add_parser("ajustes", help="mostra os ajustes padrão em JSON")
    a = ap.parse_args(argv)

    if a.cmd == "ajustes":
        json.dump(PipelineConfig().to_dict(), sys.stdout, indent=1, ensure_ascii=False)
        print()
        return 0
    if a.cmd == "relatorio":
        from sports.pipeline.runner import build_report
        cfg = PipelineConfig.from_json(a.ajustes) if a.ajustes else None
        res = build_report(a.pasta, cfg)
    else:
        from sports.pipeline.runner import Pipeline
        res = Pipeline(a.video, a.saida, _config(a), weights_folder=a.modelos).run()
    for name, path in res.files.items():
        print(f"{name:22s} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
