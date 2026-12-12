"""
Calibra uma câmera fixa a partir de pontos das linhas do campo marcados à mão
numa imagem de referência, e grava o arquivo que o pipeline usa.

Uso:
    python calibrar.py pontos_campo_treino.json referencia.png campo_treino.json

O formato do arquivo de pontos está em `sports/common/camera_fit.py`. Se você
souber as medidas reais do campo, passe --comprimento e --largura.
"""
import argparse

from sports.common.camera_fit import calibrate_from_points


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pontos")
    ap.add_argument("imagem")
    ap.add_argument("saida")
    ap.add_argument("--comprimento", type=float)
    ap.add_argument("--largura", type=float)
    a = ap.parse_args()
    fit = calibrate_from_points(a.pontos, a.imagem, a.saida, a.comprimento, a.largura)
    print(f"erro médio {fit.rms_px:.1f} px (máx {fit.max_px:.1f}) · "
          f"campo {fit.length_m:.1f} x {fit.width_m:.1f} m")
    print("gravado em", a.saida)


if __name__ == "__main__":
    main()
