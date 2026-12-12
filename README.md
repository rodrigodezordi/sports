<div align="center">

<h1>⚽ Football AI para campo de treino</h1>

**Vídeo de treino vira dado: posição de cada jogador, radar tático e finalizações, com uma câmera fixa e sem colete de GPS.**

Por [Rodrigo Dezordi](https://github.com/rodrigodezordi), preparador físico e desenvolvedor · fork de [`roboflow/sports`](https://github.com/roboflow/sports)

</div>

## Por que este projeto existe

Boa parte dos clubes, principalmente na base, não tem GPS para todos os atletas nem um analista de desempenho dedicado. Mas quase todo campo de treino tem uma câmera. Este fork adapta os modelos abertos da Roboflow para a realidade do campo de treino e entrega dados que a comissão técnica usa no dia seguinte.

## O que ele faz

| Recurso | Para que serve na comissão |
|---|---|
| Detecção e rastreamento de jogadores (YOLOv8 + ByteTrack) | Saber onde cada um esteve, quadro a quadro |
| **Câmera fixa calibrada** (`sports/common/camera.py`) | Funciona com a câmera do alambrado, mesmo quando ela gira ou dá zoom, sem depender de imagem de TV |
| **Times pela cor da camisa** (`sports/common/team_color.py`) | Separa os dois times e o árbitro de forma estável, mesmo com jogadores pequenos na imagem |
| Calibração robusta do campo (`sports/common/calibration.py`) | Recusa projeções erradas e mantém o radar estável |
| **Detecção de finalizações** (`sports/common/shots.py`) | Conta cada chute: quem, de onde, distância, ângulo e velocidade da bola |
| **Pipeline único** (`sports/pipeline`) | Um comando, ou uma célula do Colab, faz tudo: rastreamento, times, radar, mapas de calor, distância, velocidade, sprints, posse e finalizações. Retoma de onde parou se a conexão cair |
| Radar tático e exportação em JSON | Importa direto na aba Tático do **Soccer Scouting**, a plataforma de gestão de treino e carga que eu desenvolvo |

## Como usar

Abra o notebook [`examples/soccer/notebooks/soccer_scouting.ipynb`](examples/soccer/notebooks/soccer_scouting.ipynb) no Google Colab com GPU T4. O passo a passo completo, os ajustes de qualidade e as limitações estão no [LEIAME em português](examples/soccer/LEIAME.md).

Fora do Colab, pela linha de comando:

```bash
pip install git+https://github.com/rodrigodezordi/sports.git ultralytics gdown
python -m sports.pipeline analisar jogo.mp4 --saida resultados/meu-jogo
python -m pytest tests
```

## Ética de dados

Nenhum vídeo ou dado real de atleta é publicado neste repositório. Os testes usam trajetórias, imagens e camisas simuladas.

## Contato

Quer aplicar isso no seu clube ou ver o Soccer Scouting funcionando? Fale comigo pelo [GitHub](https://github.com/rodrigodezordi) ou pelo LinkedIn.

---

<details>
<summary><b>Projeto original: roboflow/sports (README em inglês)</b></summary>

<div align="center">

  <h1>sports</h1>

[notebooks](https://github.com/roboflow/notebooks) | [inference](https://github.com/roboflow/inference) | [autodistill](https://github.com/autodistill/autodistill) | [maestro](https://github.com/roboflow/multimodal-maestro)

</div>

## 👋 hello

In sports, every centimeter and every second matter. That's why Roboflow decided to use sports as a testing ground to push our object detection, image segmentation, keypoint detection, and foundational models to their limits. This repository contains reusable tools that can be applied in sports and beyond.

## 🥵 challenges

Are you also a fan of computer vision and sports?  We welcome contributions from anyone who shares our passion! Together, we can build powerful open-source tools for sports analytics. Here are the main challenges we're looking to tackle:

- **Ball tracking:** Tracking the ball is extremely difficult due to its small size and rapid movements, especially in high-resolution videos.
- **Reading jersey numbers:** Accurately reading player jersey numbers is often hampered by blurry videos, players turning away, or other objects obscuring the numbers.
- **Player tracking:** Maintaining consistent player identification throughout a game is a challenge due to frequent occlusions caused by other players or objects on the field.
- **Player re-identification:** Re-identifying players who have left and re-entered the frame is tricky, especially with moving cameras or when players are visually similar.
- **Camera calibration:** Accurately calibrating camera views is crucial for extracting advanced statistics like player speed and distance traveled. This is a complex task due to the dynamic nature of sports and varying camera angles.

## 💻 install

We don't have a Python package yet. Install from source in a
[**Python>=3.8**](https://www.python.org/) environment.

```bash
pip install git+https://github.com/roboflow/sports.git
```

## ⚽ datasets

| use case                               | dataset                                                                                                                                                           |
|:---------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ⚽ soccer player detection              | [![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)  |
| ⚽ soccer ball detection                | [![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg)     |
| ⚽ soccer pitch keypoint detection      | [![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)    |
| 🏀 basketball court keypoint detection | [![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2)      |
| 🏀 basketball jersey numbers ocr       | [![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/basketball-jersey-numbers-ocr)     |


Visit [Roboflow Universe](https://universe.roboflow.com/) and explore other sport-related datasets.

## 🔥 demos

https://github.com/roboflow/sports/assets/26109316/7ad414dd-cc4e-476d-9af3-02dfdf029205

## 🏆 contribution

We love your input! [Let us know](https://github.com/roboflow/sports/issues) what else we should build!

</details>
