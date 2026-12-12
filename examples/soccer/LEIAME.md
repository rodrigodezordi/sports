# Análise de desempenho por vídeo ⚽

Fork do [`roboflow/sports`](https://github.com/roboflow/sports) usado no projeto de
análise de desempenho. A partir de um vídeo de jogo, ele detecta e rastreia os
jogadores, separa os dois times, projeta todo mundo no campo visto de cima (radar
tático) e gera dados para o app **Soccer Scouting**.

## Pipeline único (`sports/pipeline`)

Os dois notebooks do projeto (o de análise e o do Soccer Scouting) viraram um pacote só,
`sports.pipeline`, que o notebook e a linha de comando usam do mesmo jeito:

```
vídeo → uniformes dos times → rastreamento em blocos (retomável) → métricas → arquivos
```

| módulo | o que faz |
|---|---|
| `config.py` | `PipelineConfig`: todos os ajustes, com os mesmos nomes da célula 3 |
| `models.py` | baixa e roda os YOLOv8 do `roboflow/sports` (jogadores e linhas do campo) |
| `pitch.py` | calibração por quadro: câmera fixa (com recalibração automática se mudar a medida do campo) ou modelo de linhas, e a inversão do campo |
| `tracking.py` | por quadro: detecta, rastreia, decide o time, projeta no campo e desenha o radar |
| `analytics.py` | métricas sem GPU: limpeza (time por maioria, IDs curtos, suavização), distância, m/min, velocidade média e máxima, sprints, posse, posição média, formato dos times, mapas de calor e finalizações |
| `plots.py`, `export.py` | figuras e o JSON da aba Tático do Soccer Scouting (mesmo formato de antes, com métricas a mais no `resumo`) |
| `runner.py`, `__main__.py` | o pipeline de ponta a ponta e a linha de comando |

Linha de comando (em qualquer computador; com GPU fica rápido):

```bash
pip install git+https://github.com/rodrigodezordi/sports.git ultralytics gdown
python -m sports.pipeline ajustes > ajustes.json          # ajustes padrão, para editar
python -m sports.pipeline analisar jogo.mp4 --saida resultados/meu-jogo --ajustes ajustes.json
python -m sports.pipeline relatorio resultados/meu-jogo   # refaz só métricas e figuras, sem GPU
```

Em Python:

```python
from sports.pipeline import PipelineConfig, run_pipeline
res = run_pipeline("jogo.mp4", "resultados/meu-jogo", PipelineConfig(nome_jogo="Meu jogo"))
res.analysis.stats      # métricas por jogador
res.files               # caminhos de tudo que foi gerado
```

## Como usar (Google Colab)

1. Abra [`notebooks/soccer_scouting.ipynb`](notebooks/soccer_scouting.ipynb) no Colab
   (*Arquivo → Abrir notebook → GitHub*, e cole `rodrigodezordi/sports`).
2. **Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU**.
3. Não precisa de chave: os modelos YOLOv8 do `roboflow/sports` são baixados uma vez para
   `MyDrive/football-ai/modelos` e rodam com PyTorch na GPU (meia precisão).
4. Rode a célula 1 e **espere terminar** (3 a 5 min). Se todas as bibliotecas aparecerem
   como "ok", vá em *Reiniciar sessão* e rode da célula 2 em diante.

**Deixe o vídeo no Google Drive** (célula 2, `USAR_DRIVE = True`). A análise é feita em
blocos de 1 minuto, e cada bloco pronto fica salvo em `MyDrive/football-ai/resultados/<jogo>/blocos`.
Se a conexão cair, rode as células 1 a 5 de novo: os blocos prontos são pulados e a
análise continua de onde parou, com os mesmos uniformes (`times.pkl`).

### Qualidade, velocidade e direção do campo (célula 3)

Na célula 3 os ajustes são os campos de `PipelineConfig` (em minúsculas, por exemplo
`pular_quadros=2`). O padrão é a qualidade máxima. Para ficar cerca de 4x mais rápido, use os
valores da coluna "rápido" (ou `--rapido` na linha de comando).

| ajuste | padrão | rápido | efeito |
|---|---|---|---|
| `PULAR_QUADROS` | 1 | 2 | analisa todos os quadros, ou 1 a cada 2 |
| `CALIBRAR_A_CADA` | 1 | 5 | de quantos em quantos quadros recalcula as linhas do campo |
| `CLASSIFICAR_ID_VEZES` | 1000 | 5 | quantas vezes olha o uniforme de cada jogador antes de fixar o time |
| `QUALIDADE_VIDEO` | 20 | 23 | nitidez do vídeo marcado (H.264; menor = mais nítido) |
| `GERAR_VIDEO` | True | False | `False` gera só os dados, sem o vídeo marcado |
| `INVERTER_LADOS` | False | | troca esquerda e direita no radar e nos dados |
| `INVERTER_CIMA_BAIXO` | False | | troca as laterais de cima e de baixo |

Ao mudar qualquer ajuste de rastreamento, troque também o `NOME_JOGO`: os blocos já prontos de um nome são reaproveitados. Ajustes só de análise (`vel_max_ms`, `sprint_kmh`, `min_rastro_seg`, `suavizar_seg`, `raio_posse_m`, `dados_por_seg`) não precisam disso: refaça só o relatório.

## O que o pipeline gera

| arquivo | o que é |
|---|---|
| `jogo_marcado.mp4` | o vídeo com cada jogador marcado e o radar no canto |
| `football-ai-<jogo>.json` | posições a cada 0,2 s, posse, distância, métricas por jogador, formato dos times e finalizações, para importar na aba **Tático** do Soccer Scouting |
| `metricas_jogadores.csv` | por ID: tempo visível, distância, m/min, velocidade média e máxima, sprints |
| `formato_times.csv` | por time: largura, profundidade e centro médios do bloco |
| `heatmap_times.png`, `posicao_media.png` | ocupação do campo por time e desenho tático médio |
| `posicoes.csv`, `bola.csv` | os dados brutos (10 posições por segundo e a bola em todo quadro), para outras análises |
| `finalizacoes.csv`, `mapa_finalizacoes.png` | cada chute: quem, de onde, distância, ângulo, velocidade da bola e direção |
| `chute_XX_tNNs.mp4` | 3 s de vídeo de cada chute, para conferir |

### Campo e times (célula 3)

| ajuste | padrão | efeito |
|---|---|---|
| `CALIBRACAO` | `"camera_fixa"` | usa a calibração da câmera do campo de treino (`calibracao/campo_treino.json`) e acompanha quando ela gira ou dá zoom. `"modelo"` volta ao modelo de linhas do tutorial, que só funciona com imagem de TV |
| `COMPRIMENTO_M`, `LARGURA_M` | `105`, `68` | medidas do campo (padrão oficial). Se mudar, o notebook refaz a calibração com as novas medidas. `None` usa a estimativa feita pela imagem |
| `TIMES_POR` | `"cor"` | separa os times pela cor da camisa. `"siglip"` é o método do tutorial, que mistura os times quando os jogadores aparecem pequenos |
| `TEM_ARBITRO` | True | `False` faz quem o modelo marcar como árbitro virar jogador |

**Outra câmera:** marque alguns pontos das linhas (lateral de perto, linha do meio, círculo central e, se der, a grande área) num quadro do vídeo, como em `calibracao/pontos_campo_treino.json`, e rode `python calibracao/calibrar.py pontos.json quadro.png minha_camera.json`. Use `--comprimento` e `--largura` se souber as medidas daquele campo. Depois aponte `arq_calibracao` para o arquivo novo e ajuste `comprimento_m` e `largura_m`. Se o arquivo `pontos_<nome>.json` estiver ao lado, o pipeline refaz o ajuste sozinho quando as medidas mudam.

## O que este fork acrescenta à biblioteca

- `sports/common/calibration.py`: `PitchCalibrator`. Calibra o campo a partir dos
  keypoints, recusa quadros em que os pontos estão alinhados (por exemplo, só a linha
  do meio aparece, o que gera uma projeção errada) e reaproveita a última calibração
  boa por um tempo curto.
- `sports/common/shots.py`: `detect_shots`. Conta finalizações ao gol pela trajetória
  da bola no campo: posse antes do chute, velocidade mínima, distância até o gol e
  direção para a boca do gol. Os limites ficam em `ShotDetectorConfig`.
- `sports/common/camera.py`: `CameraTracker`. Para câmera fixa que gira e dá zoom: calibra uma
  vez numa imagem de referência e, a cada quadro, acha a posição da câmera comparando a imagem
  (árvores, prédios, placas) com a referência.
- `sports/common/team_color.py`: `ColorTeamClassifier`. Separa os times pela cor da camisa,
  tirando a grama em volta do jogador, e diz quando a camisa não é de nenhum dos dois (árbitro).
- `sports/common/camera_fit.py`: o ajuste da câmera a partir dos pontos das linhas (antes só no `calibrar.py`).
- `sports/pipeline/`: o pipeline único (veja acima).
- `tests/`: testes com trajetórias, imagens, camisas e um vídeo simulados, incluindo o pipeline de ponta a ponta e a retomada (`python -m pytest tests`).

## Limitações

- **Gol ou não:** com uma câmera só, a bola no ar é projetada no lugar errado, então
  "na direção do gol" é uma estimativa. Confira pelos recortes de vídeo.
- **Bola:** o modelo de jogadores perde a bola em vários quadros, e cada chute em que
  isso acontece pode ficar de fora. O próximo passo é o detector dedicado de bola
  (`notebooks/train_ball_detector.ipynb`).
- **IDs ≠ nomes:** o rastreador dá números, e eles podem trocar quando jogadores se
  cruzam.
- **Medidas do campo:** a câmera do treino está calibrada com o padrão oficial, 105 × 68 m.
  Se o campo real for diferente, distâncias e velocidades saem proporcionalmente erradas:
  coloque as medidas certas em `COMPRIMENTO_M` e `LARGURA_M`.
