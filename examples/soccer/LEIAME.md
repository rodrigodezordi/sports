# Análise de desempenho por vídeo ⚽

Fork do [`roboflow/sports`](https://github.com/roboflow/sports) usado no projeto de
análise de desempenho. A partir de um vídeo de jogo, ele detecta e rastreia os
jogadores, separa os dois times, projeta todo mundo no campo visto de cima (radar
tático) e gera dados para o app **Soccer Scouting**.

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

O padrão é a qualidade máxima. Para ficar cerca de 4x mais rápido, use os valores da coluna "rápido".

| ajuste | padrão | rápido | efeito |
|---|---|---|---|
| `PULAR_QUADROS` | 1 | 2 | analisa todos os quadros, ou 1 a cada 2 |
| `CALIBRAR_A_CADA` | 1 | 5 | de quantos em quantos quadros recalcula as linhas do campo |
| `CLASSIFICAR_ID_VEZES` | 1000 | 5 | quantas vezes olha o uniforme de cada jogador antes de fixar o time |
| `QUALIDADE_VIDEO` | 20 | 23 | nitidez do vídeo marcado (H.264; menor = mais nítido) |
| `GERAR_VIDEO` | True | False | `False` gera só os dados, sem o vídeo marcado |
| `INVERTER_LADOS` | False | | troca esquerda e direita no radar e nos dados |
| `INVERTER_CIMA_BAIXO` | False | | troca as laterais de cima e de baixo |

Ao mudar qualquer ajuste, troque também o `NOME_JOGO`: os blocos já prontos de um nome são reaproveitados.

## O que o notebook gera

| arquivo | o que é |
|---|---|
| `jogo_marcado.mp4` | o vídeo com cada jogador marcado e o radar no canto |
| `football-ai-<jogo>.json` | posições a cada 0,2 s, posse, distância e finalizações, para importar na aba **Tático** do Soccer Scouting |
| `finalizacoes.csv`, `mapa_finalizacoes.png` | cada chute: quem, de onde, distância, ângulo, velocidade da bola e direção |
| `chute_XX_tNNs.mp4` | 3 s de vídeo de cada chute, para conferir |

### Campo e times (célula 3)

| ajuste | padrão | efeito |
|---|---|---|
| `CALIBRACAO` | `"camera_fixa"` | usa a calibração da câmera do campo de treino (`calibracao/campo_treino.json`) e acompanha quando ela gira ou dá zoom. `"modelo"` volta ao modelo de linhas do tutorial, que só funciona com imagem de TV |
| `COMPRIMENTO_M`, `LARGURA_M` | `105`, `68` | medidas do campo (padrão oficial). Se mudar, o notebook refaz a calibração com as novas medidas. `None` usa a estimativa feita pela imagem |
| `TIMES_POR` | `"cor"` | separa os times pela cor da camisa. `"siglip"` é o método do tutorial, que mistura os times quando os jogadores aparecem pequenos |
| `TEM_ARBITRO` | True | `False` faz quem o modelo marcar como árbitro virar jogador |
| `COMPENSAR_CAMERA` | True | mede o giro e o zoom da câmera no fundo da imagem (sem os jogadores) e o rastreador trabalha com esse movimento desfeito. Funciona com qualquer câmera (Veo, alambrado, celular), com ou sem calibração |
| `CONFIANCA_RASTREIO` | `0.1` | caixas fracas (jogador na sombra, longe ou encoberto) não criam jogador novo, mas continuam um que já estava sendo rastreado, em vez de ele sumir e voltar com outro número |
| `TROCA_TIME_S` | `1.0` | um ID só muda de time se o uniforme discordar por ~1 s seguido (quando o ID passou para outro jogador), e não por um quadro ruim |
| `SUAVIZAR_S` | `1.0` | suaviza a trajetória de cada ID no campo (Savitzky-Golay de ~1 s) antes de medir distância e de exportar as posições. `0` desliga |

**Outra câmera:** marque alguns pontos das linhas (lateral de perto, linha do meio, círculo central e, se der, a grande área) num quadro do vídeo, como em `calibracao/pontos_campo_treino.json`, e rode `python calibracao/calibrar.py pontos.json quadro.png minha_camera.json`. Use `--comprimento` e `--largura` se souber as medidas daquele campo. Depois aponte `ARQ_CALIBRACAO` para o arquivo novo e ajuste `COMPRIMENTO_M` e `LARGURA_M`.

**Câmera Veo (ou outra que gira para acompanhar a jogada):** a câmera fica parada num ponto, mas mostra partes bem diferentes do campo, então uma imagem de referência só não basta. `calibracao/calibrar_veo.py` liga todos os quadros do vídeo entre si pelo fundo (arquibancada, árvores, placas), acha a posição da câmera com as linhas marcadas em alguns quadros e grava ~12 imagens de referência, cada uma com a sua calibração. Já calibrado: **Estádio Os Pioneiros (Pato Branco)**, câmera Veo na lateral, no meio do campo, a ~3,4 m da linha e ~5 m de altura (`calibracao/pioneiros_veo.json`, pontos em `pontos_pioneiros_veo.json`). Para usar, troque `ARQ_CALIBRACAO` pela linha comentada na célula 3. Se a câmera for montada em outro lugar num outro jogo, rode de novo: `python calibracao/calibrar_veo.py video.mp4 pontos.json saida.json`, marcando os pontos nos quadros daquele vídeo (quadro k = segundo 2k).

## Métricas coletivas (DataGoal)

`metricas_coletivas.py` calcula as métricas coletivas do DataGoal (Bedo et al., 2026,
*Proc IMechE Part P*, doi:10.1177/17543371261455525) a partir do `football-ai-<jogo>.json`.
Não precisa de GPU: roda no Colab depois da célula 7, ou no computador com Python.

```
python examples/soccer/metricas_coletivas.py football-ai-jogo.json metricas/ --times "Casa,Visitante"
```

No Colab, depois da célula 7:

```
!wget -q -O metricas_coletivas.py https://raw.githubusercontent.com/rodrigodezordi/sports/main/examples/soccer/metricas_coletivas.py
!python metricas_coletivas.py "{nome}" "{PASTA}/metricas" --times "{NOMES_TIMES[0]},{NOMES_TIMES[1]}"
```

| métrica | o que é |
|---|---|
| centroide, distância entre centroides | posição média do time e distância até o centroide do adversário |
| comprimento, largura, razão C/L | do jogador mais recuado ao mais avançado, e de uma lateral à outra |
| área efetiva de jogo | área do polígono formado pelos jogadores da periferia |
| stretch index | distância média dos jogadores ao centroide |
| team spread | raiz da soma das distâncias ao quadrado entre todos os pares de companheiros |
| team separateness | soma das distâncias de cada jogador ao adversário mais próximo |
| área individual de jogo | comprimento x largura / número de jogadores |
| distância entre setores | defesa-meio, defesa-ataque e meio-ataque. Sem saber a posição de cada um, o time é dividido em 3 linhas pela distância ao próprio gol em cada quadro |
| campo dominado (Voronoi) | % do campo mais perto de um jogador de cada time |
| ApEn, SampEn, Shannon | regularidade (previsibilidade) do centroide, da área e do stretch index, em janelas de 1 min. Valor menor = comportamento mais regular |
| fase relativa | sincronia entre os centroides dos dois times (transformada de Hilbert), nos eixos longitudinal e lateral: % do tempo em fase (±30°) |

Gera `metricas_por_quadro.csv`, `resumo.csv` (média, mediana, desvio, mínimo, máximo),
`entropias.csv`, `fase_relativa.csv`, `painel_metricas.png` e `fase_relativa.png`.

Cuidados:
- A câmera não mostra o campo todo. Um quadro só conta para um time quando pelo menos 7
  jogadores de linha dele aparecem (`--min-jogadores`). O resumo diz quantas amostras entraram.
- O goleiro fica fora, como na literatura (`--com-goleiro` inclui).
- Os times trocam de lado no intervalo: rode cada tempo separado com `--de` e `--ate` (segundos do vídeo).
- Métricas individuais do estudo (distância, zonas de velocidade, sprints, elipse do jogador)
  e a cluster phase ficaram de fora: precisam do mesmo ID para o jogador o jogo todo.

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
  (árvores, prédios, placas) com a referência. Aceita várias referências (câmera Veo): cada
  quadro é comparado primeiro com a que funcionou por último.
- `sports/common/team_color.py`: `ColorTeamClassifier`. Separa os times pela cor da camisa,
  tirando a grama em volta do jogador, e diz quando a camisa não é de nenhum dos dois (árbitro).
- `sports/common/collective.py`: métricas coletivas lineares e não lineares do DataGoal
  (ver acima), testadas em `tests/test_collective.py`.
- `sports/common/tracking.py`: `CameraMotionTracker` e `FrameMotionEstimator`. Mede o movimento da
  câmera entre quadros (fluxo óptico no fundo, como o BoT-SORT) e roda o ByteTrack com esse movimento
  desfeito, então o giro e o zoom da câmera não quebram o rastreamento.
- `sports/common/team_vote.py`: `TeamVoter`. Time de cada ID pelos votos do último ~1 s, com
  histerese: ignora um quadro ruim, mas acompanha quando o ID passa para um jogador do outro time.
- `sports/common/smooth.py`: `smooth_tracks` e `distance_by_track`. Filtro Savitzky-Golay de ~1 s
  em cada trecho contínuo de cada ID (o mesmo do projeto SoccerMap sobre o SoccerTrack v2), com
  velocidade pela derivada do filtro. Um salto acima de 12 m/s (troca de ID) começa um trecho novo.
  A distância é a soma da velocidade suavizada, sem a tremida da caixa do detector.
- `tests/`: testes com trajetórias, imagens e camisas simuladas (`python -m pytest tests`).

## Limitações

- **Gol ou não:** com uma câmera só, a bola no ar é projetada no lugar errado, então
  "na direção do gol" é uma estimativa. Confira pelos recortes de vídeo.
- **Bola:** o modelo de jogadores perde a bola em vários quadros, e cada chute em que
  isso acontece pode ficar de fora. O próximo passo é o detector dedicado de bola
  (`notebooks/train_ball_detector.ipynb`).
- **IDs ≠ nomes:** o rastreador dá números, e eles podem trocar quando jogadores se
  cruzam. A compensação de câmera tira as trocas causadas pelo giro da câmera, não as de
  jogadores que se cruzam.
- **Suavização:** as posições vão para o arquivo a cada 0,2 s (`DADOS_POR_SEG`), e é nelas que a
  suavização roda. A janela de 1 s foi escolhida pelo SoccerMap em outro tipo de dado e ainda não
  foi conferida contra GPS.
- **Medidas do campo:** a câmera do treino está calibrada com o padrão oficial, 105 × 68 m.
  Se o campo real for diferente, distâncias e velocidades saem proporcionalmente erradas:
  coloque as medidas certas em `COMPRIMENTO_M` e `LARGURA_M`.
