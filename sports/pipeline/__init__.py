"""
Pipeline único de análise de desempenho por vídeo.

Junta o que estava espalhado nos notebooks (rastreamento, radar tático, times,
finalizações, mapas de calor, distância e velocidade, exportação para o Soccer
Scouting) num pacote só, usado igual pelo notebook do Colab e pela linha de
comando:

    python -m sports.pipeline analisar jogo.mp4 --saida resultados/meu-jogo
    python -m sports.pipeline relatorio resultados/meu-jogo

As métricas (`sports.pipeline.analytics`) não precisam de GPU nem de torch.
"""
from sports.pipeline.config import PipelineConfig
from sports.pipeline.runner import Pipeline, PipelineResult, build_report, load_tables, run_pipeline

__all__ = ["PipelineConfig", "Pipeline", "PipelineResult", "run_pipeline", "build_report", "load_tables"]
