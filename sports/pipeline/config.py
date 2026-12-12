"""
Ajustes do pipeline. Os nomes ficam em português porque são os mesmos da
célula de ajustes do notebook e do arquivo `ajustes.json` da linha de comando.
"""
import json
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional

CALIBRACAO_PADRAO = ("https://raw.githubusercontent.com/rodrigodezordi/sports/main/"
                     "examples/soccer/calibracao/campo_treino.json")


@dataclass
class PipelineConfig:
    # --- jogo e trecho ---
    nome_jogo: str = "Meu jogo"
    inicio_seg: float = 0
    fim_seg: Optional[float] = None

    # --- detecção ---
    confianca: float = 0.3
    tamanho_imagem: int = 1280
    ignorar_fora_do_campo: bool = True
    margem_m: float = 0.5

    # --- campo ---
    # "camera_fixa": calibração feita na imagem da câmera do campo de treino, que
    #                acompanha a câmera quando ela gira ou dá zoom;
    # "modelo":      o modelo de linhas do tutorial (só funciona com imagem de TV).
    calibracao: str = "camera_fixa"
    arq_calibracao: str = CALIBRACAO_PADRAO
    comprimento_m: Optional[float] = 105
    largura_m: Optional[float] = 68
    inverter_lados: bool = False
    inverter_cima_baixo: bool = False

    # --- times ---
    times_por: str = "cor"          # "cor" ou "siglip"
    tem_arbitro: bool = True
    cores: List[str] = field(default_factory=lambda: ["#00BFFF", "#FF1493", "#FFD700"])

    # --- qualidade x velocidade ---
    pular_quadros: int = 1
    calibrar_a_cada: int = 1
    classificar_id_vezes: int = 1000
    posicoes_por_seg: float = 10    # posições gravadas por segundo para as métricas

    # --- vídeo marcado ---
    gerar_video: bool = True
    qualidade_video: int = 20       # CRF do H.264 (menor = mais nítido)
    radar_tamanho: float = 0.33
    radar_canto: str = "direita"
    recortes_chutes: bool = True    # 3 s de vídeo de cada finalização

    # --- retomada ---
    bloco_seg: float = 60

    # --- análise ---
    dados_por_seg: float = 5        # posições por segundo no arquivo do Soccer Scouting
    vel_max_ms: float = 11.0        # acima disso é erro (troca de ID ou salto da calibração)
    sprint_kmh: float = 25.0
    min_rastro_seg: float = 1.0     # IDs vistos por menos tempo são descartados
    suavizar_seg: float = 0.4
    raio_posse_m: float = 2.5

    @classmethod
    def rapido(cls, **kw) -> "PipelineConfig":
        """~4x mais rápido, com vídeo menos fluido e mais erros de cor."""
        base = dict(pular_quadros=2, calibrar_a_cada=5, classificar_id_vezes=5)
        base.update(kw)
        return cls(**base)

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError("ajustes desconhecidos: " + ", ".join(unknown))
        return cls(**d)

    @classmethod
    def from_json(cls, path: str) -> "PipelineConfig":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, ensure_ascii=False)

    def slug(self) -> str:
        return "".join(ch if ch.isalnum() else "-" for ch in self.nome_jogo.lower()).strip("-") or "jogo"

    def validate(self) -> None:
        if self.calibracao not in ("camera_fixa", "modelo"):
            raise ValueError('calibracao deve ser "camera_fixa" ou "modelo"')
        if self.times_por not in ("cor", "siglip"):
            raise ValueError('times_por deve ser "cor" ou "siglip"')
        if self.radar_canto not in ("direita", "esquerda"):
            raise ValueError('radar_canto deve ser "direita" ou "esquerda"')
        if self.pular_quadros < 1 or self.calibrar_a_cada < 1:
            raise ValueError("pular_quadros e calibrar_a_cada devem ser 1 ou mais")
