"""Detecção e rastreamento de objetos por cor (segmentação no espaço HSV)."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from visao.quadro import validar_quadro

# Faixas HSV do OpenCV: H de 0 a 179, S e V de 0 a 255.
# O vermelho fica nas duas pontas do círculo de matiz, por isso tem duas faixas.
Faixa = tuple[tuple[int, int, int], tuple[int, int, int]]

CORES: dict[str, list[Faixa]] = {
    "vermelho": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "laranja": [((11, 120, 90), (24, 255, 255))],
    "amarelo": [((25, 100, 100), (35, 255, 255))],
    "verde": [((40, 70, 60), (85, 255, 255))],
    "azul": [((95, 120, 60), (130, 255, 255))],
}


@dataclass(frozen=True)
class Deteccao:
    """Objeto encontrado: centroide, raio do círculo envolvente, área do contorno e caixa."""

    centro: tuple[int, int]
    raio: int
    area: float
    caixa: tuple[int, int, int, int]  # x, y, largura, altura


def validar_faixas(faixas: object) -> list[Faixa]:
    """Check custom HSV ranges (e.g. from a config file or calibration) and return them as tuples.

    Each range is ``((h, s, v), (h, s, v))`` with H in 0..179, S and V in 0..255 and low <= high.
    """
    if not isinstance(faixas, list | tuple) or not faixas:
        raise ValueError("faixas must be a non-empty list of ((h, s, v), (h, s, v)) ranges")
    limites = (179, 255, 255)
    validas: list[Faixa] = []
    for faixa in faixas:
        try:
            baixo, alto = (tuple(int(v) for v in ponto) for ponto in faixa)
        except (TypeError, ValueError):
            raise ValueError(f"invalid HSV range {faixa!r}: expected ((h, s, v), (h, s, v))") from None
        if len(baixo) != 3 or len(alto) != 3:
            raise ValueError(f"invalid HSV range {faixa!r}: each end needs 3 values (h, s, v)")
        for b, a, limite, nome in zip(baixo, alto, limites, "HSV", strict=True):
            if not 0 <= b <= a <= limite:
                raise ValueError(
                    f"invalid HSV range {faixa!r}: {nome} must satisfy 0 <= low <= high <= {limite}"
                )
        validas.append((baixo, alto))  # type: ignore[arg-type]
    return validas


def _faixas_da_cor(cor: str, faixas: list[Faixa] | None) -> list[Faixa]:
    if faixas is not None:
        return validar_faixas(faixas)
    _validar_cor(cor)
    return CORES[cor]


def mascara_da_cor(frame_bgr: np.ndarray, cor: str, faixas: list[Faixa] | None = None) -> np.ndarray:
    """Máscara binária (0/255) dos pixels da cor, já sem ruído.

    ``faixas`` replaces the built-in ranges of ``cor`` (custom or calibrated colors); in that case
    ``cor`` is just a label.

    Raises:
        ValueError: cor desconhecida ou quadro que não é uma imagem BGR válida.
    """
    faixas = _faixas_da_cor(cor, faixas)
    frame_bgr = validar_quadro(frame_bgr)

    # Desfoque antes da conversão reduz ruído do sensor da câmera
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mascara = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for baixo, alto in faixas:
        mascara |= cv2.inRange(hsv, np.array(baixo), np.array(alto))

    # Abertura remove pontinhos isolados; fechamento tapa buracos dentro do objeto
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo, iterations=2)
    return cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo, iterations=2)


def _validar_cor(cor: str) -> None:
    if cor not in CORES:
        raise ValueError(f"Cor desconhecida: {cor}. Opções: {', '.join(CORES)}")


def detectar(
    frame_bgr: np.ndarray, cor: str, area_minima: float = 150.0, faixas: list[Faixa] | None = None
) -> Deteccao | None:
    """Maior objeto da cor no quadro, ou None se não houver nada grande o bastante."""
    todas = detectar_todos(frame_bgr, cor, area_minima, faixas)
    return todas[0] if todas else None


def detectar_todos(
    frame_bgr: np.ndarray, cor: str, area_minima: float = 150.0, faixas: list[Faixa] | None = None
) -> list[Deteccao]:
    """Every object of the color with at least ``area_minima`` pixels, largest first."""
    if area_minima < 0:
        raise ValueError("area_minima não pode ser negativa")
    contornos, _ = cv2.findContours(
        mascara_da_cor(frame_bgr, cor, faixas), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    com_area = [(cv2.contourArea(c), c) for c in contornos]
    com_area = [(area, c) for area, c in com_area if area >= area_minima]
    com_area.sort(key=lambda par: par[0], reverse=True)
    return [_deteccao(contorno, area) for area, contorno in com_area]


def _deteccao(contorno: np.ndarray, area: float) -> Deteccao:
    momentos = cv2.moments(contorno)
    (cx, cy), raio = cv2.minEnclosingCircle(contorno)
    if momentos["m00"] > 0:
        centro = (int(momentos["m10"] / momentos["m00"]), int(momentos["m01"] / momentos["m00"]))
    else:
        # Contorno degenerado (uma linha de 1 px tem área zero): com area_minima=0 ele passava
        # pelo filtro e a divisão pelos momentos estourava. Usa o centro do círculo envolvente.
        centro = (int(cx), int(cy))
    return Deteccao(centro=centro, raio=int(raio), area=area, caixa=cv2.boundingRect(contorno))


class Rastreador:
    """Acompanha o objeto quadro a quadro e guarda o rastro das últimas posições.

    Se o objeto some por mais de `perdas_maximas` quadros seguidos, o rastro é apagado:
    assim, quando ele reaparece em outro lugar, não é desenhada uma linha "teleportando"
    da posição antiga para a nova. Falhas curtas (oclusão rápida, borrão) mantêm o rastro.

    `area_minima` (em pixels) descarta manchas pequenas; diminua para objetos distantes
    da câmera, aumente em cenas com muito ruído da mesma cor.
    """

    def __init__(
        self,
        cor: str,
        tamanho_rastro: int = 32,
        perdas_maximas: int = 10,
        area_minima: float = 150.0,
        faixas: list[Faixa] | None = None,
    ):
        self.faixas = _faixas_da_cor(cor, faixas)
        if area_minima < 0:
            raise ValueError("area_minima não pode ser negativa")
        if tamanho_rastro < 1:
            raise ValueError(f"tamanho_rastro deve ser >= 1 (recebido {tamanho_rastro})")
        if perdas_maximas < 0:
            raise ValueError(f"perdas_maximas não pode ser negativo (recebido {perdas_maximas})")
        self.cor = cor
        self.area_minima = area_minima
        self.rastro: deque[tuple[int, int]] = deque(maxlen=tamanho_rastro)
        self.perdas_maximas = perdas_maximas
        self.perdas_seguidas = 0

    def atualizar(self, frame_bgr: np.ndarray) -> Deteccao | None:
        """Detecta o objeto no quadro e atualiza o rastro. Devolve a detecção (ou None)."""
        deteccao = detectar(frame_bgr, self.cor, self.area_minima, self.faixas)
        if deteccao is None:
            self.perdas_seguidas += 1
            if self.perdas_seguidas > self.perdas_maximas:
                self.rastro.clear()
        else:
            self.perdas_seguidas = 0
            self.rastro.appendleft(deteccao.centro)
        return deteccao

    def reiniciar(self) -> None:
        """Apaga o rastro e o contador de perdas (ex.: ao trocar de cena ou de câmera)."""
        self.rastro.clear()
        self.perdas_seguidas = 0

    @property
    def velocidade(self) -> tuple[float, float] | None:
        """Deslocamento médio em px/quadro nas últimas posições (x, y), ou None com menos de 2 pontos.

        Útil para o robô antecipar para onde o objeto vai, e não só onde ele está.
        """
        pontos = list(self.rastro)[:5]
        if len(pontos) < 2:
            return None
        (x_novo, y_novo), (x_antigo, y_antigo) = pontos[0], pontos[-1]
        passos = len(pontos) - 1
        return ((x_novo - x_antigo) / passos, (y_novo - y_antigo) / passos)

    def desenhar(self, frame_bgr: np.ndarray, deteccao: Deteccao | None) -> np.ndarray:
        """Cópia do quadro com o rastro, a caixa e o centro do objeto desenhados."""
        saida = validar_quadro(frame_bgr).copy()
        pontos = list(self.rastro)
        for i in range(1, len(pontos)):
            espessura = max(1, int(6 * (1 - i / len(pontos))))
            cv2.line(saida, pontos[i - 1], pontos[i], (0, 255, 255), espessura)

        if deteccao is not None:
            x, y, w, h = deteccao.caixa
            cv2.rectangle(saida, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(saida, deteccao.centro, 4, (0, 0, 255), -1)
            texto = f"{self.cor} ({deteccao.centro[0]}, {deteccao.centro[1]})"
            cv2.putText(saida, texto, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(
                saida, "objeto nao encontrado", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
        return saida
