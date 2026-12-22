"""Multi-object tracking with persistent IDs (centroid tracker with motion prediction).

``Rastreador`` in ``visao.cores`` follows the single largest object. Here every object of the color
gets an ID that stays the same while it moves, so a robot can tell "ball 1" from "ball 2":

1. detect every blob of the color (``cores.detectar_todos``)
2. predict where each known object should be now, assuming it keeps its last velocity
3. match predictions to detections, closest pairs first, ignoring pairs farther than
   ``distancia_maxima`` pixels (greedy assignment: optimal for well separated objects and O(n log n))
4. unmatched detections become new IDs; objects unseen for more than ``perdas_maximas`` frames are
   dropped, and their IDs are never reused
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from visao.cores import Deteccao, Faixa, _faixas_da_cor, detectar_todos
from visao.quadro import validar_quadro

# Distinct BGR colors for drawing the IDs
PALETA = [(255, 120, 0), (0, 200, 255), (200, 0, 200), (0, 220, 0), (0, 90, 255), (255, 255, 0)]


@dataclass
class Trilha:
    """One tracked object: its ID, last detection, recent positions and how long it has been unseen."""

    id: int
    deteccao: Deteccao
    rastro: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))
    perdas: int = 0
    quadros_vistos: int = 1

    @property
    def velocidade(self) -> tuple[float, float]:
        """Displacement per frame between the last two positions (0, 0 with a single point)."""
        if len(self.rastro) < 2:
            return (0.0, 0.0)
        (x1, y1), (x0, y0) = self.rastro[0], self.rastro[1]
        return (float(x1 - x0), float(y1 - y0))

    def previsao(self) -> tuple[float, float]:
        """Where the object should be now, counting the frames it has been missing."""
        vx, vy = self.velocidade
        x, y = self.rastro[0]
        passos = self.perdas + 1
        return (x + vx * passos, y + vy * passos)


class RastreadorMulti:
    """Tracks every object of one color and keeps an ID per object."""

    def __init__(
        self,
        cor: str,
        area_minima: float = 150.0,
        distancia_maxima: float = 80.0,
        perdas_maximas: int = 10,
        tamanho_rastro: int = 32,
        faixas: list[Faixa] | None = None,
    ):
        if area_minima < 0:
            raise ValueError("area_minima cannot be negative")
        if distancia_maxima <= 0:
            raise ValueError(f"distancia_maxima must be positive (got {distancia_maxima})")
        if perdas_maximas < 0:
            raise ValueError(f"perdas_maximas cannot be negative (got {perdas_maximas})")
        if tamanho_rastro < 1:
            raise ValueError(f"tamanho_rastro must be >= 1 (got {tamanho_rastro})")
        self.cor = cor
        self.faixas = _faixas_da_cor(cor, faixas)
        self.area_minima = area_minima
        self.distancia_maxima = distancia_maxima
        self.perdas_maximas = perdas_maximas
        self.tamanho_rastro = tamanho_rastro
        self.trilhas: dict[int, Trilha] = {}
        self._proximo_id = 1

    def atualizar(self, frame_bgr: np.ndarray) -> dict[int, Deteccao]:
        """Process one frame and return the objects seen in it, by ID."""
        deteccoes = detectar_todos(frame_bgr, self.cor, self.area_minima, self.faixas)

        pares = []
        for id_, trilha in self.trilhas.items():
            px, py = trilha.previsao()
            for indice, deteccao in enumerate(deteccoes):
                distancia = math.hypot(deteccao.centro[0] - px, deteccao.centro[1] - py)
                if distancia <= self.distancia_maxima:
                    pares.append((distancia, id_, indice))
        pares.sort()

        visiveis: dict[int, Deteccao] = {}
        usados: set[int] = set()
        for _distancia, id_, indice in pares:
            if id_ in visiveis or indice in usados:
                continue
            trilha = self.trilhas[id_]
            trilha.deteccao = deteccoes[indice]
            trilha.rastro.appendleft(deteccoes[indice].centro)
            trilha.perdas = 0
            trilha.quadros_vistos += 1
            visiveis[id_] = deteccoes[indice]
            usados.add(indice)

        for id_ in list(self.trilhas):
            if id_ not in visiveis:
                self.trilhas[id_].perdas += 1
                if self.trilhas[id_].perdas > self.perdas_maximas:
                    del self.trilhas[id_]

        for indice, deteccao in enumerate(deteccoes):
            if indice not in usados:
                id_ = self._proximo_id
                self._proximo_id += 1
                trilha = Trilha(id_, deteccao, deque([deteccao.centro], maxlen=self.tamanho_rastro))
                self.trilhas[id_] = trilha
                visiveis[id_] = deteccao
        return dict(sorted(visiveis.items()))

    def reiniciar(self) -> None:
        """Forget every object (IDs keep counting up, so old IDs never come back)."""
        self.trilhas.clear()

    def desenhar(self, frame_bgr: np.ndarray, visiveis: dict[int, Deteccao]) -> np.ndarray:
        """Copy of the frame with each object's ID, box and trail in its own color."""
        saida = validar_quadro(frame_bgr).copy()
        for id_, trilha in self.trilhas.items():
            cor = PALETA[(id_ - 1) % len(PALETA)]
            pontos = list(trilha.rastro)
            for i in range(1, len(pontos)):
                cv2.line(saida, pontos[i - 1], pontos[i], cor, max(1, int(4 * (1 - i / len(pontos)))))
            if id_ in visiveis:
                x, y, w, h = visiveis[id_].caixa
                cv2.rectangle(saida, (x, y), (x + w, y + h), cor, 2)
                cv2.putText(saida, f"#{id_}", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
        cv2.putText(
            saida,
            f"{len(visiveis)} objeto(s) {self.cor}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (30, 30, 30),
            2,
        )
        return saida
