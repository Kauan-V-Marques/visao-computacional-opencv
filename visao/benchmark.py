"""Latency and FPS benchmark of the vision pipeline on synthetic frames.

A robot loop has a time budget: at 30 FPS each frame must be processed in under 33 ms, including
capture and control. This module measures how long each task takes per frame at common camera
resolutions, so you can pick a resolution (or know you need a smaller one) before going to the robot.

Each task runs on a sequence of different frames (so caches don't flatter the result), after a few
warm-up frames, timed with ``time.perf_counter``. The report shows the mean, median and 95th
percentile latency and the FPS that the mean allows. Numbers depend on the machine: compare them
with each other, not with someone else's laptop.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from visao import cores, linha, multi, sintetico

RESOLUCOES_PADRAO = ((320, 240), (640, 480), (1280, 720))


@dataclass(frozen=True)
class Resultado:
    """Timing of one task at one resolution, in milliseconds per frame."""

    tarefa: str
    resolucao: str
    quadros: int
    media_ms: float
    p50_ms: float
    p95_ms: float
    fps: float


def ler_resolucao(texto: str) -> tuple[int, int]:
    """Parse ``"640x480"`` into ``(640, 480)``."""
    try:
        largura, altura = (int(parte) for parte in texto.lower().split("x"))
    except ValueError:
        raise ValueError(f"resolution must look like 640x480 (got {texto!r})") from None
    if not (16 <= largura <= 7680 and 16 <= altura <= 4320):
        raise ValueError(f"resolution out of range: {texto}")
    return largura, altura


def percentil(valores: Sequence[float], p: float) -> float:
    """Percentile with linear interpolation (same as ``numpy.percentile``)."""
    return float(np.percentile(np.asarray(valores, dtype=np.float64), p))


def cronometrar(
    funcao: Callable[[np.ndarray], object], quadros: Sequence[np.ndarray], aquecimento: int = 3
) -> list[float]:
    """Milliseconds spent by ``funcao`` on each frame, after ``aquecimento`` untimed calls."""
    if not quadros:
        raise ValueError("no frames to time")
    for quadro in quadros[:aquecimento]:
        funcao(quadro)
    tempos = []
    for quadro in quadros:
        inicio = time.perf_counter()
        funcao(quadro)
        tempos.append((time.perf_counter() - inicio) * 1000)
    return tempos


def _redimensionar(quadros: list[np.ndarray], resolucao: tuple[int, int]) -> list[np.ndarray]:
    return [cv2.resize(q, resolucao, interpolation=cv2.INTER_LINEAR) for q in quadros]


def _tarefas(resolucao: tuple[int, int]) -> dict[str, Callable[[np.ndarray], object]]:
    # Minimum areas scale with the image so the same objects are found at every resolution
    escala = (resolucao[0] * resolucao[1]) / (480 * 360)
    area = 150 * escala
    rastreador = cores.Rastreador("vermelho", area_minima=area)
    rastreador_multi = multi.RastreadorMulti("verde", area_minima=area, distancia_maxima=80 * escala**0.5)
    pixels = max(1, int(40 * escala))
    return {
        "detectar cor": lambda q: cores.detectar(q, "vermelho", area_minima=area),
        "rastrear + desenhar": lambda q: rastreador.desenhar(q, rastreador.atualizar(q)),
        "multi-objeto (3 IDs)": lambda q: rastreador_multi.atualizar(q),
        "ler linha": lambda q: linha.ler_linha(q, pixels_minimos=pixels),
    }


def _cenas(quantidade: int) -> dict[str, list[np.ndarray]]:
    trajetoria = sintetico.trajetoria_bola(quantidade)
    multiplos = sintetico.cena_multiplos_objetos(quantidade)
    bola = [sintetico.quadro_com_bola(c, semente=i) for i, c in enumerate(trajetoria)]
    return {
        "detectar cor": bola,
        "rastrear + desenhar": bola,
        "multi-objeto (3 IDs)": [
            sintetico.quadro_com_bolas(list(gt.values()), semente=i) for i, gt in enumerate(multiplos)
        ],
        "ler linha": [
            sintetico.quadro_com_linha(deslocamento=0.4 * np.sin(i / 5), semente=i) for i in range(quantidade)
        ],
    }


def executar(
    resolucoes: Sequence[tuple[int, int]] = RESOLUCOES_PADRAO, quadros: int = 100
) -> list[Resultado]:
    """Time every task at every resolution over ``quadros`` different frames."""
    if quadros < 2:
        raise ValueError(f"quadros must be at least 2 (got {quadros})")
    cenas = _cenas(quadros)
    resultados = []
    for resolucao in resolucoes:
        for tarefa, funcao in _tarefas(resolucao).items():
            tempos = cronometrar(funcao, _redimensionar(cenas[tarefa], resolucao))
            media = statistics.fmean(tempos)
            resultados.append(
                Resultado(
                    tarefa=tarefa,
                    resolucao=f"{resolucao[0]}x{resolucao[1]}",
                    quadros=len(tempos),
                    media_ms=round(media, 3),
                    p50_ms=round(percentil(tempos, 50), 3),
                    p95_ms=round(percentil(tempos, 95), 3),
                    fps=round(1000 / media, 1) if media > 0 else float("inf"),
                )
            )
    return resultados


def tabela(resultados: Sequence[Resultado]) -> str:
    """Markdown table of the results, ready to paste in a README or an issue."""
    linhas = [
        "| task | resolution | mean (ms) | p50 (ms) | p95 (ms) | FPS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in resultados:
        tempos = f"{r.media_ms:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f}"
        linhas.append(f"| {r.tarefa} | {r.resolucao} | {tempos} | {r.fps:.0f} |")
    return "\n".join(linhas)


def para_json(resultados: Sequence[Resultado]) -> str:
    """Results as a JSON list (to compare runs or plot them)."""
    return json.dumps([asdict(r) for r in resultados], ensure_ascii=False, indent=2)
