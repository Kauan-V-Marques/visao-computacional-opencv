"""HSV calibration: learn the color ranges of an object from a sample region of a photo.

The built-in ranges in ``visao.cores.CORES`` work for saturated toy colors under good light. A real
object under a real lamp rarely matches them, and tuning six numbers by hand is slow. Here the user
draws (or types) a rectangle around the object and the ranges are computed from its pixels:

1. only saturated pixels count, so the gray background inside the rectangle is ignored
2. hue is an **angle** (0 and 179 are neighbors), so it is centered on its circular mean before the
   percentiles are taken; a red object that straddles 0/179 produces two ranges, like the built-in red
3. the 5th-95th percentiles plus a margin become the range, which tolerates noise and shading

The result can be saved as a TOML snippet and loaded with ``--config`` (see ``visao.config``).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from visao.cores import Faixa
from visao.quadro import validar_quadro

Roi = tuple[int, int, int, int]  # x, y, width, height


def recortar(frame_bgr: np.ndarray, roi: Roi) -> np.ndarray:
    """The ``roi`` part of the frame; the rectangle must lie inside the image."""
    quadro = validar_quadro(frame_bgr)
    x, y, largura, altura = roi
    altura_img, largura_img = quadro.shape[:2]
    if largura <= 0 or altura <= 0 or x < 0 or y < 0 or x + largura > largura_img or y + altura > altura_img:
        raise ValueError(f"ROI {roi} is outside the {largura_img}x{altura_img} image")
    return quadro[y : y + altura, x : x + largura]


def _media_circular(matizes: np.ndarray) -> float:
    """Circular mean of OpenCV hues (0..179 maps to 0..358 degrees)."""
    angulos = matizes.astype(np.float64) * (2 * math.pi / 180)
    media = math.atan2(np.sin(angulos).mean(), np.cos(angulos).mean())
    return (media * 180 / (2 * math.pi)) % 180


def calibrar_faixas(
    frame_bgr: np.ndarray,
    roi: Roi,
    saturacao_minima: int = 60,
    margem_matiz: int = 6,
    margem_sv: int = 40,
    percentis: tuple[float, float] = (5, 95),
    pixels_minimos: int = 30,
) -> list[Faixa]:
    """HSV ranges that cover the colored object inside ``roi``.

    Returns one range, or two when the hue wraps around 0/179 (reds).

    Raises:
        ValueError: the ROI is outside the image or has fewer than ``pixels_minimos`` saturated pixels
            (e.g. it only contains background).
    """
    baixo_pct, alto_pct = percentis
    if not 0 <= baixo_pct < alto_pct <= 100:
        raise ValueError(f"percentiles must satisfy 0 <= low < high <= 100 (got {percentis})")
    if margem_matiz < 0 or margem_sv < 0:
        raise ValueError("margins cannot be negative")

    recorte = cv2.GaussianBlur(recortar(frame_bgr, roi), (5, 5), 0)
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    cor = hsv[hsv[:, 1] >= saturacao_minima]
    if len(cor) < pixels_minimos:
        raise ValueError(
            f"only {len(cor)} saturated pixels in ROI {roi}; draw the rectangle over the colored object"
        )

    # Rotate the hues so their circular mean sits at 90: no sample is split across 0/179 anymore
    media = _media_circular(cor[:, 0])
    rotacionado = (cor[:, 0].astype(np.float64) - media + 90) % 180
    h_baixo = np.percentile(rotacionado, baixo_pct) - margem_matiz + media - 90
    h_alto = np.percentile(rotacionado, alto_pct) + margem_matiz + media - 90

    def limite_sv(canal: int) -> tuple[int, int]:
        baixo = np.percentile(cor[:, canal], baixo_pct) - margem_sv
        alto = np.percentile(cor[:, canal], alto_pct) + margem_sv
        return int(np.clip(baixo, 0, 255)), int(np.clip(alto, 0, 255))

    s_baixo, s_alto = limite_sv(1)
    s_baixo = max(s_baixo, saturacao_minima // 2)  # never accept the gray background
    v_baixo, v_alto = limite_sv(2)

    h_baixo, h_alto = math.floor(h_baixo), math.ceil(h_alto)
    if h_alto - h_baixo >= 179:
        return [((0, s_baixo, v_baixo), (179, s_alto, v_alto))]
    if h_baixo < 0:
        return [
            ((0, s_baixo, v_baixo), (h_alto, s_alto, v_alto)),
            ((180 + h_baixo, s_baixo, v_baixo), (179, s_alto, v_alto)),
        ]
    if h_alto > 179:
        return [
            ((h_baixo, s_baixo, v_baixo), (179, s_alto, v_alto)),
            ((0, s_baixo, v_baixo), (h_alto - 180, s_alto, v_alto)),
        ]
    return [((h_baixo, s_baixo, v_baixo), (h_alto, s_alto, v_alto))]


def cobertura(frame_bgr: np.ndarray, roi: Roi, faixas: list[Faixa]) -> float:
    """Fraction of the saturated ROI pixels that fall inside ``faixas`` (1.0 = all of them)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(recortar(frame_bgr, roi), (5, 5), 0), cv2.COLOR_BGR2HSV)
    mascara = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for baixo, alto in faixas:
        mascara |= cv2.inRange(hsv, np.array(baixo), np.array(alto))
    saturados = hsv[..., 1] >= 60
    if not saturados.any():
        return 0.0
    return float((mascara[saturados] > 0).mean())


def faixas_para_toml(nome: str, faixas: list[Faixa]) -> str:
    """TOML snippet for a config file::

    [cores.bola]
    faixas = [[[0, 120, 70], [10, 255, 255]]]
    """
    if not nome.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"color name {nome!r} must use only letters, digits, '-' or '_'")
    itens = ", ".join(f"[[{b[0]}, {b[1]}, {b[2]}], [{a[0]}, {a[1]}, {a[2]}]]" for b, a in faixas)
    return f"[cores.{nome}]\nfaixas = [{itens}]\n"


def ajustar_interativo(
    frame_bgr: np.ndarray, faixa_inicial: Faixa | None = None
) -> Faixa:  # pragma: no cover
    """Tune one HSV range with OpenCV trackbars, watching the mask live. Enter/Esc returns it.

    Needs a display; the automatic ``calibrar_faixas`` is the testable path.
    """
    janela = "calibrar (Enter para confirmar)"
    (hb, sb, vb), (ha, sa, va) = faixa_inicial or ((0, 60, 60), (179, 255, 255))
    cv2.namedWindow(janela)
    for nome, valor, maximo in [
        ("H min", hb, 179), ("S min", sb, 255), ("V min", vb, 255),
        ("H max", ha, 179), ("S max", sa, 255), ("V max", va, 255),
    ]:  # fmt: skip
        cv2.createTrackbar(nome, janela, valor, maximo, lambda _valor: None)
    hsv = cv2.cvtColor(validar_quadro(frame_bgr), cv2.COLOR_BGR2HSV)
    try:
        while True:
            baixo = tuple(cv2.getTrackbarPos(n, janela) for n in ("H min", "S min", "V min"))
            alto = tuple(cv2.getTrackbarPos(n, janela) for n in ("H max", "S max", "V max"))
            mascara = cv2.inRange(hsv, np.array(baixo), np.array(alto))
            cv2.imshow(janela, np.hstack([frame_bgr, cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)]))
            if cv2.waitKey(30) & 0xFF in (13, 27):
                return baixo, alto  # type: ignore[return-value]
    finally:
        cv2.destroyWindow(janela)
