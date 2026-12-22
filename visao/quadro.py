"""Validação dos quadros recebidos pelos módulos de visão.

Sem esta checagem, um quadro em escala de cinza, vazio ou com outro tipo de dado chega até o
OpenCV e volta como um ``cv2.error`` difícil de entender (ou, pior, como "nada encontrado").
"""

import cv2
import numpy as np


def validar_quadro(quadro: object, aceita_cinza: bool = False) -> np.ndarray:
    """Confere o quadro e devolve uma versão BGR (ou cinza, se permitido) pronta para o OpenCV.

    Aceita imagens ``uint8`` com 3 canais (BGR) ou 4 canais (BGRA, ex.: PNG com transparência,
    convertida para BGR). Com ``aceita_cinza=True``, imagens 2-D em escala de cinza também passam.

    Raises:
        TypeError: se não for um ``np.ndarray`` ``uint8``.
        ValueError: se estiver vazio ou com um formato/quantidade de canais não suportado.
    """
    if not isinstance(quadro, np.ndarray):
        raise TypeError(f"o quadro deve ser um numpy.ndarray, não {type(quadro).__name__}")
    if quadro.dtype != np.uint8:
        raise TypeError(f"o quadro deve ser uint8 (0 a 255), não {quadro.dtype}")
    if quadro.size == 0:
        raise ValueError("o quadro está vazio")
    if quadro.ndim == 2:
        if aceita_cinza:
            return quadro
        raise ValueError("o quadro está em escala de cinza; a detecção por cor precisa de uma imagem BGR")
    if quadro.ndim == 3 and quadro.shape[2] == 3:
        return quadro
    if quadro.ndim == 3 and quadro.shape[2] == 4:
        return cv2.cvtColor(quadro, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"formato de quadro não suportado: {quadro.shape} (esperado altura x largura x 3)")
