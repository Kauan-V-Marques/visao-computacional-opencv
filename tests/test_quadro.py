import numpy as np
import pytest

from visao import cores, linha, sintetico
from visao.quadro import validar_quadro


def test_quadro_bgr_passa_sem_copia():
    quadro = sintetico.fundo()

    assert validar_quadro(quadro) is quadro


def test_bgra_e_convertido_para_bgr():
    quadro = np.dstack([sintetico.fundo(), np.full((360, 480), 255, np.uint8)])

    assert validar_quadro(quadro).shape == (360, 480, 3)


@pytest.mark.parametrize(
    ("quadro", "erro", "mensagem"),
    [
        ([[0, 0], [0, 0]], TypeError, "numpy"),
        (np.zeros((10, 10, 3), np.float32), TypeError, "uint8"),
        (np.zeros((0, 0, 3), np.uint8), ValueError, "vazio"),
        (np.zeros((10, 10), np.uint8), ValueError, "cinza"),
        (np.zeros((10, 10, 2), np.uint8), ValueError, "não suportado"),
    ],
)
def test_quadros_invalidos_geram_erro_claro(quadro, erro, mensagem):
    with pytest.raises(erro, match=mensagem):
        validar_quadro(quadro)


def test_deteccao_por_cor_recusa_imagem_cinza_com_mensagem_clara():
    with pytest.raises(ValueError, match="BGR"):
        cores.detectar(np.zeros((100, 100), np.uint8), "azul")


def test_leitura_de_linha_aceita_imagem_cinza():
    import cv2

    colorido = sintetico.quadro_com_linha(deslocamento=0.3)
    cinza = cv2.cvtColor(colorido, cv2.COLOR_BGR2GRAY)

    leitura = linha.ler_linha(cinza)

    assert leitura.erro == pytest.approx(linha.ler_linha(colorido).erro, abs=0.02)
    assert linha.desenhar(cinza, leitura).shape == colorido.shape


def test_quadro_vazio_na_leitura_de_linha():
    with pytest.raises(ValueError, match="vazio"):
        linha.ler_linha(np.zeros((0, 0, 3), np.uint8))
