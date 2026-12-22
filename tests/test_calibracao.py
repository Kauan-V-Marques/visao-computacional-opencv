import cv2
import numpy as np
import pytest

from visao import calibracao, cores, sintetico
from visao.demo import ROI_ROXO, ROXO_BGR, quadro_calibracao


def roi_da_bola(centro, raio=22):
    x, y = centro
    lado = int(raio * 1.2)
    return (x - lado // 2, y - lado // 2, lado, lado)


@pytest.mark.parametrize("cor", ["vermelho", "laranja", "amarelo", "verde", "azul"])
def test_calibracao_encontra_a_bola_de_cada_cor(cor):
    centro = (200, 160)
    foto = sintetico.quadro_com_bola(centro, cor=cor, distrator=None)

    faixas = calibracao.calibrar_faixas(foto, roi_da_bola(centro))

    # The calibrated ranges detect the ball in a new frame at another position
    outro = sintetico.quadro_com_bola((330, 250), cor=cor, distrator=None, semente=3)
    deteccao = cores.detectar(outro, "calibrada", faixas=faixas)
    assert deteccao is not None
    assert abs(deteccao.centro[0] - 330) <= 2 and abs(deteccao.centro[1] - 250) <= 2


def test_calibracao_ignora_o_fundo_cinza_dentro_do_roi():
    centro = (200, 160)
    foto = sintetico.quadro_com_bola(centro, cor="verde", distrator=None)
    # ROI bigger than the ball: the corners are gray background
    faixas = calibracao.calibrar_faixas(foto, (170, 130, 60, 60))

    assert len(faixas) == 1
    (h_baixo, s_baixo, _), (h_alto, _, _) = faixas[0]
    assert h_baixo <= 60 <= h_alto  # green
    assert s_baixo >= 30  # gray (S close to 0) stays out
    assert cores.detectar(sintetico.fundo(), "x", faixas=faixas) is None


def test_vermelho_que_cruza_o_zero_gera_duas_faixas():
    foto = sintetico.fundo()
    # Left half hue ~176, right half hue ~3: the same red, on both sides of 0/179
    cv2.rectangle(foto, (100, 100), (130, 160), (60, 20, 210), -1)
    cv2.rectangle(foto, (131, 100), (160, 160), (20, 40, 210), -1)

    faixas = calibracao.calibrar_faixas(foto, (100, 100, 60, 60), margem_matiz=3)

    assert len(faixas) == 2
    assert {faixas[0][0][0], faixas[1][1][0]} >= {0, 179} or {faixas[0][1][0], faixas[1][0][0]} >= {179, 0}
    assert calibracao.cobertura(foto, (100, 100, 60, 60), faixas) > 0.95


def test_objeto_sem_cor_embutida_e_detectado_apos_calibrar():
    foto = quadro_calibracao()
    # None of the built-in colors finds the purple ball
    assert all(cores.detectar(foto, cor) is None or cor == "azul" for cor in cores.CORES)
    assert cores.detectar(foto, "azul").centro != (150, 190)

    faixas = calibracao.calibrar_faixas(foto, ROI_ROXO)

    deteccao = cores.detectar(foto, "roxo", faixas=faixas)
    assert deteccao is not None and abs(deteccao.centro[0] - 150) <= 2
    assert calibracao.cobertura(foto, ROI_ROXO, faixas) > 0.95
    assert ROXO_BGR  # documented constant used by the demo


def test_roi_so_com_fundo_e_recusado():
    with pytest.raises(ValueError, match="saturated pixels"):
        calibracao.calibrar_faixas(sintetico.fundo(), (10, 10, 40, 40))


@pytest.mark.parametrize("roi", [(-1, 0, 10, 10), (0, 0, 0, 10), (470, 350, 20, 20)])
def test_roi_fora_da_imagem_e_recusado(roi):
    with pytest.raises(ValueError, match="outside"):
        calibracao.calibrar_faixas(sintetico.fundo(), roi)


@pytest.mark.parametrize(
    "opcoes", [{"percentis": (95, 5)}, {"percentis": (0, 101)}, {"margem_matiz": -1}, {"margem_sv": -1}]
)
def test_parametros_invalidos(opcoes):
    foto = sintetico.quadro_com_bola((200, 160), distrator=None)
    with pytest.raises(ValueError):
        calibracao.calibrar_faixas(foto, roi_da_bola((200, 160)), **opcoes)


def test_matiz_espalhado_pelo_circulo_todo_continua_coberto():
    foto = sintetico.fundo()
    for i, hue in enumerate(range(0, 180, 15)):
        hsv = np.uint8([[[hue, 255, 220]]])
        cor = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        cv2.rectangle(foto, (100 + 10 * i, 100), (109 + 10 * i, 160), cor, -1)

    roi = (100, 100, 120, 60)
    faixas = calibracao.calibrar_faixas(foto, roi, percentis=(0, 100))

    # Hues all around the circle: the ranges must still cover every sampled pixel
    assert calibracao.cobertura(foto, roi, faixas) > 0.98


def test_cobertura_zero_sem_pixels_saturados():
    assert calibracao.cobertura(sintetico.fundo(), (0, 0, 30, 30), [((0, 0, 0), (179, 255, 255))]) == 0.0


def test_faixas_para_toml():
    trecho = calibracao.faixas_para_toml("bola_1", [((1, 2, 3), (4, 5, 6)), ((7, 8, 9), (10, 11, 12))])
    assert trecho == "[cores.bola_1]\nfaixas = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]\n"
    with pytest.raises(ValueError):
        calibracao.faixas_para_toml("bola azul", [((1, 2, 3), (4, 5, 6))])
