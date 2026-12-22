import math

import pytest

from visao import cores, sintetico


def distancia(a, b):
    return math.dist(a, b)


@pytest.mark.parametrize("cor", ["vermelho", "laranja", "amarelo", "verde", "azul"])
def test_encontra_a_bola_de_cada_cor_na_posicao_certa(cor):
    centro = (150, 220)
    quadro = sintetico.quadro_com_bola(centro, cor=cor, distrator="azul" if cor != "azul" else "verde")

    deteccao = cores.detectar(quadro, cor)

    assert deteccao is not None
    assert distancia(deteccao.centro, centro) <= 2
    assert abs(deteccao.raio - 22) <= 3


def test_ignora_objeto_de_outra_cor():
    quadro = sintetico.quadro_com_bola((240, 180), cor="verde", distrator="azul")

    assert cores.detectar(quadro, "vermelho") is None


def test_vermelho_usa_as_duas_pontas_do_circulo_de_matiz():
    # Matiz ~175 (vermelho "puxado para o rosa") cai na segunda faixa
    quadro = sintetico.fundo()
    import cv2

    cv2.circle(quadro, (200, 150), 25, (70, 20, 200), -1)

    deteccao = cores.detectar(quadro, "vermelho")

    assert deteccao is not None
    assert distancia(deteccao.centro, (200, 150)) <= 2


def test_objeto_pequeno_demais_e_tratado_como_ruido():
    quadro = sintetico.quadro_com_bola((240, 180), raio=5, distrator=None)

    assert cores.detectar(quadro, "vermelho") is None


def test_cor_desconhecida_gera_erro_claro():
    with pytest.raises(ValueError, match="Cor desconhecida"):
        cores.mascara_da_cor(sintetico.fundo(), "roxo")


def test_rastreador_segue_a_trajetoria_e_guarda_o_rastro():
    rastreador = cores.Rastreador("vermelho", tamanho_rastro=10)
    trajetoria = sintetico.trajetoria_bola(30)

    for i, centro in enumerate(trajetoria):
        deteccao = rastreador.atualizar(sintetico.quadro_com_bola(centro, semente=i))
        assert deteccao is not None
        assert distancia(deteccao.centro, centro) <= 3

    assert len(rastreador.rastro) == 10
    assert distancia(rastreador.rastro[0], trajetoria[-1]) <= 3


def test_desenho_nao_altera_o_quadro_original():
    quadro = sintetico.quadro_com_bola((100, 100))
    copia = quadro.copy()
    rastreador = cores.Rastreador("vermelho")

    rastreador.desenhar(quadro, rastreador.atualizar(quadro))

    assert (quadro == copia).all()


def test_rastro_e_apagado_quando_o_objeto_some_por_muito_tempo():
    rastreador = cores.Rastreador("vermelho", perdas_maximas=3)
    rastreador.atualizar(sintetico.quadro_com_bola((100, 100)))

    for _ in range(4):
        assert rastreador.atualizar(sintetico.fundo()) is None
    rastreador.atualizar(sintetico.quadro_com_bola((380, 260)))

    assert len(rastreador.rastro) == 1
    assert distancia(rastreador.rastro[0], (380, 260)) <= 3


def test_falha_curta_mantem_o_rastro():
    rastreador = cores.Rastreador("vermelho", perdas_maximas=3)
    rastreador.atualizar(sintetico.quadro_com_bola((100, 100)))

    for _ in range(2):
        rastreador.atualizar(sintetico.fundo())
    rastreador.atualizar(sintetico.quadro_com_bola((110, 105)))

    assert len(rastreador.rastro) == 2


def test_rastreador_respeita_area_minima_configurada():
    import cv2

    quadro = sintetico.fundo()
    cv2.circle(quadro, (200, 150), 8, (0, 0, 220), -1)  # bola pequena, área ~200 px

    assert cores.Rastreador("vermelho", area_minima=1000).atualizar(quadro) is None
    assert cores.Rastreador("vermelho", area_minima=50).atualizar(quadro) is not None


def test_rastreador_valida_parametros():
    with pytest.raises(ValueError):
        cores.Rastreador("roxo")
    with pytest.raises(ValueError):
        cores.Rastreador("vermelho", area_minima=-1)


def test_contorno_sem_area_nao_divide_por_zero(monkeypatch):
    # Uma linha de 1 px tem área 0: com area_minima=0 ela passava no filtro e o centroide
    # pelos momentos dividia por zero
    import numpy as np

    mascara = np.zeros((100, 100), np.uint8)
    mascara[50, 10:60] = 255
    monkeypatch.setattr(cores, "mascara_da_cor", lambda quadro, cor, faixas=None: mascara)

    deteccao = cores.detectar(np.zeros((100, 100, 3), np.uint8), "vermelho", area_minima=0)

    assert deteccao is not None
    assert distancia(deteccao.centro, (35, 50)) <= 1


def test_detectar_recusa_area_minima_negativa():
    with pytest.raises(ValueError):
        cores.detectar(sintetico.fundo(), "azul", area_minima=-5)


@pytest.mark.parametrize(
    "parametros", [{"tamanho_rastro": 0}, {"tamanho_rastro": -1}, {"perdas_maximas": -1}]
)
def test_rastreador_valida_tamanho_do_rastro_e_perdas(parametros):
    with pytest.raises(ValueError):
        cores.Rastreador("vermelho", **parametros)


def test_velocidade_acompanha_o_movimento():
    rastreador = cores.Rastreador("vermelho")
    assert rastreador.velocidade is None

    for x in (100, 120, 140, 160):
        rastreador.atualizar(sintetico.quadro_com_bola((x, 200), distrator=None))

    vx, vy = rastreador.velocidade
    assert vx == pytest.approx(20, abs=2)
    assert vy == pytest.approx(0, abs=2)


def test_reiniciar_apaga_rastro_e_perdas():
    rastreador = cores.Rastreador("vermelho")
    rastreador.atualizar(sintetico.quadro_com_bola((100, 100)))
    rastreador.atualizar(sintetico.fundo())

    rastreador.reiniciar()

    assert len(rastreador.rastro) == 0
    assert rastreador.perdas_seguidas == 0
