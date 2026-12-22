import math

import pytest

from visao import cores, multi, sintetico


def rodar_cena(quadros=60, **opcoes):
    """Runs the tracker on the synthetic scene and maps every ID to the ground-truth ball it followed."""
    rastreador = multi.RastreadorMulti("verde", **opcoes)
    ids_por_bola: dict[int, set[int]] = {}
    historico = []
    for i, posicoes in enumerate(sintetico.cena_multiplos_objetos(quadros)):
        visiveis = rastreador.atualizar(sintetico.quadro_com_bolas(list(posicoes.values()), semente=i))
        historico.append((posicoes, visiveis))
        for id_, deteccao in visiveis.items():
            bola = min(posicoes, key=lambda n: math.dist(posicoes[n], deteccao.centro))
            ids_por_bola.setdefault(bola, set()).add(id_)
    return rastreador, ids_por_bola, historico


def test_cada_bola_mantem_um_unico_id_durante_toda_a_cena():
    rastreador, ids_por_bola, _ = rodar_cena()
    assert ids_por_bola == {1: {1}, 2: {2}, 3: {3}}
    assert rastreador._proximo_id == 4  # no spurious IDs were ever created


def test_id_sobrevive_a_oclusao_atras_do_pilar():
    _, _, historico = rodar_cena()
    escondida = [i for i, (posicoes, visiveis) in enumerate(historico) if 1 in posicoes and 1 not in visiveis]
    assert escondida, "ball 1 should be hidden behind the pillar for some frames"
    # After the occlusion the same ID (1) is back, following ball 1
    depois = historico[escondida[-1] + 1]
    assert 1 in depois[1]
    assert math.dist(depois[1][1].centro, depois[0][1]) <= 20


def test_centros_batem_com_a_verdade_quando_a_bola_esta_inteira():
    _, _, historico = rodar_cena()
    erros = []
    for posicoes, visiveis in historico:
        for n, centro in posicoes.items():
            if sintetico.visivel(centro) and n in visiveis:
                erros.append(math.dist(centro, visiveis[n].centro))
    assert erros and max(erros) <= 3


def test_objeto_que_sai_da_cena_e_esquecido_e_o_id_nao_volta():
    rastreador = multi.RastreadorMulti("verde", perdas_maximas=2)
    rastreador.atualizar(sintetico.quadro_com_bolas([(100, 100)], pilar=False))
    for _ in range(3):
        assert rastreador.atualizar(sintetico.fundo()) == {}
    assert rastreador.trilhas == {}
    novo = rastreador.atualizar(sintetico.quadro_com_bolas([(100, 100)], pilar=False))
    assert list(novo) == [2]


def test_salto_maior_que_a_distancia_maxima_vira_outro_id():
    rastreador = multi.RastreadorMulti("verde", distancia_maxima=50)
    assert list(rastreador.atualizar(sintetico.quadro_com_bolas([(100, 100)], pilar=False))) == [1]
    assert list(rastreador.atualizar(sintetico.quadro_com_bolas([(300, 250)], pilar=False))) == [2]


def test_previsao_de_movimento_usa_a_velocidade():
    trilha = multi.Trilha(1, None)
    trilha.rastro.extend([(110, 50), (100, 50)])
    assert trilha.velocidade == (10.0, 0.0)
    trilha.perdas = 2
    assert trilha.previsao() == (140.0, 50.0)
    assert multi.Trilha(2, None, rastro=__import__("collections").deque([(5, 5)])).velocidade == (0.0, 0.0)


def test_detectar_todos_ordena_por_area_e_aplica_area_minima():
    quadro = sintetico.fundo()
    import cv2

    cv2.circle(quadro, (100, 100), 30, sintetico.CORES_BGR["verde"], -1)
    cv2.circle(quadro, (300, 200), 15, sintetico.CORES_BGR["verde"], -1)
    cv2.circle(quadro, (400, 300), 4, sintetico.CORES_BGR["verde"], -1)

    todas = cores.detectar_todos(quadro, "verde")
    assert [d.centro for d in todas] == [(100, 100), (300, 200)]
    assert len(cores.detectar_todos(quadro, "verde", area_minima=1000)) == 1


def test_reiniciar_e_desenhar():
    rastreador, _, historico = rodar_cena(quadros=20)
    posicoes, visiveis = historico[-1]
    desenho = rastreador.desenhar(sintetico.quadro_com_bolas(list(posicoes.values())), visiveis)
    assert desenho.shape == (360, 480, 3)
    rastreador.reiniciar()
    assert rastreador.trilhas == {}
    assert min(rastreador.atualizar(sintetico.quadro_com_bolas([(100, 100)], pilar=False))) > 2


@pytest.mark.parametrize(
    "opcoes",
    [{"area_minima": -1}, {"distancia_maxima": 0}, {"perdas_maximas": -1}, {"tamanho_rastro": 0}],
)
def test_parametros_invalidos(opcoes):
    with pytest.raises(ValueError):
        multi.RastreadorMulti("verde", **opcoes)


def test_cor_desconhecida_ou_faixas_personalizadas():
    with pytest.raises(ValueError, match="Cor desconhecida"):
        multi.RastreadorMulti("roxo")
    rastreador = multi.RastreadorMulti("qualquer", faixas=cores.CORES["verde"])
    assert list(rastreador.atualizar(sintetico.quadro_com_bolas([(100, 100)], pilar=False))) == [1]


def test_cena_precisa_de_dois_quadros():
    with pytest.raises(ValueError):
        sintetico.cena_multiplos_objetos(1)
