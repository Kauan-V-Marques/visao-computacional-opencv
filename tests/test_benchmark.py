import json

import pytest

from visao import benchmark


def test_executar_mede_cada_tarefa_em_cada_resolucao():
    resultados = benchmark.executar([(160, 120), (320, 240)], quadros=5)

    assert len(resultados) == 8
    assert {r.resolucao for r in resultados} == {"160x120", "320x240"}
    assert {r.tarefa for r in resultados} == {
        "detectar cor",
        "rastrear + desenhar",
        "multi-objeto (3 IDs)",
        "ler linha",
    }
    for r in resultados:
        assert r.quadros == 5
        assert 0 < r.p50_ms <= r.p95_ms
        assert r.media_ms > 0 and r.fps == pytest.approx(1000 / r.media_ms, rel=0.01)


def test_tabela_e_json():
    resultados = benchmark.executar([(160, 120)], quadros=3)

    texto = benchmark.tabela(resultados)
    assert texto.splitlines()[0].startswith("| task | resolution |")
    assert len(texto.splitlines()) == 2 + len(resultados)

    dados = json.loads(benchmark.para_json(resultados))
    assert dados[0].keys() == {"tarefa", "resolucao", "quadros", "media_ms", "p50_ms", "p95_ms", "fps"}


def test_cronometrar_chama_a_funcao_com_aquecimento():
    chamadas = []
    tempos = benchmark.cronometrar(chamadas.append, [1, 2, 3], aquecimento=2)
    assert len(tempos) == 3
    assert chamadas == [1, 2, 1, 2, 3]
    with pytest.raises(ValueError):
        benchmark.cronometrar(chamadas.append, [])


def test_percentil_igual_ao_numpy():
    assert benchmark.percentil([1, 2, 3, 4], 50) == 2.5
    assert benchmark.percentil([10, 20], 95) == pytest.approx(19.5)


@pytest.mark.parametrize(("texto", "esperado"), [("640x480", (640, 480)), ("1280X720", (1280, 720))])
def test_ler_resolucao(texto, esperado):
    assert benchmark.ler_resolucao(texto) == esperado


@pytest.mark.parametrize("texto", ["640", "640x", "axb", "8x8", "100000x100"])
def test_ler_resolucao_invalida(texto):
    with pytest.raises(ValueError):
        benchmark.ler_resolucao(texto)


def test_executar_precisa_de_dois_quadros():
    with pytest.raises(ValueError):
        benchmark.executar(quadros=1)
