from pathlib import Path

import pytest

from visao import config, cores

EXEMPLO = Path(__file__).resolve().parent.parent / "exemplos" / "visao.toml"


def test_sem_arquivo_usa_os_padroes():
    padrao = config.carregar(None)
    assert padrao.cores == cores.CORES
    assert padrao.rastreador["area_minima"] == 150
    assert padrao.linha["faixas"] == 5


def test_exemplo_do_repositorio_e_valido():
    cfg = config.carregar(EXEMPLO)
    assert "roxo" in cfg.cores and "vermelho" in cfg.cores
    assert len(cfg.cores["vermelho_escuro"]) == 2
    assert cfg.rastreador == {
        "area_minima": 120.0,
        "perdas_maximas": 12,
        "tamanho_rastro": 40,
        "distancia_maxima": 90.0,
    }
    assert cfg.linha["faixas"] == 6 and isinstance(cfg.linha["faixas"], int)
    assert cfg.linha["regiao"] == 0.55


def test_secoes_opcionais_mantem_os_padroes(tmp_path):
    arquivo = tmp_path / "c.toml"
    arquivo.write_text("[rastreador]\narea_minima = 50\n")
    cfg = config.carregar(arquivo)
    assert cfg.rastreador["area_minima"] == 50
    assert cfg.rastreador["perdas_maximas"] == 10
    assert cfg.linha == config.PADRAO_LINHA


def test_cor_personalizada_pode_substituir_uma_embutida():
    cfg = config.de_dicionario({"cores": {"azul": {"faixas": [[[100, 50, 50], [120, 255, 255]]]}}})
    assert cfg.cores["azul"] == [((100, 50, 50), (120, 255, 255))]
    assert cores.CORES["azul"] != cfg.cores["azul"]  # the module default is untouched


@pytest.mark.parametrize(
    ("dados", "mensagem"),
    [
        ({"camera": {}}, "unknown section"),
        ({"rastreador": {"area_minma": 3}}, "unknown key.*area_minma"),
        ({"rastreador": {"area_minima": "muito"}}, "must be a number"),
        ({"rastreador": {"area_minima": True}}, "must be a number"),
        ({"rastreador": {"area_minima": -1}}, "cannot be negative"),
        ({"rastreador": {"tamanho_rastro": 0}}, "at least 1"),
        ({"rastreador": []}, "must be a table"),
        ({"linha": {"faixas": 2.5}}, "whole number"),
        ({"linha": {"faixas": 0}}, "at least 1"),
        ({"linha": {"regiao": 1.5}}, r"\(0, 1\]"),
        ({"cores": []}, "table of colors"),
        ({"cores": {"x": {"faixa": []}}}, "only 'faixas'"),
        ({"cores": {"x": {"faixas": []}}}, r"\[cores.x\].*non-empty"),
        ({"cores": {"x": {"faixas": [[[0, 0, 0], [200, 255, 255]]]}}}, "H must satisfy"),
        ({"cores": {"x": {"faixas": [[[50, 0, 0], [40, 255, 255]]]}}}, "low <= high"),
        ({"cores": {"x": {"faixas": [[[0, 0], [10, 255]]]}}}, "3 values"),
        ({"cores": {"x": {"faixas": [["abc", [10, 255, 255]]]}}}, "invalid HSV range"),
    ],
)
def test_erros_de_configuracao_sao_claros(dados, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        config.de_dicionario(dados)


def test_arquivo_inexistente_ou_toml_invalido(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        config.carregar(tmp_path / "nada.toml")
    ruim = tmp_path / "ruim.toml"
    ruim.write_text("[rastreador\narea_minima = 1")
    with pytest.raises(ValueError, match="invalid TOML"):
        config.carregar(ruim)
