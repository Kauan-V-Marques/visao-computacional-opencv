"""Configuration file support (TOML).

One file keeps everything that depends on the camera, the lighting and the track, so the same code
runs on different robots without editing it::

    [cores.bola_laranja]          # custom color, e.g. from `python -m visao calibrar`
    faixas = [[[8, 140, 120], [22, 255, 255]]]

    [rastreador]
    area_minima = 80
    perdas_maximas = 15
    tamanho_rastro = 48
    distancia_maxima = 90         # multi-object tracking only

    [linha]
    faixas = 6
    regiao = 0.6
    contraste_minimo = 40

Every section is optional. Unknown sections or keys are an error (a typo like ``area_minma`` would
otherwise be silently ignored, which on a robot looks like "the setting does nothing").
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from visao.cores import CORES, Faixa, validar_faixas

PADRAO_RASTREADOR: dict[str, float] = {
    "area_minima": 150.0,
    "perdas_maximas": 10,
    "tamanho_rastro": 32,
    "distancia_maxima": 80.0,
}
PADRAO_LINHA: dict[str, float] = {
    "faixas": 5,
    "regiao": 0.5,
    "pixels_minimos": 40,
    "largura_maxima": 0.5,
    "contraste_minimo": 50.0,
}
_INTEIROS = {"perdas_maximas", "tamanho_rastro", "faixas", "pixels_minimos"}


@dataclass(frozen=True)
class Configuracao:
    """Colors (built-in plus custom) and the parameters of the tracker and the line reader."""

    cores: dict[str, list[Faixa]] = field(default_factory=lambda: dict(CORES))
    rastreador: dict[str, float] = field(default_factory=lambda: dict(PADRAO_RASTREADOR))
    linha: dict[str, float] = field(default_factory=lambda: dict(PADRAO_LINHA))


def _numeros(secao: str, dados: Any, padrao: dict[str, float]) -> dict[str, float]:
    if not isinstance(dados, dict):
        raise ValueError(f"[{secao}] must be a table")
    desconhecidas = set(dados) - set(padrao)
    if desconhecidas:
        raise ValueError(
            f"unknown key(s) in [{secao}]: {', '.join(sorted(desconhecidas))}; "
            f"valid keys: {', '.join(padrao)}"
        )
    resultado = dict(padrao)
    for chave, valor in dados.items():
        if isinstance(valor, bool) or not isinstance(valor, int | float):
            raise ValueError(f"[{secao}] {chave} must be a number (got {valor!r})")
        if chave in _INTEIROS and not float(valor).is_integer():
            raise ValueError(f"[{secao}] {chave} must be a whole number (got {valor!r})")
        if valor < 0:
            raise ValueError(f"[{secao}] {chave} cannot be negative (got {valor!r})")
        resultado[chave] = int(valor) if chave in _INTEIROS else float(valor)
    return resultado


def de_dicionario(dados: dict[str, Any]) -> Configuracao:
    """Validate an already parsed configuration (the content of a TOML file)."""
    desconhecidas = set(dados) - {"cores", "rastreador", "linha"}
    if desconhecidas:
        raise ValueError(
            f"unknown section(s): {', '.join(sorted(desconhecidas))}; valid: cores, rastreador, linha"
        )

    cores = dict(CORES)
    secao_cores = dados.get("cores", {})
    if not isinstance(secao_cores, dict):
        raise ValueError("[cores] must be a table of colors")
    for nome, definicao in secao_cores.items():
        if not isinstance(definicao, dict) or set(definicao) != {"faixas"}:
            raise ValueError(f"[cores.{nome}] must contain only 'faixas'")
        try:
            cores[nome] = validar_faixas(definicao["faixas"])
        except ValueError as erro:
            raise ValueError(f"[cores.{nome}] {erro}") from None

    linha = _numeros("linha", dados.get("linha", {}), PADRAO_LINHA)
    if not 0 < linha["regiao"] <= 1 or not 0 < linha["largura_maxima"] <= 1:
        raise ValueError("[linha] regiao and largura_maxima must be in (0, 1]")
    if linha["faixas"] < 1 or linha["pixels_minimos"] < 1:
        raise ValueError("[linha] faixas and pixels_minimos must be at least 1")
    rastreador = _numeros("rastreador", dados.get("rastreador", {}), PADRAO_RASTREADOR)
    if rastreador["tamanho_rastro"] < 1:
        raise ValueError("[rastreador] tamanho_rastro must be at least 1")
    return Configuracao(cores=cores, rastreador=rastreador, linha=linha)


def carregar(caminho: str | Path | None) -> Configuracao:
    """Read and validate a TOML file; ``None`` returns the defaults."""
    if caminho is None:
        return Configuracao()
    try:
        with open(caminho, "rb") as arquivo:
            dados = tomllib.load(arquivo)
    except FileNotFoundError:
        raise ValueError(f"config file not found: {caminho}") from None
    except tomllib.TOMLDecodeError as erro:
        raise ValueError(f"invalid TOML in {caminho}: {erro}") from None
    return de_dicionario(dados)
