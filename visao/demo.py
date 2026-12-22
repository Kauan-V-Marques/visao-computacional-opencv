"""Gera os GIFs do README a partir de quadros sintéticos (resultado reproduzível)."""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from visao import calibracao, cores, linha, multi, sintetico

# A purple object: no built-in color covers its hue, so it has to be calibrated
ROXO_BGR = (200, 60, 160)
ROI_ROXO = (128, 168, 44, 44)


def _salvar_gif(quadros_bgr, caminho: Path, ms_por_quadro: int = 50) -> Path:
    imagens = [
        Image.fromarray(cv2.cvtColor(q, cv2.COLOR_BGR2RGB)).resize((360, 270), Image.Resampling.BILINEAR)
        for q in quadros_bgr
    ]
    # Uma paleta só para todos os quadros e sem pontilhado: o que não muda entre quadros
    # fica idêntico e o GIF comprime muito melhor
    amostras = imagens[:: max(1, len(imagens) // 8)]
    mosaico = Image.new("RGB", (360 * len(amostras), 270 + 60))
    for i, amostra in enumerate(amostras):
        mosaico.paste(amostra, (360 * i, 0))
    # Faixa com o degradê verde -> vermelho da barra de erro, para essas cores entrarem na paleta
    for passo in range(12):
        nivel = passo / 11
        cor = (int(255 * nivel), int(255 * (1 - nivel)), 0)
        largura = mosaico.width // 12
        mosaico.paste(cor, (passo * largura, 270, (passo + 1) * largura, 330))
    paleta = mosaico.quantize(colors=96, dither=Image.Dither.NONE)
    convertidas = [img.quantize(palette=paleta, dither=Image.Dither.NONE) for img in imagens]
    convertidas[0].save(
        caminho, save_all=True, append_images=convertidas[1:], duration=ms_por_quadro, loop=0, optimize=True
    )
    return caminho


def gerar_demos(pasta: Path) -> list[Path]:
    pasta.mkdir(parents=True, exist_ok=True)

    rastreador = cores.Rastreador("vermelho")
    quadros = []
    for centro in sintetico.trajetoria_bola(60):
        quadro = sintetico.quadro_com_bola(centro)
        quadros.append(rastreador.desenhar(quadro, rastreador.atualizar(quadro)))
    gif_cor = _salvar_gif(quadros, pasta / "rastreamento-cor.gif")

    quadros = []
    for i in range(60):
        t = 2 * math.pi * i / 60
        quadro = sintetico.quadro_com_linha(deslocamento=0.35 * math.sin(t), curvatura=0.5 * math.cos(t))
        quadros.append(linha.desenhar(quadro, linha.ler_linha(quadro)))
    gif_linha = _salvar_gif(quadros, pasta / "seguidor-de-linha.gif", ms_por_quadro=70)

    rastreador_multi = multi.RastreadorMulti("verde")
    quadros = []
    for posicoes in sintetico.cena_multiplos_objetos(60):
        quadro = sintetico.quadro_com_bolas(list(posicoes.values()))
        quadros.append(rastreador_multi.desenhar(quadro, rastreador_multi.atualizar(quadro)))
    gif_multi = _salvar_gif(quadros, pasta / "multi-rastreamento.gif")

    return [gif_cor, gif_linha, gif_multi, gerar_painel_calibracao(pasta / "calibracao.png")]


def quadro_calibracao() -> np.ndarray:
    """Synthetic photo with a purple ball (to calibrate) and a blue box (to ignore)."""
    quadro = sintetico.fundo(semente=7)
    cv2.rectangle(quadro, (330, 60), (420, 130), sintetico.CORES_BGR["azul"], -1)
    cv2.circle(quadro, (150, 190), 30, ROXO_BGR, -1, lineType=cv2.LINE_AA)
    return quadro


def gerar_painel_calibracao(caminho: Path) -> Path:
    """Three panels: the photo with the ROI, the mask of the calibrated ranges and the detection."""
    quadro = quadro_calibracao()
    faixas = calibracao.calibrar_faixas(quadro, ROI_ROXO)

    x, y, w, h = ROI_ROXO
    com_roi = quadro.copy()
    cv2.rectangle(com_roi, (x, y), (x + w, y + h), (0, 255, 255), 2)
    mascara = cv2.cvtColor(cores.mascara_da_cor(quadro, "roxo", faixas), cv2.COLOR_GRAY2BGR)
    rastreador = cores.Rastreador("roxo", faixas=faixas)
    detectado = rastreador.desenhar(quadro, rastreador.atualizar(quadro))

    titulos = ["1. ROI sobre o objeto", "2. mascara calibrada", "3. deteccao"]
    paineis = []
    for imagem, titulo in zip([com_roi, mascara, detectado], titulos, strict=True):
        painel = cv2.resize(imagem, (360, 270), interpolation=cv2.INTER_AREA)
        cv2.rectangle(painel, (0, 0), (360, 26), (245, 245, 245), -1)
        cv2.putText(painel, titulo, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        paineis.append(painel)
    cv2.imwrite(str(caminho), cv2.hconcat(paineis), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return caminho
