"""Linha de comando.

python -m visao rastrear --cor vermelho --camera 0
python -m visao rastrear --cor azul --video entrada.mp4 --saida resultado.mp4
python -m visao rastrear --cor verde --area-minima 40   # objetos pequenos/distantes
python -m visao linha --camera 0 --mostrar-erro
python -m visao imagem foto.png --tarefa rastrear --cor azul --saida anotada.png
python -m visao demo            # gera os GIFs de demonstração em docs/
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from visao import __version__, cores, linha

ProcessaQuadro = Callable[[np.ndarray], np.ndarray]


def _nao_negativo(texto: str) -> float:
    """Tipo do argparse para números >= 0 (erro de uso claro em vez de traceback)."""
    try:
        valor = float(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{texto!r} não é um número") from None
    if valor < 0:
        raise argparse.ArgumentTypeError(f"deve ser >= 0 (recebido {texto})")
    return valor


def _abrir(args: argparse.Namespace) -> cv2.VideoCapture:
    # --camera fica None por padrão: com default=0, o argparse do Python 3.11 não acusa o conflito
    # em "--camera 0 --video x.mp4" (o valor é igual ao padrão) e ignoraria a câmera pedida
    fonte = args.video if args.video else (args.camera if args.camera is not None else 0)
    if args.video and not Path(args.video).is_file():
        sys.exit(f"Arquivo de vídeo não encontrado: {args.video}")
    captura = cv2.VideoCapture(fonte)
    if not captura.isOpened():
        sys.exit(f"Não foi possível abrir {fonte!r}.")
    return captura


def _gravador(caminho: str, fps: float, largura: int, altura: int) -> cv2.VideoWriter:
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    gravador = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))
    if not gravador.isOpened():
        sys.exit(f"Não foi possível criar o vídeo de saída {caminho!r}.")
    return gravador


def _processar(args: argparse.Namespace, processa_quadro: ProcessaQuadro) -> int:
    """Lê a câmera/vídeo quadro a quadro, aplica `processa_quadro` e mostra/grava o resultado.

    Devolve quantos quadros foram processados.
    """
    captura = _abrir(args)
    gravador = None
    quadros = 0
    try:
        while True:
            ok, quadro = captura.read()
            if not ok:
                break
            saida = processa_quadro(quadro)
            quadros += 1

            if args.saida:
                if gravador is None:
                    altura, largura = saida.shape[:2]
                    fps = captura.get(cv2.CAP_PROP_FPS) or 30
                    gravador = _gravador(args.saida, fps, largura, altura)
                gravador.write(saida)
            if not args.sem_janela:
                cv2.imshow("visao (q para sair)", saida)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        captura.release()
        if gravador is not None:
            gravador.release()
        if not args.sem_janela:
            cv2.destroyAllWindows()
    if args.saida:
        print(f"{quadros} quadros gravados em {args.saida}")
    return quadros


def _formatar_leitura(leitura: linha.LeituraLinha) -> str:
    if not leitura.encontrou:
        return "linha perdida"
    texto = f"erro {leitura.erro:+.3f}"
    if leitura.angulo is not None:
        texto += f" angulo {leitura.angulo:+.1f}"
    return texto


def comando_rastrear(args: argparse.Namespace) -> None:
    rastreador = cores.Rastreador(args.cor, area_minima=args.area_minima)
    _processar(args, lambda quadro: rastreador.desenhar(quadro, rastreador.atualizar(quadro)))


def comando_linha(args: argparse.Namespace) -> None:
    def processa(quadro: np.ndarray) -> np.ndarray:
        leitura = linha.ler_linha(quadro)
        if args.mostrar_erro:
            print(_formatar_leitura(leitura))
        return linha.desenhar(quadro, leitura)

    _processar(args, processa)


def comando_imagem(args: argparse.Namespace) -> None:
    """Processa uma única imagem: útil para testar sem câmera ou calibrar com uma foto da pista."""
    quadro = cv2.imread(args.arquivo, cv2.IMREAD_COLOR)
    if quadro is None:
        sys.exit(f"Não foi possível ler a imagem {args.arquivo!r}.")

    if args.tarefa == "rastrear":
        rastreador = cores.Rastreador(args.cor, area_minima=args.area_minima)
        deteccao = rastreador.atualizar(quadro)
        resultado = {"cor": args.cor, "encontrou": deteccao is not None}
        if deteccao is not None:
            resultado |= asdict(deteccao)
        anotada = rastreador.desenhar(quadro, deteccao)
    else:
        leitura = linha.ler_linha(quadro)
        resultado = {"encontrou": leitura.encontrou, **asdict(leitura)}
        anotada = linha.desenhar(quadro, leitura)

    print(json.dumps(resultado, ensure_ascii=False))
    if args.saida:
        Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(args.saida, anotada):
            sys.exit(f"Não foi possível salvar {args.saida!r} (use uma extensão como .png ou .jpg).")


def comando_demo(args: argparse.Namespace) -> None:
    from visao.demo import gerar_demos

    for caminho in gerar_demos(Path(args.pasta)):
        print(f"gerado: {caminho}")


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m visao",
        description=__doc__.split("\n")[0],
        epilog="exemplos:\n" + "\n".join("  " + x for x in __doc__.strip().split("\n")[2:]),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--versao", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="comando", required=True)

    def entrada(p: argparse.ArgumentParser) -> None:
        grupo = p.add_mutually_exclusive_group()
        grupo.add_argument("--camera", type=int, default=None, help="índice da webcam (padrão 0)")
        grupo.add_argument("--video", help="arquivo de vídeo de entrada")
        p.add_argument("--saida", help="grava o resultado em um .mp4")
        p.add_argument("--sem-janela", action="store_true", help="não abre janela (útil em servidores)")

    def opcoes_cor(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cor", choices=sorted(cores.CORES), default="vermelho")
        p.add_argument(
            "--area-minima",
            type=_nao_negativo,
            default=150.0,
            help="área mínima em pixels para considerar o objeto (padrão 150)",
        )

    rastrear = sub.add_parser("rastrear", help="rastreia um objeto pela cor")
    opcoes_cor(rastrear)
    entrada(rastrear)
    rastrear.set_defaults(func=comando_rastrear)

    seguir = sub.add_parser("linha", help="lê a posição da linha para um robô seguidor")
    seguir.add_argument("--mostrar-erro", action="store_true", help="imprime o erro de cada quadro")
    entrada(seguir)
    seguir.set_defaults(func=comando_linha)

    imagem = sub.add_parser("imagem", help="processa uma única imagem e imprime o resultado em JSON")
    imagem.add_argument("arquivo", help="imagem de entrada (.png, .jpg...)")
    imagem.add_argument("--tarefa", choices=["linha", "rastrear"], default="linha")
    opcoes_cor(imagem)
    imagem.add_argument("--saida", help="salva a imagem anotada")
    imagem.set_defaults(func=comando_imagem)

    demo = sub.add_parser("demo", help="gera os GIFs de demonstração")
    demo.add_argument("--pasta", default="docs")
    demo.set_defaults(func=comando_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = criar_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
