"""Linha de comando.

python -m visao rastrear --cor vermelho --camera 0
python -m visao rastrear --cor azul --video entrada.mp4 --saida resultado.mp4
python -m visao rastrear --cor verde --area-minima 40   # objetos pequenos/distantes
python -m visao linha --camera 0 --mostrar-erro
python -m visao imagem foto.png --tarefa rastrear --cor azul --saida anotada.png
python -m visao multi --cor verde --video entrada.mp4      # vários objetos, cada um com um ID
python -m visao calibrar foto.png --roi 120,80,60,60 --nome bola --salvar visao.toml
python -m visao --config visao.toml rastrear --cor bola --camera 0
python -m visao benchmark --resolucoes 320x240,640x480
python -m visao demo            # gera os GIFs de demonstração em docs/
"""

import argparse
import json
import sys
import tomllib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from visao import __version__, config, cores, linha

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


def _roi(texto: str) -> tuple[int, int, int, int]:
    """argparse type for a rectangle written as ``x,y,width,height``."""
    try:
        x, y, largura, altura = (int(parte) for parte in texto.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"ROI must be x,y,width,height (got {texto!r})") from None
    if min(x, y) < 0 or min(largura, altura) <= 0:
        raise argparse.ArgumentTypeError(f"ROI needs x, y >= 0 and a positive size (got {texto!r})")
    return x, y, largura, altura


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


def _area_minima(args: argparse.Namespace) -> float:
    return args.area_minima if args.area_minima is not None else args.config.rastreador["area_minima"]


def _rastreador(args: argparse.Namespace) -> cores.Rastreador:
    ajustes = args.config.rastreador
    return cores.Rastreador(
        args.cor,
        tamanho_rastro=ajustes["tamanho_rastro"],
        perdas_maximas=ajustes["perdas_maximas"],
        area_minima=_area_minima(args),
        faixas=args.config.cores[args.cor],
    )


def comando_rastrear(args: argparse.Namespace) -> None:
    rastreador = _rastreador(args)
    _processar(args, lambda quadro: rastreador.desenhar(quadro, rastreador.atualizar(quadro)))


def comando_multi(args: argparse.Namespace) -> None:
    from visao.multi import RastreadorMulti

    ajustes = args.config.rastreador
    rastreador = RastreadorMulti(
        args.cor,
        area_minima=_area_minima(args),
        distancia_maxima=args.distancia_maxima or ajustes["distancia_maxima"],
        perdas_maximas=ajustes["perdas_maximas"],
        tamanho_rastro=ajustes["tamanho_rastro"],
        faixas=args.config.cores[args.cor],
    )

    def processa(quadro: np.ndarray) -> np.ndarray:
        visiveis = rastreador.atualizar(quadro)
        if args.mostrar_ids:
            print(" ".join(f"#{i}@{d.centro[0]},{d.centro[1]}" for i, d in visiveis.items()) or "-")
        return rastreador.desenhar(quadro, visiveis)

    _processar(args, processa)


def comando_linha(args: argparse.Namespace) -> None:
    def processa(quadro: np.ndarray) -> np.ndarray:
        leitura = linha.ler_linha(quadro, **args.config.linha)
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
        rastreador = _rastreador(args)
        deteccao = rastreador.atualizar(quadro)
        resultado = {"cor": args.cor, "encontrou": deteccao is not None}
        if deteccao is not None:
            resultado |= asdict(deteccao)
        anotada = rastreador.desenhar(quadro, deteccao)
    else:
        leitura = linha.ler_linha(quadro, **args.config.linha)
        resultado = {"encontrou": leitura.encontrou, **asdict(leitura)}
        anotada = linha.desenhar(quadro, leitura)

    print(json.dumps(resultado, ensure_ascii=False))
    if args.saida:
        Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(args.saida, anotada):
            sys.exit(f"Não foi possível salvar {args.saida!r} (use uma extensão como .png ou .jpg).")


def comando_calibrar(args: argparse.Namespace) -> None:
    """Learn the HSV ranges of the object inside --roi and print (or save) them as a config color."""
    from visao import calibracao

    quadro = cv2.imread(args.arquivo, cv2.IMREAD_COLOR)
    if quadro is None:
        sys.exit(f"Não foi possível ler a imagem {args.arquivo!r}.")
    try:
        faixas = calibracao.calibrar_faixas(quadro, args.roi, margem_matiz=args.margem_matiz)
        if args.interativo:  # pragma: no cover - needs a display
            faixas = [calibracao.ajustar_interativo(quadro, faixas[0])]
        trecho = calibracao.faixas_para_toml(args.nome, faixas)
    except ValueError as erro:
        sys.exit(f"Calibration failed: {erro}")

    resultado = {
        "nome": args.nome,
        "faixas": [[list(b), list(a)] for b, a in faixas],
        "cobertura_roi": round(calibracao.cobertura(quadro, args.roi, faixas), 3),
    }
    print(json.dumps(resultado, ensure_ascii=False))

    if args.salvar:
        destino = Path(args.salvar)
        existente = destino.read_text(encoding="utf-8") if destino.exists() else ""
        try:
            atual = config.de_dicionario(tomllib.loads(existente))
        except (ValueError, tomllib.TOMLDecodeError) as erro:
            sys.exit(f"Cannot add the color to {destino}: {erro}")
        if args.nome in atual.cores and f"[cores.{args.nome}]" in existente:
            sys.exit(f"{destino} already defines [cores.{args.nome}]; choose another --nome")
        separador = "\n" if existente and not existente.endswith("\n\n") else ""
        destino.write_text(existente + separador + trecho, encoding="utf-8")
        config.carregar(destino)  # the file must still be valid after the change
        print(f"cor '{args.nome}' salva em {destino}")
    else:
        print(trecho, end="")


def comando_benchmark(args: argparse.Namespace) -> None:
    from visao import benchmark

    try:
        resolucoes = [benchmark.ler_resolucao(r) for r in args.resolucoes.split(",")]
    except ValueError as erro:
        sys.exit(str(erro))
    resultados = benchmark.executar(resolucoes, quadros=args.quadros)
    print(benchmark.tabela(resultados))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(benchmark.para_json(resultados) + "\n", encoding="utf-8")
        print(f"resultados salvos em {args.json}")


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
    parser.add_argument(
        "--config", metavar="ARQUIVO.toml", help="TOML file with custom colors and parameters"
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    def entrada(p: argparse.ArgumentParser) -> None:
        grupo = p.add_mutually_exclusive_group()
        grupo.add_argument("--camera", type=int, default=None, help="índice da webcam (padrão 0)")
        grupo.add_argument("--video", help="arquivo de vídeo de entrada")
        p.add_argument("--saida", help="grava o resultado em um .mp4")
        p.add_argument("--sem-janela", action="store_true", help="não abre janela (útil em servidores)")

    def opcoes_cor(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--cor",
            default="vermelho",
            help=f"cor do objeto: {', '.join(sorted(cores.CORES))} ou uma cor definida no --config",
        )
        p.add_argument(
            "--area-minima",
            type=_nao_negativo,
            default=None,
            help="área mínima em pixels para considerar o objeto (padrão 150 ou o valor do --config)",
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

    varios = sub.add_parser("multi", help="rastreia vários objetos da mesma cor, cada um com um ID")
    opcoes_cor(varios)
    varios.add_argument(
        "--distancia-maxima",
        type=_nao_negativo,
        default=None,
        help="maior salto (px) entre quadros para manter o mesmo ID (padrão 80)",
    )
    varios.add_argument("--mostrar-ids", action="store_true", help="imprime os IDs e centros de cada quadro")
    entrada(varios)
    varios.set_defaults(func=comando_multi)

    calibrar = sub.add_parser("calibrar", help="aprende as faixas HSV de um objeto a partir de uma foto")
    calibrar.add_argument("arquivo", help="foto com o objeto")
    calibrar.add_argument(
        "--roi", type=_roi, required=True, help="retângulo sobre o objeto: x,y,largura,altura"
    )
    calibrar.add_argument("--nome", default="calibrada", help="nome da cor no arquivo de configuração")
    calibrar.add_argument("--margem-matiz", type=int, default=6, help="folga no matiz (padrão 6)")
    calibrar.add_argument("--salvar", metavar="ARQUIVO.toml", help="acrescenta a cor a um arquivo TOML")
    calibrar.add_argument("--interativo", action="store_true", help="ajusta com barras deslizantes (janela)")
    calibrar.set_defaults(func=comando_calibrar)

    medir = sub.add_parser("benchmark", help="mede latência e FPS de cada tarefa em quadros sintéticos")
    medir.add_argument("--quadros", type=int, default=100, help="quadros por medição (padrão 100)")
    medir.add_argument("--resolucoes", default="320x240,640x480,1280x720", help="lista separada por vírgulas")
    medir.add_argument("--json", metavar="ARQUIVO", help="também salva os resultados em JSON")
    medir.set_defaults(func=comando_benchmark)

    demo = sub.add_parser("demo", help="gera os GIFs de demonstração")
    demo.add_argument("--pasta", default="docs")
    demo.set_defaults(func=comando_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = criar_parser()
    args = parser.parse_args(argv)
    try:
        args.config = config.carregar(args.config)
    except ValueError as erro:
        parser.error(str(erro))
    if getattr(args, "cor", None) is not None and args.cor not in args.config.cores:
        parser.error(
            f"cor desconhecida {args.cor!r}; opções: {', '.join(sorted(args.config.cores))} "
            "(cores novas podem ser definidas com --config)"
        )
    if getattr(args, "quadros", 2) < 2:
        parser.error("--quadros deve ser pelo menos 2")
    args.func(args)


if __name__ == "__main__":
    main()
