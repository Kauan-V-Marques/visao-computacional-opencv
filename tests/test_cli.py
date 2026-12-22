import json

import cv2
import pytest

from visao import __main__ as cli
from visao import sintetico


@pytest.fixture()
def video_bola(tmp_path):
    """Vídeo .mp4 sintético com a bola vermelha percorrendo a trajetória em "8"."""
    caminho = tmp_path / "bola.mp4"
    gravador = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), 20, (480, 360))
    if not gravador.isOpened():
        pytest.skip("codec mp4v indisponível neste OpenCV")
    for i, centro in enumerate(sintetico.trajetoria_bola(15)):
        gravador.write(sintetico.quadro_com_bola(centro, semente=i))
    gravador.release()
    return caminho


def test_rastrear_video_e_grava_o_resultado(video_bola, tmp_path, capsys):
    saida = tmp_path / "saida" / "resultado.mp4"

    cli.main(
        ["rastrear", "--cor", "vermelho", "--video", str(video_bola), "--saida", str(saida), "--sem-janela"]
    )

    assert saida.stat().st_size > 0
    captura = cv2.VideoCapture(str(saida))
    assert int(captura.get(cv2.CAP_PROP_FRAME_COUNT)) == 15
    captura.release()
    assert "15 quadros gravados" in capsys.readouterr().out


def test_linha_mostra_o_erro_de_cada_quadro(tmp_path, capsys):
    caminho = tmp_path / "linha.mp4"
    gravador = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), 20, (480, 360))
    if not gravador.isOpened():
        pytest.skip("codec mp4v indisponível neste OpenCV")
    for _ in range(3):
        gravador.write(sintetico.quadro_com_linha(deslocamento=0.4))
    gravador.write(sintetico.fundo())
    gravador.release()

    cli.main(["linha", "--video", str(caminho), "--sem-janela", "--mostrar-erro"])

    linhas = capsys.readouterr().out.strip().splitlines()
    assert len(linhas) == 4
    assert all(linha.startswith("erro +0.") for linha in linhas[:3])
    assert linhas[3] == "linha perdida"


def test_imagem_rastrear_imprime_json_e_salva_anotada(tmp_path, capsys):
    foto = tmp_path / "bola.png"
    cv2.imwrite(str(foto), sintetico.quadro_com_bola((150, 220), cor="azul", distrator="verde"))
    anotada = tmp_path / "anotada.png"

    cli.main(["imagem", str(foto), "--tarefa", "rastrear", "--cor", "azul", "--saida", str(anotada)])

    resultado = json.loads(capsys.readouterr().out)
    assert resultado["encontrou"] is True
    assert abs(resultado["centro"][0] - 150) <= 2 and abs(resultado["centro"][1] - 220) <= 2
    assert cv2.imread(str(anotada)).shape == (360, 480, 3)


def test_imagem_linha_sem_linha(tmp_path, capsys):
    foto = tmp_path / "vazia.png"
    cv2.imwrite(str(foto), sintetico.fundo())

    cli.main(["imagem", str(foto)])

    assert json.loads(capsys.readouterr().out) == {
        "encontrou": False,
        "pontos": [],
        "erro": None,
        "angulo": None,
    }


def test_imagem_inexistente_e_video_inexistente(tmp_path):
    with pytest.raises(SystemExit, match="Não foi possível ler"):
        cli.main(["imagem", str(tmp_path / "nada.png")])
    with pytest.raises(SystemExit, match="não encontrado"):
        cli.main(["linha", "--video", str(tmp_path / "nada.mp4"), "--sem-janela"])


@pytest.mark.parametrize(
    "argv",
    [
        ["rastrear", "--area-minima", "-5"],
        ["rastrear", "--area-minima", "abc"],
        ["rastrear", "--cor", "roxo"],
        ["rastrear", "--camera", "0", "--video", "x.mp4"],
        [],
    ],
)
def test_argumentos_invalidos_sao_erro_de_uso(argv, capsys):
    with pytest.raises(SystemExit) as erro:
        cli.main(argv)

    assert erro.value.code == 2
    assert "usage" in capsys.readouterr().err


def test_versao(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--versao"])

    assert cli.__version__ in capsys.readouterr().out


def test_demo_gera_os_dois_gifs(tmp_path, capsys):
    cli.main(["demo", "--pasta", str(tmp_path)])

    for nome in ("rastreamento-cor.gif", "seguidor-de-linha.gif"):
        assert (tmp_path / nome).stat().st_size > 0
    assert capsys.readouterr().out.count("gerado:") == 2
