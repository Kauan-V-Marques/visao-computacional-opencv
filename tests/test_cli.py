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


def test_demo_gera_os_gifs_e_o_painel_de_calibracao(tmp_path, capsys):
    cli.main(["demo", "--pasta", str(tmp_path)])

    for nome in ("rastreamento-cor.gif", "seguidor-de-linha.gif", "multi-rastreamento.gif"):
        assert (tmp_path / nome).stat().st_size > 0
    assert cv2.imread(str(tmp_path / "calibracao.png")).shape == (270, 1080, 3)
    assert capsys.readouterr().out.count("gerado:") == 4


@pytest.fixture()
def video_multi(tmp_path):
    caminho = tmp_path / "multi.mp4"
    gravador = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), 20, (480, 360))
    if not gravador.isOpened():
        pytest.skip("codec mp4v indisponível neste OpenCV")
    for i, posicoes in enumerate(sintetico.cena_multiplos_objetos(20)):
        gravador.write(sintetico.quadro_com_bolas(list(posicoes.values()), semente=i))
    gravador.release()
    return caminho


def test_multi_imprime_ids_por_quadro(video_multi, tmp_path, capsys):
    saida = tmp_path / "multi-saida.mp4"
    cli.main(
        [
            "multi",
            "--cor",
            "verde",
            "--video",
            str(video_multi),
            "--sem-janela",
            "--mostrar-ids",
            "--saida",
            str(saida),
        ]
    )

    linhas = capsys.readouterr().out.strip().splitlines()
    assert linhas[0].startswith("#1@") and "#2@" in linhas[0]
    assert linhas[-1] == "20 quadros gravados em " + str(saida)
    assert saida.stat().st_size > 0


def test_calibrar_imprime_json_e_trecho_toml(tmp_path, capsys):
    from visao.demo import quadro_calibracao

    foto = tmp_path / "roxo.png"
    cv2.imwrite(str(foto), quadro_calibracao())

    cli.main(["calibrar", str(foto), "--roi", "128,168,44,44", "--nome", "roxo"])

    saida = capsys.readouterr().out.splitlines()
    resultado = json.loads(saida[0])
    assert resultado["nome"] == "roxo" and resultado["cobertura_roi"] > 0.95
    assert saida[1] == "[cores.roxo]"


def test_calibrar_salva_e_a_cor_vira_opcao_do_rastreador(tmp_path, capsys):
    from visao.demo import quadro_calibracao

    foto = tmp_path / "roxo.png"
    cv2.imwrite(str(foto), quadro_calibracao())
    arquivo = tmp_path / "visao.toml"
    arquivo.write_text("[rastreador]\narea_minima = 100\n")

    cli.main(["calibrar", str(foto), "--roi", "128,168,44,44", "--nome", "roxo", "--salvar", str(arquivo)])
    assert "cor 'roxo' salva" in capsys.readouterr().out
    assert "[rastreador]" in arquivo.read_text() and "[cores.roxo]" in arquivo.read_text()

    cli.main(["--config", str(arquivo), "imagem", str(foto), "--tarefa", "rastrear", "--cor", "roxo"])
    resultado = json.loads(capsys.readouterr().out)
    assert resultado["encontrou"] is True and abs(resultado["centro"][0] - 150) <= 2

    with pytest.raises(SystemExit, match="already defines"):
        cli.main(
            ["calibrar", str(foto), "--roi", "128,168,44,44", "--nome", "roxo", "--salvar", str(arquivo)]
        )


def test_calibrar_em_area_sem_cor_falha_com_mensagem(tmp_path):
    foto = tmp_path / "vazia.png"
    cv2.imwrite(str(foto), sintetico.fundo())
    with pytest.raises(SystemExit, match="Calibration failed"):
        cli.main(["calibrar", str(foto), "--roi", "10,10,40,40"])
    with pytest.raises(SystemExit, match="Não foi possível ler"):
        cli.main(["calibrar", str(tmp_path / "nada.png"), "--roi", "10,10,40,40"])


def test_calibrar_nao_estraga_arquivo_invalido(tmp_path):
    from visao.demo import quadro_calibracao

    foto = tmp_path / "roxo.png"
    cv2.imwrite(str(foto), quadro_calibracao())
    ruim = tmp_path / "ruim.toml"
    ruim.write_text("[camera]\nx = 1\n")
    with pytest.raises(SystemExit, match="Cannot add the color"):
        cli.main(["calibrar", str(foto), "--roi", "128,168,44,44", "--salvar", str(ruim)])
    assert ruim.read_text() == "[camera]\nx = 1\n"


def test_config_altera_parametros_da_linha(tmp_path, capsys):
    foto = tmp_path / "pista.png"
    cv2.imwrite(str(foto), sintetico.quadro_com_linha(deslocamento=0.3))
    arquivo = tmp_path / "linha.toml"
    arquivo.write_text("[linha]\nfaixas = 3\n")

    cli.main(["--config", str(arquivo), "imagem", str(foto)])

    assert len(json.loads(capsys.readouterr().out)["pontos"]) == 3


def test_benchmark_imprime_tabela_e_salva_json(tmp_path, capsys):
    destino = tmp_path / "bench" / "resultado.json"
    cli.main(["benchmark", "--quadros", "3", "--resolucoes", "160x120", "--json", str(destino)])

    saida = capsys.readouterr().out
    assert "| ler linha | 160x120 |" in saida
    assert len(json.loads(destino.read_text())) == 4


def test_benchmark_resolucao_invalida():
    with pytest.raises(SystemExit, match="640x480"):
        cli.main(["benchmark", "--resolucoes", "grande"])


@pytest.mark.parametrize(
    "argv",
    [
        ["calibrar", "foto.png"],
        ["calibrar", "foto.png", "--roi", "1,2,3"],
        ["calibrar", "foto.png", "--roi", "1,2,0,4"],
        ["benchmark", "--quadros", "1"],
        ["--config", "nao-existe.toml", "linha"],
        ["multi", "--cor", "roxo"],
    ],
)
def test_novos_argumentos_invalidos_sao_erro_de_uso(argv, capsys):
    with pytest.raises(SystemExit) as erro:
        cli.main(argv)
    assert erro.value.code == 2
    assert "usage" in capsys.readouterr().err
