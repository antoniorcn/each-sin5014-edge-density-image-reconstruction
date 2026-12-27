#!/usr/bin/env python3
"""Consolida os CSVs de métricas de super-resolução do CDNet 2014.

Estrutura esperada abaixo da pasta raiz:

    pasta_raiz/
      categoria/
        subcategoria/
          metricas-bicubic.csv

O algoritmo é extraído do nome do arquivo. Se o nome não informar um método
conhecido, o script usa o texto após prefixos como 'metricas-' ou 'metrics_'.
O CSV final usa ponto e vírgula entre colunas e vírgula como separador decimal.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


# Reconhece os métodos mais usados no experimento, inclusive grafias compostas.
ALGORITMOS_CONHECIDOS = (
    ("nearest_neighbor", re.compile(r"nearest[ _-]*neighbor", re.IGNORECASE)),
    ("nearest", re.compile(r"(?<![a-z])nearest(?![a-z])", re.IGNORECASE)),
    ("bicubic", re.compile(r"(?<![a-z])bicubic(?![a-z])", re.IGNORECASE)),
    ("bilinear", re.compile(r"(?<![a-z])bilinear(?![a-z])", re.IGNORECASE)),
    ("lanczos", re.compile(r"(?<![a-z])lanczos(?![a-z])", re.IGNORECASE)),
    ("fft", re.compile(r"(?<![a-z])fft(?![a-z])", re.IGNORECASE)),
    ("fourier", re.compile(r"(?<![a-z])fourier(?![a-z])", re.IGNORECASE)),
    ("pocs", re.compile(r"(?<![a-z])pocs(?![a-z])", re.IGNORECASE)),
    ("btv", re.compile(r"(?<![a-z])btv(?![a-z])", re.IGNORECASE)),
)

PREFIXOS_GENERICOS = re.compile(
    r"^(?:(?:metricas?|metrics?|resultados?|results?)[ _.-]*)+",
    re.IGNORECASE,
)
NUMERO_DECIMAL_COM_PONTO = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$"
)


def detectar_delimitador(caminho: Path) -> str:
    """Detecta vírgula, ponto e vírgula ou tabulação; usa vírgula como padrão."""
    with caminho.open("r", encoding="utf-8-sig", newline="") as arquivo:
        amostra = arquivo.read(8192)

    if not amostra.strip():
        return ","

    try:
        return csv.Sniffer().sniff(amostra, delimiters=",;\t").delimiter
    except csv.Error:
        return ","


def inferir_algoritmo(nome_arquivo: str, valor_existente: str = "") -> str:
    """Obtém o algoritmo do nome do CSV; usa a coluna existente como reserva."""
    stem = Path(nome_arquivo).stem

    for nome, padrao in ALGORITMOS_CONHECIDOS:
        if padrao.search(stem):
            return nome

    restante = PREFIXOS_GENERICOS.sub("", stem).strip(" _.-")
    if restante:
        return restante.replace("-", "_").replace(" ", "_").lower()

    return valor_existente.strip()


def ler_csv(caminho: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Lê um CSV com BOM opcional e devolve cabeçalho e linhas como texto."""
    delimitador = detectar_delimitador(caminho)
    with caminho.open("r", encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo, delimiter=delimitador)
        campos = leitor.fieldnames or []
        linhas: list[dict[str, str]] = []
        for linha in leitor:
            # Descarta eventual campo excedente criado por uma linha malformada.
            linha.pop(None, None)
            linhas.append({chave: (valor or "") for chave, valor in linha.items()})
    return campos, linhas


def obter_categoria_subcategoria(caminho_csv: Path, pasta_raiz: Path) -> tuple[str, str]:
    """Usa os dois primeiros diretórios relativos à raiz como categoria e subcategoria."""
    partes = caminho_csv.parent.relative_to(pasta_raiz).parts
    categoria = partes[0] if len(partes) >= 1 else ""
    subcategoria = partes[1] if len(partes) >= 2 else ""
    return categoria, subcategoria


def usar_virgula_decimal(valor: str) -> str:
    """Converte decimais com ponto para vírgula sem alterar texto ou caminhos."""
    if NUMERO_DECIMAL_COM_PONTO.fullmatch(valor.strip()):
        return valor.replace(".", ",")
    return valor


def consolidar(pasta_raiz: Path, arquivo_saida: Path) -> tuple[int, int, list[Path]]:
    pasta_raiz = pasta_raiz.resolve()
    arquivo_saida = arquivo_saida.resolve()

    if not pasta_raiz.is_dir():
        raise NotADirectoryError(f"A pasta raiz não existe: {pasta_raiz}")

    arquivos = sorted(
        caminho
        for caminho in pasta_raiz.rglob("*.csv")
        if caminho.resolve() != arquivo_saida
    )
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em: {pasta_raiz}")

    todos_campos: list[str] = []
    registros: list[dict[str, str]] = []
    arquivos_lidos: list[Path] = []

    for caminho in arquivos:
        campos, linhas = ler_csv(caminho)
        if not campos:
            print(f"Aviso: CSV vazio ou sem cabeçalho, ignorado: {caminho}", file=sys.stderr)
            continue

        for campo in campos:
            if campo and campo not in todos_campos:
                todos_campos.append(campo)

        categoria, subcategoria = obter_categoria_subcategoria(caminho, pasta_raiz)
        for linha in linhas:
            algoritmo = inferir_algoritmo(caminho.name, linha.get("algoritmo", ""))
            # A informação do nome do arquivo prevalece sobre a coluna já existente.
            linha["algoritmo"] = algoritmo
            linha["categoria"] = categoria
            linha["subcategoria"] = subcategoria
            registros.append(
                {campo: usar_virgula_decimal(valor) for campo, valor in linha.items()}
            )

        if "algoritmo" not in todos_campos:
            todos_campos.append("algoritmo")
        arquivos_lidos.append(caminho)

    if not registros:
        raise ValueError("Os CSVs encontrados não contêm linhas de dados.")

    for campo in ("categoria", "subcategoria"):
        if campo not in todos_campos:
            todos_campos.append(campo)

    arquivo_saida.parent.mkdir(parents=True, exist_ok=True)
    with arquivo_saida.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(
            arquivo,
            fieldnames=todos_campos,
            delimiter=";",
            extrasaction="ignore",
            lineterminator="\n",
        )
        escritor.writeheader()
        escritor.writerows(registros)

    return len(arquivos_lidos), len(registros), arquivos_lidos


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Junta recursivamente CSVs de métricas, adicionando algoritmo, "
            "categoria e subcategoria."
        )
    )
    parser.add_argument(
        "pasta_raiz",
        type=Path,
        help="Pasta que contém as pastas de categoria e subcategoria.",
    )
    parser.add_argument(
        "-o",
        "--saida",
        type=Path,
        default=None,
        help="Caminho do CSV final (padrão: <pasta_raiz>/metricas_consolidadas.csv).",
    )
    args = parser.parse_args()

    pasta_raiz = args.pasta_raiz
    arquivo_saida = args.saida or (pasta_raiz / "metricas_consolidadas.csv")

    try:
        quantidade_arquivos, quantidade_linhas, arquivos_lidos = consolidar(
            pasta_raiz, arquivo_saida
        )
    except (OSError, ValueError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 1

    print(f"Arquivos consolidados: {quantidade_arquivos}")
    print(f"Linhas de métricas: {quantidade_linhas}")
    print(f"CSV gerado: {arquivo_saida.resolve()}")
    print("\nArquivos lidos:")
    for caminho in arquivos_lidos:
        print(f"  - {caminho}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
