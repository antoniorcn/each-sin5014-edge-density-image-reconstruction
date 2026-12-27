#!/usr/bin/env python3
"""Extrai dimensões, tipo visual e estatísticas de bordas de imagens.

Percorre recursivamente uma ou mais pastas e grava uma linha por imagem em CSV.
O comprimento é uma estimativa em pixels calculada sobre o esqueleto do mapa
de bordas: ligações ortogonais valem 1 e diagonais valem sqrt(2).

Dependências:
    pip install opencv-python pillow scikit-image numpy

Exemplo:
    python extrair_caracteristicas_bordas.py "D:/cdnet/input" \
        --saida "D:/resultados/caracteristicas_bordas.csv"
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize


EXTENSOES_IMAGEM = {
    ".bmp", ".dib", ".gif", ".jpeg", ".jpg", ".jp2", ".png", ".pbm",
    ".pgm", ".ppm", ".pnm", ".tif", ".tiff", ".webp",
}

CAMPOS_CSV = [
    "caminho_imagem",
    "largura",
    "altura",
    "tipo_imagem",
    "numero_segmentos_conectados",
    "comprimento_total_bordas",
    "comprimento_medio",
    "comprimento_mediano",
    "comprimento_maximo",
]


def classificar_imagem(imagem: Image.Image, rgb: np.ndarray) -> str:
    """Classifica a aparência em B&W, tons de cinza, Color ou Outros.

    B&W significa imagem binária com valores de luminância somente 0 e 255.
    Modos de cor especializados, como CMYK ou LAB, são classificados como
    Outros, embora sejam convertidos para RGB antes da detecção de bordas.
    """
    if imagem.mode in {"CMYK", "LAB", "HSV", "YCbCr", "F", "I", "I;16", "I;16B", "I;16L"}:
        return "Outros"

    canal_r = rgb[:, :, 0]
    canal_g = rgb[:, :, 1]
    canal_b = rgb[:, :, 2]

    if np.array_equal(canal_r, canal_g) and np.array_equal(canal_g, canal_b):
        unicos = np.unique(canal_r)
        if np.all(np.isin(unicos, (0, 255))):
            return "B&W"
        return "tons de cinza"

    return "Color"


def comprimento_dos_componentes(labels: np.ndarray, numero_rotulos: int) -> np.ndarray:
    """Aproxima o comprimento de cada componente do esqueleto em pixels.

    Cada par de pixels vizinhos é contado uma vez. Ligações diagonais que já
    possuem um caminho ortogonal imediato são ignoradas para reduzir atalhos
    artificiais em cantos de 90 graus.
    """
    comprimentos = np.zeros(numero_rotulos, dtype=np.float64)

    def acumular(a: np.ndarray, b: np.ndarray, peso: float,
                 valido_extra: np.ndarray | None = None) -> None:
        validos = (a == b) & (a > 0)
        if valido_extra is not None:
            validos &= valido_extra
        ids = a[validos]
        if ids.size:
            comprimentos[:] += np.bincount(ids, minlength=numero_rotulos) * peso

    # Pares horizontais e verticais: distância 1 pixel.
    acumular(labels[:, :-1], labels[:, 1:], 1.0)
    acumular(labels[:-1, :], labels[1:, :], 1.0)

    # Diagonais: distância sqrt(2). Evita contar uma diagonal quando um dos
    # pixels ortogonais intermediários já conecta o mesmo componente.
    diag_baixo_direita_a = labels[:-1, :-1]
    diag_baixo_direita_b = labels[1:, 1:]
    ponte1 = labels[:-1, 1:]
    ponte2 = labels[1:, :-1]
    sem_atalho = (ponte1 != diag_baixo_direita_a) & (ponte2 != diag_baixo_direita_a)
    acumular(diag_baixo_direita_a, diag_baixo_direita_b, math.sqrt(2), sem_atalho)

    diag_baixo_esquerda_a = labels[:-1, 1:]
    diag_baixo_esquerda_b = labels[1:, :-1]
    ponte1 = labels[:-1, :-1]
    ponte2 = labels[1:, 1:]
    sem_atalho = (ponte1 != diag_baixo_esquerda_a) & (ponte2 != diag_baixo_esquerda_a)
    acumular(diag_baixo_esquerda_a, diag_baixo_esquerda_b, math.sqrt(2), sem_atalho)

    # Um componente isolado tem extensão geométrica nula entre centros de
    # pixels; registramos 1 pixel como convenção para não descartá-lo.
    contagens_pixels = np.bincount(labels.ravel(), minlength=numero_rotulos)
    isolados = (contagens_pixels == 1) & (np.arange(numero_rotulos) > 0)
    comprimentos[isolados] = 1.0

    return comprimentos[1:]


def analisar_imagem(caminho: Path, limiar_baixo: int, limiar_alto: int) -> dict[str, str | int | float]:
    with Image.open(caminho) as imagem:
        largura, altura = imagem.size
        modo_original = imagem.mode
        rgb = np.asarray(imagem.convert("RGB"))
        tipo = classificar_imagem(imagem, rgb)

    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    suavizada = cv2.GaussianBlur(cinza, (5, 5), 1.0)
    mapa_bordas = cv2.Canny(
        suavizada,
        limiar_baixo,
        limiar_alto,
        apertureSize=3,
        L2gradient=True,
    )

    esqueleto = skeletonize(mapa_bordas > 0)
    binario = esqueleto.astype(np.uint8)
    numero_rotulos, labels = cv2.connectedComponents(binario, connectivity=8)
    comprimentos = comprimento_dos_componentes(labels, numero_rotulos)

    if comprimentos.size:
        total = float(np.sum(comprimentos))
        media = float(np.mean(comprimentos))
        mediana = float(np.median(comprimentos))
        maximo = float(np.max(comprimentos))
    else:
        total = media = mediana = maximo = 0.0

    return {
        "caminho_imagem": str(caminho.resolve()),
        "largura": largura,
        "altura": altura,
        "tipo_imagem": tipo,
        "numero_segmentos_conectados": int(comprimentos.size),
        "comprimento_total_bordas": total,
        "comprimento_medio": media,
        "comprimento_mediano": mediana,
        "comprimento_maximo": maximo,
    }


def formatar_decimal(valor: float) -> str:
    """Formata até 4 casas decimais com vírgula decimal para Excel PT-BR."""
    texto = f"{valor:.4f}".rstrip("0").rstrip(".")
    return texto.replace(".", ",")


def encontrar_imagens(entradas: list[Path], saida: Path) -> list[Path]:
    encontrados: set[Path] = set()
    saida_resolvida = saida.resolve()

    for entrada in entradas:
        if not entrada.exists():
            print(f"Aviso: caminho inexistente, ignorado: {entrada}", file=sys.stderr)
            continue

        if entrada.is_file():
            candidatos = [entrada]
        else:
            candidatos = entrada.rglob("*")

        for caminho in candidatos:
            if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM:
                resolvido = caminho.resolve()
                if resolvido != saida_resolvida:
                    encontrados.add(resolvido)

    return sorted(encontrados)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extrai dimensões, tipo visual e estatísticas aproximadas de bordas "
            "de imagens em pastas."
        )
    )
    parser.add_argument(
        "entradas",
        nargs="+",
        type=Path,
        help="Uma ou mais pastas (percorridas recursivamente) ou arquivos de imagem.",
    )
    parser.add_argument(
        "--saida",
        "-o",
        required=True,
        type=Path,
        help="Caminho do CSV que será gerado.",
    )
    parser.add_argument(
        "--limiar-baixo",
        type=int,
        default=100,
        help="Limiar inferior do Canny (padrão: 100).",
    )
    parser.add_argument(
        "--limiar-alto",
        type=int,
        default=200,
        help="Limiar superior do Canny (padrão: 200).",
    )
    args = parser.parse_args()

    if not (0 <= args.limiar_baixo < args.limiar_alto <= 255):
        parser.error("os limiares devem satisfazer 0 <= baixo < alto <= 255")

    imagens = encontrar_imagens(args.entradas, args.saida)
    if not imagens:
        print("Erro: nenhum arquivo de imagem compatível foi encontrado.", file=sys.stderr)
        return 1

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    processadas = 0
    falhas = 0

    with args.saida.open("w", encoding="utf-8-sig", newline="") as arquivo_csv:
        escritor = csv.DictWriter(
            arquivo_csv,
            fieldnames=CAMPOS_CSV,
            delimiter=";",
            lineterminator="\n",
        )
        escritor.writeheader()

        for caminho in imagens:
            try:
                dados = analisar_imagem(caminho, args.limiar_baixo, args.limiar_alto)
                for campo in (
                    "comprimento_total_bordas",
                    "comprimento_medio",
                    "comprimento_mediano",
                    "comprimento_maximo",
                ):
                    dados[campo] = formatar_decimal(float(dados[campo]))
                escritor.writerow(dados)
                processadas += 1
            except Exception as erro:
                falhas += 1
                print(f"Aviso: falha ao processar {caminho}: {erro}", file=sys.stderr)

    print(f"Imagens processadas: {processadas}")
    print(f"Falhas: {falhas}")
    print(f"CSV gerado: {args.saida.resolve()}")
    print(
        f"Limiares Canny: baixo={args.limiar_baixo}, alto={args.limiar_alto}; "
        "CSV delimitado por ';' com vírgula decimal."
    )
    return 0 if processadas else 1


if __name__ == "__main__":
    raise SystemExit(main())
