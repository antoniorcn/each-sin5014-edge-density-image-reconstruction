from pathlib import Path
import argparse
import csv
import random
import shutil

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

parser = argparse.ArgumentParser()
parser.add_argument("--raiz", required=True, help="Pasta raiz do CDNet")
parser.add_argument("--saida", required=True, help="Pasta para a amostra")
parser.add_argument("--por-video", type=int, default=10, help="Quadros por sequência")
parser.add_argument("--semente", type=int, default=42)
args = parser.parse_args()

raiz = Path(args.raiz).resolve()
saida = Path(args.saida).resolve()

pastas_input = sorted(
    p for p in raiz.rglob("input")
    if p.is_dir() and saida not in p.parents
)

if not pastas_input:
    raise SystemExit(f"Nenhuma pasta input encontrada em: {raiz}")

rng = random.Random(args.semente)
manifesto = []

for pasta in pastas_input:
    imagens = sorted(
        p for p in pasta.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES
    )

    if len(imagens) < args.por_video:
        raise SystemExit(
            f"{pasta}: há {len(imagens)} imagens, "
            f"menos que o solicitado ({args.por_video})."
        )

    # Divide a sequência em intervalos temporais e sorteia
    # um quadro de cada intervalo para espalhar a amostra.
    selecionadas = []
    total = len(imagens)

    for i in range(args.por_video):
        inicio = i * total // args.por_video
        fim = (i + 1) * total // args.por_video
        selecionadas.append(rng.choice(imagens[inicio:fim]))

    destino_input = saida / pasta.relative_to(raiz)
    destino_input.mkdir(parents=True, exist_ok=True)

    for origem in selecionadas:
        destino = destino_input / origem.name
        shutil.copy2(origem, destino)

        manifesto.append({
            "sequencia": pasta.parent.name,
            "arquivo": origem.name,
            "origem": str(origem),
            "destino": str(destino),
        })

arquivo_csv = saida / "manifesto.csv"
with arquivo_csv.open("w", newline="", encoding="utf-8-sig") as f:
    campos = ["sequencia", "arquivo", "origem", "destino"]
    escritor = csv.DictWriter(f, fieldnames=campos)
    escritor.writeheader()
    escritor.writerows(manifesto)

print(f"Sequências processadas: {len(pastas_input)}")
print(f"Imagens copiadas: {len(manifesto)}")
print(f"Manifesto: {arquivo_csv}")