#!/usr/bin/env python3
"""Experimento de ampliacao LR->HR por reamostragem de Fourier, com avaliacao e GUI Pygame.

A FFT de uma unica imagem LR realiza interpolacao band-limited; nao recupera
informacoes acima do limite de Nyquist. Para super-resolucao de reconstrução
multiquadro sao necessarias varias observacoes LR deslocadas e um modelo de degradacao.
"""
import argparse
import csv
import math
import sys
import time
import cv2
from pathlib import Path

import numpy as np
import pygame
from PIL import Image, ImageOps
from scipy.signal import resample
from skimage.metrics import structural_similarity
from algoritmo_btv import super_resolucao_btv
from algoritmo_pocs_classico import pocs_classico

ALGORITHMS = ("fft", "bicubic", "lanczos", "nearest", "pocs-classico", "btv")
METRICS = ("all", "psnr", "ssim", "mse", "mae")
CSV_FIELDS = ("lr", "hr", "algoritmo", "tempo_segundos", "psnr", "ssim", "mse", "mae")

def parse_args():
    p = argparse.ArgumentParser(
        description="Ampliacao por Super Resolução e avaliacao contra imagem HR com Pygame"
    )
    p.add_argument("--lr", required=True, type=Path, help="Imagem ou pasta de baixa resolucao")
    p.add_argument("--hr", required=True, type=Path, help="Imagem ou pasta de referencia de alta resolucao")
    p.add_argument("--algorithm", choices=ALGORITHMS, default="fft", help="Algoritmo de ampliacao")
    p.add_argument("--metric", choices=METRICS, default="all", help="Metrica exibida em destaque")
    p.add_argument("--output", type=Path, help="Arquivo PNG de saida ou pasta para imagens reconstruidas")
    p.add_argument("--csv", type=Path, default=Path("metricas.csv"),
                   help="Arquivo CSV de metricas (padrao: metricas.csv)")
    p.add_argument("--no-gui", action="store_true", help="Nao abrir a interface grafica")
    return p.parse_args()


def load_image(path):
    if not path.is_file():
        raise ValueError(f"Arquivo nao encontrado: {path}")
    if path.suffix.lower() == ".mp4":
        frame_count = 0
        frames_to_load = 1
        cap = cv2.VideoCapture(path)
        pil_image = None
        while cap.isOpened() and frame_count < frames_to_load:
            ret, frame = cap.read()
            # Se 'ret' for False, o vídeo acabou ou houve erro
            if not ret:
                break

            # O OpenCV lê os frames no formato BGR. Convertemos para RGB:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 2. Converte o array do NumPy/OpenCV para um objeto Image do Pillow
            pil_image = Image.fromarray(frame_rgb)

            # --- Faça o que precisar com a imagem PIL aqui ---
            # Exemplo: pil_image.save(f"frame_{frame_count}.png")

            frame_count += 1

        # 3. Libera o arquivo de vídeo da memória
        cap.release()
        cv2.destroyAllWindows()
        return pil_image
    else:
        with Image.open(path) as img:
            return ImageOps.exif_transpose(img).convert("RGB").copy()


def reconstruct(lr, target_size, algorithm):
    """Devolve PIL RGB no tamanho (largura, altura) da referencia."""
    if algorithm in ("bicubic", "lanczos", "nearest"):
        filters = {"bicubic": Image.Resampling.BICUBIC,
                   "lanczos": Image.Resampling.LANCZOS,
                   "nearest": Image.Resampling.NEAREST}
        return lr.resize(target_size, filters[algorithm])
    elif algorithm == "fft":
        # Eixos NumPy da imagem: (altura, largura, canais).
        # scipy.signal.resample usa FFT, completa com zeros nas frequencias
        # ausentes e aplica transformada inversa; trata adequadamente Nyquist.
        w, h = target_size
        pixels = np.asarray(lr, dtype=np.float64)
        interp_h = resample(pixels, h, axis=0)
        interp_hw = resample(interp_h, w, axis=1)
        return Image.fromarray(np.clip(np.rint(interp_hw), 0, 255).astype(np.uint8), "RGB")
    elif algorithm == "pocs-classico":
        return pocs_classico(lr, target_size)
    elif algorithm == "btv":
        return super_resolucao_btv(lr, target_size)


def evaluate(result, reference):
    pred = np.asarray(result, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    diff = pred - ref
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    psnr = math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
    # SSIM sobre imagens RGB, usando valores reais [0,255].
    ssim = None
    if min(ref.shape[:2]) >= 7:
        ssim = float(structural_similarity(
            ref.astype(np.uint8), pred.astype(np.uint8),
            data_range=255, channel_axis=2))
    err = np.mean(np.abs(diff), axis=2)
    heat = np.zeros_like(pred, dtype=np.uint8)
    heat[:, :, 0] = np.clip(err * 3.0, 0, 255).astype(np.uint8)
    heat[:, :, 1] = np.clip(err * 0.6, 0, 255).astype(np.uint8)
    return {"psnr": psnr, "ssim": ssim, "mse": mse, "mae": mae}, Image.fromarray(heat, "RGB")


def fmt_metric(name, value):
    if value is None:
        return f"{name.upper()}: indisponivel (imagem pequena)"
    if math.isinf(value):
        return f"{name.upper()}: infinito"
    unit = " dB" if name == "psnr" else ""
    return f"{name.upper()}: {value:.5f}{unit}"


def validate_pair(lr, hr):
    if hr.width < lr.width or hr.height < lr.height:
        raise ValueError("A imagem HR deve ter largura e altura maior ou igual a imagem LR")
    r_lr, r_hr = lr.width / lr.height, hr.width / hr.height
    if abs(r_lr - r_hr) / r_hr > 0.01:
        raise ValueError(
            "As imagens LR e HR precisam representar a mesma proporcao (aspect ratio)."
        )
    if lr.size == hr.size:
        print("AVISO: LR e HR possuem o mesmo tamanho; nao havera ampliacao.")


def compute(lr, hr, algorithm):
    start = time.perf_counter()
    sr = reconstruct(lr, hr.size, algorithm)
    elapsed = time.perf_counter() - start
    scores, error_image = evaluate(sr, hr)
    print(f"\nAlgoritmo: {algorithm} | LR {lr.size} -> SR {sr.size} | HR {hr.size}")
    for k, v in scores.items():
        print("  " + fmt_metric(k, v))
    return sr, scores, error_image, elapsed


def append_metrics(path, lr_path, hr_path, algorithm, elapsed, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            try:
                header = next(csv.reader(csv_file), None)
            except csv.Error as exc:
                raise ValueError(f"CSV invalido: {path}: {exc}") from exc
        if header != list(CSV_FIELDS):
            raise ValueError(f"Cabecalho de CSV incompativel: {path}")
        with path.open("rb") as csv_file:
            csv_file.seek(-1, 2)
            if csv_file.read(1) not in (b"\n", b"\r"):
                raise ValueError(f"CSV sem quebra de linha final: {path}")
        has_header = True
    else:
        has_header = False

    with path.open("a", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if not has_header:
            writer.writeheader()
        writer.writerow({
            "lr": str(lr_path.resolve()),
            "hr": str(hr_path.resolve()),
            "algoritmo": algorithm,
            "tempo_segundos": elapsed,
            **scores,
        })


def process_directories(args):
    if not args.lr.is_dir() or not args.hr.is_dir():
        raise ValueError("--lr e --hr devem ser ambas pastas ou ambos arquivos.")
    if args.output:
        if args.output.resolve() in (args.lr.resolve(), args.hr.resolve()):
            raise ValueError("A pasta de saida deve ser diferente das pastas LR e HR.")
        args.output.mkdir(parents=True, exist_ok=True)

    extensions = Image.registered_extensions()
    files = sorted(
        (path for path in args.lr.iterdir()
         if path.is_file() and extensions.get(path.suffix.lower()) in Image.OPEN),
        key=lambda path: path.name,
    )
    if not files:
        raise ValueError(f"Nenhuma imagem encontrada na pasta LR: {args.lr}")

    print("IMPORTANTE: LR e HR devem estar registradas/alinhadas para metricas validas.")
    failures = 0
    for lr_path in files:
        hr_path = args.hr / lr_path.name
        print(f"\nImagem: {lr_path.name}", flush=True)
        try:
            lr, hr = load_image(lr_path), load_image(hr_path)
            validate_pair(lr, hr)
            sr, scores, _, elapsed = compute(lr, hr, args.algorithm)
            if args.output:
                destination = args.output / f"sr_{lr_path.name}.png"
                sr.save(destination)
                print(f"Imagem salva em {destination}")
        except (OSError, ValueError) as exc:
            failures += 1
            print(f"ERRO em {lr_path.name}: {exc}", file=sys.stderr, flush=True)
            continue
        append_metrics(args.csv, lr_path, hr_path, args.algorithm, elapsed, scores)

    print(f"\nConcluido: {len(files) - failures} imagem(ns) processada(s), {failures} erro(s).")
    return 2 if failures else 0


def pygame_surface(image):
    # frombuffer pode manter referencia ao buffer; fromstring faz copia.
    return pygame.image.fromstring(image.tobytes(), image.size, "RGB")


def draw_panel(screen, image, title, rect, font, small_font):
    x, y, w, h = rect
    pygame.draw.rect(screen, (30, 36, 48), rect, border_radius=9)
    caption = font.render(title, True, (237, 242, 250))
    screen.blit(caption, (x + 10, y + 8))
    area = pygame.Rect(x + 10, y + 40, max(1, w - 20), max(1, h - 65))
    preview = pygame_surface(image)
    scale = min(area.width / image.width, area.height / image.height)
    iw, ih = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    preview = pygame.transform.smoothscale(preview, (iw, ih))
    px = area.x + (area.width - iw) // 2
    py = area.y + (area.height - ih) // 2
    screen.blit(preview, (px, py))
    dims = small_font.render(f"{image.width} x {image.height} pixels", True, (170, 185, 201))
    screen.blit(dims, (x + 10, y + h - 20))


def main():
    args = parse_args()
    if args.csv.suffix.lower() != ".csv":
        raise ValueError("O arquivo de metricas deve ter extensao .csv.")
    if args.csv.resolve() in (args.lr.resolve(), args.hr.resolve()):
        raise ValueError("O arquivo de metricas deve ser diferente das entradas LR e HR.")
    if args.output and args.csv.resolve() == args.output.resolve():
        raise ValueError("O arquivo de metricas deve ser diferente da saida de imagem.")
    if args.lr.is_dir() or args.hr.is_dir():
        return process_directories(args)

    lr, hr = load_image(args.lr), load_image(args.hr)
    validate_pair(lr, hr)
    print("IMPORTANTE: LR e HR devem estar registradas/alinhadas para metricas validas.")

    algorithm = args.algorithm
    metric = args.metric

    lr_arr = np.asarray(lr)
    hr_arr = np.asarray(hr)
    print("Shape LR: ", lr_arr.shape)
    print("Shape HR: ", hr_arr.shape)
    sr, scores, error_image, elapsed = compute(lr, hr, algorithm)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sr.save(args.output)
        print(f"Imagem salva em {args.output}")
    append_metrics(args.csv, args.lr, args.hr, algorithm, elapsed, scores)
    if args.no_gui:
        return

    pygame.init()
    screen = pygame.display.set_mode((1200, 850), pygame.RESIZABLE)
    pygame.display.set_caption("Super-resolucao - Comparacao Low Resolution vs High Resolution")
    font = pygame.font.SysFont("arial", 21, bold=True)
    small_font = pygame.font.SysFont("arial", 16)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_a, pygame.K_RIGHT):
                    algorithm = ALGORITHMS[(ALGORITHMS.index(algorithm) + 1) % len(ALGORITHMS)]
                    sr, scores, error_image, elapsed = compute(lr, hr, algorithm)
                    append_metrics(args.csv, args.lr, args.hr, algorithm, elapsed, scores)
                elif event.key == pygame.K_m:
                    metric = METRICS[(METRICS.index(metric) + 1) % len(METRICS)]
                elif event.key == pygame.K_s:
                    destination = args.output or Path(f"sr_{algorithm}.png")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    sr.save(destination)
                    print(f"Imagem salva em {destination}")
        width, height = screen.get_size()
        screen.fill((15, 20, 30))
        title = font.render(f"Fourier SR | Algoritmo: {algorithm.upper()} | Metrica: {metric.upper()}", True, (236, 244, 250))
        screen.blit(title, (20, 14))
        help_text = small_font.render("A ou ->: trocar algoritmo    M: trocar metrica    S: salvar SR    ESC: sair", True, (173, 194, 214))
        screen.blit(help_text, (20, 46))
        margin, gap = 18, 14
        top = 82
        bottom_reserved = 120
        panel_w = max(100, (width - 2 * margin - gap) // 2)
        panel_h = max(100, (height - top - bottom_reserved - gap) // 2)
        draw_panel(screen, lr, "Imagem de entrada (LR)", (margin, top, panel_w, panel_h), font, small_font)
        draw_panel(screen, sr, "Reconstrucao (SR)", (margin + panel_w + gap, top, panel_w, panel_h), font, small_font)
        row2 = top + panel_h + gap
        draw_panel(screen, hr, "Referencia (HR)", (margin, row2, panel_w, panel_h), font, small_font)
        draw_panel(screen, error_image, "Erro absoluto (realce visual x3)",
                   (margin + panel_w + gap, row2, panel_w, panel_h), font, small_font)
        names = ("psnr", "ssim", "mse", "mae") if metric == "all" else (metric,)
        metric_line = "    |    ".join(fmt_metric(k, scores[k]) for k in names)
        line = small_font.render(metric_line, True, (120, 230, 178))
        screen.blit(line, (20, height - 68))
        note = small_font.render("Interpolacao FFT de quadro unico: NAO recupera frequencias desconhecidas.", True, (255, 195, 126))
        screen.blit(note, (20, height - 40))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        sys.exit(2)
