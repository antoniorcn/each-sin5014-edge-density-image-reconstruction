import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, zoom


def pocs_classico(
    imagem_lr: Image.Image,
    tamanho_hr: tuple[int, int],
    iteracoes: int = 50,
    sigma: float = 1.0,
    alpha: float = 0.2,
    tolerancia: float = 1e-5
) -> Image.Image:
    """
    Reconstrução iterativa de uma imagem utilizando POCS.

    Parâmetros:
        imagem_lr: imagem de baixa resolução (PIL).
        tamanho_hr: dimensões desejadas (largura, altura).
        iteracoes: número máximo de iterações.
        sigma: desvio padrão do filtro gaussiano.
        alpha: intensidade da correção.
        tolerancia: critério de convergência.

    Retorno:
        Imagem reconstruída em alta resolução (PIL).
    """

    # Converte a imagem LR para uma matriz
    lr = np.asarray(
        imagem_lr.convert("RGB"),
        dtype=np.float64
    ) / 255.0

    altura_lr, largura_lr, canais = lr.shape
    largura_hr, altura_hr = tamanho_hr

    # Estimativa inicial por interpolação bicúbica
    imagem_inicial = imagem_lr.convert("RGB").resize(
        tamanho_hr,
        Image.Resampling.BICUBIC
    )

    hr = np.asarray(
        imagem_inicial,
        dtype=np.float64
    ) / 255.0

    for i in range(iteracoes):

        hr_anterior = hr.copy()

        # 1. Simula o processo de aquisição da imagem LR
        imagem_suavizada = gaussian_filter(
            hr,
            sigma=(sigma, sigma, 0)
        )

        # 2. Reduz a imagem estimada para a resolução LR
        lr_estimada = np.asarray(
            Image.fromarray(
                np.uint8(np.clip(imagem_suavizada * 255, 0, 255))
            ).resize(
                (largura_lr, altura_lr),
                Image.Resampling.BICUBIC
            ),
            dtype=np.float64
        ) / 255.0

        # 3. Calcula o erro entre LR original e estimada
        erro = lr - lr_estimada

        # 4. Amplia o erro para a resolução HR
        erro_hr = zoom(
            erro,
            (
                altura_hr / altura_lr,
                largura_hr / largura_lr,
                1
            ),
            order=3
        )

        # 5. Corrige a estimativa de alta resolução
        hr = hr + alpha * erro_hr

        # 6. Projeta os valores para o conjunto válido [0,1]
        hr = np.clip(hr, 0.0, 1.0)

        # 7. Verifica convergência
        diferenca = np.mean(
            np.abs(hr - hr_anterior)
        )

        if diferenca < tolerancia:
            print(f"POCS convergiu na iteração {i + 1}")
            break

    # Converte para imagem PIL
    resultado = np.uint8(
        np.clip(hr * 255.0, 0, 255)
    )

    return Image.fromarray(resultado, "RGB")