import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def super_resolucao_btv(
    imagem_lr: Image.Image,
    tamanho_hr: tuple[int, int],
    iteracoes: int = 200,
    sigma: float = 1.0,
    lambda_btv: float = 0.02,
    alpha: float = 0.7,
    p: int = 2,
    taxa_aprendizado: float = 0.2,
    tolerancia: float = 1e-6,
    epsilon: float = 0.01
) -> Image.Image:
    """
    Super-resolução por otimização com regularização BTV.
    Minimiza:
        E(X) = 0.5 * ||Y - D(B(X))||² + lambda * R_BTV(X)
    Parâmetros:
        imagem_lr:
            Imagem de baixa resolução (PIL).
        tamanho_hr:
            Dimensões desejadas (largura, altura).
        iteracoes:
            Número máximo de iterações.
        sigma:
            Desvio padrão do filtro gaussiano.
        lambda_btv:
            Peso da regularização BTV.
        alpha:
            Decaimento dos pesos espaciais da BTV (0 < alpha < 1).
        p:
            Raio da vizinhança BTV.
        taxa_aprendizado:
            Passo da descida do gradiente.
        tolerancia:
            Limite para interromper o processo.
        epsilon:
            Parâmetro para suavizar a norma L1.
    Retorno:
        Imagem reconstruída em alta resolução (PIL).
    """

    if not 0 < alpha < 1:
        raise ValueError("alpha deve estar entre 0 e 1.")

    if p < 1 or iteracoes < 1:
        raise ValueError("p e iteracoes devem ser positivos.")

    if sigma < 0 or lambda_btv < 0:
        raise ValueError("sigma e lambda_btv não podem ser negativos.")

    if taxa_aprendizado <= 0 or epsilon <= 0:
        raise ValueError("taxa_aprendizado e epsilon devem ser positivos.")

    lr = np.asarray(
        imagem_lr.convert("RGB"),
        dtype=np.float64
    ) / 255.0

    altura_lr, largura_lr, canais = lr.shape
    largura_hr, altura_hr = tamanho_hr

    # Nesta versão, utilizamos fatores inteiros.
    if (
        largura_hr % largura_lr != 0
        or altura_hr % altura_lr != 0
    ):
        raise ValueError(
            "As dimensões HR devem ser múltiplos inteiros "
            "das dimensões LR."
        )

    escala_x = largura_hr // largura_lr
    escala_y = altura_hr // altura_lr

    # Coordenadas de amostragem na imagem HR.
    inicio_x = escala_x // 2
    inicio_y = escala_y // 2

    # --------------------------------------------------
    # 2. Estimativa inicial utilizando Bicubic
    # --------------------------------------------------

    inicial = imagem_lr.convert("RGB").resize(
        tamanho_hr,
        Image.Resampling.BICUBIC
    )

    hr = np.asarray(
        inicial,
        dtype=np.float64
    ) / 255.0

    # --------------------------------------------------
    # 3. Modelo de degradação
    # --------------------------------------------------

    def degradar(imagem):
        """
        Aplica blur seguido de downsampling.

        Y_estimado = D(B(X))
        """

        suavizada = gaussian_filter(
            imagem,
            sigma=(sigma, sigma, 0),
            mode="reflect"
        )

        reduzida = suavizada[
            inicio_y::escala_y,
            inicio_x::escala_x,
            :
        ]

        return reduzida

    # --------------------------------------------------
    # 4. Operador adjunto do modelo de degradação
    # --------------------------------------------------

    def retroprojetar(erro_lr):
        """
        Calcula B^T D^T (erro_lr).

        D^T insere os valores nas posições amostradas.
        B^T aplica o adjunto do filtro gaussiano.
        """

        erro_hr = np.zeros(
            (altura_hr, largura_hr, canais),
            dtype=np.float64
        )

        erro_hr[
            inicio_y::escala_y,
            inicio_x::escala_x,
            :
        ] = erro_lr

        return gaussian_filter(
            erro_hr,
            sigma=(sigma, sigma, 0),
            mode="reflect"
        )

    # --------------------------------------------------
    # 5. Gradiente da regularização BTV
    # --------------------------------------------------

    def gradiente_btv(imagem):
        """
        Calcula o gradiente de uma versão suavizada da BTV.

        R(X) = soma w(d) * sqrt(diff² + epsilon²)

        Cada par de pixels é considerado apenas uma vez.
        """

        gradiente = np.zeros_like(imagem)

        altura, largura, _ = imagem.shape

        for dy in range(-p, p + 1):
            for dx in range(-p, p + 1):

                # Exclui deslocamento nulo.
                if dx == 0 and dy == 0:
                    continue

                # Evita contar o mesmo par duas vezes.
                if dy < 0 or (dy == 0 and dx < 0):
                    continue

                if abs(dy) >= altura or abs(dx) >= largura:
                    continue

                # Peso da vizinhança.
                peso = alpha ** (abs(dx) + abs(dy))

                # Regiões sobrepostas após o deslocamento.
                y0 = max(0, -dy)
                y1 = min(altura, altura - dy)

                x0 = max(0, -dx)
                x1 = min(largura, largura - dx)

                regiao_a = imagem[y0:y1, x0:x1, :]

                regiao_b = imagem[
                    y0 + dy:y1 + dy,
                    x0 + dx:x1 + dx,
                    :
                ]

                # Diferença entre pixels deslocados.
                diferenca = regiao_a - regiao_b

                # Derivada suavizada da norma L1.
                derivada = (
                    peso
                    * diferenca
                    / np.sqrt(diferenca**2 + epsilon**2)
                )

                # Acumula contribuições do par.
                gradiente[
                    y0:y1,
                    x0:x1,
                    :
                ] += derivada

                gradiente[
                    y0 + dy:y1 + dy,
                    x0 + dx:x1 + dx,
                    :
                ] -= derivada

        return gradiente

    # --------------------------------------------------
    # 6. Processo iterativo de otimização
    # --------------------------------------------------

    for i in range(iteracoes):

        hr_anterior = hr.copy()

        # 6.1 Simula a imagem LR a partir da HR.
        lr_estimada = degradar(hr)

        # 6.2 Calcula o erro de reconstrução.
        erro = lr_estimada - lr

        # 6.3 Gradiente do termo de fidelidade.
        gradiente_dados = retroprojetar(erro)

        # 6.4 Gradiente da regularização BTV.
        gradiente_regularizacao = gradiente_btv(hr)

        # 6.5 Gradiente total.
        gradiente_total = (
            gradiente_dados
            + lambda_btv * gradiente_regularizacao
        )

        # 6.6 Atualização pela descida do gradiente.
        hr = hr - taxa_aprendizado * gradiente_total

        # 6.7 Restringe os valores ao intervalo válido.
        hr = np.clip(hr, 0.0, 1.0)

        # 6.8 Critério de convergência.
        diferenca_media = np.mean(
            np.abs(hr - hr_anterior)
        )

        if diferenca_media < tolerancia:
            print(
                f"BTV convergiu na iteração {i + 1}"
            )
            break

    # --------------------------------------------------
    # 7. Converte resultado para PIL
    # --------------------------------------------------

    resultado = np.uint8(
        np.clip(
            np.rint(hr * 255.0),
            0,
            255
        )
    )

    return Image.fromarray(resultado, "RGB")