# Experimento de ampliacao por Fourier (FFT) com Pygame

## Instalar

```bash
python -m pip install -r requirements.txt
```

## Executar

```bash
python super_resolucao.py --lr ./imagens/placas_carro_baixa.png --hr ./imagens/placas_carro_alta.png --algorithm fft --metric all --output resultado.png
```

Alternativas para `--algorithm`: `fft`, `bicubic`, `lanczos`, `nearest`.
Alternativas para `--metric`: `all`, `psnr`, `ssim`, `mse`, `mae`.

Controles: **A** ou **seta direita** muda algoritmo; **M** muda metrica; **S** salva imagem; **ESC** fecha.

Para processar uma imagem individual sem abrir a interface, acrescente
`--no-gui`. As metricas continuam sendo exibidas e salvas no CSV, e `--output`
continua salvando a imagem reconstruida.

### Processamento de pastas

```bash
python super_resolucao.py --lr .\imagens_lr --hr .\imagens_hr --algorithm fft --output .\resultados
```

As metricas sao registradas em `metricas.csv` no diretorio atual. Para escolher
outro arquivo, acrescente `--csv .\resultados\metricas.csv`. O arquivo e criado
se necessario e novas execucoes acrescentam linhas, sem apagar as anteriores.
No modo individual, a primeira avaliacao e cada troca de algoritmo geram uma
nova linha.

Cada linha contem os caminhos absolutos de LR e HR (incluindo os nomes dos
arquivos), o algoritmo, o tempo de reconstrucao em segundos e as metricas PSNR,
SSIM, MSE e MAE em colunas separadas. O tempo nao inclui carregamento, avaliacao
ou gravacao. SSIM indisponivel e registrado como campo vazio; PSNR infinito,
como `inf`. Apenas pares processados com sucesso sao registrados. Um CSV
existente deve ter o mesmo cabecalho e uma quebra de linha final.

O programa processa as imagens diretamente na pasta LR, procurando na pasta HR
uma imagem com **o mesmo nome e extensao**. Subpastas e arquivos que nao sao
imagens sao ignorados. Para cada par, todas as metricas sao exibidas no terminal;
o modo de pastas nao abre a interface grafica. O argumento `--metric` afeta
apenas o destaque na interface do modo individual. A opcao `--no-gui` tambem e
aceita com pastas, mas nao e necessaria nesse caso.

`--output` e opcional e, quando informado, deve indicar uma pasta diferente das
pastas LR e HR. Cada resultado e salvo em PNG como `sr_<nome-original>.png`
(por exemplo, `sr_foto.jpg.png`). Imagens sem referencia correspondente ou
com erro sao informadas, as demais continuam sendo processadas e o programa
retorna codigo 2 se alguma falhar. Uma pasta LR sem imagens tambem e um erro.

A imagem SR e calculada no tamanho exato da imagem HR. As duas entradas precisam retratar **a mesma cena, enquadramento e alinhamento**. A HR e usada apenas na avaliacao e para determinar o tamanho desejado, nunca para completar detalhes da LR.

### Interpretacao

- **PSNR (dB)**: maior tende a ser melhor; infinito significa erro quadratico zero.
- **SSIM**: maior tende a ser melhor (1 = identidade estrutural).
- **MSE e MAE**: menor e melhor (intervalo dos pixels: 0 a 255).
- **Erro**: diferenca absoluta media dos canais por pixel, realcada artificialmente por 3 para visualizacao.

### Limitacao cientifica

Com apenas uma imagem LR, o metodo e **interpolacao pela FFT**, nao a recuperacao comprovada de detalhes espaciais perdidos. `scipy.signal.resample` aplica uma reamostragem de Fourier (zero-padding de frequencias) e pressupoe periodicidade, podendo gerar *ringing* nas bordas. Para realizar super-resolucao multiquadro baseada em reconstrucao no dominio da frequencia, inclua multiplas imagens LR com deslocamentos subpixel, estimativa de movimento, modelo de desfoque e metodo de reconstrucao.
