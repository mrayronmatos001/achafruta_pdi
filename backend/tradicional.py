"""
Módulo da Abordagem Tradicional de PDI — Papel 2 (Engenheiro de PDI: Luis).

Pipeline simples baseado diretamente nas aulas de TAD0018:
1. Pré-processamento: padding branco de 10 px + suavização Gaussiana (Aula 08).
2. Segmentação: separação do objeto em HSV (Aula 05) + abertura/fechamento (Aula 12).
   (Inclui também segmentação por Otsu da Aula 11 para comparação experimental.)
3. Representação: contorno externo de maior área (cv2.findContours, Aulas 14 e 15)
   e máscara binária preenchida do objeto.
4. Descrição numérica (19 dimensões, todas calculadas sobre o objeto segmentado - RN04):
   - Forma (9): circularidade, excentricidade e 7 Momentos de Hu com escala log.
   - Textura estatística na máscara (4): média, variância, uniformidade e entropia.
   - Cor na máscara (6): média e desvio padrão de H, S e V.
5. Padronização z-score congelada na indexação e reutilizada na consulta (RN07).
"""

from pathlib import Path

import cv2
import numpy as np

# Caminho padrão do padronizador z-score salvo durante a indexação da coleção
CAMINHO_SCALER_PADRAO = Path("indices/scaler_tradicional.npz")

# Nomes dos 19 descritores (útil para inspeção, relatórios e gráficos)
NOMES_DESCRITORES = [
    "circularidade",
    "excentricidade",
    "hu_1",
    "hu_2",
    "hu_3",
    "hu_4",
    "hu_5",
    "hu_6",
    "hu_7",
    "textura_media",
    "textura_variancia",
    "textura_uniformidade",
    "textura_entropia",
    "cor_h_media",
    "cor_h_desvio",
    "cor_s_media",
    "cor_s_desvio",
    "cor_v_media",
    "cor_v_desvio",
]

# Cache simples em memória para não reler o arquivo .npz a cada consulta
_CACHE_SCALER: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def aplicar_padding_branco(imagem_bgr: np.ndarray, margem: int = 10) -> np.ndarray:
    """
    Adiciona uma borda branca ao redor da imagem.
    Na Fruits-360, cerca de 7% a 19% das frutas encostam na borda; o padding
    evita contornos achatados e preserva a forma antes das transformações.
    """
    if margem <= 0:
        return imagem_bgr.copy()
    return cv2.copyMakeBorder(
        imagem_bgr,
        top=margem,
        bottom=margem,
        left=margem,
        right=margem,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def _refinar_mascara_e_extrair_contorno(
    mascara_bruta: np.ndarray, tamanho_kernel: int = 5
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Aplica morfologia matemática (abertura para remover ruídos isolados e
    fechamento para tampar buracos internos - Aula 12) e mantém apenas
    o contorno externo de maior área (Aula 14/15).
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (tamanho_kernel, tamanho_kernel)
    )
    # Abertura (erosão -> dilatação): remove pequenos pontos soltos no fundo
    mascara = cv2.morphologyEx(mascara_bruta, cv2.MORPH_OPEN, kernel)
    # Fechamento (dilatação -> erosão): fecha pequenos buracos dentro da fruta
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contornos:
        return np.zeros_like(mascara, dtype=np.uint8), None

    maior_contorno = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(maior_contorno) < 10.0:
        return np.zeros_like(mascara, dtype=np.uint8), None

    # Cria máscara binária limpa contendo somente a região do maior contorno preenchida
    mascara_limpa = np.zeros_like(mascara, dtype=np.uint8)
    cv2.drawContours(
        mascara_limpa, [maior_contorno], contourIdx=-1, color=255, thickness=cv2.FILLED
    )
    return mascara_limpa, maior_contorno


def segmentar_otsu(
    imagem_bgr: np.ndarray, margem: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Segmentação clássica por Otsu em escala de cinza (Aula 11).
    Mantida para comparação experimental com a segmentação em HSV (RN03).

    Retorna: (imagem_com_padding, mascara_binaria, maior_contorno)
    """
    img_pad = aplicar_padding_branco(imagem_bgr, margem=margem)
    cinza = cv2.cvtColor(img_pad, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(cinza, (5, 5), 0)
    # BINARY_INV porque o fundo é branco (claro) e a fruta é mais escura
    _, mascara_bruta = cv2.threshold(
        suavizada, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    mascara, contorno = _refinar_mascara_e_extrair_contorno(mascara_bruta)
    return img_pad, mascara, contorno


def segmentar_objeto(
    imagem_bgr: np.ndarray,
    margem: int = 10,
    limiar_s: int = 25,
    limiar_v: int = 235,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Segmentação oficial do sistema usando o espaço de cores HSV (Aula 05) +
    suavização Gaussiana (Aula 08) + abertura e fechamento (Aula 12).

    Por que HSV em vez de Otsu na Fruits-360?
    O fundo branco possui baixa saturação (S baixo) e alto brilho (V alto).
    Frutas claras (como limão e maçã verde) viram cinza claro e perdem partes
    no Otsu, mas mantêm saturação alta em HSV e são separadas com precisão.

    Retorna: (imagem_com_padding, mascara_binaria, maior_contorno)
    """
    img_pad = aplicar_padding_branco(imagem_bgr, margem=margem)
    suavizada = cv2.GaussianBlur(img_pad, (5, 5), 0)
    hsv = cv2.cvtColor(suavizada, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)

    # Pixel pertence ao objeto se tiver cor (S > limiar_s) OU não for branco brilhante (V < limiar_v)
    mascara_bruta = np.where((s > limiar_s) | (v < limiar_v), 255, 0).astype(np.uint8)
    mascara, contorno = _refinar_mascara_e_extrair_contorno(mascara_bruta)
    return img_pad, mascara, contorno


def _mascara_imagem_inteira(imagem_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fallback / modo sem segmentação: máscara preenchida na imagem inteira."""
    h, w = imagem_bgr.shape[:2]
    mascara = np.full((h, w), 255, dtype=np.uint8)
    contorno = np.array(
        [[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]], dtype=np.int32
    )
    return mascara, contorno


def extrair_descritores_brutos(
    imagem_bgr: np.ndarray,
    usar_segmentacao: bool = True,
    metodo_segmentacao: str = "hsv",
    incluir_cor: bool = True,
) -> np.ndarray:
    """
    Extrai o vetor numérico bruto (sem z-score) de uma imagem BGR.

    Parâmetros:
    - usar_segmentacao: True usa a máscara segmentada (obrigatório - RN04);
      False usa a imagem inteira (apenas para o experimento comparativo do Papel 2).
    - metodo_segmentacao: "hsv" (oficial) ou "otsu" (comparativo).
    - incluir_cor: True retorna 19 dimensões (forma + textura + cor);
      False retorna 13 dimensões (apenas forma + textura).
    """
    if usar_segmentacao:
        if metodo_segmentacao == "otsu":
            img_proc, mascara, contorno = segmentar_otsu(imagem_bgr)
        else:
            img_proc, mascara, contorno = segmentar_objeto(imagem_bgr)

        # Proteção caso uma transformação extrema (ex.: brilho muito alto) apague a fruta
        if contorno is None or np.count_nonzero(mascara) < 10:
            img_proc = imagem_bgr
            mascara, contorno = _mascara_imagem_inteira(img_proc)
    else:
        img_proc = imagem_bgr
        mascara, contorno = _mascara_imagem_inteira(img_proc)

    # 1) Descritores de FORMA (sobre o contorno e a máscara - Aula 15)
    area = float(cv2.contourArea(contorno))
    perimetro = float(cv2.arcLength(contorno, True))
    circularidade = (4.0 * np.pi * area) / (perimetro ** 2) if perimetro > 0 else 0.0

    excentricidade = 0.0
    if len(contorno) >= 5:
        try:
            _, (eixo1, eixo2), _ = cv2.fitEllipse(contorno)
            a = max(eixo1, eixo2) / 2.0
            b = min(eixo1, eixo2) / 2.0
            if a > 0:
                excentricidade = float(np.sqrt(max(0.0, 1.0 - (b ** 2 / a ** 2))))
        except cv2.error:
            excentricidade = 0.0

    momentos = cv2.moments(mascara)
    hu = cv2.HuMoments(momentos).flatten()
    # Ajuste logarítmico exatamente como na Aula 15 (p. 48), com 1e-12 evitando log(0)
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    # 2) Descritores de TEXTURA ESTATÍSTICA (somente nos pixels da máscara - Aula 15)
    cinza = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY)
    pixels_cinza = cinza[mascara > 0]
    textura_media = float(np.mean(pixels_cinza))
    textura_variancia = float(np.var(pixels_cinza))

    hist = cv2.calcHist([cinza], [0], mascara, [256], [0, 256]).flatten()
    soma_hist = float(hist.sum())
    if soma_hist > 0:
        p = hist / soma_hist
        uniformidade = float(np.sum(p ** 2))
        p_positivos = p[p > 0]
        entropia = float(-np.sum(p_positivos * np.log2(p_positivos)))
    else:
        uniformidade = 0.0
        entropia = 0.0

    caracteristicas = [
        circularidade,
        excentricidade,
        *hu_log.tolist(),
        textura_media,
        textura_variancia,
        uniformidade,
        entropia,
    ]

    # 3) Descritores de COR em HSV (somente nos pixels da máscara - Aula 05)
    if incluir_cor:
        hsv = cv2.cvtColor(img_proc, cv2.COLOR_BGR2HSV)
        pixels_hsv = hsv[mascara > 0]
        for canal in range(3):
            valores_canal = pixels_hsv[:, canal]
            caracteristicas.append(float(np.mean(valores_canal)))
            caracteristicas.append(float(np.std(valores_canal)))

    vetor = np.array(caracteristicas, dtype=np.float32)
    return np.nan_to_num(vetor, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ajustar_e_salvar_scaler(
    vetores_brutos: np.ndarray,
    caminho_scaler: str | Path = CAMINHO_SCALER_PADRAO,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula média e desvio padrão por atributo sobre a coleção indexada e salva
    em arquivo .npz para ser reutilizado de forma idêntica nas consultas (RN07).
    """
    matriz = np.asarray(vetores_brutos, dtype=np.float32)
    media = matriz.mean(axis=0).astype(np.float32)
    desvio = matriz.std(axis=0).astype(np.float32)
    # Proteção contra divisão por zero caso algum descritor seja constante
    desvio = np.where(desvio < 1e-8, 1.0, desvio).astype(np.float32)

    caminho = Path(caminho_scaler)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez(caminho, media=media, desvio=desvio)

    # Atualiza cache em memória
    _CACHE_SCALER[str(caminho.resolve())] = (media, desvio)
    return media, desvio


def carregar_scaler(
    caminho_scaler: str | Path = CAMINHO_SCALER_PADRAO,
) -> tuple[np.ndarray, np.ndarray]:
    """Carrega média e desvio padrão do z-score salvos na indexação."""
    caminho = Path(caminho_scaler)
    chave = str(caminho.resolve())
    if chave not in _CACHE_SCALER:
        if not caminho.is_file():
            raise FileNotFoundError(
                f"Padronizador z-score não encontrado em '{caminho}'. "
                "Execute primeiro a indexação da coleção (ajustar_e_salvar_scaler)."
            )
        dados = np.load(caminho)
        _CACHE_SCALER[chave] = (
            dados["media"].astype(np.float32),
            dados["desvio"].astype(np.float32),
        )
    return _CACHE_SCALER[chave]


def padronizar_vetor(
    vetor_bruto: np.ndarray,
    caminho_scaler: str | Path = CAMINHO_SCALER_PADRAO,
) -> np.ndarray:
    """Aplica z-score: (x - media) / desvio usando os parâmetros da coleção."""
    media, desvio = carregar_scaler(caminho_scaler)
    padronizado = (np.asarray(vetor_bruto, dtype=np.float32) - media) / desvio
    return np.nan_to_num(padronizado, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extrair_vetor_tradicional(
    imagem_bgr: np.ndarray,
    padronizar: bool = True,
    caminho_scaler: str | Path = CAMINHO_SCALER_PADRAO,
) -> np.ndarray:
    """
    Função principal do contrato entre módulos (Agentes.md).
    Recebe uma imagem BGR (OpenCV) e retorna vetor 1D float32 de 19 dimensões.

    - Na indexação da coleção: chamar com padronizar=False para coletar os vetores
      brutos, chamar ajustar_e_salvar_scaler(...) e padronizar a matriz.
    - Nas consultas (teste ou externas): manter padronizar=True (padrão) para
      garantir consistência com a indexação (RN07).
    """
    vetor_bruto = extrair_descritores_brutos(
        imagem_bgr, usar_segmentacao=True, metodo_segmentacao="hsv", incluir_cor=True
    )
    if padronizar:
        return padronizar_vetor(vetor_bruto, caminho_scaler=caminho_scaler)
    return vetor_bruto


def gerar_visualizacao_segmentacao(
    imagem_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Auxiliar visual (útil para relatórios e para a interface do Arquiteto):
    retorna (mascara_binaria, imagem_com_contorno_verde).
    """
    img_pad, mascara, contorno = segmentar_objeto(imagem_bgr)
    img_contorno = img_pad.copy()
    if contorno is not None:
        cv2.drawContours(img_contorno, [contorno], -1, (0, 180, 0), 2)
    return mascara, img_contorno
