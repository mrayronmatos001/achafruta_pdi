"""
Script de validação da Etapa 2 — Papel 2 (Engenheiro de PDI: Luis).

Faz o mínimo necessário para validar backend/tradicional.py e backend/profundo.py
e gerar as primeiras evidências visuais e numéricas de comparação:
1. Gera a grade visual das 12 classes: Original | Padding | Otsu | HSV | Contorno.
2. Testa tradicional.py em todas as 1.020 (coleção) + 240 (teste) imagens e salva
   indices/scaler_tradicional.npz.
3. Compara rapidamente com FAISS (IndexFlatL2) nas 240 consultas de teste:
   - Otsu (19D) vs. HSV (19D)
   - HSV sem cor (13D) vs. HSV com cor (19D)
   - Sem segmentação (19D) vs. Com segmentação HSV (19D)
4. Testa profundo.py (DINOv2 dinov2_vits14) nas 1.020 + 240 imagens em CPU.
5. Salva o resumo em experimentos/papel2_pdi/resumo_validacao_etapa2.csv.
"""

import sys
import time
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import cv2
import faiss
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.profundo import extrair_lote_profundo, extrair_vetor_profundo
from backend.tradicional import (
    ajustar_e_salvar_scaler,
    aplicar_padding_branco,
    extrair_descritores_brutos,
    extrair_vetor_tradicional,
    segmentar_objeto,
    segmentar_otsu,
)

PASTA_COLECAO = RAIZ_PROJETO / "dados" / "colecao"
PASTA_TESTE = RAIZ_PROJETO / "dados" / "consultas_teste"
PASTA_SAIDA = RAIZ_PROJETO / "experimentos" / "papel2_pdi"
CAMINHO_SCALER = RAIZ_PROJETO / "indices" / "scaler_tradicional.npz"


def carregar_conjunto(pasta: Path) -> tuple[list[np.ndarray], list[str], list[Path]]:
    """Lê todas as imagens organizadas em subpastas <classe>/*.jpg."""
    imagens, classes, caminhos = [], [], []
    for subpasta in sorted([p for p in pasta.iterdir() if p.is_dir()]):
        for arq in sorted(subpasta.glob("*.jpg")):
            img = cv2.imread(str(arq))
            if img is None:
                raise RuntimeError(f"Falha ao ler imagem: {arq}")
            imagens.append(img)
            classes.append(subpasta.name)
            caminhos.append(arq)
    return imagens, classes, caminhos


def gerar_grade_segmentacao_12_classes() -> Path:
    """Salva figura comparando Otsu vs. HSV + Morfologia em 1 imagem de cada classe."""
    subpastas = sorted([p for p in PASTA_COLECAO.iterdir() if p.is_dir()])
    fig, eixos = plt.subplots(len(subpastas), 5, figsize=(11, 22))
    titulos = ["Original", "Padding 10 px", "Máscara Otsu", "Máscara HSV+Morf", "Contorno HSV"]

    for col, titulo in enumerate(titulos):
        eixos[0, col].set_title(titulo, fontsize=10, fontweight="bold")

    for linha, subpasta in enumerate(subpastas):
        arq = sorted(subpasta.glob("*.jpg"))[0]
        img_bgr = cv2.imread(str(arq))
        img_pad = aplicar_padding_branco(img_bgr, margem=10)
        _, mask_otsu, _ = segmentar_otsu(img_bgr)
        img_pad_hsv, mask_hsv, contorno = segmentar_objeto(img_bgr)

        img_contorno = img_pad_hsv.copy()
        if contorno is not None:
            cv2.drawContours(img_contorno, [contorno], -1, (0, 180, 0), 2)

        paineis = [
            (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(img_pad, cv2.COLOR_BGR2RGB), None),
            (mask_otsu, "gray"),
            (mask_hsv, "gray"),
            (cv2.cvtColor(img_contorno, cv2.COLOR_BGR2RGB), None),
        ]
        for col, (img_mostrar, cmap) in enumerate(paineis):
            ax = eixos[linha, col]
            ax.imshow(img_mostrar, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(subpasta.name, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)

    plt.tight_layout()
    caminho_fig = PASTA_SAIDA / "comparacao_segmentacao_12_classes.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho_fig


def avaliar_faiss_l2(
    vetores_col: np.ndarray,
    classes_col: list[str],
    vetores_tst: np.ndarray,
    classes_tst: list[str],
) -> tuple[float, float]:
    """
    Avalia rapidamente via FAISS IndexFlatL2 nas 240 consultas de teste:
    - Top-1 (%): a 1ª imagem retornada é da mesma classe da consulta.
    - Precision@5 (%): média da fração de acertos nas 5 imagens retornadas.
    """
    col = np.ascontiguousarray(vetores_col, dtype=np.float32)
    tst = np.ascontiguousarray(vetores_tst, dtype=np.float32)
    assert np.isfinite(col).all() and np.isfinite(tst).all(), "Encontrados valores NaN ou Inf!"

    indice = faiss.IndexFlatL2(col.shape[1])
    indice.add(col)
    _, indices_ret = indice.search(tst, 5)

    acertos_top1 = 0
    precisao_5_lista = []
    for i, classe_real in enumerate(classes_tst):
        retornadas = [classes_col[idx] for idx in indices_ret[i]]
        if retornadas[0] == classe_real:
            acertos_top1 += 1
        precisao_5_lista.append(sum(1 for c in retornadas if c == classe_real) / 5.0)

    top1_pct = 100.0 * acertos_top1 / len(classes_tst)
    p5_pct = 100.0 * float(np.mean(precisao_5_lista))
    return top1_pct, p5_pct


def padronizar_par(
    col_bruto: np.ndarray, tst_bruto: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica z-score calculado somente na coleção e aplicado no teste (RN07)."""
    media = col_bruto.mean(axis=0).astype(np.float32)
    desvio = col_bruto.std(axis=0).astype(np.float32)
    desvio = np.where(desvio < 1e-8, 1.0, desvio).astype(np.float32)
    return ((col_bruto - media) / desvio).astype(np.float32), (
        (tst_bruto - media) / desvio
    ).astype(np.float32)


def main() -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    print("1) Carregando base Fruits-360...")
    imgs_col, cls_col, _ = carregar_conjunto(PASTA_COLECAO)
    imgs_tst, cls_tst, _ = carregar_conjunto(PASTA_TESTE)
    print(f"   Coleção: {len(imgs_col)} imagens | Consultas teste: {len(imgs_tst)} imagens")

    print("2) Gerando figura comparativa Otsu vs. HSV nas 12 classes...")
    fig_path = gerar_grade_segmentacao_12_classes()
    print(f"   Figura salva em: {fig_path}")

    resultados = []

    # --- Comparação A: HSV oficial (19D) + salvar scaler oficial ---
    print("3) Validando Tradicional oficial (HSV + Morfologia, 19D)...")
    t0 = time.perf_counter()
    col_hsv19_bruto = np.vstack([extrair_vetor_tradicional(img, padronizar=False) for img in imgs_col])
    ajustar_e_salvar_scaler(col_hsv19_bruto, caminho_scaler=CAMINHO_SCALER)
    col_hsv19 = np.vstack([extrair_vetor_tradicional(img, padronizar=True, caminho_scaler=CAMINHO_SCALER) for img in imgs_col])
    tempo_col_hsv = time.perf_counter() - t0

    t0 = time.perf_counter()
    tst_hsv19 = np.vstack([extrair_vetor_tradicional(img, padronizar=True, caminho_scaler=CAMINHO_SCALER) for img in imgs_tst])
    tempo_tst_hsv = time.perf_counter() - t0

    assert col_hsv19.shape == (len(imgs_col), 19) and col_hsv19.dtype == np.float32
    top1, p5 = avaliar_faiss_l2(col_hsv19, cls_col, tst_hsv19, cls_tst)
    resultados.append(
        {
            "configuracao": "Tradicional Oficial (HSV + Morfologia, 19D)",
            "dimensao": 19,
            "tempo_colecao_s": round(tempo_col_hsv, 2),
            "tempo_medio_consulta_ms": round(1000.0 * tempo_tst_hsv / len(imgs_tst), 2),
            "acerto_top1_pct": round(top1, 2),
            "precision_at_5_pct": round(p5, 2),
        }
    )
    print(f"   HSV 19D -> Top-1: {top1:.2f}% | P@5: {p5:.2f}% | Scaler salvo em {CAMINHO_SCALER}")

    # --- Comparação B: Otsu (19D) ---
    print("4) Comparando com Otsu (19D)...")
    t0 = time.perf_counter()
    col_otsu_b = np.vstack([extrair_descritores_brutos(img, True, "otsu", True) for img in imgs_col])
    tst_otsu_b = np.vstack([extrair_descritores_brutos(img, True, "otsu", True) for img in imgs_tst])
    tempo_otsu = time.perf_counter() - t0
    col_otsu, tst_otsu = padronizar_par(col_otsu_b, tst_otsu_b)
    top1, p5 = avaliar_faiss_l2(col_otsu, cls_col, tst_otsu, cls_tst)
    resultados.append(
        {
            "configuracao": "Tradicional Otsu (cinza, 19D)",
            "dimensao": 19,
            "tempo_colecao_s": round(tempo_otsu, 2),
            "tempo_medio_consulta_ms": round(1000.0 * tempo_otsu / (len(imgs_col) + len(imgs_tst)), 2),
            "acerto_top1_pct": round(top1, 2),
            "precision_at_5_pct": round(p5, 2),
        }
    )
    print(f"   Otsu 19D -> Top-1: {top1:.2f}% | P@5: {p5:.2f}%")

    # --- Comparação C: HSV sem cor (13D) ---
    print("5) Comparando com HSV sem cor (13D)...")
    t0 = time.perf_counter()
    col_13_b = np.vstack([extrair_descritores_brutos(img, True, "hsv", False) for img in imgs_col])
    tst_13_b = np.vstack([extrair_descritores_brutos(img, True, "hsv", False) for img in imgs_tst])
    tempo_13 = time.perf_counter() - t0
    col_13, tst_13 = padronizar_par(col_13_b, tst_13_b)
    top1, p5 = avaliar_faiss_l2(col_13, cls_col, tst_13, cls_tst)
    resultados.append(
        {
            "configuracao": "Tradicional HSV sem cor (13D)",
            "dimensao": 13,
            "tempo_colecao_s": round(tempo_13, 2),
            "tempo_medio_consulta_ms": round(1000.0 * tempo_13 / (len(imgs_col) + len(imgs_tst)), 2),
            "acerto_top1_pct": round(top1, 2),
            "precision_at_5_pct": round(p5, 2),
        }
    )
    print(f"   HSV 13D (sem cor) -> Top-1: {top1:.2f}% | P@5: {p5:.2f}%")

    # --- Comparação D: Sem segmentação (imagem inteira, 19D) ---
    print("6) Comparando sem segmentação (imagem inteira, 19D)...")
    t0 = time.perf_counter()
    col_noseg_b = np.vstack([extrair_descritores_brutos(img, False, "hsv", True) for img in imgs_col])
    tst_noseg_b = np.vstack([extrair_descritores_brutos(img, False, "hsv", True) for img in imgs_tst])
    tempo_noseg = time.perf_counter() - t0
    col_noseg, tst_noseg = padronizar_par(col_noseg_b, tst_noseg_b)
    top1, p5 = avaliar_faiss_l2(col_noseg, cls_col, tst_noseg, cls_tst)
    resultados.append(
        {
            "configuracao": "Tradicional sem segmentação (imagem inteira, 19D)",
            "dimensao": 19,
            "tempo_colecao_s": round(tempo_noseg, 2),
            "tempo_medio_consulta_ms": round(1000.0 * tempo_noseg / (len(imgs_col) + len(imgs_tst)), 2),
            "acerto_top1_pct": round(top1, 2),
            "precision_at_5_pct": round(p5, 2),
        }
    )
    print(f"   Sem segmentação 19D -> Top-1: {top1:.2f}% | P@5: {p5:.2f}%")

    # --- Validação E: DINOv2 (dinov2_vits14, 384D) ---
    print("7) Validando Abordagem Profunda (DINOv2 dinov2_vits14, 384D em CPU)...")
    # Warm-up + teste da função unitária do contrato
    v_unit = extrair_vetor_profundo(imgs_col[0])
    assert v_unit.shape == (384,) and v_unit.dtype == np.float32 and np.isfinite(v_unit).all()

    t0 = time.perf_counter()
    col_dino = extrair_lote_profundo(imgs_col, batch_size=32)
    tempo_col_dino = time.perf_counter() - t0

    t0 = time.perf_counter()
    tst_dino = extrair_lote_profundo(imgs_tst, batch_size=32)
    tempo_tst_dino = time.perf_counter() - t0

    assert col_dino.shape == (len(imgs_col), 384) and col_dino.dtype == np.float32
    # Verifica consistência entre extração unitária e em lote
    diff_max = float(np.max(np.abs(v_unit - col_dino[0])))
    print(f"   Consistência unitário vs. lote DINOv2 (diff max): {diff_max:.2e}")

    top1, p5 = avaliar_faiss_l2(col_dino, cls_col, tst_dino, cls_tst)
    resultados.append(
        {
            "configuracao": "Profunda DINOv2 (dinov2_vits14, 384D)",
            "dimensao": 384,
            "tempo_colecao_s": round(tempo_col_dino, 2),
            "tempo_medio_consulta_ms": round(1000.0 * tempo_tst_dino / len(imgs_tst), 2),
            "acerto_top1_pct": round(top1, 2),
            "precision_at_5_pct": round(p5, 2),
        }
    )
    print(f"   DINOv2 384D -> Top-1: {top1:.2f}% | P@5: {p5:.2f}% | Tempo coleção: {tempo_col_dino:.1f}s")

    df = pd.DataFrame(resultados)
    caminho_csv = PASTA_SAIDA / "resumo_validacao_etapa2.csv"
    df.to_csv(caminho_csv, index=False, encoding="utf-8-sig")
    print(f"\nResumo salvo em: {caminho_csv}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
