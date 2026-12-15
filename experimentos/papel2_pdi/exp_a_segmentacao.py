"""
Experimento 3A — Qualidade da Segmentação (IoU) e Impacto nos Descritores (Papel 2: Luis).

Objetivos (Seção 3.2 do edital + RN03 e RN04):
1. Construir e salvar 24 máscaras de referência (2 por classe, seed=42) usando
   separação independente do fundo branco conectado às bordas da imagem (flood-fill
   em RGB + preenchimento de interior), gerando grade para inspeção visual.
2. Medir a qualidade da segmentação por IoU (média, mediana, desvio padrão, mín, máx)
   comparando Otsu (escala de cinza) vs. HSV + Morfologia (método oficial).
3. Avaliar a influência da segmentação sobre os descritores tradicionais (RN04),
   comparando: Com segmentação HSV vs. Otsu vs. Sem segmentação (imagem inteira)
   em consultas limpas e sob alterações geométricas (escala 0,50x e translação 30%).
"""

import random
import sys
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

from backend.tradicional import (
    aplicar_padding_branco,
    extrair_descritores_brutos,
    segmentar_objeto,
    segmentar_otsu,
)

SEED = 42
MARGEM_PAD = 10
PASTA_COLECAO = RAIZ_PROJETO / "dados" / "colecao"
PASTA_TESTE = RAIZ_PROJETO / "dados" / "consultas_teste"
PASTA_SAIDA = RAIZ_PROJETO / "experimentos" / "papel2_pdi"
PASTA_MASCARAS_GT = PASTA_SAIDA / "mascaras_gt"


def gerar_mascara_referencia_independente(
    imagem_bgr: np.ndarray, margem: int = MARGEM_PAD, tol_rgb: float = 28.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gera máscara de referência (ground truth) independente de Otsu e HSV:
    usa distância Euclidiana ao branco puro (255, 255, 255) em RGB + flood-fill
    a partir dos 4 cantos da imagem com padding (separa apenas fundo conectado à borda)
    e preenche o interior da fruta. Todas as 24 máscaras são inspecionadas visualmente.
    """
    img_pad = aplicar_padding_branco(imagem_bgr, margem=margem)
    dist_branco = np.linalg.norm(
        255.0 - img_pad.astype(np.float32), axis=2
    )
    candidato_fundo = (dist_branco < tol_rgb).astype(np.uint8) * 255

    # Flood-fill a partir do canto (0, 0) para marcar somente o fundo externo conectado
    h, w = candidato_fundo.shape
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    fundo_conectado = candidato_fundo.copy()
    cv2.floodFill(fundo_conectado, ff_mask, seedPoint=(0, 0), newVal=128)
    mascara_obj = np.where(fundo_conectado == 128, 0, 255).astype(np.uint8)

    # Mantém apenas o contorno externo principal preenchido (remove eventual ruído de 1 px)
    contornos, _ = cv2.findContours(mascara_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mascara_gt = np.zeros_like(mascara_obj)
    if contornos:
        maior = max(contornos, key=cv2.contourArea)
        cv2.drawContours(mascara_gt, [maior], -1, 255, thickness=cv2.FILLED)
    return img_pad, mascara_gt


def calcular_iou(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    """Intersection over Union (IoU) entre duas máscaras binárias."""
    p = mask_pred > 0
    g = mask_gt > 0
    intersecao = int(np.logical_and(p, g).sum())
    uniao = int(np.logical_or(p, g).sum())
    return float(intersecao / uniao) if uniao > 0 else 0.0


def transformar_escala(img_bgr: np.ndarray, fator: float) -> np.ndarray:
    """Escala centralizada sobre fundo branco (canvas original)."""
    img_pad = aplicar_padding_branco(img_bgr, margem=MARGEM_PAD)
    h, w = img_pad.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=0.0, scale=fator)
    return cv2.warpAffine(
        img_pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def transformar_translacao(img_bgr: np.ndarray, frac: float) -> np.ndarray:
    """Translação horizontal + vertical com replicação do fundo branco."""
    img_pad = aplicar_padding_branco(img_bgr, margem=MARGEM_PAD)
    h, w = img_pad.shape[:2]
    tx, ty = w * frac, h * (frac * 0.5)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(
        img_pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def carregar_imagens_pasta(pasta: Path) -> tuple[list[np.ndarray], list[str], list[Path]]:
    imgs, classes, paths = [], [], []
    for sub in sorted([p for p in pasta.iterdir() if p.is_dir()]):
        for arq in sorted(sub.glob("*.jpg")):
            img = cv2.imread(str(arq))
            if img is not None:
                imgs.append(img)
                classes.append(sub.name)
                paths.append(arq)
    return imgs, classes, paths


def avaliar_p5_por_classe(
    vet_col: np.ndarray,
    cls_col: list[str],
    vet_q: np.ndarray,
    cls_q: list[str],
) -> float:
    """Precision@5 média (%) usando FAISS IndexFlatL2 + z-score da coleção."""
    media = vet_col.mean(axis=0).astype(np.float32)
    desvio = vet_col.std(axis=0).astype(np.float32)
    desvio = np.where(desvio < 1e-8, 1.0, desvio).astype(np.float32)

    col_z = np.ascontiguousarray((vet_col - media) / desvio, dtype=np.float32)
    q_z = np.ascontiguousarray((vet_q - media) / desvio, dtype=np.float32)

    idx = faiss.IndexFlatL2(col_z.shape[1])
    idx.add(col_z)
    _, ids = idx.search(q_z, 5)

    p5s = []
    for i, c_real in enumerate(cls_q):
        ret = [cls_col[j] for j in ids[i]]
        p5s.append(sum(1 for c in ret if c == c_real) / 5.0)
    return 100.0 * float(np.mean(p5s))


def main() -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    PASTA_MASCARAS_GT.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    subpastas = sorted([p for p in PASTA_COLECAO.iterdir() if p.is_dir()])

    # 1) Seleciona 24 imagens (2 por classe) para avaliação de IoU
    amostra_gt = []
    for sub in subpastas:
        arqs = sorted(sub.glob("*.jpg"))
        escolhidos = rng.sample(arqs, 2)
        for arq in escolhidos:
            amostra_gt.append((sub.name, arq))

    linhas_iou = []
    fig_gt, eixos_gt = plt.subplots(6, 4, figsize=(10, 14))
    eixos_flat = eixos_gt.flatten()

    for idx_i, (classe, arq) in enumerate(amostra_gt):
        img_bgr = cv2.imread(str(arq))
        img_pad, mask_gt = gerar_mascara_referencia_independente(img_bgr)
        _, mask_otsu, _ = segmentar_otsu(img_bgr, margem=MARGEM_PAD)
        _, mask_hsv, _ = segmentar_objeto(img_bgr, margem=MARGEM_PAD)

        nome_mask = f"{classe.replace(' ', '_')}__{arq.stem}_gt.png"
        cv2.imwrite(str(PASTA_MASCARAS_GT / nome_mask), mask_gt)

        iou_otsu = calcular_iou(mask_otsu, mask_gt)
        iou_hsv = calcular_iou(mask_hsv, mask_gt)
        linhas_iou.append(
            {
                "classe": classe,
                "arquivo": arq.name,
                "mascara_gt": nome_mask,
                "iou_otsu": round(iou_otsu, 4),
                "iou_hsv": round(iou_hsv, 4),
                "ganho_hsv_sobre_otsu": round(iou_hsv - iou_otsu, 4),
            }
        )

        # Desenha contorno GT (azul) vs HSV (verde) para inspeção visual
        vis = img_pad.copy()
        cnt_gt, _ = cv2.findContours(mask_gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt_hsv, _ = cv2.findContours(mask_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnt_gt, -1, (255, 0, 0), 2)   # Azul = GT
        cv2.drawContours(vis, cnt_hsv, -1, (0, 200, 0), 1)  # Verde = HSV
        ax = eixos_flat[idx_i]
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{classe}\nIoU HSV={iou_hsv:.3f} | Otsu={iou_otsu:.3f}", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig_gt.suptitle(
        "Verificação das 24 Máscaras de Referência (Azul=GT | Verde=HSV)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fig_gt.savefig(PASTA_SAIDA / "verificacao_mascaras_gt_24.png", dpi=140, bbox_inches="tight")
    plt.close(fig_gt)

    df_iou = pd.DataFrame(linhas_iou)
    df_iou.to_csv(PASTA_SAIDA / "resultados_iou_segmentacao.csv", index=False, encoding="utf-8-sig")

    # Resumo estatístico (média, mediana, desvio padrão, mín, máx)
    resumo_iou = []
    for col_nome, rotulo in [("iou_otsu", "Otsu (escala de cinza)"), ("iou_hsv", "HSV + Morfologia (oficial)")]:
        vals = df_iou[col_nome].values
        resumo_iou.append(
            {
                "metodo": rotulo,
                "n_imagens": len(vals),
                "media_iou": round(float(np.mean(vals)), 4),
                "mediana_iou": round(float(np.median(vals)), 4),
                "desvio_padrao_iou": round(float(np.std(vals, ddof=1)), 4),
                "min_iou": round(float(np.min(vals)), 4),
                "max_iou": round(float(np.max(vals)), 4),
            }
        )
    df_resumo_iou = pd.DataFrame(resumo_iou)
    df_resumo_iou.to_csv(PASTA_SAIDA / "resumo_iou_por_metodo.csv", index=False, encoding="utf-8-sig")

    # Boxplot comparativo de IoU (Otsu vs. HSV)
    fig_bp, ax_bp = plt.subplots(figsize=(6.5, 4.2))
    ax_bp.boxplot(
        [df_iou["iou_otsu"].values, df_iou["iou_hsv"].values],
        tick_labels=["Otsu (cinza)", "HSV + Morfologia\n(oficial)"],
        patch_artist=True,
        boxprops=dict(facecolor="#CBD5E0", color="#1B365D"),
        medianprops=dict(color="#C53030", linewidth=2),
    )
    ax_bp.set_ylabel("IoU (Interseção sobre União)")
    ax_bp.set_title("Qualidade da Segmentação nas 24 Imagens de Referência")
    ax_bp.set_ylim(0.45, 1.03)
    ax_bp.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig_bp.savefig(PASTA_SAIDA / "grafico_iou_otsu_vs_hsv.png", dpi=150)
    plt.close(fig_bp)

    # 2) Influência da segmentação sobre os descritores tradicionais (RN04)
    print("Calculando impacto da segmentação nos descritores tradicionais...")
    imgs_col, cls_col, _ = carregar_imagens_pasta(PASTA_COLECAO)
    imgs_tst, cls_tst, _ = carregar_imagens_pasta(PASTA_TESTE)

    # Cenários de consulta: (1) 240 limpas; (2) 240 sob escala 0.50x; (3) 240 sob translação 30%
    imgs_tst_escala = [transformar_escala(im, 0.50) for im in imgs_tst]
    imgs_tst_transl = [transformar_translacao(im, 0.30) for im in imgs_tst]

    cenarios = [
        ("Consultas limpas (Test)", imgs_tst),
        ("Sob escala 0,50x", imgs_tst_escala),
        ("Sob translação 30%", imgs_tst_transl),
    ]
    modos = [
        ("Com segmentação HSV (oficial)", True, "hsv"),
        ("Com segmentação Otsu", True, "otsu"),
        ("Sem segmentação (imagem inteira)", False, "hsv"),
    ]

    linhas_imp = []
    for nome_modo, usar_seg, metodo in modos:
        vet_col = np.vstack(
            [extrair_descritores_brutos(im, usar_seg, metodo, True) for im in imgs_col]
        )
        for nome_cen, lista_q in cenarios:
            vet_q = np.vstack(
                [extrair_descritores_brutos(im, usar_seg, metodo, True) for im in lista_q]
            )
            p5 = avaliar_p5_por_classe(vet_col, cls_col, vet_q, cls_tst)
            linhas_imp.append(
                {
                    "modo": nome_modo,
                    "cenario": nome_cen,
                    "precision_at_5_pct": round(p5, 2),
                }
            )

    df_imp = pd.DataFrame(linhas_imp)
    df_imp.to_csv(PASTA_SAIDA / "impacto_segmentacao.csv", index=False, encoding="utf-8-sig")

    # Gráfico de barras agrupadas: Impacto da Segmentação
    pivot = df_imp.pivot(index="cenario", columns="modo", values="precision_at_5_pct")
    ordem_cen = [c[0] for c in cenarios]
    ordem_mod = [m[0] for m in modos]
    pivot = pivot.loc[ordem_cen, ordem_mod]

    ax_bar = pivot.plot(kind="bar", figsize=(8.2, 4.4), color=["#1B365D", "#4A90E2", "#C53030"])
    ax_bar.set_ylabel("Precision@5 (%)")
    ax_bar.set_xlabel("")
    ax_bar.set_title("Influência da Segmentação nos Descritores Tradicionais (FAISS L2)")
    ax_bar.set_ylim(0, 110)
    ax_bar.tick_params(axis="x", rotation=0)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
    for container in ax_bar.containers:
        ax_bar.bar_label(container, fmt="%.1f%%", fontsize=7.5, padding=2)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "grafico_impacto_segmentacao.png", dpi=150)
    plt.close()

    print("\n=== RESUMO IoU (24 MÁSCARAS) ===")
    print(df_resumo_iou.to_string(index=False))
    print("\n=== MENORES IoU DO OTSU (TOP 5 PIORES) ===")
    print(df_iou.sort_values("iou_otsu").head(5)[["classe", "arquivo", "iou_otsu", "iou_hsv"]].to_string(index=False))
    print("\n=== IMPACTO DA SEGMENTAÇÃO (Precision@5 %) ===")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
