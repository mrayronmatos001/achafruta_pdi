"""
Experimento 3B — Robustez às 8 Alterações Visuais e Limites (Papel 2: Luis).

Objetivos (Seção 3.2 do edital):
- Investigar a influência das 5 transformações geométricas (escala, translação,
  rotação, espelhamento e cisalhamento) e das 3 alterações de aparência (brilho,
  contraste e textura via GaussianBlur) sobre a qualidade das representações
  Tradicional (HSV 19D + z-score) e Profunda (DINOv2 dinov2_vits14 384D).
- Identificar os limites de cada alteração usando o critério objetivo:
  maior nível em que Precision@5 média permanece >= 80% (busca FAISS IndexFlatL2
  contra as 1.020 imagens de dados/colecao/).
- Medir também a Similaridade de Cosseno média entre o vetor da imagem original e
  o vetor da mesma imagem transformada (invariância direta da representação).
"""

import random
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

from backend.profundo import extrair_lote_profundo
from backend.tradicional import (
    ajustar_e_salvar_scaler,
    aplicar_padding_branco,
    extrair_vetor_tradicional,
)

SEED = 42
MARGEM_PAD = 10
LIMITE_P5_PCT = 80.0
PASTA_COLECAO = RAIZ_PROJETO / "dados" / "colecao"
PASTA_TESTE = RAIZ_PROJETO / "dados" / "consultas_teste"
PASTA_SAIDA = RAIZ_PROJETO / "experimentos" / "papel2_pdi"
CAMINHO_SCALER = RAIZ_PROJETO / "indices" / "scaler_tradicional.npz"


# ---------------------------------------------------------------------------
# As 8 transformações obrigatórias (aplicadas uma por vez com BORDER_REPLICATE)
# ---------------------------------------------------------------------------

def t_escala(img: np.ndarray, fator: float) -> np.ndarray:
    pad = aplicar_padding_branco(img, MARGEM_PAD)
    h, w = pad.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, fator)
    return cv2.warpAffine(pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def t_translacao(img: np.ndarray, frac: float) -> np.ndarray:
    pad = aplicar_padding_branco(img, MARGEM_PAD)
    h, w = pad.shape[:2]
    tx, ty = w * frac, h * (frac * 0.5)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def t_rotacao(img: np.ndarray, angulo: float) -> np.ndarray:
    pad = aplicar_padding_branco(img, MARGEM_PAD)
    h, w = pad.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angulo, 1.0)
    return cv2.warpAffine(pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def t_espelhamento(img: np.ndarray, modo: str) -> np.ndarray:
    pad = aplicar_padding_branco(img, MARGEM_PAD)
    flip_code = 1 if modo == "Horizontal" else 0
    return cv2.flip(pad, flip_code)


def t_cisalhamento(img: np.ndarray, shear: float) -> np.ndarray:
    pad = aplicar_padding_branco(img, MARGEM_PAD)
    h, w = pad.shape[:2]
    # Cisalhamento horizontal centralizado em y = h/2 para não deslocar a fruta para fora
    M = np.float32([[1.0, shear, -shear * (h / 2.0)], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def t_brilho(img: np.ndarray, beta: int) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=1.0, beta=beta)


def t_contraste(img: np.ndarray, alpha: float) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=alpha, beta=0)


def t_textura_blur(img: np.ndarray, k: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (k, k), 0)


TRANSFORMACOES = [
    ("Escala", t_escala, [("0,50x", 0.50), ("0,75x", 0.75), ("1,25x", 1.25), ("1,50x", 1.50)]),
    ("Translação", t_translacao, [("5%", 0.05), ("10%", 0.10), ("20%", 0.20), ("30%", 0.30)]),
    ("Rotação", t_rotacao, [("15°", 15), ("45°", 45), ("90°", 90), ("180°", 180)]),
    ("Espelhamento", t_espelhamento, [("Horizontal", "Horizontal"), ("Vertical", "Vertical")]),
    ("Cisalhamento", t_cisalhamento, [("0,10", 0.10), ("0,20", 0.20), ("0,30", 0.30), ("0,40", 0.40)]),
    ("Brilho (β)", t_brilho, [("-60", -60), ("-30", -30), ("+30", 30), ("+60", 60)]),
    ("Contraste (α)", t_contraste, [("0,50", 0.50), ("0,75", 0.75), ("1,25", 1.25), ("1,50", 1.50)]),
    ("Textura (Blur)", t_textura_blur, [("k=3", 3), ("k=5", 5), ("k=9", 9), ("k=15", 15)]),
]


def carregar_colecao(pasta: Path) -> tuple[list[np.ndarray], list[str]]:
    imgs, classes = [], []
    for sub in sorted([p for p in pasta.iterdir() if p.is_dir()]):
        for arq in sorted(sub.glob("*.jpg")):
            img = cv2.imread(str(arq))
            if img is not None:
                imgs.append(img)
                classes.append(sub.name)
    return imgs, classes


def selecionar_amostra_teste(pasta: Path, por_classe: int = 2) -> tuple[list[np.ndarray], list[str], list[str]]:
    """Seleciona amostra balanceada fixa (24 imagens = 2/classe) de dados/consultas_teste/."""
    rng = random.Random(SEED)
    imgs, classes, nomes = [], [], []
    for sub in sorted([p for p in pasta.iterdir() if p.is_dir()]):
        arqs = sorted(sub.glob("*.jpg"))
        for arq in rng.sample(arqs, por_classe):
            imgs.append(cv2.imread(str(arq)))
            classes.append(sub.name)
            nomes.append(f"{sub.name}/{arq.name}")
    return imgs, classes, nomes


def similaridade_cosseno_linha(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Similaridade de cosseno par a par entre matrizes (N, D)."""
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return num / den


def avaliar_p5_por_imagem(
    indice: faiss.IndexFlatL2,
    classes_col: list[str],
    vetores_q: np.ndarray,
    classes_q: list[str],
) -> np.ndarray:
    """Retorna vetor com a Precision@5 (%) de cada imagem de consulta."""
    q = np.ascontiguousarray(vetores_q, dtype=np.float32)
    _, ids = indice.search(q, 5)
    p5s = []
    for i, c_real in enumerate(classes_q):
        ret = [classes_col[j] for j in ids[i]]
        p5s.append(100.0 * sum(1 for c in ret if c == c_real) / 5.0)
    return np.array(p5s, dtype=np.float32)


def salvar_exemplo_8_transformacoes(img_exemplo: np.ndarray, nome_classe: str) -> None:
    """Gera figura ilustrativa com 1 fruta sob as 8 alterações (pronta para o relatório)."""
    fig, eixos = plt.subplots(3, 3, figsize=(8.2, 8.2))
    exemplos = [
        ("Original", img_exemplo),
        ("Escala (0,50x)", t_escala(img_exemplo, 0.50)),
        ("Translação (20%)", t_translacao(img_exemplo, 0.20)),
        ("Rotação (90°)", t_rotacao(img_exemplo, 90)),
        ("Espelhamento (Horiz.)", t_espelhamento(img_exemplo, "Horizontal")),
        ("Cisalhamento (0,30)", t_cisalhamento(img_exemplo, 0.30)),
        ("Brilho (+60)", t_brilho(img_exemplo, 60)),
        ("Contraste (α=0,50)", t_contraste(img_exemplo, 0.50)),
        ("Textura (Blur k=15)", t_textura_blur(img_exemplo, 15)),
    ]
    for ax, (titulo, img_bgr) in zip(eixos.flatten(), exemplos):
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(titulo, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Exemplo das 8 Alterações Visuais Aplicadas ({nome_classe})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PASTA_SAIDA / "exemplo_8_transformacoes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plotar_painel_2x4(
    df: pd.DataFrame,
    coluna_media: str,
    ylabel: str,
    titulo_geral: str,
    caminho_saida: Path,
    linha_limite: float | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Gera painel 2x4 comparando Tradicional vs. DINOv2 nas 8 transformações."""
    fig, eixos = plt.subplots(2, 4, figsize=(13.5, 6.8))
    for ax, (nome_t, _, niveis) in zip(eixos.flatten(), TRANSFORMACOES):
        rotulos = ["Orig."] + [n[0] for n in niveis]
        sub = df[df["transformacao"] == nome_t]
        for abordagem, cor, marcador in [
            ("Tradicional (HSV 19D)", "#1B365D", "o"),
            ("DINOv2 (vits14 384D)", "#D97706", "s"),
        ]:
            s_ab = sub[sub["abordagem"] == abordagem].set_index("nivel")
            ys = [float(s_ab.loc[r, coluna_media]) for r in rotulos]
            ax.plot(range(len(rotulos)), ys, marker=marcador, color=cor, linewidth=2, label=abordagem)

        if linha_limite is not None:
            ax.axhline(linha_limite, color="#C53030", linestyle="--", linewidth=1.2, label="Limite 80%")

        ax.set_title(nome_t, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(rotulos)))
        ax.set_xticklabels(rotulos, fontsize=8, rotation=20)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.4)

    for r in range(2):
        eixos[r, 0].set_ylabel(ylabel, fontsize=9)

    handles, labels = eixos[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), fontsize=9)
    fig.suptitle(titulo_geral, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(caminho_saida, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_inicio = time.perf_counter()
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    print("1) Carregando coleção (1.020) e amostra balanceada de teste (24 imagens = 2/classe)...")
    imgs_col, cls_col = carregar_colecao(PASTA_COLECAO)
    imgs_amostra, cls_amostra, nomes_amostra = selecionar_amostra_teste(PASTA_TESTE, por_classe=2)

    # Salva imagem ilustrativa usando um Strawberry (tem forma, cor e textura ricas!)
    idx_morango = next((i for i, c in enumerate(cls_amostra) if "Strawberry" in c), 0)
    salvar_exemplo_8_transformacoes(imgs_amostra[idx_morango], cls_amostra[idx_morango])

    print("2) Extraindo vetores da coleção (1.020) e montando índices FAISS IndexFlatL2...")
    col_trad_bruto = np.vstack([extrair_vetor_tradicional(im, padronizar=False) for im in imgs_col])
    ajustar_e_salvar_scaler(col_trad_bruto, caminho_scaler=CAMINHO_SCALER)
    col_trad = np.vstack([extrair_vetor_tradicional(im, padronizar=True, caminho_scaler=CAMINHO_SCALER) for im in imgs_col])
    col_dino = extrair_lote_profundo(imgs_col, batch_size=32)

    idx_trad = faiss.IndexFlatL2(col_trad.shape[1])
    idx_trad.add(np.ascontiguousarray(col_trad, dtype=np.float32))
    idx_dino = faiss.IndexFlatL2(col_dino.shape[1])
    idx_dino.add(np.ascontiguousarray(col_dino, dtype=np.float32))

    # Baseline (amostra original sem alteração)
    orig_trad = np.vstack([extrair_vetor_tradicional(im, padronizar=True, caminho_scaler=CAMINHO_SCALER) for im in imgs_amostra])
    orig_dino = extrair_lote_profundo(imgs_amostra, batch_size=32)

    p5_orig_trad = avaliar_p5_por_imagem(idx_trad, cls_col, orig_trad, cls_amostra)
    p5_orig_dino = avaliar_p5_por_imagem(idx_dino, cls_col, orig_dino, cls_amostra)

    linhas = []
    resumo_limites = []

    print("3) Avaliando as 8 alterações visuais progressivas nas duas abordagens...")
    for nome_t, fn_t, niveis in TRANSFORMACOES:
        # Registra baseline "Orig." para o gráfico
        for abordagem, p5_orig in [
            ("Tradicional (HSV 19D)", p5_orig_trad),
            ("DINOv2 (vits14 384D)", p5_orig_dino),
        ]:
            linhas.append(
                {
                    "transformacao": nome_t,
                    "nivel": "Orig.",
                    "abordagem": abordagem,
                    "sim_cosseno_media": 1.0000,
                    "sim_cosseno_dp": 0.0000,
                    "precision_at_5_media_pct": round(float(np.mean(p5_orig)), 2),
                    "precision_at_5_dp_pct": round(float(np.std(p5_orig, ddof=1)), 2),
                    "atende_limite_80": bool(np.mean(p5_orig) >= LIMITE_P5_PCT),
                }
            )

        niveis_ok = {"Tradicional (HSV 19D)": [], "DINOv2 (vits14 384D)": []}

        for rotulo_nivel, param in niveis:
            imgs_t = [fn_t(im, param) for im in imgs_amostra]
            q_trad = np.vstack([extrair_vetor_tradicional(im, padronizar=True, caminho_scaler=CAMINHO_SCALER) for im in imgs_t])
            q_dino = extrair_lote_profundo(imgs_t, batch_size=32)

            for abordagem, v_orig, v_q, idx_f in [
                ("Tradicional (HSV 19D)", orig_trad, q_trad, idx_trad),
                ("DINOv2 (vits14 384D)", orig_dino, q_dino, idx_dino),
            ]:
                sims = similaridade_cosseno_linha(v_orig, v_q)
                p5s = avaliar_p5_por_imagem(idx_f, cls_col, v_q, cls_amostra)
                p5_med = float(np.mean(p5s))
                ok = p5_med >= LIMITE_P5_PCT
                if ok:
                    niveis_ok[abordagem].append(rotulo_nivel)
                linhas.append(
                    {
                        "transformacao": nome_t,
                        "nivel": rotulo_nivel,
                        "abordagem": abordagem,
                        "sim_cosseno_media": round(float(np.mean(sims)), 4),
                        "sim_cosseno_dp": round(float(np.std(sims, ddof=1)), 4),
                        "precision_at_5_media_pct": round(p5_med, 2),
                        "precision_at_5_dp_pct": round(float(np.std(p5s, ddof=1)), 2),
                        "atende_limite_80": ok,
                    }
                )
        print(
            f"   {nome_t:<15} | Tradicional >=80%: {niveis_ok['Tradicional (HSV 19D)']} "
            f"| DINOv2 >=80%: {niveis_ok['DINOv2 (vits14 384D)']}"
        )
        resumo_limites.append(
            {
                "transformacao": nome_t,
                "niveis_testados": ", ".join(n[0] for n in niveis),
                "tradicional_niveis_ok_80pct": ", ".join(niveis_ok["Tradicional (HSV 19D)"]) or "Nenhum",
                "dinov2_niveis_ok_80pct": ", ".join(niveis_ok["DINOv2 (vits14 384D)"]) or "Nenhum",
            }
        )

    df = pd.DataFrame(linhas)
    df.to_csv(PASTA_SAIDA / "resultados_8_transformacoes.csv", index=False, encoding="utf-8-sig")

    df_lim = pd.DataFrame(resumo_limites)
    df_lim.to_csv(PASTA_SAIDA / "resumo_limites_transformacoes.csv", index=False, encoding="utf-8-sig")

    print("4) Gerando gráficos comparativos 2x4...")
    plotar_painel_2x4(
        df,
        coluna_media="precision_at_5_media_pct",
        ylabel="Precision@5 (%)",
        titulo_geral="Robustez às 8 Alterações Visuais — Precision@5 (FAISS L2, 24 imagens)",
        caminho_saida=PASTA_SAIDA / "grafico_8_transformacoes_p5.png",
        linha_limite=LIMITE_P5_PCT,
        ylim=(0, 108),
    )
    plotar_painel_2x4(
        df,
        coluna_media="sim_cosseno_media",
        ylabel="Similaridade Cosseno",
        titulo_geral="Preservação da Representação (Original vs. Transformada) — Similaridade Cosseno",
        caminho_saida=PASTA_SAIDA / "grafico_8_transformacoes_sim.png",
        linha_limite=None,
        ylim=(-0.1, 1.08),
    )

    print(f"\nConcluído em {time.perf_counter() - t_inicio:.1f}s!")
    print("\n=== RESUMO DOS LIMITES (Precision@5 >= 80%) ===")
    print(df_lim.to_string(index=False))


if __name__ == "__main__":
    main()
