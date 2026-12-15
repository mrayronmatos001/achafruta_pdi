"""
Experimento Oficial do Papel 3 — Engenheiro de Recuperação de Informação (Allefe).

Avalia apenas o mínimo obrigatório pelo edital:
- Abordagens: Tradicional (19D HSV + z-score) vs. Profunda (DINOv2 384D)
- Distâncias no FAISS: L2 (IndexFlatL2) vs. Cosseno (IndexFlatIP + normalização L2)
- Quantidade de resultados retornados: K = 1, 5, 10

Critério de relevância: mesma classe de fruta da imagem de consulta.
Métricas: Precision@K (%), Recall@K (%) e tempo médio de busca (ms).
"""

import sys
import time
from collections import Counter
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

from backend.indice import (
    PASTA_COLECAO_PADRAO,
    PASTA_INDICES_PADRAO,
    buscar,
    carregar_indice,
    carregar_metadados,
    indexar_colecao,
    ler_imagem_bgr,
    listar_imagens_colecao,
)
from backend.profundo import extrair_lote_profundo
from backend.tradicional import extrair_vetor_tradicional

PASTA_TESTE = RAIZ_PROJETO / "dados" / "consultas_teste"
PASTA_SAIDA = RAIZ_PROJETO / "experimentos" / "papel3_ri"
REPETICOES_TEMPO = 5
VALORES_K = (1, 5, 10)


def garantir_indices_prontos() -> None:
    """Garante que os 4 índices FAISS e os vetores da coleção estejam gerados."""
    arquivos_necessarios = [
        PASTA_INDICES_PADRAO / "metadados.json",
        PASTA_INDICES_PADRAO / "scaler_tradicional.npz",
        PASTA_INDICES_PADRAO / "tradicional_l2.faiss",
        PASTA_INDICES_PADRAO / "tradicional_cosseno.faiss",
        PASTA_INDICES_PADRAO / "profunda_l2.faiss",
        PASTA_INDICES_PADRAO / "profunda_cosseno.faiss",
    ]
    if not all(arq.is_file() for arq in arquivos_necessarios):
        print("Índices ausentes. Executando indexação da coleção...")
        resumo = indexar_colecao(PASTA_COLECAO_PADRAO, PASTA_INDICES_PADRAO)
        print(f"Indexação concluída: {resumo['total_imagens']} imagens.")


def carregar_consultas_teste() -> tuple[list[np.ndarray], list[str], list[Path]]:
    """Carrega todas as 240 imagens de dados/consultas_teste/ organizadas por classe."""
    itens = listar_imagens_colecao(PASTA_TESTE)
    imagens, classes, caminhos = [], [], []
    for arq, classe in itens:
        imagens.append(ler_imagem_bgr(arq))
        classes.append(classe)
        caminhos.append(arq)
    return imagens, classes, caminhos


def medir_configuracao(
    vetores_consulta: np.ndarray,
    classes_consulta: list[str],
    metadados: list[dict],
    contagem_por_classe: Counter,
    abordagem: str,
    metrica: str,
) -> tuple[list[dict], dict]:
    """
    Executa as 240 consultas no FAISS para uma configuração (abordagem, metrica)
    e calcula Precision@K, Recall@K (K = 1, 5, 10) e tempo médio de busca (ms).
    """
    indice = carregar_indice(abordagem, metrica, PASTA_INDICES_PADRAO)

    consultas = np.ascontiguousarray(vetores_consulta, dtype=np.float32)
    if metrica == "cosseno":
        copia = consultas.copy()
        faiss.normalize_L2(copia)
        consultas = copia

    k_max = max(VALORES_K)
    n_consultas = len(consultas)

    # Primeira passada para estabilizar cache antes de medir tempo
    for i in range(n_consultas):
        indice.search(consultas[i : i + 1], k_max)

    tempos_ms: list[float] = []
    ids_finais = np.empty((n_consultas, k_max), dtype=np.int64)

    for rep in range(REPETICOES_TEMPO):
        for i in range(n_consultas):
            q = consultas[i : i + 1]
            t0 = time.perf_counter()
            _, ids = indice.search(q, k_max)
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                ids_finais[i] = ids[0]

    linhas_metricas: list[dict] = []
    por_classe_p5: dict[str, list[float]] = {c: [] for c in sorted(contagem_por_classe)}
    por_classe_r5: dict[str, list[float]] = {c: [] for c in sorted(contagem_por_classe)}

    media_ms = float(np.mean(tempos_ms))
    mediana_ms = float(np.median(tempos_ms))
    desvio_ms = float(np.std(tempos_ms, ddof=1))

    for k in VALORES_K:
        precisoes, recalls = [], []
        for i, classe_q in enumerate(classes_consulta):
            top_ids = ids_finais[i, :k]
            acertos = sum(
                1
                for idx in top_ids
                if 0 <= idx < len(metadados) and metadados[int(idx)]["classe"] == classe_q
            )
            p_k = (acertos / k) * 100.0
            total_rel = contagem_por_classe[classe_q]
            r_k = (acertos / total_rel) * 100.0 if total_rel > 0 else 0.0
            precisoes.append(p_k)
            recalls.append(r_k)
            if k == 5:
                por_classe_p5[classe_q].append(p_k)
                por_classe_r5[classe_q].append(r_k)

        linhas_metricas.append(
            {
                "abordagem": abordagem,
                "metrica": metrica,
                "k": k,
                "precision_pct": round(float(np.mean(precisoes)), 2),
                "precision_dp": round(float(np.std(precisoes, ddof=1)), 2),
                "recall_pct": round(float(np.mean(recalls)), 2),
                "recall_teto_pct": round((k / 85.0) * 100.0, 2),
                "tempo_busca_media_ms": round(media_ms, 4),
                "tempo_busca_mediana_ms": round(mediana_ms, 4),
                "tempo_busca_dp_ms": round(desvio_ms, 4),
            }
        )

    detalhes = {
        "por_classe_p5": {c: round(float(np.mean(v)), 2) for c, v in por_classe_p5.items()},
        "por_classe_r5": {c: round(float(np.mean(v)), 2) for c, v in por_classe_r5.items()},
    }
    return linhas_metricas, detalhes


def coletar_e_plotar_casos_de_erro(
    vetores_trad: np.ndarray,
    imagens_teste: list[np.ndarray],
    classes_teste: list[str],
    caminhos_teste: list[Path],
) -> pd.DataFrame:
    """Coleta até 4 casos reais de erro no Top-5 (Tradicional L2) para análise qualitativa."""
    candidatos_erro: list[dict] = []
    classes_usadas: set[str] = set()

    for i in range(len(imagens_teste)):
        if len(candidatos_erro) >= 4:
            break
        resultados = buscar(
            vetores_trad[i],
            abordagem="tradicional",
            k=5,
            metrica="l2",
            pasta_indices=PASTA_INDICES_PADRAO,
        )
        erros = [r for r in resultados if r["classe"] != classes_teste[i]]
        if not erros:
            continue
        if classes_teste[i] in classes_usadas and len(candidatos_erro) < 3:
            continue

        classes_usadas.add(classes_teste[i])
        candidatos_erro.append(
            {
                "idx_teste": i,
                "arquivo_consulta": caminhos_teste[i].name,
                "classe_real": classes_teste[i],
                "acertos_top5": 5 - len(erros),
                "classes_erradas": ", ".join(sorted({e["classe"] for e in erros})),
                "resultados": resultados,
            }
        )

    # Completa se faltou algum erro após filtro de classe única
    if len(candidatos_erro) < 4:
        usados = {c["arquivo_consulta"] for c in candidatos_erro}
        for i in range(len(imagens_teste)):
            if len(candidatos_erro) >= 4:
                break
            if caminhos_teste[i].name in usados:
                continue
            resultados = buscar(
                vetores_trad[i],
                abordagem="tradicional",
                k=5,
                metrica="l2",
                pasta_indices=PASTA_INDICES_PADRAO,
            )
            erros = [r for r in resultados if r["classe"] != classes_teste[i]]
            if erros:
                candidatos_erro.append(
                    {
                        "idx_teste": i,
                        "arquivo_consulta": caminhos_teste[i].name,
                        "classe_real": classes_teste[i],
                        "acertos_top5": 5 - len(erros),
                        "classes_erradas": ", ".join(sorted({e["classe"] for e in erros})),
                        "resultados": resultados,
                    }
                )

    linhas_csv = [
        {k: v for k, v in item.items() if k not in ("idx_teste", "resultados")}
        for item in candidatos_erro
    ]
    df_erros = pd.DataFrame(linhas_csv)
    df_erros.to_csv(PASTA_SAIDA / "casos_de_erro.csv", index=False, encoding="utf-8")

    if candidatos_erro:
        n_linhas = len(candidatos_erro)
        fig, eixos = plt.subplots(n_linhas, 6, figsize=(13, 2.7 * n_linhas))
        if n_linhas == 1:
            eixos = np.expand_dims(eixos, axis=0)

        for linha, caso in enumerate(candidatos_erro):
            ax_q = eixos[linha, 0]
            ax_q.imshow(cv2.cvtColor(imagens_teste[caso["idx_teste"]], cv2.COLOR_BGR2RGB))
            ax_q.set_title(f"Consulta\n{caso['classe_real']}\n(Tradicional L2)", fontsize=8, fontweight="bold")
            ax_q.set_xticks([])
            ax_q.set_yticks([])

            for col, res in enumerate(caso["resultados"], start=1):
                ax = eixos[linha, col]
                img_res = ler_imagem_bgr(RAIZ_PROJETO / res["caminho"])
                ax.imshow(cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB))
                acertou = res["classe"] == caso["classe_real"]
                cor_borda = "#2ca02c" if acertou else "#d62728"
                for spine in ax.spines.values():
                    spine.set_edgecolor(cor_borda)
                    spine.set_linewidth(2.5)
                ax.set_title(f"#{res['rank']} {res['classe']}\nd={res['distancia']:.2f}", fontsize=8, color=cor_borda)
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle(
            "Análise Qualitativa — Casos Reais de Erro (Verde = Acerto | Vermelho = Erro)",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(PASTA_SAIDA / "figura_casos_de_erro.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return df_erros


def gerar_graficos(df_metricas: pd.DataFrame, df_classes: pd.DataFrame) -> None:
    """Gera os 3 gráficos principais do Papel 3."""
    # 1) Qualidade: Precision@K (K=1, 5, 10)
    configs = [
        ("tradicional", "l2", "Tradicional (L2)"),
        ("tradicional", "cosseno", "Tradicional (Cosseno)"),
        ("profunda", "l2", "DINOv2 (L2)"),
        ("profunda", "cosseno", "DINOv2 (Cosseno)"),
    ]
    ks = [1, 5, 10]
    x = np.arange(len(ks))
    largura = 0.19

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    cores = ["#1f77b4", "#6baed6", "#2ca02c", "#74c476"]
    for idx, (ab, met, rotulo) in enumerate(configs):
        vals = [
            float(
                df_metricas[(df_metricas["abordagem"] == ab) & (df_metricas["metrica"] == met) & (df_metricas["k"] == k)][
                    "precision_pct"
                ].iloc[0]
            )
            for k in ks
        ]
        barras = ax.bar(x + (idx - 1.5) * largura, vals, largura, label=rotulo, color=cores[idx])
        for b in barras:
            h = b.get_height()
            ax.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h + 0.5), ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Precision@{k}" for k in ks])
    ax.set_ylabel("Precision (%)")
    ax.set_ylim(85, 104)
    ax.set_title("Qualidade da Recuperação no FAISS: Tradicional vs. DINOv2")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(PASTA_SAIDA / "grafico_precision_tradicional_vs_dinov2.png", dpi=150)
    plt.close(fig)

    # 2) Velocidade: Tempo médio de busca no FAISS (ms)
    df_k5 = df_metricas[df_metricas["k"] == 5]
    rotulos_t = ["Tradicional\n(L2)", "Tradicional\n(Cosseno)", "DINOv2\n(L2)", "DINOv2\n(Cosseno)"]
    tempos_t = [
        float(df_k5[(df_k5["abordagem"] == ab) & (df_k5["metrica"] == met)]["tempo_busca_media_ms"].iloc[0])
        for ab, met, _ in configs
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    barras_t = ax.bar(rotulos_t, tempos_t, width=0.5, color=cores)
    for b in barras_t:
        h = b.get_height()
        ax.annotate(f"{h:.4f} ms", (b.get_x() + b.get_width() / 2, h + 0.004), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Tempo médio por consulta (ms)")
    ax.set_ylim(0, max(tempos_t) * 1.2)
    ax.set_title("Velocidade de Busca no FAISS (1.020 imagens na coleção)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(PASTA_SAIDA / "grafico_tempo_busca.png", dpi=150)
    plt.close(fig)

    # 3) Desempenho por classe (Precision@5)
    df_ord = df_classes.sort_values("tradicional_l2_p5", ascending=True)
    y = np.arange(len(df_ord))
    alt = 0.38

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.barh(y - alt / 2, df_ord["tradicional_l2_p5"], alt, label="Tradicional (L2)", color="#1f77b4")
    ax.barh(y + alt / 2, df_ord["profunda_l2_p5"], alt, label="DINOv2 (L2)", color="#2ca02c")
    ax.set_yticks(y)
    ax.set_yticklabels(df_ord["classe"])
    ax.set_xlabel("Precision@5 (%)")
    ax.set_xlim(75, 105)
    ax.set_title("Precision@5 por Classe — Evidenciando Pares Confundíveis")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(PASTA_SAIDA / "grafico_precision_por_classe.png", dpi=150)
    plt.close(fig)


def main() -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    garantir_indices_prontos()

    metadados = carregar_metadados(PASTA_INDICES_PADRAO)
    contagem_por_classe = Counter(m["classe"] for m in metadados)

    imagens_teste, classes_teste, caminhos_teste = carregar_consultas_teste()
    print(f"Consultas de teste carregadas: {len(imagens_teste)} imagens ({len(contagem_por_classe)} classes).")

    caminho_scaler = PASTA_INDICES_PADRAO / "scaler_tradicional.npz"
    vetores_trad_teste = np.vstack(
        [extrair_vetor_tradicional(img, padronizar=True, caminho_scaler=caminho_scaler) for img in imagens_teste]
    ).astype(np.float32)
    vetores_prof_teste = extrair_lote_profundo(imagens_teste, batch_size=32).astype(np.float32)

    todas_linhas: list[dict] = []
    detalhes_l2: dict[str, dict] = {}
    detalhes_cos: dict[str, dict] = {}

    for abordagem, matriz_consulta in [("tradicional", vetores_trad_teste), ("profunda", vetores_prof_teste)]:
        for metrica in ("l2", "cosseno"):
            linhas, det = medir_configuracao(
                matriz_consulta, classes_teste, metadados, contagem_por_classe,
                abordagem=abordagem, metrica=metrica,
            )
            todas_linhas.extend(linhas)
            if metrica == "l2":
                detalhes_l2[abordagem] = det
            else:
                detalhes_cos[abordagem] = det

    df_metricas = pd.DataFrame(todas_linhas)
    df_metricas.to_csv(PASTA_SAIDA / "resultados_ri_metricas.csv", index=False, encoding="utf-8")

    classes_ord = sorted(contagem_por_classe.keys())
    df_classes = pd.DataFrame(
        [
            {
                "classe": c,
                "tradicional_l2_p5": detalhes_l2["tradicional"]["por_classe_p5"][c],
                "tradicional_l2_r5": detalhes_l2["tradicional"]["por_classe_r5"][c],
                "tradicional_cosseno_p5": detalhes_cos["tradicional"]["por_classe_p5"][c],
                "profunda_l2_p5": detalhes_l2["profunda"]["por_classe_p5"][c],
                "profunda_l2_r5": detalhes_l2["profunda"]["por_classe_r5"][c],
            }
            for c in classes_ord
        ]
    )
    df_classes.to_csv(PASTA_SAIDA / "resultados_por_classe.csv", index=False, encoding="utf-8")

    df_erros = coletar_e_plotar_casos_de_erro(vetores_trad_teste, imagens_teste, classes_teste, caminhos_teste)
    gerar_graficos(df_metricas, df_classes)

    print("\n=== RESUMO DE RI (Papel 3 — Mínimo Obrigatório) ===")
    print("Obs.: Com 85 imagens por classe na coleção, o máximo possível de Recall@5 é 5/85 = 5,88%.\n")
    print(df_metricas[df_metricas["k"] == 5].to_string(index=False))
    print(f"\nCasos de erro coletados: {len(df_erros)} -> experimentos/papel3_ri/casos_de_erro.csv")
    print(f"Arquivos salvos em: {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
