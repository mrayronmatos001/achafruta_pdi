"""
Gera os gráficos do relatório do Papel 1 a partir dos CSVs de exp_desempenho.py.

    python experimentos/papel1_arquiteto/gerar_graficos.py [pasta_com_os_csvs]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PASTA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
COR = {"tradicional": "#1b6ca8", "profunda": "#d9730d"}
NOME = {"tradicional": "Tradicional", "profunda": "DINOv2"}
ETAPAS_IDX = [("leitura_s", "Leitura", "#9ecae1"), ("extracao_s", "Extração", "#3182bd"),
              ("resto_s", "Índice FAISS + disco", "#08306b")]
ETAPAS_CON = [("decodificacao_ms", "Decodificação", "#a1d99b"), ("extracao_ms", "Extração", "#31a354"),
              ("busca_ms", "Busca FAISS", "#006d2c")]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

idx = pd.read_csv(PASTA / "resultados_indexacao.csv")
res_idx = pd.read_csv(PASTA / "resumo_indexacao.csv")
res_con = pd.read_csv(PASTA / "resumo_consulta.csv")
con = pd.read_csv(PASTA / "resultados_consulta.csv")
tamanhos = sorted(res_idx["n"].unique())
abordagens = [a for a in ("tradicional", "profunda") if a in set(res_idx["abordagem"])]


def barras_empilhadas(ax, df, etapas, ylabel, titulo):
    """Uma barra por (N, abordagem), empilhada por etapa."""
    largura = 0.38
    for j, ab in enumerate(abordagens):
        sub = df[df["abordagem"] == ab].set_index("n").reindex(tamanhos)
        base = pd.Series(0.0, index=sub.index)
        for col, rotulo, cor in etapas:
            xs = [i + (j - (len(abordagens) - 1) / 2) * largura for i in range(len(tamanhos))]
            ax.bar(xs, sub[col], largura * 0.95, bottom=base, color=cor, edgecolor="white", linewidth=0.5,
                   label=rotulo if j == 0 else None, hatch="//" if ab == "profunda" else None)
            base += sub[col]
    ax.set_xticks(range(len(tamanhos)))
    ax.set_xticklabels(tamanhos)
    ax.set_xlabel("N  (esq.: Tradicional · dir. hachurado: DINOv2)")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.legend(frameon=False, fontsize=8)


# ---------- 1. indexação: tempo total (linhas) e por etapa (barras)
res_idx["resto_s"] = res_idx["indice_s"] + res_idx["salvar_s"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
for ab in abordagens:
    s = res_idx[res_idx["abordagem"] == ab]
    a1.errorbar(s["n"], s["tempo_total_media_s"], yerr=s["tempo_total_desvio_s"].fillna(0), marker="o",
                capsize=3, color=COR[ab], label=NOME[ab])
a1.set_xlabel("Nº de imagens indexadas (N)")
a1.set_ylabel("Tempo total de indexação (s)")
a1.set_title("Tempo de indexação x volume (média ± desvio, 3 repetições)")
a1.set_xticks(tamanhos)
a1.legend(frameon=False)
barras_empilhadas(a2, res_idx, ETAPAS_IDX, "Tempo (s)", "Indexação: tempo por etapa")
fig.tight_layout()
fig.savefig(PASTA / "grafico_indexacao_tempo.png", dpi=150)
plt.close(fig)

# ---------- 2. consulta: tempo por etapa
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
barras_empilhadas(a1, res_con, ETAPAS_CON, "Tempo médio por consulta (ms)", "Consulta: tempo por etapa (K=5, IndexFlatL2)")
for ab in abordagens:
    s = res_con[res_con["abordagem"] == ab]
    a2.plot(s["n"], s["busca_ms"], marker="o", color=COR[ab], label=NOME[ab])
a2.set_xlabel("Nº de imagens indexadas (N)")
a2.set_ylabel("Busca FAISS (ms por consulta)")
a2.set_title("Busca FAISS por consulta (detalhe da etapa de busca)")
a2.set_xticks(tamanhos)
a2.legend(frameon=False)
fig.tight_layout()
fig.savefig(PASTA / "grafico_consulta_etapas.png", dpi=150)
plt.close(fig)

# ---------- 3. memória e disco
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
for ab in abordagens:
    s = res_idx[res_idx["abordagem"] == ab]
    a1.plot(s["n"], s["ram_pico_mb"], marker="o", color=COR[ab], label=NOME[ab])
    a2.plot(s["n"], s["indice_kb"], marker="o", color=COR[ab], label=NOME[ab])
a1.set_ylabel("Crescimento de RAM no pico (MB)")
a1.set_title("Memória durante a indexação")
a2.set_ylabel("Índice FAISS + metadados em disco (KB)")
a2.set_title("Espaço em disco do índice")
for a in (a1, a2):
    a.set_xlabel("Nº de imagens indexadas (N)")
    a.set_xticks(tamanhos)
    a.legend(frameon=False)
fig.tight_layout()
fig.savefig(PASTA / "grafico_ram_disco.png", dpi=150)
plt.close(fig)

# ---------- 4. dispersão do tempo de consulta (boxplot)
fig, ax = plt.subplots(figsize=(8, 4.5))
posicoes, dados, cores, rotulos = [], [], [], []
for i, n in enumerate(tamanhos):
    for j, ab in enumerate(abordagens):
        posicoes.append(i + (j - (len(abordagens) - 1) / 2) * 0.35)
        dados.append(con[(con["abordagem"] == ab) & (con["n"] == n)]["total_ms"])
        cores.append(COR[ab])
bp = ax.boxplot(dados, positions=posicoes, widths=0.28, patch_artist=True, showfliers=True,
                flierprops={"markersize": 3})
for caixa, cor in zip(bp["boxes"], cores):
    caixa.set_facecolor(cor)
    caixa.set_alpha(0.75)
ax.set_xticks(range(len(tamanhos)))
ax.set_xticklabels(tamanhos)
ax.set_yscale("log")
ax.set_xlabel("Nº de imagens indexadas (N)")
ax.set_ylabel("Tempo total por consulta (ms, escala log)")
ax.set_title("Variabilidade do tempo de consulta")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=COR[a], alpha=0.75) for a in abordagens],
          [NOME[a] for a in abordagens], frameon=False)
fig.tight_layout()
fig.savefig(PASTA / "grafico_boxplot_consulta.png", dpi=150)
plt.close(fig)

print("Gráficos salvos em", PASTA)
