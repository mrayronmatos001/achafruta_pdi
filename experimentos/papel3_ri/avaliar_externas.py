"""
Avaliação de Consultas Externas (RF08) — Papel 3 (Engenheiro de RI: Allefe).

Lê imagens reais adicionadas pelo grupo em `dados/consultas_externas/`
(fotos soltas com prefixo da fruta ou organizadas em subpastas `<classe>/`),
executa a busca Top-5 com L2 Flat nas abordagens Tradicional e DINOv2,
salva `resultados_externas.csv` e gera a figura `figura_consultas_externas.png`.
"""

import sys
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.indice import (
    EXTENSOES_IMAGEM,
    PASTA_COLECAO_PADRAO,
    PASTA_INDICES_PADRAO,
    consultar_por_imagem,
    indexar_colecao,
    ler_imagem_bgr,
)

PASTA_EXTERNAS = RAIZ_PROJETO / "dados" / "consultas_externas"
PASTA_SAIDA = RAIZ_PROJETO / "experimentos" / "papel3_ri"

# Mapeamento simples de prefixos em português para nomes oficiais das classes na coleção
MAPA_PREFIXOS_CLASSE = {
    "abacaxi": "Pineapple 1",
    "banana": "Banana 1",
    "laranja": "Orange 1",
    "limao": "Limes 1",
    "maca": "Apple Red 1",
    "morango": "Strawberry 1",
    "pera": "Pear 1",
    "tomate": "Tomato 1",
}


def inferir_classe_pelo_nome(nome_arquivo: str) -> str:
    """Infere a classe esperada pelo prefixo do arquivo quando salvo solto na pasta."""
    nome_lower = nome_arquivo.lower()
    for prefixo, classe in MAPA_PREFIXOS_CLASSE.items():
        if nome_lower.startswith(prefixo):
            return classe
    return "nao_rotulada"


def listar_imagens_externas() -> list[tuple[Path, str]]:
    """Lista arquivos em subpastas `<classe>/` (prioridade) ou soltos em dados/consultas_externas/."""
    if not PASTA_EXTERNAS.is_dir():
        return []

    itens: list[tuple[Path, str]] = []
    for subpasta in sorted([p for p in PASTA_EXTERNAS.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        for arq in sorted(subpasta.iterdir(), key=lambda p: p.name.lower()):
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_IMAGEM:
                itens.append((arq, subpasta.name))

    for arq in sorted(PASTA_EXTERNAS.iterdir(), key=lambda p: p.name.lower()):
        if arq.is_file() and arq.suffix.lower() in EXTENSOES_IMAGEM:
            itens.append((arq, inferir_classe_pelo_nome(arq.name)))

    return itens


def main() -> int:
    itens = listar_imagens_externas()
    if not itens:
        print("Nenhuma imagem encontrada em 'dados/consultas_externas/'.")
        print("Para validar o RF08 com fotos reais:")
        print("  1. Tire ~10 fotos de frutas (maçã, banana, laranja, limão, etc.) sobre folha branca.")
        print("  2. Salve em 'dados/consultas_externas/' (ou em subpastas com o nome da classe, ex.: 'Apple Red 1/').")
        print("  3. Execute novamente: .\\.venv\\Scripts\\python.exe experimentos/papel3_ri/avaliar_externas.py")
        return 0

    if not (PASTA_INDICES_PADRAO / "tradicional_l2.faiss").is_file():
        print("Índices ausentes. Executando indexação da coleção...")
        indexar_colecao(PASTA_COLECAO_PADRAO, PASTA_INDICES_PADRAO)

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    registros: list[dict] = []
    paineis_figura: list[tuple[str, str, np.ndarray, list[dict], list[dict]]] = []

    for arq, classe_esperada in itens:
        img_bgr = ler_imagem_bgr(arq)
        res_trad, t_trad = consultar_por_imagem(img_bgr, abordagem="tradicional", k=5, metrica="l2")
        res_prof, t_prof = consultar_por_imagem(img_bgr, abordagem="profunda", k=5, metrica="l2")

        rotulada = classe_esperada != "nao_rotulada"
        trad_top1 = res_trad[0]["classe"] if res_trad else ""
        dinov2_top1 = res_prof[0]["classe"] if res_prof else ""

        trad_acertou_top1 = (trad_top1 == classe_esperada) if rotulada else None
        dinov2_acertou_top1 = (dinov2_top1 == classe_esperada) if rotulada else None
        trad_p5 = (
            round(sum(1 for r in res_trad if r["classe"] == classe_esperada) / len(res_trad) * 100.0, 2)
            if rotulada and res_trad
            else None
        )
        dinov2_p5 = (
            round(sum(1 for r in res_prof if r["classe"] == classe_esperada) / len(res_prof) * 100.0, 2)
            if rotulada and res_prof
            else None
        )

        registros.append(
            {
                "arquivo": arq.name,
                "classe_esperada": classe_esperada,
                "trad_top1": trad_top1,
                "trad_acertou_top1": trad_acertou_top1,
                "trad_p5_pct": trad_p5,
                "trad_top5": ", ".join(r["classe"] for r in res_trad),
                "trad_tempo_ms": t_trad["tempo_total_ms"],
                "dinov2_top1": dinov2_top1,
                "dinov2_acertou_top1": dinov2_acertou_top1,
                "dinov2_p5_pct": dinov2_p5,
                "dinov2_top5": ", ".join(r["classe"] for r in res_prof),
                "dinov2_tempo_ms": t_prof["tempo_total_ms"],
            }
        )
        paineis_figura.append((arq.name, classe_esperada, img_bgr, res_trad, res_prof))

    df = pd.DataFrame(registros)
    caminho_csv = PASTA_SAIDA / "resultados_externas.csv"
    df.to_csv(caminho_csv, index=False, encoding="utf-8")

    df_rot = df[df["classe_esperada"] != "nao_rotulada"]
    print(
        df[
            [
                "arquivo",
                "classe_esperada",
                "trad_top1",
                "trad_p5_pct",
                "dinov2_top1",
                "dinov2_p5_pct",
            ]
        ].to_string(index=False)
    )
    if not df_rot.empty:
        print("\n=== RESUMO CONSULTAS EXTERNAS (RF08) ===")
        print(
            f"Tradicional (L2 Flat): Top-1 = {df_rot['trad_acertou_top1'].mean()*100:.1f}% "
            f"| Precision@5 média = {df_rot['trad_p5_pct'].mean():.1f}%"
        )
        print(
            f"DINOv2      (L2 Flat): Top-1 = {df_rot['dinov2_acertou_top1'].mean()*100:.1f}% "
            f"| Precision@5 média = {df_rot['dinov2_p5_pct'].mean():.1f}%"
        )

    # Gera figura com até 10 consultas externas (Consulta | Top-3 Tradicional | Top-3 DINOv2)
    amostra = paineis_figura[:10]
    n = len(amostra)
    fig, eixos = plt.subplots(n, 7, figsize=(14, 2.3 * n))
    if n == 1:
        eixos = np.expand_dims(eixos, axis=0)

    for linha, (nome, cls_esp, img_q, r_trad, r_prof) in enumerate(amostra):
        ax0 = eixos[linha, 0]
        ax0.imshow(cv2.cvtColor(img_q, cv2.COLOR_BGR2RGB))
        titulo_q = f"Externa\n{nome}" if cls_esp == "nao_rotulada" else f"{nome}\n({cls_esp})"
        ax0.set_title(titulo_q, fontsize=7.5, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        rotulada = cls_esp != "nao_rotulada"
        for j in range(3):
            for offset, res_lista, prefixo in [(1, r_trad, "Trad"), (4, r_prof, "DINOv2")]:
                ax = eixos[linha, offset + j]
                if j < len(res_lista):
                    item = res_lista[j]
                    img_r = ler_imagem_bgr(RAIZ_PROJETO / item["caminho"])
                    ax.imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))
                    if rotulada:
                        acertou = item["classe"] == cls_esp
                        cor = "#2ca02c" if acertou else "#d62728"
                        for spine in ax.spines.values():
                            spine.set_edgecolor(cor)
                            spine.set_linewidth(2.2)
                    else:
                        cor = "#222222"
                    ax.set_title(f"{prefixo} #{j+1}\n{item['classe']}", fontsize=7, color=cor)
                ax.set_xticks([])
                ax.set_yticks([])

    fig.suptitle(
        "Consultas Externas (RF08): Top-3 Tradicional vs. Top-3 DINOv2 (Verde = Acerto | Vermelho = Erro)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    caminho_fig = PASTA_SAIDA / "figura_consultas_externas.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSalvos: {caminho_csv} e {caminho_fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
