"""
Script de preparação da base Fruits-360 para o projeto de PDI (TAD0018).

Objetivo metodológico:
- Respeitar a separação oficial Training/ (coleção indexada) e Test/ (consultas),
  evitando vazamento de dados (data leakage) entre quadros consecutivos do mesmo vídeo.
- Selecionar 12 classes balanceadas (incluindo pares visualmente confundíveis),
  com 85 imagens por classe para coleção (1.020 no total) e 20 por classe para
  consultas de teste (240 no total), usando semente fixa para reprodutibilidade.
"""

import argparse
import difflib
import json
import random
import shutil
import sys
from pathlib import Path

# Configurações padrão do recorte da base
SEED = 42
QTD_COLECAO = 85  # 12 * 85 = 1.020 imagens de Training/
QTD_TESTE = 20    # 12 * 20 = 240 imagens de Test/

# 12 classes comuns na Fruits-360 escolhidas com pares visualmente parecidos
# (ex.: Apple Red 1 vs Tomato 1; Orange 1 vs Clementine 1; Limes 1 vs Pear 1 vs Apple Granny Smith 1)
CLASSES_PADRAO = [
    "Apple Red 1",
    "Tomato 1",
    "Orange 1",
    "Clementine 1",
    "Lemon 1",
    "Banana 1",
    "Limes 1",
    "Apple Granny Smith 1",
    "Pear 1",
    "Avocado 1",
    "Strawberry 1",
    "Pineapple 1",
]

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp"}


def listar_imagens(pasta: Path) -> list[Path]:
    """Retorna os arquivos de imagem de uma pasta ordenados pelo nome."""
    if not pasta.is_dir():
        return []
    arquivos = [
        p for p in pasta.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    ]
    return sorted(arquivos, key=lambda p: p.name.lower())


def encontrar_pastas_train_test(raiz_brutos: Path) -> tuple[Path, Path] | None:
    """
    Procura recursivamente em `raiz_brutos` um diretório que contenha
    simultaneamente as subpastas `Training` e `Test`, priorizando caminhos
    que contenham `100x100` caso existam múltiplas versões no pacote.
    """
    if not raiz_brutos.exists():
        print(f"[ERRO] A pasta '{raiz_brutos}' não existe.")
        print("Extraia o download da Fruits-360 dentro de 'dados/brutos/' e tente novamente.")
        return None

    candidatos: list[Path] = []
    # Verifica a própria raiz e todas as subpastas
    pastas_para_checar = [raiz_brutos] + [p for p in raiz_brutos.rglob("*") if p.is_dir()]
    for pasta in pastas_para_checar:
        if (pasta / "Training").is_dir() and (pasta / "Test").is_dir():
            candidatos.append(pasta)

    if not candidatos:
        print(f"[ERRO] Não foram encontradas as pastas 'Training' e 'Test' dentro de '{raiz_brutos}'.")
        print("Passos esperados:")
        print("  1. Baixe o dataset Fruits-360 (Kaggle ou GitHub).")
        print("  2. Extraia o conteúdo (especialmente a versão 100x100) em 'dados/brutos/'.")
        print("  3. Execute novamente: python scripts/preparar_base.py")
        return None

    # Prioriza caminhos com '100x100' no nome; em empate, o caminho mais raso
    candidatos.sort(key=lambda p: ("100x100" not in str(p).lower(), len(p.parts)))
    escolhida = candidatos[0]
    return escolhida / "Training", escolhida / "Test"


def listar_classes_disponiveis(pasta_training: Path) -> None:
    """Exibe todas as subpastas de classes encontradas em Training/ e sua contagem."""
    subpastas = sorted([p for p in pasta_training.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    print(f"Classes encontradas em '{pasta_training}' ({len(subpastas)} no total):")
    for pasta in subpastas:
        qtd = len(listar_imagens(pasta))
        print(f"  - {pasta.name} ({qtd} imagens)")


def validar_classes(
    pasta_training: Path,
    pasta_test: Path,
    classes: list[str],
    qtd_colecao: int,
    qtd_teste: int,
) -> bool:
    """
    Garante antes de copiar que todas as classes existem em Training/ e Test/
    e possuem quantidade suficiente de imagens.
    """
    disponiveis_train = sorted([p.name for p in pasta_training.iterdir() if p.is_dir()])
    disponiveis_test = {p.name for p in pasta_test.iterdir() if p.is_dir()}

    erros: list[str] = []
    for classe in classes:
        if classe not in disponiveis_train:
            sugestoes = difflib.get_close_matches(classe, disponiveis_train, n=3, cutoff=0.4)
            dica = f" Sugestões parecidas: {', '.join(sugestoes)}" if sugestoes else ""
            erros.append(f"Classe '{classe}' não encontrada em Training/.{dica}")
            continue

        if classe not in disponiveis_test:
            erros.append(f"Classe '{classe}' encontrada em Training/, mas ausente em Test/.")
            continue

        n_train = len(listar_imagens(pasta_training / classe))
        n_test = len(listar_imagens(pasta_test / classe))
        if n_train < qtd_colecao:
            erros.append(f"Classe '{classe}' tem apenas {n_train} imagens em Training/ (pedido: {qtd_colecao}).")
        if n_test < qtd_teste:
            erros.append(f"Classe '{classe}' tem apenas {n_test} imagens em Test/ (pedido: {qtd_teste}).")

    if erros:
        print("[ERRO] Validação da base falhou. Nenhum arquivo foi copiado:")
        for err in erros:
            print(f"  * {err}")
        print("\nDica: rode 'python scripts/preparar_base.py --listar' para ver os nomes exatos das pastas.")
        return False

    return True


def limpar_pasta_destino(pasta: Path) -> None:
    """Remove os arquivos e subpastas antigos de uma pasta de saída, preservando .gitkeep."""
    if not pasta.exists():
        return
    for item in pasta.iterdir():
        if item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def copiar_amostra(origem: Path, destino: Path, quantidade: int, rng: random.Random) -> int:
    """Seleciona `quantidade` imagens de forma reprodutível e copia para `destino`."""
    imagens = listar_imagens(origem)
    copia_lista = list(imagens)
    rng.shuffle(copia_lista)
    selecionadas = copia_lista[:quantidade]

    destino.mkdir(parents=True, exist_ok=True)
    for img in selecionadas:
        shutil.copy2(img, destino / img.name)
    return len(selecionadas)


def calcular_tamanho_mb(pastas: list[Path]) -> float:
    """Calcula o tamanho total em MB dos arquivos dentro das pastas informadas."""
    total_bytes = 0
    for pasta in pastas:
        if pasta.exists():
            for arquivo in pasta.rglob("*"):
                if arquivo.is_file() and arquivo.name != ".gitkeep":
                    total_bytes += arquivo.stat().st_size
    return round(total_bytes / (1024 * 1024), 2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepara o recorte balanceado da base Fruits-360 (coleção e consultas de teste)."
    )
    parser.add_argument(
        "--brutos",
        type=Path,
        default=Path("dados/brutos"),
        help="Pasta onde a base Fruits-360 foi extraída (padrão: dados/brutos).",
    )
    parser.add_argument(
        "--listar",
        action="store_true",
        help="Lista todas as classes disponíveis em Training/ e encerra.",
    )
    parser.add_argument(
        "--qtd-colecao",
        type=int,
        default=QTD_COLECAO,
        help=f"Quantidade de imagens por classe para dados/colecao/ (padrão: {QTD_COLECAO}).",
    )
    parser.add_argument(
        "--qtd-teste",
        type=int,
        default=QTD_TESTE,
        help=f"Quantidade de imagens por classe para dados/consultas_teste/ (padrão: {QTD_TESTE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Semente aleatória para reprodutibilidade da amostragem (padrão: {SEED}).",
    )
    parser.add_argument(
        "--limpar",
        action="store_true",
        help="Remove conteúdo anterior de dados/colecao/ e dados/consultas_teste/ antes de copiar.",
    )

    args = parser.parse_args()

    pastas = encontrar_pastas_train_test(args.brutos)
    if pastas is None:
        return 1
    pasta_training, pasta_test = pastas

    if args.listar:
        listar_classes_disponiveis(pasta_training)
        return 0

    if not validar_classes(pasta_training, pasta_test, CLASSES_PADRAO, args.qtd_colecao, args.qtd_teste):
        return 1

    destino_colecao = Path("dados/colecao")
    destino_teste = Path("dados/consultas_teste")

    if args.limpar:
        limpar_pasta_destino(destino_colecao)
        limpar_pasta_destino(destino_teste)

    # Usa um gerador aleatório fixo para garantir exatamente o mesmo recorte em qualquer máquina
    rng = random.Random(args.seed)
    resumo_classes: dict[str, dict[str, int]] = {}
    total_colecao = 0
    total_teste = 0

    for classe in CLASSES_PADRAO:
        n_col = copiar_amostra(pasta_training / classe, destino_colecao / classe, args.qtd_colecao, rng)
        n_tst = copiar_amostra(pasta_test / classe, destino_teste / classe, args.qtd_teste, rng)
        resumo_classes[classe] = {"colecao": n_col, "teste": n_tst}
        total_colecao += n_col
        total_teste += n_tst

    tamanho_mb = calcular_tamanho_mb([destino_colecao, destino_teste])

    resumo = {
        "base": "Fruits-360",
        "seed": args.seed,
        "origem_training": str(pasta_training),
        "origem_test": str(pasta_test),
        "total_colecao": total_colecao,
        "total_teste": total_teste,
        "tamanho_total_mb": tamanho_mb,
        "classes": resumo_classes,
    }

    caminho_resumo = Path("dados/resumo_base.json")
    caminho_resumo.parent.mkdir(parents=True, exist_ok=True)
    with caminho_resumo.open("w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("Base preparada com sucesso!")
    print(f"  - Origem Training: {pasta_training}")
    print(f"  - Origem Test:     {pasta_test}")
    print(f"  - Coleção:         {total_colecao} imagens ({len(CLASSES_PADRAO)} classes) -> {destino_colecao}")
    print(f"  - Consultas teste: {total_teste} imagens ({len(CLASSES_PADRAO)} classes) -> {destino_teste}")
    print(f"  - Tamanho total:   {tamanho_mb} MB")
    print(f"  - Resumo salvo em: {caminho_resumo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
