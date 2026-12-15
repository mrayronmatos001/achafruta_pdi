"""
Módulo de Indexação Vetorial e Recuperação por Similaridade (FAISS) —
Papel 3 (Engenheiro de Recuperação de Informação: Allefe).

Implementa apenas o mínimo obrigatório pelo edital (RN02, RN06, RN07, RF01–RF08):
- Indexar os vetores da abordagem tradicional (19D) e profunda (DINOv2, 384D).
- Suportar 2 medidas de comparação no FAISS:
  * "l2": distância em linha reta (IndexFlatL2 — menor valor = mais parecida).
  * "cosseno": ângulo entre vetores (IndexFlatIP + normalização L2 — maior valor = mais parecida).
- Salvar metadados simples em JSON (id, nome, classe, caminho) para identificar resultados (RF07).
"""

import json
import time
from pathlib import Path

import cv2
import faiss
import numpy as np

from backend.profundo import extrair_lote_profundo, extrair_vetor_profundo
from backend.tradicional import (
    ajustar_e_salvar_scaler,
    extrair_vetor_tradicional,
    padronizar_vetor,
)

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
PASTA_COLECAO_PADRAO = RAIZ_PROJETO / "dados" / "colecao"
PASTA_INDICES_PADRAO = RAIZ_PROJETO / "indices"
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp"}

# Caches em memória para não reler os arquivos do disco a cada consulta
_CACHE_INDICES: dict[str, faiss.Index] = {}
_CACHE_METADADOS: dict[str, list[dict]] = {}


def ler_imagem_bgr(caminho: str | Path) -> np.ndarray:
    """Lê uma imagem em BGR suportando caminhos com espaços ou acentos no Windows."""
    caminho_path = Path(caminho)
    dados = np.fromfile(str(caminho_path), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError(f"Não foi possível carregar a imagem: '{caminho_path}'")
    return imagem


def normalizar_l2(vetores: np.ndarray) -> np.ndarray:
    """Deixa cada vetor com comprimento igual a 1 (necessário para busca por cosseno)."""
    matriz = np.ascontiguousarray(vetores, dtype=np.float32)
    if matriz.ndim == 1:
        matriz = matriz.reshape(1, -1)
    copia = matriz.copy()
    faiss.normalize_L2(copia)
    return copia


def distancia_para_similaridade(valor: float, metrica: str) -> tuple[float, float]:
    """
    Converte o valor retornado pelo FAISS em (distancia, similaridade):
    - Cosseno (IndexFlatIP): retorna similaridade em [-1, 1] -> distancia = 1 - sim.
    - L2 (IndexFlatL2): retorna distância ao quadrado -> dist = sqrt(valor) e sim = 1 / (1 + dist).
    """
    if metrica == "cosseno":
        sim = float(valor)
        return 1.0 - sim, sim

    dist = float(np.sqrt(max(0.0, float(valor))))
    sim = 1.0 / (1.0 + dist)
    return dist, sim


def construir_indice_faiss(vetores: np.ndarray, metrica: str = "l2") -> faiss.Index:
    """Cria um índice FAISS exato (IndexFlatL2 ou IndexFlatIP) e adiciona os vetores."""
    if metrica not in ("l2", "cosseno"):
        raise ValueError(f"Métrica inválida '{metrica}'. Use 'l2' ou 'cosseno'.")

    matriz = np.ascontiguousarray(vetores, dtype=np.float32)
    if matriz.ndim != 2 or matriz.shape[0] == 0:
        raise ValueError("A matriz de vetores precisa ser 2D e ter ao menos 1 imagem.")

    dim = matriz.shape[1]
    if metrica == "cosseno":
        matriz = normalizar_l2(matriz)
        indice = faiss.IndexFlatIP(dim)
    else:
        indice = faiss.IndexFlatL2(dim)

    indice.add(matriz)
    return indice


def listar_imagens_colecao(pasta_colecao: Path) -> list[tuple[Path, str]]:
    """Lista imagens em subpastas `<classe>/*` ou soltas na raiz (classe 'sem_classe')."""
    if not pasta_colecao.is_dir():
        raise FileNotFoundError(f"Pasta da coleção não encontrada: '{pasta_colecao}'")

    itens: list[tuple[Path, str]] = []
    for subpasta in sorted([p for p in pasta_colecao.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        arquivos = sorted(
            [p for p in subpasta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM],
            key=lambda p: p.name.lower(),
        )
        for arq in arquivos:
            itens.append((arq, subpasta.name))

    soltos = sorted(
        [p for p in pasta_colecao.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM],
        key=lambda p: p.name.lower(),
    )
    for arq in soltos:
        itens.append((arq, "sem_classe"))

    return itens


def limpar_cache_indices() -> None:
    """Limpa caches em memória após reindexar a coleção."""
    _CACHE_INDICES.clear()
    _CACHE_METADADOS.clear()


def _nome_arquivo_indice(abordagem: str, metrica: str) -> str:
    return f"{abordagem}_{metrica}.faiss"


def indexar_colecao(
    pasta_colecao: str | Path = PASTA_COLECAO_PADRAO,
    pasta_indices: str | Path = PASTA_INDICES_PADRAO,
    abordagens: tuple[str, ...] = ("tradicional", "profunda"),
) -> dict:
    """
    Extrai os vetores de toda a coleção, salva o padronizador z-score,
    o arquivo metadados.json e os índices FAISS (.faiss).
    """
    caminho_colecao = Path(pasta_colecao)
    caminho_indices = Path(pasta_indices)
    caminho_indices.mkdir(parents=True, exist_ok=True)

    itens = listar_imagens_colecao(caminho_colecao)
    if not itens:
        raise ValueError(f"Nenhuma imagem encontrada em '{caminho_colecao}'.")

    imagens_bgr: list[np.ndarray] = []
    metadados: list[dict] = []

    for idx, (arq, classe) in enumerate(itens):
        imagens_bgr.append(ler_imagem_bgr(arq))
        try:
            caminho_rel = arq.resolve().relative_to(RAIZ_PROJETO.resolve()).as_posix()
        except ValueError:
            caminho_rel = arq.as_posix()

        metadados.append(
            {
                "id": idx,
                "nome": arq.name,
                "classe": classe,
                "caminho": caminho_rel,
            }
        )

    caminho_meta = caminho_indices / "metadados.json"
    with caminho_meta.open("w", encoding="utf-8") as f:
        json.dump(metadados, f, indent=2, ensure_ascii=False)

    tempos_s: dict[str, float] = {}
    arquivos_gerados: list[str] = [str(caminho_meta)]

    if "tradicional" in abordagens:
        t0 = time.perf_counter()
        vetores_brutos = np.vstack(
            [extrair_vetor_tradicional(img, padronizar=False) for img in imagens_bgr]
        ).astype(np.float32)

        caminho_scaler = caminho_indices / "scaler_tradicional.npz"
        ajustar_e_salvar_scaler(vetores_brutos, caminho_scaler=caminho_scaler)

        vetores_trad = np.vstack(
            [padronizar_vetor(v, caminho_scaler=caminho_scaler) for v in vetores_brutos]
        ).astype(np.float32)
        np.save(caminho_indices / "vetores_tradicional.npy", vetores_trad)
        arquivos_gerados.extend([str(caminho_scaler), str(caminho_indices / "vetores_tradicional.npy")])

        for metrica in ("l2", "cosseno"):
            indice = construir_indice_faiss(vetores_trad, metrica=metrica)
            arq_idx = caminho_indices / _nome_arquivo_indice("tradicional", metrica)
            faiss.write_index(indice, str(arq_idx))
            arquivos_gerados.append(str(arq_idx))

        tempos_s["tradicional"] = round(time.perf_counter() - t0, 3)

    if "profunda" in abordagens:
        t0 = time.perf_counter()
        vetores_prof = extrair_lote_profundo(imagens_bgr, batch_size=32).astype(np.float32)
        np.save(caminho_indices / "vetores_profunda.npy", vetores_prof)
        arquivos_gerados.append(str(caminho_indices / "vetores_profunda.npy"))

        for metrica in ("l2", "cosseno"):
            indice = construir_indice_faiss(vetores_prof, metrica=metrica)
            arq_idx = caminho_indices / _nome_arquivo_indice("profunda", metrica)
            faiss.write_index(indice, str(arq_idx))
            arquivos_gerados.append(str(arq_idx))

        tempos_s["profunda"] = round(time.perf_counter() - t0, 3)

    limpar_cache_indices()

    classes_unicas = sorted({m["classe"] for m in metadados})
    return {
        "total_imagens": len(metadados),
        "total_classes": len(classes_unicas),
        "tempos_s": tempos_s,
        "arquivos": arquivos_gerados,
    }


def carregar_metadados(pasta_indices: str | Path = PASTA_INDICES_PADRAO) -> list[dict]:
    """Carrega os metadados JSON da coleção indexada."""
    caminho = Path(pasta_indices) / "metadados.json"
    chave = str(caminho.resolve())
    if chave not in _CACHE_METADADOS:
        if not caminho.is_file():
            raise FileNotFoundError(
                f"Metadados não encontrados em '{caminho}'. Execute primeiro indexar_colecao()."
            )
        with caminho.open("r", encoding="utf-8") as f:
            _CACHE_METADADOS[chave] = json.load(f)
    return _CACHE_METADADOS[chave]


def carregar_indice(
    abordagem: str,
    metrica: str = "l2",
    pasta_indices: str | Path = PASTA_INDICES_PADRAO,
) -> faiss.Index:
    """Carrega do disco o índice FAISS escolhido."""
    if abordagem not in ("tradicional", "profunda"):
        raise ValueError(f"Abordagem inválida '{abordagem}'. Use 'tradicional' ou 'profunda'.")
    if metrica not in ("l2", "cosseno"):
        raise ValueError(f"Métrica inválida '{metrica}'. Use 'l2' ou 'cosseno'.")

    caminho = Path(pasta_indices) / _nome_arquivo_indice(abordagem, metrica)
    chave = str(caminho.resolve())
    if chave not in _CACHE_INDICES:
        if not caminho.is_file():
            raise FileNotFoundError(
                f"Índice FAISS não encontrado em '{caminho}'. Execute primeiro indexar_colecao()."
            )
        _CACHE_INDICES[chave] = faiss.read_index(str(caminho))
    return _CACHE_INDICES[chave]


def buscar(
    vetor_consulta: np.ndarray,
    abordagem: str = "tradicional",
    k: int = 5,
    metrica: str = "l2",
    pasta_indices: str | Path = PASTA_INDICES_PADRAO,
) -> list[dict]:
    """Busca as `k` imagens mais parecidas no FAISS e devolve lista ordenada."""
    indice = carregar_indice(abordagem=abordagem, metrica=metrica, pasta_indices=pasta_indices)
    metadados = carregar_metadados(pasta_indices=pasta_indices)

    consulta = np.ascontiguousarray(vetor_consulta, dtype=np.float32)
    if consulta.ndim == 1:
        consulta = consulta.reshape(1, -1)
    if metrica == "cosseno":
        consulta = normalizar_l2(consulta)

    k_efetivo = max(1, min(int(k), len(metadados)))
    valores, ids = indice.search(consulta, k_efetivo)

    resultados: list[dict] = []
    for pos, (idx, val) in enumerate(zip(ids[0], valores[0]), start=1):
        if idx < 0 or idx >= len(metadados):
            continue
        item = metadados[int(idx)]
        dist, sim = distancia_para_similaridade(float(val), metrica)
        resultados.append(
            {
                "rank": pos,
                "id": item["id"],
                "nome": item["nome"],
                "classe": item["classe"],
                "caminho": item["caminho"],
                "distancia": round(dist, 6),
                "similaridade": round(sim, 6),
            }
        )

    return resultados


def consultar_por_imagem(
    imagem_bgr: np.ndarray,
    abordagem: str = "tradicional",
    k: int = 5,
    metrica: str = "l2",
    pasta_indices: str | Path = PASTA_INDICES_PADRAO,
) -> tuple[list[dict], dict]:
    """
    Wrapper completo para a API (backend/app.py):
    recebe a imagem BGR, extrai o vetor consistente com a indexação (RN07),
    busca no FAISS e retorna (resultados, tempos_ms).
    """
    caminho_indices = Path(pasta_indices)

    t0 = time.perf_counter()
    if abordagem == "tradicional":
        vetor = extrair_vetor_tradicional(
            imagem_bgr,
            padronizar=True,
            caminho_scaler=caminho_indices / "scaler_tradicional.npz",
        )
    elif abordagem == "profunda":
        vetor = extrair_vetor_profundo(imagem_bgr)
    else:
        raise ValueError(f"Abordagem inválida '{abordagem}'. Use 'tradicional' ou 'profunda'.")
    tempo_extracao_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    resultados = buscar(
        vetor_consulta=vetor,
        abordagem=abordagem,
        k=k,
        metrica=metrica,
        pasta_indices=caminho_indices,
    )
    tempo_busca_ms = (time.perf_counter() - t1) * 1000.0

    tempos = {
        "tempo_extracao_ms": round(tempo_extracao_ms, 3),
        "tempo_busca_ms": round(tempo_busca_ms, 3),
        "tempo_total_ms": round(tempo_extracao_ms + tempo_busca_ms, 3),
    }
    return resultados, tempos


if __name__ == "__main__":
    print("Indexando coleção padrão com abordagem tradicional e DINOv2...")
    resumo = indexar_colecao()
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
