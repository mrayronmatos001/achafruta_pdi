"""
Funções de apoio da arquitetura — Papel 1 (Arquiteto de Software: Ayron).

Mapa do sistema (RN01):

    frontend/index.html --HTTP/JSON--> backend/app.py --> backend/indice.py  (FAISS + wrappers - Allefe)
                                                              |--> backend/tradicional.py (PDI - Luis)
                                                              |--> backend/profundo.py    (DINOv2 - Luis)

O app.py usa direto `indice.indexar_colecao()` e `indice.consultar_por_imagem()`.

Este arquivo guarda apenas o que é da camada de arquitetura:
  - caminhos do projeto e leitura/decodificação de imagens;
  - amostras balanceadas da coleção (N = 100, 250, ...) para o experimento de escalabilidade;
  - `indexar_amostra`: a mesma indexação de indice.py, mas MEDINDO o tempo de cada etapa
    (usa as mesmas funções de baixo nível: extratores + indice.construir_indice_faiss);
  - detalhes de segmentação para a interface (RF09).
"""

import base64
import json
import random
import time
from pathlib import Path

import cv2
import faiss
import numpy as np

from backend import indice, tradicional

# ---------------------------------------------------------------- caminhos e constantes
RAIZ = Path(__file__).resolve().parent.parent
PASTA_COLECAO = RAIZ / "dados" / "colecao"
PASTA_TESTE = RAIZ / "dados" / "consultas_teste"
PASTA_INDICES = RAIZ / "indices"          # os experimentos trocam este valor por uma pasta temporária

ABORDAGENS = ("tradicional", "profunda")
DIMENSAO = {"tradicional": 19, "profunda": 384}
METRICAS = ("l2", "cosseno")
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42


# ---------------------------------------------------------------- leitura de imagens
def decodificar_imagem(dados: bytes) -> np.ndarray | None:
    """Bytes de um arquivo de imagem (upload) -> matriz BGR do OpenCV."""
    return cv2.imdecode(np.frombuffer(dados, dtype=np.uint8), cv2.IMREAD_COLOR)


def ler_imagem(caminho: Path) -> np.ndarray | None:
    """Lê do disco. Usa fromfile+imdecode porque cv2.imread falha com acentos no Windows."""
    return cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)


def listar_colecao(pasta: Path = PASTA_COLECAO, n: int | None = None) -> list[Path]:
    """
    Imagens da coleção. Com `n`, devolve uma amostra balanceada e reprodutível (seed=42):
    embaralha cada classe e pega uma imagem de cada classe por vez (round-robin) até chegar em n.
    """
    rng = random.Random(SEED)
    por_classe: dict[str, list[Path]] = {}
    for pasta_classe in sorted(p for p in pasta.iterdir() if p.is_dir()):
        imagens = sorted(p for p in pasta_classe.iterdir() if p.suffix.lower() in EXTENSOES)
        rng.shuffle(imagens)
        por_classe[pasta_classe.name] = imagens

    if n is None:
        return [img for imagens in por_classe.values() for img in sorted(imagens)]

    escolhidas: list[Path] = []
    rodada = 0
    while len(escolhidas) < n and any(rodada < len(v) for v in por_classe.values()):
        for imagens in por_classe.values():
            if rodada < len(imagens) and len(escolhidas) < n:
                escolhidas.append(imagens[rodada])
        rodada += 1
    return escolhidas


# ---------------------------------------------------------------- indexação medida por etapa
def indexar_amostra(abordagem: str, caminhos: list[Path], pasta_indices: Path | None = None) -> dict:
    """
    Indexa as imagens `caminhos` em UMA abordagem e devolve o tempo de cada etapa.
    Gera os mesmos arquivos de indice.indexar_colecao (metadados.json, scaler, vetores .npy e os
    2 índices .faiss da abordagem: l2 e cosseno).
    """
    pasta = Path(pasta_indices or PASTA_INDICES)
    pasta.mkdir(parents=True, exist_ok=True)

    # 1) leitura das imagens do disco
    t0 = time.perf_counter()
    imagens = [ler_imagem(c) for c in caminhos]
    t_leitura = time.perf_counter() - t0

    # 2) extração dos vetores (etapa mais cara)
    t0 = time.perf_counter()
    if abordagem == "tradicional":
        scaler = pasta / "scaler_tradicional.npz"
        brutos = np.vstack([tradicional.extrair_vetor_tradicional(i, padronizar=False) for i in imagens])
        tradicional.ajustar_e_salvar_scaler(brutos, caminho_scaler=scaler)  # RN07
        vetores = np.vstack([tradicional.padronizar_vetor(v, scaler) for v in brutos]).astype(np.float32)
    elif abordagem == "profunda":
        from backend.profundo import extrair_lote_profundo
        vetores = extrair_lote_profundo(imagens, batch_size=32).astype(np.float32)
    else:
        raise ValueError(f"Abordagem inválida: {abordagem}")
    t_extracao = time.perf_counter() - t0

    # 3) construção dos 2 índices FAISS (funções do Allefe)
    t0 = time.perf_counter()
    indices = {m: indice.construir_indice_faiss(vetores, metrica=m) for m in METRICAS}
    t_indice = time.perf_counter() - t0

    # 4) gravação em disco
    metadados = [{"id": i, "nome": c.name, "classe": c.parent.name, "caminho": c.relative_to(RAIZ).as_posix()}
                 for i, c in enumerate(caminhos)]
    t0 = time.perf_counter()
    (pasta / "metadados.json").write_text(json.dumps(metadados, ensure_ascii=False), encoding="utf-8")
    np.save(pasta / f"vetores_{abordagem}.npy", vetores)
    for m, idx in indices.items():
        faiss.write_index(idx, str(pasta / indice._nome_arquivo_indice(abordagem, m)))
    t_salvar = time.perf_counter() - t0
    indice.limpar_cache_indices()  # força o buscar() a reler o que acabou de ser gravado

    bytes_indices = sum((pasta / indice._nome_arquivo_indice(abordagem, m)).stat().st_size
                        for m in indices) + (pasta / "metadados.json").stat().st_size
    return {
        "abordagem": abordagem,
        "n": len(caminhos),
        "dimensao": int(vetores.shape[1]),
        "tempo_leitura_s": t_leitura,
        "tempo_extracao_s": t_extracao,
        "tempo_indice_s": t_indice,
        "tempo_salvar_s": t_salvar,
        "tempo_total_s": t_leitura + t_extracao + t_indice + t_salvar,
        "disco_bytes": bytes_indices,
    }


# ---------------------------------------------------------------- estado e apoio à interface
def total_indexado(abordagem: str) -> int:
    """Quantas imagens estão indexadas nesta abordagem (0 se ainda não foi indexada)."""
    pasta = Path(PASTA_INDICES)
    if not (pasta / indice._nome_arquivo_indice(abordagem, "l2")).is_file():
        return 0
    return len(indice.carregar_metadados(pasta))


def status() -> dict:
    return {
        "indexado": {a: total_indexado(a) for a in ABORDAGENS},
        "imagens_na_colecao": len(listar_colecao()),
    }


def exemplos_de_consulta(por_classe: int = 2) -> list[dict]:
    """Algumas imagens de dados/consultas_teste para o usuário testar sem fazer upload."""
    saida = []
    for pasta_classe in sorted(p for p in PASTA_TESTE.iterdir() if p.is_dir()):
        imagens = sorted(p for p in pasta_classe.iterdir() if p.suffix.lower() in EXTENSOES)
        for img in imagens[:por_classe]:
            saida.append({"classe": pasta_classe.name, "nome": img.name,
                          "url": f"/teste/{pasta_classe.name}/{img.name}"})
    return saida


def detalhes_segmentacao(imagem_bgr: np.ndarray) -> dict:
    """Evidência visual de RF09/RN04: 19 descritores, máscara e contorno (abordagem tradicional)."""
    bruto = tradicional.extrair_descritores_brutos(imagem_bgr)
    mascara, contorno = tradicional.gerar_visualizacao_segmentacao(imagem_bgr)
    return {
        "descritores": {n: round(float(v), 4) for n, v in zip(tradicional.NOMES_DESCRITORES, bruto)},
        "segmentacao": {"mascara": _png_base64(mascara), "contorno": _png_base64(contorno)},
    }


def _png_base64(imagem: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", imagem)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
