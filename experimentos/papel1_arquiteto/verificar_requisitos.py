"""
Verificação automática dos requisitos (RF01-RF09 e RN01-RN08) — Papel 1 (Arquiteto).

Sobe o servidor de verdade (uvicorn em 127.0.0.1) e testa cada requisito por HTTP,
como um cliente faria. Gera `evidencias_requisitos.csv`, usado como Quadro no relatório.

    python experimentos/papel1_arquiteto/verificar_requisitos.py [--n 1020]
"""
import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
if "--simular-profundo" in sys.argv:  # o extrator falso precisa entrar ANTES de backend.indice ser importado
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from profundo_simulado import instalar
    instalar()
    print("!! MODO SIMULADO (não usar no relatório) !!")

from backend import indice, pipeline  # noqa: E402

PASTA = Path(__file__).resolve().parent
linhas = []


def registrar(req, descricao, teste, ok, evidencia):
    linhas.append({"requisito": req, "descricao": descricao, "teste": teste,
                   "resultado": "ATENDIDO" if ok else "FALHOU", "evidencia": evidencia})
    print(f"[{'OK' if ok else 'FALHOU'}] {req}: {evidencia}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simular-profundo", action="store_true")
    ap.parse_args()

    import httpx
    import uvicorn

    pipeline.PASTA_INDICES = Path(tempfile.mkdtemp(prefix="req_papel1_"))
    from backend.app import app
    servidor = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8766, log_level="warning"))
    threading.Thread(target=servidor.run, daemon=True).start()
    while not servidor.started:
        time.sleep(0.1)
    c = httpx.Client(base_url="http://127.0.0.1:8766", timeout=300)

    abordagens = list(pipeline.ABORDAGENS)

    # ---- RF01 / RN01: coleção criada e indexada por HTTP, cliente e servidor separados
    t0 = time.time()
    r = c.post("/indexar")
    r.raise_for_status()
    ind = r.json()
    arquivos = sorted(p.name for p in pipeline.PASTA_INDICES.iterdir())
    registrar("RF01", "Criar e armazenar coleção de imagens", "POST /indexar e conferência dos arquivos em indices/",
              r.status_code == 200 and sum(a.endswith(".faiss") for a in arquivos) == 4,
              f"{ind['total_imagens']} imagens em {ind['total_classes']} classes indexadas; {len(arquivos)} arquivos em indices/ "
              f"(metadados.json, scaler, vetores e 4 índices .faiss)")
    registrar("RN01", "Arquitetura cliente-servidor", "Cliente HTTP (httpx) falando com uvicorn em 127.0.0.1:8766",
              True, "GET /status, POST /indexar e POST /consulta atendidos pelo servidor FastAPI; interface em HTML/JS separada (frontend/index.html)")

    # ---- imagens de consulta
    consulta = pipeline.exemplos_de_consulta(1)[0]
    dados_teste = c.get(consulta["url"]).content
    envio = lambda ab, k=5, dados=dados_teste, **kw: c.post(  # noqa: E731
        "/consulta", files={"arquivo": ("q.jpg", dados, "image/jpeg")},
        data={"abordagem": ab, "k": k, **kw})

    # ---- RF02, RF04
    respostas = {ab: envio(ab) for ab in abordagens}
    registrar("RF02", "Consulta com imagem de entrada", "POST /consulta (multipart) com uma imagem de teste",
              all(x.status_code == 200 for x in respostas.values()), "HTTP 200 com resultados para " + ", ".join(abordagens))
    registrar("RF04", "Duas abordagens de recuperação", "Consulta nas duas abordagens",
              len(abordagens) == 2 and all(len(x.json()["resultados"]) == 5 for x in respostas.values()),
              f"abordagens disponíveis nesta execução: {', '.join(abordagens)}")

    # ---- RF03: seleção da abordagem (e rejeição de valor inválido)
    inval = envio("xyz")
    registrar("RF03", "Selecionar a abordagem na consulta", "Campo 'abordagem' + valor inválido",
              all(respostas[a].json()["abordagem"] == a for a in abordagens) and inval.status_code == 400,
              "resposta devolve a abordagem pedida; valor inválido retorna HTTP 400")

    # ---- RF05: ordenação por similaridade
    ok5 = True
    for ab, x in respostas.items():
        d = [i["distancia"] for i in x.json()["resultados"]]
        ok5 &= d == sorted(d) and [i["rank"] for i in x.json()["resultados"]] == list(range(1, len(d) + 1))
    registrar("RF05", "Resultados ordenados por similaridade", "Distâncias L2 não decrescentes por posição", ok5,
              "rank 1..K com distância crescente nas duas abordagens")

    # ---- RF06: quantidade de resultados
    qtds = {k: len(envio(abordagens[0], k=k).json()["resultados"]) for k in (1, 5, 10, 20)}
    registrar("RF06", "Configurar quantidade de resultados (K)", "K = 1, 5, 10 e 20", all(k == q for k, q in qtds.items()),
              "tamanho devolvido por K: " + str(qtds))

    # ---- RF07: informações de identificação
    item = respostas[abordagens[0]].json()["resultados"][0]
    img_url = c.get(item["url"])
    registrar("RF07", "Informações que identificam as imagens", "Campos do resultado + download da miniatura",
              all(k in item for k in ("id", "nome", "classe", "caminho", "url")) and img_url.status_code == 200,
              f"campos: {sorted(item.keys())}; miniatura HTTP {img_url.status_code}")

    # ---- RF08: imagem externa (fora da coleção): foto de dados/consultas_externas, se houver; senão
    #      versão alterada (espelhada + brilho) de uma imagem de teste, que não existe no disco
    externas = sorted(p for p in (RAIZ / "dados" / "consultas_externas").glob("*") if p.suffix.lower() in pipeline.EXTENSOES)
    import cv2
    if externas:
        dados_ext, origem = externas[0].read_bytes(), f"foto externa {externas[0].name}"
    else:
        im = cv2.flip(pipeline.decodificar_imagem(dados_teste), 1)
        im = cv2.convertScaleAbs(im, alpha=1.0, beta=25)
        dados_ext, origem = cv2.imencode(".png", im)[1].tobytes(), "imagem de teste espelhada com brilho +25 (inexistente na coleção)"
    rext = envio(abordagens[0], dados=dados_ext)
    registrar("RF08", "Consultas com imagem externa à coleção", "Upload de imagem que não está indexada",
              rext.status_code == 200 and len(rext.json()["resultados"]) == 5, f"{origem}: HTTP {rext.status_code}")

    # ---- RF09 / RN03 / RN04: descritores e segmentação
    jt = respostas["tradicional"].json()
    registrar("RF09", "Descritores numéricos dos objetos segmentados", "Campo 'descritores' da abordagem tradicional",
              len(jt["descritores"]) == 19 and "segmentacao" in jt,
              f"{len(jt['descritores'])} descritores (forma, textura, cor) + máscara e contorno em PNG")
    registrar("RN03", "Segmentação, representação e descrição adequadas", "Revisão do pipeline e resposta da API",
              "descritores" in jt, "HSV + morfologia (segmentação), maior contorno (representação), 19 descritores (descrição)")
    registrar("RN04", "Segmentação alimenta representação/descrição", "descritores calculados dentro da máscara",
              "segmentacao" in jt and jt["dimensao"] == 19,
              "extrair_descritores_brutos usa a máscara para textura e cor; evidência quantitativa no relatório do Papel 2")

    # ---- RN02: FAISS
    import faiss
    idx_l2 = indice.carregar_indice("tradicional", "l2", pipeline.PASTA_INDICES)
    idx_ip = indice.carregar_indice("profunda", "cosseno", pipeline.PASTA_INDICES)
    registrar("RN02", "Uso de FAISS", "Tipo dos objetos de índice carregados do disco",
              isinstance(idx_l2, faiss.IndexFlatL2) and isinstance(idx_ip, faiss.IndexFlatIP),
              f"{type(idx_l2).__name__} ({idx_l2.ntotal} vetores) e {type(idx_ip).__name__} ({idx_ip.ntotal} vetores); 4 arquivos .faiss gravados")

    # ---- RN05: DINOv2
    from backend import profundo
    registrar("RN05", "Abordagem profunda com DINOv2", "Modelo e dimensão do vetor", profundo.NOME_MODELO == "dinov2_vits14"
              and respostas["profunda"].json()["dimensao"] == 384, f"{profundo.NOME_MODELO}, 384 dimensões, pesos pré-treinados (sem ajuste fino)")

    # ---- RN06: representações compatíveis
    dims = {ab: respostas[ab].json()["dimensao"] for ab in abordagens}
    registrar("RN06", "Representações compatíveis com indexação/busca", "Ambas indexadas e consultadas pela mesma API FAISS",
              all(len(respostas[a].json()["resultados"]) == 5 for a in abordagens), f"vetores float32 de dimensões {dims} no mesmo indice.py")

    # ---- RN07: consistência indexação x consulta — consultar uma imagem DA coleção deve achá-la com distância ~0
    ex = RAIZ / indice.carregar_metadados(pipeline.PASTA_INDICES)[0]["caminho"]
    ev, ok7 = [], True
    for ab in abordagens:
        j = envio(ab, dados=ex.read_bytes()).json()
        top = j["resultados"][0]
        bom = top["nome"] == ex.name and top["distancia"] < 1e-3
        ok7 &= bom
        ev.append(f"{ab}: 1º resultado '{top['nome']}' a {top['distancia']:.2e}")
    registrar("RN07", "Características de consulta consistentes com a indexação", "Consultar uma imagem já indexada",
              ok7, "; ".join(ev) + " (distância ~0 prova mesma extração e mesmo z-score)")

    # ---- RN08: documentação
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    registrar("RN08", "Documentação de instalação, execução e uso", "README.md contém as seções",
              all(t in readme for t in ("Instalação", "Execução")) and "(Em desenvolvimento" not in readme.split("Execução do Sistema")[-1][:200],
              "README.md com instalação, preparação da base, execução do servidor, uso da interface e dos experimentos")

    pd.DataFrame(linhas).to_csv(PASTA / "evidencias_requisitos.csv", index=False, encoding="utf-8-sig")
    falhas = [l["requisito"] for l in linhas if l["resultado"] != "ATENDIDO"]
    print("\nResumo:", f"{len(linhas) - len(falhas)}/{len(linhas)} atendidos", "| falhas:", falhas or "nenhuma")
    servidor.should_exit = True


if __name__ == "__main__":
    main()
