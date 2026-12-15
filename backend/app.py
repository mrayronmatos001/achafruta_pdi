"""
API cliente-servidor (FastAPI) — Papel 1 (Arquiteto de Software: Ayron).

Rodar (na raiz do projeto):
    uvicorn backend.app:app --port 8000
Abrir no navegador:  http://localhost:8000

Rotas (RN01 - arquitetura cliente-servidor):
    GET  /            página do cliente (frontend/index.html)
    GET  /status      quantas imagens estão indexadas em cada abordagem
    POST /indexar     cria os índices da coleção (RF01)          -> indice.indexar_colecao
    POST /consulta    busca por imagem enviada (RF02-RF09)       -> indice.consultar_por_imagem
    GET  /exemplos    imagens de teste para consultar sem upload
    GET  /imagens/... arquivos da coleção (miniaturas dos resultados - RF07)
"""

import threading
import time
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import indice, pipeline

app = FastAPI(title="Recuperação de Imagens por Similaridade Visual")
_trava_indexacao = threading.Lock()  # evita duas indexações ao mesmo tempo

app.add_middleware(GZipMiddleware, minimum_size=1024)  # comprime a página e o JSON (index.html: ~100 KB -> ~25 KB)


@app.middleware("http")
async def cache_de_imagens(request, call_next):
    """Fotos da coleção e de teste não mudam: o navegador pode guardá-las (menos requisições e o 3D carrega as 16 vistas mais rápido)."""
    resposta = await call_next(request)
    if request.url.path.startswith(("/imagens/", "/teste/")) and resposta.status_code == 200:
        resposta.headers["Cache-Control"] = "public, max-age=86400"
    return resposta


# Arquivos estáticos: coleção (miniaturas dos resultados) e consultas de teste (exemplos)
app.mount("/imagens", StaticFiles(directory=pipeline.PASTA_COLECAO), name="imagens")
app.mount("/teste", StaticFiles(directory=pipeline.PASTA_TESTE), name="teste")


@app.get("/")
def pagina_inicial():
    return FileResponse(pipeline.RAIZ / "frontend" / "index.html")


@app.get("/status")
def status():
    return pipeline.status()


@app.get("/exemplos")
def exemplos():
    return pipeline.exemplos_de_consulta()


@app.get("/vistas/{classe}")
def vistas(classe: str, n: int = 16):
    """Imagens da coleção de uma classe (ângulos diferentes da mesma fruta), espaçadas, para montar o modelo 3D do cliente."""
    pasta = pipeline.PASTA_COLECAO / classe
    if not pasta.is_dir() or pasta.parent != pipeline.PASTA_COLECAO:
        raise HTTPException(404, "classe não encontrada")
    arquivos = sorted((a.name for a in pasta.iterdir() if a.suffix.lower() in pipeline.EXTENSOES),
                      key=lambda x: (len(x), x))
    passo = max(1, len(arquivos) // max(1, n))
    return [f"/imagens/{quote(classe)}/{quote(a)}" for a in arquivos[::passo][:n]]


@app.post("/indexar")
def indexar():
    """Indexa toda a coleção (dados/colecao) nas duas abordagens e grava os índices em indices/. RF01."""
    with _trava_indexacao:
        resumo = indice.indexar_colecao(pipeline.PASTA_COLECAO, pipeline.PASTA_INDICES)
    return resumo


@app.post("/consulta")
def consulta(
    arquivo: UploadFile = File(...),
    abordagem: str = Form("profunda"),           # RF03
    k: int = Form(5),                            # RF06
    metrica: str = Form("l2"),
):
    """Recebe uma imagem (da coleção ou externa - RF08) e devolve as k mais parecidas (RF05)."""
    inicio = time.perf_counter()

    if abordagem not in pipeline.ABORDAGENS:
        raise HTTPException(400, f"abordagem deve ser uma de {pipeline.ABORDAGENS}")
    if metrica not in pipeline.METRICAS:
        raise HTTPException(400, f"metrica deve ser uma de {pipeline.METRICAS}")
    if not 1 <= k <= 100:
        raise HTTPException(400, "k deve estar entre 1 e 100")
    if pipeline.total_indexado(abordagem) == 0:
        raise HTTPException(409, "Coleção ainda não indexada para esta abordagem. Clique em 'Indexar coleção'.")

    t0 = time.perf_counter()
    imagem = pipeline.decodificar_imagem(arquivo.file.read())
    t_decodificacao = (time.perf_counter() - t0) * 1000
    if imagem is None:
        raise HTTPException(400, "Arquivo enviado não é uma imagem válida")

    resultados, tempos = indice.consultar_por_imagem(
        imagem, abordagem=abordagem, k=k, metrica=metrica, pasta_indices=pipeline.PASTA_INDICES,
    )
    for item in resultados:  # RF07: dados que identificam a imagem + endereço para exibi-la
        classe_e_nome = item["caminho"].split("/", 2)[2]
        item["url"] = "/imagens/" + quote(classe_e_nome)

    resposta = {
        "abordagem": abordagem, "k": k, "metrica": metrica,
        "dimensao": pipeline.DIMENSAO[abordagem],
        "resultados": resultados,
        "tempos_ms": {
            "decodificacao": t_decodificacao,
            "extracao": tempos["tempo_extracao_ms"],
            "busca": tempos["tempo_busca_ms"],
        },
    }
    if abordagem == "tradicional":  # RF09 / RN04: mostra a segmentação e os 19 descritores
        resposta.update(pipeline.detalhes_segmentacao(imagem))
    resposta["tempos_ms"]["total_servidor"] = (time.perf_counter() - inicio) * 1000
    return resposta
