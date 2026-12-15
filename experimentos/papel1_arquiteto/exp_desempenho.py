"""
Experimento do Papel 1 (Arquiteto de Software): DESEMPENHO E ESCALABILIDADE.

Pergunta: como o tempo, a memória e o espaço em disco crescem quando o volume de
imagens N aumenta, em cada abordagem (Tradicional x DINOv2)? Onde está o gargalo?

Desenho (resumo — detalhes no relatório):
  Variáveis independentes : N = 100, 250, 500, 1000 imagens  |  abordagem
  Variáveis dependentes   : tempo de indexação por etapa (leitura / extração / índice FAISS),
                            tempo de consulta por etapa (decodificação / extração / busca),
                            tempo ponta a ponta via HTTP, RAM de pico, tamanho do índice em disco
  Variáveis controladas   : mesma máquina, K = 5, IndexFlatL2 nas consultas (a indexação grava os 4
                            índices exatos L2 e cosseno de indice.py), as mesmas 24 imagens de consulta,
                            coleção sempre amostrada com seed = 42 (balanceada por classe),
                            modelo DINOv2 carregado ANTES das medições (carga medida à parte)
  Repetições              : indexação 3x por (abordagem, N);
                            consulta: 1 passada de aquecimento + 5 passadas medidas
  Fontes de ruído         : processos em segundo plano, cache de arquivos do sistema operacional,
                            inicialização do PyTorch (por isso o aquecimento)

Como rodar (na raiz do projeto, com o .venv ativo):
    python experimentos/papel1_arquiteto/exp_desempenho.py
Para testar o script sem PyTorch (NÃO usar os números no relatório):
    python experimentos/papel1_arquiteto/exp_desempenho.py --simular-profundo
"""

import argparse
import gc
import json
import platform
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))  # permite "from backend import ..." rodando de qualquer pasta

if "--simular-profundo" in sys.argv:  # o extrator falso precisa entrar ANTES de backend.indice ser importado
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from profundo_simulado import instalar
    instalar()
    print("!! MODO SIMULADO: números da abordagem 'profunda' NÃO são do DINOv2 !!")

from backend import indice, pipeline  # noqa: E402

SAIDA_PADRAO = Path(__file__).resolve().parent


# ------------------------------------------------------------------ utilidades
class MedidorRAM:
    """Amostra a memória (RSS) do processo a cada 20 ms em uma thread e guarda o pico."""

    def __init__(self):
        self.proc = psutil.Process()
        self.pico = 0
        self._parar = threading.Event()

    def __enter__(self):
        self.base = self.proc.memory_info().rss
        self.pico = self.base
        self._thread = threading.Thread(target=self._amostrar, daemon=True)
        self._thread.start()
        return self

    def _amostrar(self):
        while not self._parar.is_set():
            self.pico = max(self.pico, self.proc.memory_info().rss)
            time.sleep(0.02)

    def __exit__(self, *args):
        self.pico = max(self.pico, self.proc.memory_info().rss)
        self._parar.set()
        self._thread.join()

    @property
    def pico_mb(self):  # crescimento de memória causado pela operação (pico - base)
        return (self.pico - self.base) / 1024 / 1024


def descrever_ambiente() -> dict:
    cpu = platform.processor()
    try:
        if sys.platform == "win32":
            import winreg
            chave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(chave, "ProcessorNameString")[0].strip()
        elif Path("/proc/cpuinfo").exists():
            for linha in Path("/proc/cpuinfo").read_text().splitlines():
                if linha.startswith("model name"):
                    cpu = linha.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    info = {
        "data": time.strftime("%Y-%m-%d %H:%M:%S"),
        "so": platform.platform(),
        "cpu": cpu,
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "python": platform.python_version(),
    }
    for nome in ("numpy", "cv2", "faiss", "torch", "fastapi"):
        try:
            modulo = __import__(nome)
            info[nome] = getattr(modulo, "__version__", "?")
        except Exception:
            info[nome] = "não instalado"
    try:
        import torch
        info["gpu_cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    return info


def escolher_consultas(qtd: int) -> list[Path]:
    """qtd imagens de dados/consultas_teste, balanceadas por classe e reprodutíveis (seed 42)."""
    rng = random.Random(pipeline.SEED)
    classes = sorted(p for p in pipeline.PASTA_TESTE.iterdir() if p.is_dir())
    por_classe = []
    for c in classes:
        imgs = sorted(p for p in c.iterdir() if p.suffix.lower() in pipeline.EXTENSOES)
        rng.shuffle(imgs)
        por_classe.append(imgs)
    escolhidas, rodada = [], 0
    while len(escolhidas) < qtd:
        for imgs in por_classe:
            if len(escolhidas) < qtd:
                escolhidas.append(imgs[rodada])
        rodada += 1
    return escolhidas


def limpar_pasta(pasta: Path) -> None:
    for item in pasta.iterdir():
        shutil.rmtree(item) if item.is_dir() else item.unlink()


def tamanho_pasta(pasta: Path) -> int:
    return sum(f.stat().st_size for f in pasta.rglob("*") if f.is_file())


# ------------------------------------------------------------------ programa principal
def main():
    ap = argparse.ArgumentParser(description="Experimento de desempenho e escalabilidade (Papel 1).")
    ap.add_argument("--tamanhos", type=int, nargs="+", default=[100, 250, 500, 1000])
    ap.add_argument("--abordagens", nargs="+", default=["tradicional", "profunda"])
    ap.add_argument("--rep-indexacao", type=int, default=3)
    ap.add_argument("--rep-consulta", type=int, default=5)
    ap.add_argument("--consultas", type=int, default=24)
    ap.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    ap.add_argument("--sem-http", action="store_true", help="pula a medição ponta a ponta via HTTP")
    ap.add_argument("--simular-profundo", action="store_true",
                    help="usa extrator falso no lugar do DINOv2 (só para testar o script)")
    args = ap.parse_args()

    abordagens = list(args.abordagens)

    args.saida.mkdir(parents=True, exist_ok=True)
    pasta_tmp = Path(tempfile.mkdtemp(prefix="exp_papel1_"))
    pipeline.PASTA_INDICES = pasta_tmp  # não mexe nos índices reais da pasta indices/

    ambiente = descrever_ambiente()
    ambiente["simulado"] = bool(args.simular_profundo)
    print(json.dumps(ambiente, indent=2, ensure_ascii=False))

    # -- carga e aquecimento do modelo (medidos à parte e fora das tabelas por N)
    consultas = escolher_consultas(args.consultas)
    bytes_consultas = [c.read_bytes() for c in consultas]
    imagens_consulta = [pipeline.decodificar_imagem(b) for b in bytes_consultas]
    if "profunda" in abordagens:
        from backend import profundo
        t0 = time.perf_counter()
        profundo.extrair_vetor_profundo(imagens_consulta[0])
        ambiente["carga_dinov2_s"] = round(time.perf_counter() - t0, 2)
        print(f"Carga + 1ª inferência do DINOv2: {ambiente['carga_dinov2_s']} s")
    (args.saida / "ambiente.json").write_text(json.dumps(ambiente, indent=2, ensure_ascii=False), encoding="utf-8")

    # -- servidor HTTP real (loopback) para medir o ponta a ponta
    servidor = None
    if not args.sem_http:
        import httpx
        import uvicorn
        from backend.app import app
        servidor = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="warning"))
        threading.Thread(target=servidor.run, daemon=True).start()
        while not servidor.started:
            time.sleep(0.1)
        cliente = httpx.Client(base_url="http://127.0.0.1:8765", timeout=120)

    linhas_indexacao, linhas_consulta, linhas_http = [], [], []

    for abordagem in abordagens:
        for n in args.tamanhos:
            print(f"\n=== {abordagem} | N = {n} ===")
            caminhos = pipeline.listar_colecao(n=n)

            # ---------- INDEXAÇÃO (repetida)
            for rep in range(1, args.rep_indexacao + 1):
                limpar_pasta(pasta_tmp)  # cada repetição parte de uma pasta vazia (mede só esta abordagem)
                gc.collect()
                with MedidorRAM() as ram:
                    r = pipeline.indexar_amostra(abordagem, caminhos)
                disco_total = tamanho_pasta(pasta_tmp)  # índices + metadados + vetores + scaler
                r.update(repeticao=rep, ram_pico_mb=ram.pico_mb, disco_total_bytes=disco_total)
                linhas_indexacao.append(r)
                print(f"  indexação #{rep}: {r['tempo_total_s']:.2f} s | RAM +{ram.pico_mb:.0f} MB | "
                      f"índice {r['disco_bytes'] / 1024:.0f} KB")

            # ---------- CONSULTA (índice da última repetição; K=5, L2, Flat)
            for passada in range(args.rep_consulta + 1):  # passada 0 = aquecimento (descartada)
                for i, (dados, caminho) in enumerate(zip(bytes_consultas, consultas)):
                    t0 = time.perf_counter()
                    imagem = pipeline.decodificar_imagem(dados)
                    t_dec = (time.perf_counter() - t0) * 1000
                    _, tempos = indice.consultar_por_imagem(
                        imagem, abordagem=abordagem, k=5, metrica="l2", pasta_indices=pasta_tmp)
                    r = {"tempos_ms": {"extracao": tempos["tempo_extracao_ms"], "busca": tempos["tempo_busca_ms"]}}
                    if passada > 0:
                        linhas_consulta.append({
                            "abordagem": abordagem, "n": n, "passada": passada, "consulta": caminho.name,
                            "decodificacao_ms": t_dec, "extracao_ms": r["tempos_ms"]["extracao"],
                            "busca_ms": r["tempos_ms"]["busca"],
                            "total_ms": t_dec + r["tempos_ms"]["extracao"] + r["tempos_ms"]["busca"],
                        })
            sub = [l for l in linhas_consulta if l["abordagem"] == abordagem and l["n"] == n]
            print(f"  consulta: média {np.mean([l['total_ms'] for l in sub]):.1f} ms "
                  f"(busca FAISS {np.mean([l['busca_ms'] for l in sub]):.2f} ms)")

            # ---------- PONTA A PONTA via HTTP real (loopback): upload + resposta JSON; na tradicional a resposta inclui máscara e contorno em PNG
            if servidor is not None:
                for passada in range(args.rep_consulta + 1):
                    for dados, caminho in zip(bytes_consultas, consultas):
                        t0 = time.perf_counter()
                        resp = cliente.post("/consulta", files={"arquivo": (caminho.name, dados, "image/jpeg")},
                                            data={"abordagem": abordagem, "k": 5, "metrica": "l2"})
                        t_http = (time.perf_counter() - t0) * 1000
                        resp.raise_for_status()
                        if passada > 0:
                            js = resp.json()
                            linhas_http.append({
                                "abordagem": abordagem, "n": n, "passada": passada, "consulta": caminho.name,
                                "http_total_ms": t_http,
                                "servidor_ms": js["tempos_ms"]["total_servidor"],
                                "bytes_resposta": len(resp.content),
                            })
                sub = [l for l in linhas_http if l["abordagem"] == abordagem and l["n"] == n]
                print(f"  HTTP ponta a ponta: média {np.mean([l['http_total_ms'] for l in sub]):.1f} ms")

    # ------------------------------------------------------------------ salvar CSVs
    df_idx = pd.DataFrame(linhas_indexacao)
    df_con = pd.DataFrame(linhas_consulta)
    df_idx.to_csv(args.saida / "resultados_indexacao.csv", index=False)
    df_con.to_csv(args.saida / "resultados_consulta.csv", index=False)
    if linhas_http:
        pd.DataFrame(linhas_http).to_csv(args.saida / "resultados_http.csv", index=False)

    # resumos (média, mediana, desvio padrão)
    grupo = df_idx.groupby(["abordagem", "n"])
    resumo_idx = grupo.agg(
        tempo_total_media_s=("tempo_total_s", "mean"), tempo_total_desvio_s=("tempo_total_s", "std"),
        leitura_s=("tempo_leitura_s", "mean"), extracao_s=("tempo_extracao_s", "mean"),
        indice_s=("tempo_indice_s", "mean"), salvar_s=("tempo_salvar_s", "mean"),
        ram_pico_mb=("ram_pico_mb", "max"), ram_media_mb=("ram_pico_mb", "mean"), indice_kb=("disco_bytes", lambda x: x.mean() / 1024),
        disco_total_kb=("disco_total_bytes", lambda x: x.mean() / 1024),
    ).reset_index()
    resumo_idx["ms_por_imagem"] = resumo_idx["tempo_total_media_s"] * 1000 / resumo_idx["n"]
    resumo_idx["pct_extracao"] = 100 * resumo_idx["extracao_s"] / resumo_idx["tempo_total_media_s"]
    resumo_idx.to_csv(args.saida / "resumo_indexacao.csv", index=False)

    def p95(x):
        return np.percentile(x, 95)

    resumo_con = df_con.groupby(["abordagem", "n"]).agg(
        decodificacao_ms=("decodificacao_ms", "mean"), extracao_ms=("extracao_ms", "mean"),
        busca_ms=("busca_ms", "mean"), total_media_ms=("total_ms", "mean"),
        total_mediana_ms=("total_ms", "median"), total_desvio_ms=("total_ms", "std"),
        total_p95_ms=("total_ms", p95), medicoes=("total_ms", "count"),
    ).reset_index()
    resumo_con.to_csv(args.saida / "resumo_consulta.csv", index=False)

    if linhas_http:
        resumo_http = pd.DataFrame(linhas_http).groupby(["abordagem", "n"]).agg(
            http_media_ms=("http_total_ms", "mean"), http_mediana_ms=("http_total_ms", "median"),
            http_desvio_ms=("http_total_ms", "std"), servidor_media_ms=("servidor_ms", "mean"),
            bytes_resposta=("bytes_resposta", "mean"),
        ).reset_index()
        resumo_http["sobrecusto_http_ms"] = resumo_http["http_media_ms"] - resumo_http["servidor_media_ms"]
        resumo_http.to_csv(args.saida / "resumo_http.csv", index=False)

    # linearidade: tempo de indexação ~ a*N + b  (R² perto de 1 = escala linear)
    linhas_reg = []
    for ab, g in resumo_idx.groupby("abordagem"):
        if len(g) >= 3:
            a, b = np.polyfit(g["n"], g["tempo_total_media_s"], 1)
            pred = a * g["n"] + b
            ss_res = float(((g["tempo_total_media_s"] - pred) ** 2).sum())
            ss_tot = float(((g["tempo_total_media_s"] - g["tempo_total_media_s"].mean()) ** 2).sum())
            linhas_reg.append({"abordagem": ab, "ms_por_imagem_inclinacao": a * 1000, "intercepto_s": b,
                               "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 1.0})
    pd.DataFrame(linhas_reg).to_csv(args.saida / "regressao_linear_indexacao.csv", index=False)

    shutil.rmtree(pasta_tmp, ignore_errors=True)
    print("\nPronto! CSVs salvos em", args.saida)
    if args.simular_profundo:
        print("!! Lembre: este resultado usou o extrator SIMULADO. Rode de novo sem --simular-profundo.")
    if servidor is not None:
        servidor.should_exit = True


if __name__ == "__main__":
    main()
