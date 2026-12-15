# Sistema de Recuperação de Imagens por Similaridade Visual

Projeto da Unidade III — **Processamento Digital de Imagens** — Análise e Desenvolvimento de Sistemas (EAJ/UFRN).

## Equipe e Papéis
- **Ayron Matos** — Arquiteto de Software *(arquitetura cliente-servidor, integração, interface, desempenho e escalabilidade)*
- **Luis Façanha** — Engenheiro de Processamento Digital de Imagens *(segmentação, representação, descritores tradicionais, DINOv2 e robustez)*
- **Allefe Filipe** — Engenheiro de Recuperação de Informação *(indexação FAISS, métricas de similaridade e qualidade da recuperação)*

---

## Visão Geral
Sistema cliente-servidor para busca de imagens por similaridade visual comparando duas abordagens:
- **Abordagem Tradicional:** pré-processamento, segmentação, representação por contorno/máscara e descrição numérica (forma, textura e cor) com padronização *z-score*.
- **Abordagem Profunda:** extração automática de *embeddings* com o modelo **DINOv2** pré-treinado (`dinov2_vits14`).
- **Indexação Vetorial:** **FAISS** (`IndexFlatL2` e `IndexFlatIP` com normalização L2) em ambas as abordagens.
- **Cliente-Servidor:** backend em **FastAPI** e frontend em **HTML/CSS/JS** puro.

---

## Estrutura de Pastas
```text
analisador-de-imagens/
├── backend/                  # API FastAPI, extratores e indexação FAISS
├── frontend/                 # Interface web estática
├── scripts/
│   └── preparar_base.py      # Seleção balanceada da Fruits-360
├── dados/
│   ├── brutos/               # Arquivos baixados do Kaggle/GitHub (ignorado no Git)
│   ├── colecao/              # Coleção indexada (12 classes × 85 = 1.020 imagens)
│   ├── consultas_teste/      # Consultas da pasta Test oficial (12 × 20 = 240 imagens)
│   └── consultas_externas/   # Fotos reais de celular para testes externos (RF08)
├── indices/                  # Índices FAISS e estatísticas salvas (gerado)
├── experimentos/             # Scripts, CSVs e gráficos dos 3 papéis
├── docs/                     # Relatórios ABNT, diagramas UML e slides
├── requirements.txt
└── README.md
```

---

## Instalação (Windows / PowerShell)

1. Crie e ative o ambiente virtual:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Instale primeiro o **PyTorch na versão CPU** (evita baixar pacotes CUDA pesados):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

3. Instale as demais dependências:
```powershell
pip install -r requirements.txt
```

---

## Preparação da Base de Imagens (Fruits-360)

> **Nota:** A base de imagens inicial (`dados/colecao/` com 1.020 imagens, `dados/consultas_teste/` com 240 imagens e `dados/consultas_externas/` com 9 fotos reais) **já está incluída neste pacote** pronta para uso. Os passos abaixo só são necessários caso deseje recriá-la do zero.

1. Baixe a base **Fruits-360** (versão `100x100`) e extraia o conteúdo dentro de `dados/brutos/` (mantendo as subpastas `Training` e `Test`).
2. *(Opcional)* Confira os nomes exatos das classes disponíveis:
```powershell
python scripts/preparar_base.py --listar
```
3. Gere o recorte balanceado em `dados/colecao/` e `dados/consultas_teste/`:
```powershell
python scripts/preparar_base.py
```
*(Use `--limpar` caso precise refazer a cópia do zero.)*

---

## Execução do Sistema Cliente-Servidor

Com o ambiente virtual ativo, na **raiz do projeto**:

```powershell
uvicorn backend.app:app --port 8000
```

Abra **http://localhost:8000** no navegador. Passo a passo de uso:

1. **Coleção → "Indexar coleção".** Cria os índices FAISS das duas abordagens a partir de `dados/colecao/`
   (`indice.indexar_colecao`). Na CPU, a abordagem profunda leva cerca de 1 a 2 minutos para 1.020 imagens;
   na primeira vez o PyTorch baixa os pesos do DINOv2 (~85 MB). Os índices ficam salvos em `indices/` e
   continuam valendo quando o servidor reinicia (não precisa indexar de novo).
2. **Consulta.** Envie uma imagem (qualquer foto, inclusive externa à coleção) ou clique em uma das imagens de
   teste; escolha a abordagem (profunda ou tradicional), o número de resultados K, e a distância (L2 ou cosseno).
   Clique em **Buscar**.
3. **Resultados.** As imagens aparecem da mais parecida para a menos parecida, com classe, nome do arquivo e
   distância. Na abordagem tradicional a tela também mostra a máscara da segmentação, o contorno e os 19
   descritores numéricos. Os tempos de cada etapa (decodificação, extração, busca FAISS) são exibidos.

### API (para quem quiser testar sem a interface)

| Rota | Função |
|---|---|
| `GET /status` | Quantas imagens estão indexadas em cada abordagem |
| `POST /indexar` | Indexa toda a coleção nas duas abordagens |
| `POST /consulta` | Campos: `arquivo` (imagem), `abordagem` (`tradicional`/`profunda`), `k`, `metrica` (`l2`/`cosseno`) |
| `GET /exemplos` | Lista de imagens de teste |

Documentação interativa gerada pelo FastAPI: **http://localhost:8000/docs**.

### Arquitetura em uma linha

`frontend/index.html` → HTTP/JSON → `backend/app.py` → `backend/indice.py` (FAISS + chamada aos extratores
`tradicional.py` e `profundo.py`). `backend/pipeline.py` guarda as funções de apoio (leitura de imagens, amostras
e medição por etapa usadas no experimento do Arquiteto). Diagramas UML em `docs/uml/`.

## Execução dos Experimentos

Sempre na raiz do projeto, com o ambiente virtual ativo.

**Papel 1 — Arquiteto (desempenho e escalabilidade e verificação dos requisitos):**
```powershell
python experimentos/papel1_arquiteto/exp_desempenho.py        # ~10-15 min; gera CSVs
python experimentos/papel1_arquiteto/gerar_graficos.py        # gráficos .png a partir dos CSVs
python experimentos/papel1_arquiteto/verificar_requisitos.py  # testa RF01-RF09 e RN01-RN08 por HTTP
```
Feche programas pesados durante a medição. As opções `--tamanhos`, `--rep-indexacao` e `--rep-consulta`
reduzem o tempo para testes rápidos; `--simular-profundo` testa o script sem PyTorch (não usar os números).

**Papel 2 — PDI:** `python experimentos/papel2_pdi/exp_a_segmentacao.py` e `exp_b_transformacoes.py`.

**Papel 3 — RI:** scripts em `experimentos/papel3_ri/`.

## Referência da Base de Imagens
- **Fruits-360:** Horea Mureșan, Mihai Oltean, *Fruit recognition from images using deep learning*, Acta Univ. Sapientiae, Informatica Vol. 10, Issue 1, pp. 26–42, 2018. Disponível em: https://www.kaggle.com/datasets/moltean/fruits e https://github.com/fruits-360.
