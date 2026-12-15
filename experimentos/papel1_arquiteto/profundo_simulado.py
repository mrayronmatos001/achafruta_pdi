"""
EXTRATOR PROFUNDO SIMULADO — usado só para TESTAR o encanamento do sistema
(app, pipeline, índice) em máquinas sem PyTorch/DINOv2.

NÃO usar para os resultados do relatório: o vetor aqui é um histograma de cor 8x8x6=384
dims, não um embedding do DINOv2. Os resultados oficiais devem ser gerados com o
backend/profundo.py real (python exp_desempenho.py, sem --simular-profundo).
"""
import sys
import types

import cv2
import numpy as np


def _vetor(img):
    small = cv2.resize(img, (64, 64))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 6], [0, 180, 0, 256, 0, 256]).flatten()
    return (h / (h.sum() + 1e-9)).astype(np.float32)


def instalar():
    m = types.ModuleType("backend.profundo")
    m.DIMENSAO_VETOR = 384
    m.NOME_MODELO = "dinov2_vits14"  # só para o teste de encanamento
    m.extrair_vetor_profundo = _vetor
    m.extrair_lote_profundo = lambda imgs, batch_size=32: np.vstack([_vetor(i) for i in imgs])
    sys.modules["backend.profundo"] = m
    import backend
    backend.profundo = m
