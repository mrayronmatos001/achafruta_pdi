"""
Módulo da Abordagem Profunda (DINOv2) — Papel 2 (Engenheiro de PDI: Luis).

Utiliza o modelo pré-treinado dinov2_vits14 (Vision Transformer Small, patch 14x14,
384 dimensões) via torch.hub, sem treinamento nem ajuste fino (conforme RN05).
"""

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

NOME_MODELO = "dinov2_vits14"
DIMENSAO_VETOR = 384

# Transformação padrão ImageNet usada pelo DINOv2 (múltiplo de 14: 224x224)
_TRANSFORMACAO = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

# Cache global para carregar o modelo apenas uma vez durante a execução
_MODELO_DINOV2 = None
_DISPOSITIVO = torch.device("cpu")


def carregar_modelo_dinov2():
    """
    Carrega e mantém em cache o modelo DINOv2 pré-treinado em modo de avaliação.
    Na primeira execução, o PyTorch baixa os pesos (~85 MB) no cache local do usuário.
    """
    global _MODELO_DINOV2
    if _MODELO_DINOV2 is None:
        modelo = torch.hub.load(
            "facebookresearch/dinov2",
            NOME_MODELO,
            trust_repo=True,
        )
        modelo.eval()
        modelo.to(_DISPOSITIVO)
        _MODELO_DINOV2 = modelo
    return _MODELO_DINOV2


def preprocessar_imagem(imagem_bgr: np.ndarray) -> torch.Tensor:
    """Converte imagem OpenCV (BGR) para tensor RGB normalizado (3, 224, 224)."""
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    imagem_pil = Image.fromarray(imagem_rgb)
    return _TRANSFORMACAO(imagem_pil)


def extrair_vetor_profundo(imagem_bgr: np.ndarray) -> np.ndarray:
    """
    Função principal do contrato entre módulos (Agentes.md).
    Recebe uma imagem BGR (OpenCV) e retorna o embedding 1D float32 (384 dims).
    """
    modelo = carregar_modelo_dinov2()
    tensor = preprocessar_imagem(imagem_bgr).unsqueeze(0).to(_DISPOSITIVO)
    with torch.no_grad():
        saida = modelo(tensor)
    vetor = saida.squeeze(0).cpu().numpy().astype(np.float32)
    return np.nan_to_num(vetor, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extrair_lote_profundo(
    lista_imagens_bgr: list[np.ndarray], batch_size: int = 32
) -> np.ndarray:
    """
    Extrai embeddings em lote para acelerar a indexação em CPU (mesma saída que
    chamar extrair_vetor_profundo imagem por imagem).

    Retorna matriz float32 de shape (N, 384).
    """
    if not lista_imagens_bgr:
        return np.empty((0, DIMENSAO_VETOR), dtype=np.float32)

    modelo = carregar_modelo_dinov2()
    blocos: list[np.ndarray] = []

    with torch.no_grad():
        for inicio in range(0, len(lista_imagens_bgr), batch_size):
            lote_imgs = lista_imagens_bgr[inicio : inicio + batch_size]
            lote_tensor = torch.stack(
                [preprocessar_imagem(img) for img in lote_imgs]
            ).to(_DISPOSITIVO)
            saida = modelo(lote_tensor).cpu().numpy().astype(np.float32)
            blocos.append(saida)

    matriz = np.vstack(blocos).astype(np.float32)
    return np.nan_to_num(matriz, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
