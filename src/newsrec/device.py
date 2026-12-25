"""Choix du device (CPU ou GPU) et déplacement des batchs.

    device = get_device("auto")        # le GPU s'il y en a un, sinon le CPU
    model = model.to(device)
    batch = to_device(batch, device)   # avant chaque appel du modèle

En ligne de commande : uv run train --device auto (défaut), --device cpu ou --device cuda.
"""

from __future__ import annotations

import torch
from torch import nn


def get_device(name: str = "auto") -> torch.device:
    """"auto" : le GPU (cuda) s'il y en a un, sinon le CPU ; sinon le device demandé ("cpu", "cuda:1"…)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("pas de GPU CUDA disponible : utiliser --device auto ou cpu "
                         "(avec un GPU, vérifier que torch n'est pas la version CPU, voir le README)")

    return torch.device(name)


def model_device(model: nn.Module) -> torch.device:
    """Le device des poids (ou des buffers) du modèle ; le CPU s'il n'a ni l'un ni l'autre."""
    tensors = list(model.parameters()) + list(model.buffers())
    if len(tensors) == 0:
        return torch.device("cpu")
    return tensors[0].device


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Le même batch, avec chaque tenseur sur `device`."""
    result = {}
    for key, value in batch.items():
        result[key] = value.to(device)
    return result
