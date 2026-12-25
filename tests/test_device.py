"""Tests de newsrec.device. Lancer : uv run pytest tests/test_device.py

Pas besoin de GPU : torch.cuda.is_available est remplacé quand il le faut, et le device
"meta" de PyTorch joue le rôle d'un autre device que le CPU.
"""

import pytest
import torch
from torch import nn

from newsrec.device import get_device, model_device, to_device


# --- get_device ---------------------------------------------------------------------------

def test_get_device_cpu():
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_auto_sans_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device("auto") == torch.device("cpu")


def test_get_device_auto_avec_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto") == torch.device("cuda")


def test_get_device_cuda_demande_sans_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="pas de GPU"):
        get_device("cuda")


# --- model_device -------------------------------------------------------------------------

def test_model_device_suit_les_poids():
    assert model_device(nn.Linear(2, 1)) == torch.device("cpu")
    assert model_device(nn.Linear(2, 1).to("meta")).type == "meta"


def test_model_device_sans_poids_mais_avec_un_buffer():
    model = nn.Module()                                       # comme PopularityModel
    model.register_buffer("counts", torch.zeros(3, device="meta"))
    assert model_device(model).type == "meta"


def test_model_device_ni_poids_ni_buffer():
    assert model_device(nn.Module()) == torch.device("cpu")


# --- to_device ----------------------------------------------------------------------------

def test_to_device_deplace_chaque_tenseur():
    batch = {"history": torch.zeros(2, 3, dtype=torch.long),
             "history_mask": torch.ones(2, 3, dtype=torch.bool)}
    moved = to_device(batch, torch.device("meta"))

    assert list(moved) == ["history", "history_mask"]
    assert all(value.device.type == "meta" for value in moved.values())
    assert moved["history"].dtype == torch.long               # le type ne change pas
    assert batch["history"].device.type == "cpu"              # le batch d'origine ne bouge pas
