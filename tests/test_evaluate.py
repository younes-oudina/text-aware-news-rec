"""Tests de newsrec.evaluate. Lancer : uv run pytest tests/test_evaluate.py

Pas besoin des données MIND : 3 impressions écrites à la main et un faux modèle dont on
connaît les scores à l'avance.
"""

import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from newsrec.data.mind import to_long
from newsrec.evaluate import (GROUPS, EvalDataset, click_groups, collate, evaluate_model,
                              score_impressions, train_clicks)
from newsrec.metrics import METRICS, evaluate, evaluate_by_group

NEWS_INDEX = {"N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5}


def make_behaviors():
    """3 impressions ; U1 revient deux fois, avec le même historique."""
    return pd.DataFrame({
        "impression_id": [10, 20, 30],
        "user_id": ["U1", "U2", "U1"],
        "time": pd.to_datetime(["2019-11-14 09:00", "2019-11-14 10:00", "2019-11-14 11:00"]),
        "history": [["N1", "N2"], [], ["N1", "N2"]],
        "candidates": [["N3", "N4"], ["N1", "N3", "N5", "N2"], ["N5", "N4", "N3"]],
        "labels": [[1, 0], [0, 0, 1, 0], [0, 0, 1]],
    })


class FakeModel(nn.Module):
    """score = numéro de l'article + 0,1 × nombre de clics dans l'historique.

    Retient, à chaque appel, s'il était en mode entraînement et si le gradient était actif.
    """

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, history, history_mask, candidates):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return candidates.float() + 0.1 * history_mask.sum(1, keepdim=True)


# Scores attendus, dans l'ordre de to_long :
#   impression 10 (2 clics d'historique) : N3, N4         -> 3,2  4,2
#   impression 20 (historique vide)      : N1, N3, N5, N2 -> 1    3    5    2
#   impression 30 (2 clics d'historique) : N5, N4, N3     -> 5,2  4,2  3,2
EXPECTED_SCORES = [3.2, 4.2, 1.0, 3.0, 5.0, 2.0, 5.2, 4.2, 3.2]


# --- EvalDataset --------------------------------------------------------------------------

def test_eval_dataset_un_exemple_par_impression():
    assert len(EvalDataset(make_behaviors(), NEWS_INDEX)) == 3


def test_eval_dataset_garde_tous_les_candidats():
    item = EvalDataset(make_behaviors(), NEWS_INDEX)[1]
    assert item["candidates"].tolist() == [1, 3, 5, 2]
    assert item["labels"].tolist() == [0, 0, 1, 0]
    assert item["candidates"].dtype == torch.long


def test_eval_dataset_historique_complete_par_des_zeros():
    dataset = EvalDataset(make_behaviors(), NEWS_INDEX)   # plus long historique : 2 clics
    assert dataset[0]["history"].tolist() == [1, 2]
    assert dataset[0]["history_mask"].tolist() == [True, True]
    assert dataset[1]["history"].tolist() == [0, 0]       # historique vide
    assert dataset[1]["history_mask"].tolist() == [False, False]


def test_eval_dataset_history_length():
    item = EvalDataset(make_behaviors(), NEWS_INDEX, history_length=4)[0]
    assert item["history"].tolist() == [1, 2, 0, 0]
    assert item["history_mask"].tolist() == [True, True, False, False]


# --- collate ------------------------------------------------------------------------------

def test_collate_complete_les_candidats():
    dataset = EvalDataset(make_behaviors(), NEWS_INDEX)
    batch = collate([dataset[0], dataset[1]])             # 2 et 4 candidats
    assert set(batch) == {"history", "history_mask", "candidates", "candidates_mask", "labels"}
    assert batch["candidates"].tolist() == [[3, 4, 0, 0], [1, 3, 5, 2]]
    assert batch["candidates_mask"].tolist() == [[True, True, False, False], [True] * 4]
    assert batch["labels"].tolist() == [[1, 0, 0, 0], [0, 0, 1, 0]]
    assert batch["history"].tolist() == [[1, 2], [0, 0]]
    assert batch["history_mask"].tolist() == [[True, True], [False, False]]


def test_collate_avec_le_dataloader():
    loader = DataLoader(EvalDataset(make_behaviors(), NEWS_INDEX), batch_size=2,
                        collate_fn=collate)
    shapes = [tuple(batch["candidates"].shape) for batch in loader]
    assert shapes == [(2, 4), (1, 3)]                     # chaque batch a sa propre taille C


# --- score_impressions --------------------------------------------------------------------

@pytest.mark.parametrize("batch_size", [1, 2, 64])
def test_score_impressions_aligne_les_scores(batch_size):
    long = score_impressions(FakeModel(), make_behaviors(), NEWS_INDEX, batch_size=batch_size)
    assert long["score"].tolist() == pytest.approx(EXPECTED_SCORES)


def test_score_impressions_format_long():
    behaviors = make_behaviors()
    long = score_impressions(FakeModel(), behaviors, NEWS_INDEX)
    pd.testing.assert_frame_equal(long.drop(columns="score"), to_long(behaviors))


def test_score_impressions_mode_eval_sans_gradient():
    model = FakeModel()                                   # un nn.Module démarre en mode train
    score_impressions(model, make_behaviors(), NEWS_INDEX)
    assert len(model.calls) > 0
    assert all(call == (False, False) for call in model.calls)   # (training, gradient)
    assert model.training                                 # remis en mode train ensuite


def test_score_impressions_laisse_un_modele_deja_en_eval():
    model = FakeModel().eval()
    score_impressions(model, make_behaviors(), NEWS_INDEX)
    assert not model.training


# --- train_clicks -------------------------------------------------------------------------

def test_train_clicks_impressions_et_historiques():
    clicks = train_clicks(make_behaviors())
    # impressions : N3 cliqué en 10 et en 30, N5 en 20
    # historiques : U1 -> N1, N2, compté une seule fois (même historique en 10 et en 30) ; U2 vide
    # N4 n'est jamais cliqué : absent
    assert clicks.to_dict() == {"N1": 1, "N2": 1, "N3": 2, "N5": 1}


def test_train_clicks_entiers():
    assert pd.api.types.is_integer_dtype(train_clicks(make_behaviors()))


# --- click_groups -------------------------------------------------------------------------

def test_click_groups_bornes():
    clicks = pd.Series({"A": 1, "B": 5, "C": 6, "D": 20, "E": 21, "F": 100, "G": 101})
    news_ids = pd.Series(["Z", "A", "B", "C", "D", "E", "F", "G"], index=range(10, 18))
    groups = click_groups(news_ids, clicks)
    # "Z" n'est pas dans clicks : 0 clic
    assert groups.tolist() == ["0", "1–5", "1–5", "6–20", "6–20", "21–100", "21–100", "> 100"]
    assert groups.index.equals(news_ids.index)


def test_click_groups_dans_l_ordre_des_groupes():
    groups = click_groups(pd.Series(["A"]), pd.Series({"A": 3}))
    assert groups.cat.categories.tolist() == GROUPS


# --- evaluate_model -----------------------------------------------------------------------

def test_evaluate_model_sans_groupes():
    result = evaluate_model(FakeModel(), make_behaviors(), NEWS_INDEX)
    assert list(result.index) == ["tous"]
    assert list(result.columns) == METRICS + ["impressions"]
    # AUC   : 0 (10 : N3 sous N4), 1 (20 : N5 en tête), 0 (30 : N3 en dernier)
    # MRR   : 1/2, 1, 1/3
    assert result.loc["tous", "AUC"] == pytest.approx(1 / 3)
    assert result.loc["tous", "MRR"] == pytest.approx((1 / 2 + 1 + 1 / 3) / 3)
    assert result.loc["tous", "impressions"] == 3


def test_evaluate_model_meme_resultat_que_metrics():
    behaviors = make_behaviors()
    long = score_impressions(FakeModel(), behaviors, NEWS_INDEX)
    result = evaluate_model(FakeModel(), behaviors, NEWS_INDEX, seed=1)
    assert result.loc["tous"].tolist() == pytest.approx(evaluate(long, seed=1).tolist())


def test_evaluate_model_par_groupe():
    behaviors = make_behaviors()
    result = evaluate_model(FakeModel(), behaviors, NEWS_INDEX, clicks=train_clicks(behaviors))
    # N4 : 0 clic -> "0" ; N1, N2, N3, N5 : 1 ou 2 clics -> "1–5" ; les autres groupes sont vides
    assert list(result.index) == ["tous", "0", "1–5"]
    assert list(result.columns) == METRICS + ["impressions"]
    # "0" : seulement N4, jamais cliqué -> aucune impression comptée
    assert result.loc["0", "impressions"] == 0
    # "1–5" : 10 ignorée (seul N3 reste) ; 20 -> AUC 1 ; 30 -> N5 (5,2) devant N3 (3,2), AUC 0
    assert result.loc["1–5", "AUC"] == pytest.approx(0.5)
    assert result.loc["1–5", "impressions"] == 2


def test_evaluate_model_meme_resultat_que_evaluate_by_group():
    behaviors = make_behaviors()
    clicks = train_clicks(behaviors)
    long = score_impressions(FakeModel(), behaviors, NEWS_INDEX)
    long["groupe"] = click_groups(long["news_id"], clicks)
    expected = evaluate_by_group(long, "groupe")
    result = evaluate_model(FakeModel(), behaviors, NEWS_INDEX, clicks=clicks)
    assert result.loc["1–5"].tolist() == pytest.approx(expected.loc["1–5"].tolist())


def test_evaluate_model_barre_de_progression(capsys):
    evaluate_model(FakeModel(), make_behaviors(), NEWS_INDEX, desc="valid")
    bar = capsys.readouterr().err                  # tqdm écrit sur la sortie d'erreur
    assert "valid" in bar and "3/3" in bar and "AUC=0.3333" in bar


def test_evaluate_model_sans_barre(capsys):
    evaluate_model(FakeModel(), make_behaviors(), NEWS_INDEX, desc=None)
    assert capsys.readouterr().err == ""


# --- device (CPU ou GPU) ------------------------------------------------------------------

class DeviceSpy(FakeModel):
    """Le FakeModel, qui note en plus le device de ses entrées."""

    def __init__(self):
        super().__init__()
        self.devices = set()

    def forward(self, history, history_mask, candidates):
        self.devices |= {history.device.type, history_mask.device.type, candidates.device.type}
        return torch.tensor(EXPECTED_SCORES[:1]).expand(candidates.shape)   # scores sur le CPU


def test_score_impressions_envoie_le_batch_sur_le_device_du_modele(monkeypatch):
    # "meta" joue le rôle du GPU : le modèle est censé y être, le batch doit y aller aussi
    monkeypatch.setattr("newsrec.evaluate.model_device", lambda model: torch.device("meta"))
    model = DeviceSpy()
    long = score_impressions(model, make_behaviors(), NEWS_INDEX)
    assert model.devices == {"meta"}
    assert len(long) == len(EXPECTED_SCORES)                  # les scores reviennent sur le CPU
