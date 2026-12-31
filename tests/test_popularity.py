"""Tests de newsrec.data.popularity, et du passage de ses colonnes jusqu'au modèle.
Lancer : uv run pytest tests/test_popularity.py

Pas besoin des données MIND : 4 impressions écrites à la main, avec des compteurs qu'on peut refaire à la main.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from newsrec.data.mind import MindData
from newsrec.data.popularity import add_popularity
from newsrec.data.sampling import TrainDataset
from newsrec.evaluate import EvalDataset, collate, model_scores, score_impressions

NEWS_INDEX = {"N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5}
HALF_LIFE_1H = 1 / math.log(2)      # avec cette mémoire, un compteur est divisé par 2 chaque heure


def impressions(*rows):
    """Une impression par ligne : (heure, candidats, étiquettes), le 14 novembre."""
    return pd.DataFrame({
        "impression_id": range(1, len(rows) + 1),
        "user_id": "U1",
        "time": pd.to_datetime([f"2019-11-14 {hour}" for hour, _, _ in rows]),
        "history": [["N5"]] * len(rows),
        "candidates": [candidates for _, candidates, _ in rows],
        "labels": [labels for _, _, labels in rows],
    })


def make_data(valid=True):
    """Train à 8 h et 9 h, valid à 10 h, test à 11 h."""
    return MindData(
        news=None,
        train=impressions(("08:00", ["N1", "N2"], [1, 0]), ("09:00", ["N1", "N2"], [0, 1])),
        valid=impressions(("10:00", ["N1", "N3"], [1, 0])) if valid else None,
        test=impressions(("11:00", ["N1", "N2", "N3"], [0, 0, 1])))


def values(df, column):
    """La colonne en listes, une par impression."""
    return [list(row) for row in df[column]]


# --- add_popularity -----------------------------------------------------------------------

def test_add_popularity_valeurs_calculees_a_la_main():
    data = add_popularity(make_data(), NEWS_INDEX, memory_hours=HALF_LIFE_1H, delay_hours=0.5, smoothing=1)

    # taux moyen du train : 2 clics pour 4 affichages = 0,5 ; taux lissé = (clics + 0,5) / (affichages + 1)
    # 8 h : rien n'est connu -> le taux moyen, donc log(1) = 0
    assert values(data.train, "popularity")[0] == pytest.approx([0, 0])
    # 9 h : l'impression de 8 h compte pour 1/2 (1 heure)
    #   N1 : (0,5 + 0,5) / (0,5 + 1) = 2/3 ; N2 : (0 + 0,5) / (0,5 + 1) = 1/3
    assert values(data.train, "popularity")[1] == pytest.approx([math.log(4 / 3), math.log(2 / 3)])
    # 10 h : 8 h compte pour 1/4 et 9 h pour 1/2
    #   N1 : (0,25 + 0,5) / (0,75 + 1) = 3/7 ; N3 : jamais affiché -> 0
    assert values(data.valid, "popularity")[0] == pytest.approx([math.log(6 / 7), 0])
    # 11 h : 1/8, 1/4 et 1/2 (l'impression de valid est connue)
    #   N1 : (5/8 + 1/2) / (7/8 + 1) = 0,6 ; N2 : (1/4 + 1/2) / (3/8 + 1) = 6/11 ; N3 : (0 + 1/2) / (1/2 + 1) = 1/3
    assert values(data.test, "popularity")[0] == pytest.approx([math.log(1.2), math.log(12 / 11), math.log(2 / 3)])


def test_add_popularity_times_shown_compte_les_affichages_deja_connus():
    data = add_popularity(make_data(), NEWS_INDEX)
    assert values(data.train, "times_shown") == [[0, 0], [1, 1]]      # 9 h : N1 et N2 affichés à 8 h
    assert values(data.valid, "times_shown") == [[2, 0]]              # sans oubli : 8 h et 9 h ; N3 est tout nouveau
    assert values(data.test, "times_shown") == [[3, 2, 1]]            # l'affichage de 11 h ne se compte pas lui-même


def test_add_popularity_un_clic_est_connu_apres_le_delai():
    train = impressions(("08:00", ["N1", "N2"], [1, 0]),
                        ("08:29", ["N1", "N2"], [0, 1]),              # 29 minutes après : pas encore connu
                        ("08:30", ["N1", "N2"], [0, 1]),              # 30 minutes pile : pas encore
                        ("08:31", ["N1", "N2"], [0, 1]))              # 31 minutes : le clic de 8 h est connu
    test = impressions(("12:00", ["N1", "N2"], [1, 0]))
    data = add_popularity(MindData(None, train, None, test), NEWS_INDEX, delay_hours=0.5)
    assert values(data.train, "times_shown") == [[0, 0], [0, 0], [0, 0], [1, 1]]
    popularity = values(data.train, "popularity")
    assert popularity[:3] == [[0, 0]] * 3
    assert popularity[3][0] > 0 > popularity[3][1]                    # N1 a été cliqué, N2 non


def test_add_popularity_sans_delai_une_impression_ne_voit_pas_ses_propres_clics():
    train = impressions(("08:00", ["N1", "N2"], [1, 0]), ("08:00", ["N1", "N2"], [1, 0]))   # à la même seconde
    test = impressions(("08:01", ["N1", "N2"], [1, 0]))
    data = add_popularity(MindData(None, train, None, test), NEWS_INDEX, delay_hours=0)
    assert values(data.train, "times_shown") == values(data.train, "popularity") == [[0, 0], [0, 0]]
    assert values(data.test, "times_shown") == [[2, 2]]


def random_data(seed=0, n=60):
    """n impressions par ensemble, à des heures et avec des clics au hasard, pas dans l'ordre du temps (comme MIND)."""
    rng = np.random.default_rng(seed)
    frames = []
    for day_start in [0, 8, 16]:                                      # train, valid, test : l'un après l'autre
        rows = []
        for _ in range(n):
            minute = int(rng.integers(0, 8 * 60))
            candidates = [str(c) for c in rng.permutation(list(NEWS_INDEX))[:rng.integers(2, 6)]]
            labels = [int(y) for y in rng.random(len(candidates)) < 0.4]
            rows.append((f"{day_start + minute // 60:02d}:{minute % 60:02d}", candidates, labels))
        frames.append(impressions(*rows))
    return MindData(None, *frames)


def test_add_popularity_comme_un_calcul_direct():
    # le calcul direct relit toutes les impressions à chaque fois : lent, mais écrit comme la définition
    data = add_popularity(random_data(), NEWS_INDEX, memory_hours=3, delay_hours=0.5, smoothing=20)
    everything = pd.concat([data.train, data.valid, data.test])
    mean_rate = np.mean([y for labels in data.train["labels"] for y in labels])

    for row in everything.itertuples():
        for news_id, popularity, times_shown in zip(row.candidates, row.popularity, row.times_shown):
            shown, clicked, total = 0, 0, 0
            for other in everything.itertuples():
                hours = (row.time - other.time).total_seconds() / 3600
                if hours > 0.5 and news_id in other.candidates:       # plus de 30 minutes avant
                    label = other.labels[other.candidates.index(news_id)]
                    shown += math.exp(-hours / 3)
                    clicked += math.exp(-hours / 3) * label
                    total += 1
            rate = (clicked + 20 * mean_rate) / (shown + 20)
            assert popularity == pytest.approx(math.log(rate / mean_rate), abs=1e-5)
            assert times_shown == total


def test_add_popularity_rien_ne_vient_du_futur():
    data = random_data()
    before = add_popularity(data, NEWS_INDEX)
    # on inverse toutes les étiquettes du test : le train et valid, plus tôt, ne doivent pas changer
    changed = data.test.assign(labels=[[1 - y for y in labels] for labels in data.test["labels"]])
    after = add_popularity(data._replace(test=changed), NEWS_INDEX)
    for name in ["train", "valid"]:
        for column in ["popularity", "times_shown"]:
            assert values(getattr(after, name), column) == values(getattr(before, name), column)
    assert values(after.test, "popularity") != values(before.test, "popularity")


def test_add_popularity_ne_modifie_pas_les_donnees_recues():
    data = make_data()
    result = add_popularity(data, NEWS_INDEX)
    assert "popularity" not in data.train and "times_shown" not in data.test
    pd.testing.assert_frame_equal(result.test.drop(columns=["popularity", "times_shown"]), data.test)


def test_add_popularity_sans_valid():
    data = add_popularity(make_data(valid=False), NEWS_INDEX)
    assert data.valid is None
    assert values(data.test, "times_shown") == [[2, 2, 0]]            # sans l'impression de valid


# --- des données au modèle : TrainDataset, EvalDataset, collate, model_scores ---------------

def with_columns(df):
    """Des colonnes faciles à suivre : popularity = 10 × le numéro de l'article, times_shown = 100 × son numéro."""
    numbers = [np.array([NEWS_INDEX[n] for n in ids], dtype=np.float32) for ids in df["candidates"]]
    return df.assign(popularity=[10 * x for x in numbers], times_shown=[100 * x for x in numbers])


def test_train_dataset_chaque_candidat_garde_ses_nombres():
    train = random_data(n=30).train
    plain = TrainDataset(train, NEWS_INDEX, n_negatives=3)
    dataset = TrainDataset(with_columns(train), NEWS_INDEX, n_negatives=3)
    assert len(dataset) == len(plain) > 10
    for i in range(len(dataset)):
        torch.manual_seed(i)
        item = dataset[i]
        torch.manual_seed(i)
        assert torch.equal(item["candidates"], plain[i]["candidates"])        # les mêmes tirages qu'avant
        assert item["popularity"].tolist() == (10 * item["candidates"]).tolist()
        assert item["times_shown"].tolist() == (100 * item["candidates"]).tolist()
        assert item["popularity"].dtype == item["times_shown"].dtype == torch.float32


def test_les_datasets_sans_les_colonnes_ne_changent_pas():
    data = make_data()
    assert set(TrainDataset(data.train, NEWS_INDEX, n_negatives=1)[0]) == {"history", "history_mask", "candidates"}
    assert set(EvalDataset(data.test, NEWS_INDEX)[0]) == {"history", "history_mask", "candidates", "labels"}


def test_collate_complete_les_nombres_par_des_zeros():
    df = with_columns(impressions(("08:00", ["N3", "N4"], [1, 0]), ("09:00", ["N1", "N3", "N5"], [0, 0, 1])))
    dataset = EvalDataset(df, NEWS_INDEX)
    batch = collate([dataset[0], dataset[1]])
    assert batch["popularity"].tolist() == [[30, 40, 0], [10, 30, 50]]
    assert batch["times_shown"].tolist() == [[300, 400, 0], [100, 300, 500]]


class SumModel(nn.Module):
    """score = popularity + times_shown : demande les deux colonnes."""

    inputs = ["popularity", "times_shown"]

    def forward(self, popularity, times_shown):
        return popularity + times_shown


class ThreeInputs(nn.Module):
    """Un modèle ordinaire : score = numéro de l'article."""

    def forward(self, history, history_mask, candidates):
        return candidates.float()


def test_model_scores_donne_au_modele_ses_entrees():
    df = with_columns(impressions(("08:00", ["N3", "N4"], [1, 0]), ("09:00", ["N1", "N3", "N5"], [0, 0, 1])))
    assert score_impressions(SumModel(), df, NEWS_INDEX)["score"].tolist() == [330, 440, 110, 330, 550]
    assert score_impressions(ThreeInputs(), df, NEWS_INDEX)["score"].tolist() == [3, 4, 1, 3, 5]   # sans les colonnes


def test_model_scores_colonnes_absentes_message_clair():
    batch = collate([EvalDataset(make_data().test, NEWS_INDEX)[0]])
    with pytest.raises(ValueError, match="add_popularity"):
        model_scores(SumModel(), batch)
