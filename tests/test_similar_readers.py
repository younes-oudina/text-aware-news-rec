"""Tests de newsrec.data.similar_readers. Lancer : uv run pytest tests/test_similar_readers.py

Pas besoin des données MIND : des profils de 2 nombres, pour refaire les moyennes à la main, puis des impressions au
hasard comparées à un calcul direct. Le modèle de texte est remplacé par un faux modèle dont on connaît les vecteurs.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from newsrec.data.mind import MindData
from newsrec.data.similar_readers import add_similar_readers, count_similar_readers, reader_profiles

NEWS_INDEX = {"N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5}
MINUTE = 60


def count(*rows, delay=30 * MINUTE):
    """similar_readers de chaque impression ; une ligne : (jour, minute, profil, candidats, étiquettes)."""
    minutes = np.array([row[0] * 24 * 60 + row[1] for row in rows])
    result = count_similar_readers(profiles=np.array([row[2] for row in rows], dtype=np.float32),
                                   days=np.array([row[0] for row in rows]), seconds=minutes * MINUTE,
                                   candidates=[np.array(row[3]) for row in rows],
                                   labels=[np.array(row[4]) for row in rows], delay=delay)
    return [values.tolist() for values in result]


# --- count_similar_readers ----------------------------------------------------------------

def test_similar_readers_l_exemple_de_la_docstring():
    # l'utilisateur a le profil (1, 0) : sa ressemblance avec un lecteur est le premier nombre de celui-ci
    # 2 clics : r = (0,4 + 0,6) / 2 = 0,5 ; 3 lecteurs l'ont vu : v = (0,4 + 0,6 - 0,4) / 3 = 0,2
    result = count((0, 0, (0.4, 0.3), [1, 2], [1, 0]),
                   (0, 1, (0.6, -0.9), [1], [1]),
                   (0, 2, (-0.4, 0.5), [1], [0]),
                   (0, 60, (1.0, 0.0), [3, 1, 2], [0, 0, 1]))
    # article 3 : jamais montré -> 0 ; article 1 : 2 / 12 × (0,5 - 0,2) = 0,05 ; article 2 : vu, aucun clic -> 0
    assert result[3] == pytest.approx([0, 0.05, 0], abs=1e-6)
    assert result[:3] == [[0, 0], [0], [0]]                          # les premiers : rien n'est encore connu


def test_similar_readers_positif_pour_qui_ressemble_negatif_pour_les_autres():
    # (1, 0) a cliqué l'article 1, (0, 1) l'a vu sans le cliquer : K = 1 et v = 0,5 pour les deux lecteurs suivants
    first = [(0, 0, (1.0, 0.0), [1], [1]), (0, 0, (0.0, 1.0), [1], [0])]
    result = count(*first, (0, 60, (1.0, 0.0), [1], [0]), (0, 60, (0.0, 1.0), [1], [0]))
    assert result[2] == pytest.approx([1 / 11 * (1 - 0.5)], abs=1e-6)     # il ressemble à celui qui a cliqué
    assert result[3] == pytest.approx([1 / 11 * (0 - 0.5)], abs=1e-6)     # il ressemble à celui qui n'a pas cliqué


def test_similar_readers_un_clic_est_connu_apres_le_delai():
    first = [(0, 0, (1.0, 0.0), [1], [1]), (0, 0, (0.0, 1.0), [1], [0])]
    result = count(*first, (0, 29, (1.0, 0.0), [1], [0]), (0, 30, (1.0, 0.0), [1], [0]), (0, 31, (1.0, 0.0), [1], [0]))
    assert result[2] == result[3] == [0]                             # 29 minutes, 30 minutes pile : pas encore
    assert result[4] == pytest.approx([1 / 11 * 0.5], abs=1e-6)      # 31 minutes : le clic est connu


def test_similar_readers_sans_delai_une_impression_ne_voit_pas_son_propre_clic():
    # à la même seconde : ni la sienne ni celle de l'autre ne comptent
    assert count((0, 0, (1.0, 0.0), [1], [1]), (0, 0, (0.0, 1.0), [1], [0]), delay=0) == [[0], [0]]


def test_similar_readers_repart_de_zero_chaque_jour():
    first = [(0, 0, (1.0, 0.0), [1], [1]), (0, 0, (0.0, 1.0), [1], [0])]
    result = count(*first, (0, 23 * 60, (1.0, 0.0), [1], [0]), (1, 60, (1.0, 0.0), [1], [0]))
    assert result[2][0] > 0                                          # 23 h plus tard, le même jour
    assert result[3] == [0]                                          # 25 h plus tard : un autre jour


def test_similar_readers_un_lecteur_sans_historique_ne_compte_pas():
    first = [(0, 0, (1.0, 0.0), [1], [1]), (0, 0, (0.0, 1.0), [1], [0])]
    unknown = [(0, 1, (0.0, 0.0), [1], [1]), (0, 2, (0.0, 0.0), [1], [0])]     # profil nul : historique vide
    me = (0, 60, (1.0, 0.0), [1], [0])
    assert count(*first, *unknown, me)[-1] == count(*first, me)[-1]            # ni son clic ni son affichage
    assert count(*first, (0, 60, (0.0, 0.0), [1], [0]))[-1] == [0]             # et lui-même n'a que des 0


# --- reader_profiles et add_similar_readers -------------------------------------------------

class TableModel(nn.Module):
    """Un faux modèle de texte : le vecteur d'un utilisateur est la somme des lignes de ses articles."""

    def __init__(self, table):
        super().__init__()
        self.table = nn.Parameter(torch.tensor(table, dtype=torch.float32))    # (articles + 1, dim), ligne 0 = padding

    @torch.no_grad()
    def user_vectors(self, history, history_mask):
        return (self.table[history] * history_mask.unsqueeze(-1)).sum(dim=1)


SIMPLE = TableModel([[9, 9], [3, 0], [0, 2], [3, 4], [0, 0], [0, 0]])          # N1 (3, 0), N2 (0, 2), N3 (3, 4)


def test_reader_profiles_longueur_1_et_historique_vide(monkeypatch):
    histories = pd.Series([["N1"], [], ["N2", "N2"], ["N3"]])
    expected = [[1, 0], [0, 0], [0, 1], [0.6, 0.8]]                  # (3, 0) -> (1, 0) ; (3, 4) -> (3, 4) / 5
    assert reader_profiles(SIMPLE, histories, NEWS_INDEX) == pytest.approx(np.array(expected), abs=1e-6)
    monkeypatch.setattr("newsrec.data.similar_readers.BATCH_SIZE", 3)          # en deux paquets : pareil
    assert reader_profiles(SIMPLE, histories, NEWS_INDEX) == pytest.approx(np.array(expected), abs=1e-6)
    assert reader_profiles(SIMPLE, pd.Series([[], []]), NEWS_INDEX).tolist() == [[0, 0], [0, 0]]


def impressions(day, *rows):
    """Une impression par ligne : (heure, utilisateur, historique, candidats, étiquettes), ce jour de novembre."""
    return pd.DataFrame({"user_id": [row[1] for row in rows],
                         "time": pd.to_datetime([f"2019-11-{day} {row[0]}" for row in rows]),
                         "history": [row[2] for row in rows],
                         "candidates": [row[3] for row in rows],
                         "labels": [row[4] for row in rows]})


def make_data():
    """Valid : U1 (profil de N1) clique N4, U2 (profil de N2) le voit sans cliquer, puis U3 et U4 arrivent."""
    train = impressions(13, ("08:00", "U1", ["N1"], ["N4"], [1]), ("09:00", "U1", ["N1"], ["N4"], [1]),
                        ("10:00", "U2", ["N2"], ["N4"], [0]), ("11:00", "U5", [], ["N4"], [1]))
    valid = impressions(14, ("08:00", "U1", ["N1"], ["N4"], [1]), ("08:00", "U2", ["N2"], ["N4"], [0]),
                        ("09:00", "U3", ["N1"], ["N5", "N4"], [0, 1]), ("09:00", "U4", [], ["N4"], [1]))
    test = impressions(15, ("08:00", "U1", ["N1"], ["N4"], [1]), ("09:00", "U3", ["N2"], ["N4", "N5"], [0, 1]))
    return MindData(None, train, valid, test)


def test_add_similar_readers_calcule_a_la_main():
    data = add_similar_readers(make_data(), NEWS_INDEX, SIMPLE)
    # profil moyen du train : U1 (1, 0), une seule fois, et U2 (0, 1) -> (0,5 ; 0,5) ; U5 n'a pas de profil
    # profils : N1 -> (0,5 ; -0,5) et N2 -> (-0,5 ; 0,5) ; produits scalaires : 0,5 et -0,5
    # valid, 9 h, U3 (comme U1) : N4 a K = 1, r = 0,5, v = (0,5 - 0,5) / 2 = 0 -> 1 / 11 × 0,5 ; N5 : jamais vu -> 0
    valid = [values.tolist() for values in data.valid["similar_readers"]]
    assert valid[0] == valid[1] == [0]
    assert valid[2] == pytest.approx([0, 0.5 / 11], abs=1e-6)
    assert valid[3] == [0]                                           # historique vide
    # test, 9 h, U3 (comme U2 cette fois) : U1 est le seul lecteur de N4 ce jour-là -> r = v, donc 0
    assert data.test["similar_readers"].iloc[1].tolist() == pytest.approx([0, 0], abs=1e-6)


def test_add_similar_readers_ne_touche_ni_au_train_ni_aux_donnees_recues():
    data = make_data()
    result = add_similar_readers(data, NEWS_INDEX, SIMPLE)
    assert result.train is data.train                                # l'hybride n'apprend pas sur le train
    assert "similar_readers" not in data.valid and "similar_readers" not in data.test
    pd.testing.assert_frame_equal(result.test.drop(columns="similar_readers"), data.test)


def test_add_similar_readers_sans_valid():
    data = add_similar_readers(make_data()._replace(valid=None), NEWS_INDEX, SIMPLE)
    assert data.valid is None
    assert len(data.test["similar_readers"]) == 2


def random_data(seed=0, n=80):
    """n impressions par ensemble, dans le désordre, avec des historiques et des clics au hasard (certains vides)."""
    rng = np.random.default_rng(seed)
    frames = []
    for days in [[11, 12], [13, 14], [15]]:                          # valid sur deux jours, pour voir le changement
        rows = []
        for _ in range(n):
            hour = f"{rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}"
            history = [str(x) for x in rng.choice(list(NEWS_INDEX), rng.integers(0, 4))]
            candidates = [str(x) for x in rng.permutation(list(NEWS_INDEX))[:rng.integers(1, 6)]]
            labels = [int(y) for y in rng.random(len(candidates)) < 0.4]
            rows.append(impressions(rng.choice(days), (hour, f"U{rng.integers(0, 30)}", history, candidates, labels)))
        frames.append(pd.concat(rows, ignore_index=True))
    return MindData(None, *frames)


RANDOM = TableModel(np.random.default_rng(1).normal(size=(6, 4)))


def test_add_similar_readers_comme_un_calcul_direct():
    # le calcul direct relit toutes les impressions à chaque fois : lent, mais écrit comme la définition
    data = add_similar_readers(random_data(), NEWS_INDEX, RANDOM, delay_hours=0.5)
    table = RANDOM.table.detach().numpy()

    def unit(history):
        vector = sum(table[NEWS_INDEX[n]] for n in history)
        return vector / np.linalg.norm(vector)

    readers = {}                                                     # l'historique de chaque lecteur, une fois chacun
    for user, history in zip(data.train["user_id"], data.train["history"]):
        readers.setdefault(user, history)
    mean = np.mean([unit(history) for history in readers.values() if history], axis=0)

    for df in [data.valid, data.test]:
        rows = list(df.itertuples())
        for row in rows:
            for news_id, value in zip(row.candidates, row.similar_readers):
                clicked, shown = [], []
                for other in rows:
                    early = other.time < row.time - pd.Timedelta(minutes=30) and other.time.date() == row.time.date()
                    if early and row.history and other.history and news_id in other.candidates:
                        similarity = (unit(row.history) - mean) @ (unit(other.history) - mean)
                        shown.append(similarity)
                        if other.labels[other.candidates.index(news_id)] == 1:
                            clicked.append(similarity)
                K = len(clicked)
                expected = K / (K + 10) * (np.mean(clicked) - np.mean(shown)) if K > 0 else 0
                assert value == pytest.approx(expected, abs=1e-5)
    assert max(abs(x) for values in data.valid["similar_readers"] for x in values) > 0.05     # pas que des zéros


def test_add_similar_readers_rien_ne_vient_du_futur():
    data = random_data()
    before = add_similar_readers(data, NEWS_INDEX, RANDOM).test
    # on inverse toutes les étiquettes à partir de midi : rien ne doit changer jusqu'à 12 h 30
    late = data.test["time"] >= "2019-11-15 12:00"
    labels = [[1 - y for y in labels] if is_late else labels for labels, is_late in zip(data.test["labels"], late)]
    after = add_similar_readers(data._replace(test=data.test.assign(labels=labels)), NEWS_INDEX, RANDOM).test

    same = [np.array_equal(a, b) for a, b in zip(after["similar_readers"], before["similar_readers"])]
    early = (data.test["time"] <= "2019-11-15 12:30").tolist()
    assert all(s for s, e in zip(same, early) if e) and sum(early) > 20
    assert not all(s for s, e in zip(same, early) if not e)          # plus tard, si
