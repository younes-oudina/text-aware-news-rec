"""Tests de newsrec.models.hybrid. Lancer : uv run pytest tests/test_hybrid.py

Pas besoin des données MIND : 6 articles, un petit Fastformer tiré au hasard comme modèle de texte.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from newsrec.data.mind import MindData
from newsrec.data.popularity import DELAY_HOURS, MEMORY_HOURS
from newsrec.evaluate import evaluate_model
from newsrec.models import FastformerModel, HybridModel
from newsrec.train import build_model, data_for_model, fit

NEWS_INDEX = {f"N{i}": i for i in range(1, 7)}


def make_behaviors(n, start, clicked, seed=0):
    """n impressions de 6 candidats, une par heure à partir de `start` : l'article `clicked` est cliqué."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        candidates = [str(c) for c in rng.permutation(list(NEWS_INDEX))]
        rows.append({"impression_id": i, "user_id": f"U{i % 3}",
                     "time": pd.Timestamp(start) + pd.Timedelta(hours=i), "history": ["N2", "N3"],
                     "candidates": candidates, "labels": [int(c == clicked) for c in candidates]})
    return pd.DataFrame(rows)


def make_data():
    """N1 est cliqué dans le train ; un autre article, N6, est à la mode en valid et en test."""
    news = pd.DataFrame({"category": ["sports", "sports", "news", "news", "sports", "news"],
                         "subcategory": ["golf", "nba", "movies", "movies", "nba", "golf"],
                         "title": ["Dogs love parks", "Cats sleep all day", "Stocks fall again",
                                   "Dogs love parks", "New phone released", "Rain expected tomorrow"],
                         "abstract": [""] * 6}, index=pd.Index(list(NEWS_INDEX), name="news_id"))
    return MindData(news, make_behaviors(20, "2019-11-12", "N1"),
                    make_behaviors(10, "2019-11-14", "N6", seed=1), make_behaviors(8, "2019-11-15", "N6", seed=2))


def make_model(**hybrid_args):
    """Un modèle hybride dont le modèle de texte est un petit Fastformer (vecteurs de mots au hasard)."""
    torch.manual_seed(0)
    return build_model("hybrid", make_data(), NEWS_INDEX, text_model="fastformer", word_dim=12, dim=8, n_heads=2,
                       **hybrid_args)


HISTORY = torch.tensor([[2, 3, 0], [0, 0, 0]])          # du padding ; un historique vide
CANDIDATES = torch.tensor([[1, 4, 5], [6, 2, 0]])
POPULARITY = torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.0, 0.0]])


def scores(model, times_shown, seen_today=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))):
    """Les scores du modèle hybride sur ce petit batch, avec ces nombres d'affichages (en tout, à cet utilisateur)."""
    with torch.no_grad():
        return model(HISTORY, HISTORY != 0, CANDIDATES, POPULARITY, torch.tensor(times_shown), torch.tensor(seen_today))


def text_scores(model):
    """Les scores de son modèle de texte, appelé directement."""
    with torch.no_grad():
        return model.text_model.eval()(HISTORY, HISTORY != 0, CANDIDATES)


# --- la formule ---------------------------------------------------------------------------

def test_hybrid_au_depart_le_score_du_texte():
    model = make_model()
    assert isinstance(model.text_model, FastformerModel)
    result = scores(model, [[0.0, 100.0, 900.0], [5000.0, 3.0, 0.0]])
    assert torch.allclose(result, text_scores(model), atol=1e-6)
    assert text_scores(model)[0].abs().min() > 0                      # pas des zéros : le test compare quelque chose


def set_weights(model, a, b, c):
    with torch.no_grad():
        model.text_weight.fill_(a)
        model.popularity_weight.fill_(b)
        model.bias.fill_(c)


def test_hybrid_formule_calculee_a_la_main():
    model = make_model(gate_shown=100)
    set_weights(model, a=2, b=3, c=1)
    t = text_scores(model)[0].tolist()
    result = scores(model, [[0.0, 100.0, 900.0], [0.0, 0.0, 0.0]])[0].tolist()

    assert result[0] == pytest.approx(2 * t[0], abs=1e-5)                             # tout nouveau : g = 0, le texte
    assert result[1] == pytest.approx(2 * t[1] + 0.5 * (3 * -1.0 + 1), abs=1e-5)      # 100 affichages : g = 0,5
    assert result[2] == pytest.approx(2 * t[2] + 0.9 * (3 * 2.0 + 1), abs=1e-5)       # 900 affichages : g = 0,9


def test_hybrid_un_article_tout_nouveau_est_juge_sur_son_texte_seul():
    model = make_model()
    set_weights(model, a=1, b=50, c=-20)                                              # quels que soient b et c
    assert torch.allclose(scores(model, [[0.0] * 3] * 2), text_scores(model), atol=1e-6)


def test_hybrid_gate_shown_ouvre_la_porte_a_moitie():
    model = make_model(gate_shown=4)
    set_weights(model, a=0, b=1, c=0)
    assert scores(model, [[0.0, 0.0, 4.0], [0.0] * 3])[0].tolist() == pytest.approx([0, 0, 0.5 * 2.0], abs=1e-6)


def test_hybrid_historique_vide_la_popularite_departage():
    # sans historique, le texte donne 0 à tous les candidats : seule la popularité peut les classer
    model = make_model()
    set_weights(model, a=1, b=2, c=0)
    assert text_scores(model)[1].tolist() == [0, 0, 0]
    result = scores(model, [[0.0] * 3, [900.0, 900.0, 0.0]])[1]
    assert result.tolist() == pytest.approx([0.9 * 2 * 1.0, 0, 0], abs=1e-6)


# --- déjà montré à cet utilisateur aujourd'hui (use_seen_today) -----------------------------

def test_hybrid_seen_today_calcule_a_la_main():
    model = make_model(gate_shown=100, use_seen_today=True)
    set_weights(model, a=2, b=3, c=1)
    with torch.no_grad():
        model.seen_weight.fill_(-1.5)
    without = scores(model, [[0.0, 100.0, 900.0], [0.0, 0.0, 0.0]])
    result = scores(model, [[0.0, 100.0, 900.0], [0.0, 0.0, 0.0]], [[0.0, 1.0, 3.0], [0.0, 0.0, 7.0]])

    expected = [[0, -1.5 * math.log(2), -1.5 * math.log(4)],        # montré 0, 1 et 3 fois : d × log(1 + vu)
                [0, 0, -1.5 * math.log(8)]]
    assert torch.allclose(result - without, torch.tensor(expected), atol=1e-5)
    assert without[0, 1].item() == pytest.approx(2 * text_scores(model)[0, 1].item() - 1, abs=1e-5)   # comme sans d


def test_hybrid_sans_use_seen_today_la_colonne_ne_compte_pas():
    model = make_model()
    set_weights(model, a=1, b=1, c=0)
    times_shown = [[0.0, 100.0, 900.0], [5.0, 5.0, 0.0]]
    assert torch.equal(scores(model, times_shown), scores(model, times_shown, [[5.0, 0.0, 2.0], [1.0, 9.0, 0.0]]))


def test_hybrid_fit_apprend_qu_un_article_deja_montre_est_moins_clique():
    # chaque utilisateur voit deux articles, puis les deux mêmes et un nouveau, mélangés : il clique le nouveau
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        first, second, new = [str(n) for n in rng.permutation(list(NEWS_INDEX))[:3]]
        for minute, ids in [(0, [first, second]), (45, [str(n) for n in rng.permutation([first, second, new])])]:
            rows.append({"impression_id": len(rows), "user_id": f"U{i}", "history": ["N2", "N3"],
                         "time": pd.Timestamp("2019-11-14") + pd.Timedelta(minutes=minute),
                         "candidates": ids, "labels": [int(n == new) for n in ids]})
    data = make_data()._replace(valid=pd.DataFrame(rows))

    aucs = {}
    for use_seen_today in [False, True]:
        model = make_model(use_seen_today=use_seen_today)
        ready = data_for_model(model, data, NEWS_INDEX)
        second_look = ready.valid[ready.valid["candidates"].str.len() == 3]       # là où il y a un clic
        fit(model, second_look, second_look, NEWS_INDEX, epochs=5, batch_size=4, lr=0.3, verbose=False)
        aucs[use_seen_today] = evaluate_model(model, second_look, NEWS_INDEX, desc=None).loc["tous", "AUC"]
    assert model.seen_weight.item() < 0                             # déjà montré = moins bien classé
    assert aucs[True] == 1.0 and aucs[False] < 0.9


# --- le texte est figé ---------------------------------------------------------------------

def test_hybrid_seuls_trois_ou_quatre_poids_sont_appris():
    def trained(model):
        return [name for name, p in model.named_parameters() if p.requires_grad]

    assert trained(make_model()) == ["text_weight", "popularity_weight", "bias"]
    assert trained(make_model(use_seen_today=True)) == ["text_weight", "popularity_weight", "bias", "seen_weight"]


def test_hybrid_fit_apprend_la_popularite_sans_toucher_au_texte():
    model = make_model()
    data = data_for_model(model, make_data(), NEWS_INDEX)
    text_before = {name: value.clone() for name, value in model.text_model.state_dict().items()}
    before = evaluate_model(model, data.valid, NEWS_INDEX, desc=None).loc["tous", "AUC"]     # le texte seul

    fit(model, data.train, data.valid, NEWS_INDEX, epochs=5, batch_size=4, lr=0.3, verbose=False)

    after = evaluate_model(model, data.valid, NEWS_INDEX, desc=None).loc["tous", "AUC"]
    assert model.popularity_weight.item() > 0                   # plus cliqué récemment = mieux classé
    assert after > before + 0.1                                 # N6, à la mode en valid, remonte
    for name, value in model.text_model.state_dict().items():
        assert torch.equal(value, text_before[name])


def test_hybrid_pas_de_dropout_meme_en_mode_train():
    model = make_model(dropout=0.5)
    model.train()
    assert model.training and not model.text_model.training
    times_shown = [[0.0, 100.0, 900.0], [1.0, 1.0, 0.0]]
    in_train_mode = scores(model, times_shown)
    assert torch.equal(in_train_mode, scores(model.eval(), times_shown))
    assert torch.allclose(scores(make_model(dropout=0.5).train(), [[0.0] * 3] * 2), text_scores(model), atol=1e-6)


def test_hybrid_chaque_article_n_est_encode_qu_une_fois(monkeypatch):
    model = make_model()
    monkeypatch.setattr("newsrec.models.hybrid.NEWS_BATCH_SIZE", 3)          # 7 articles (avec le padding) : 3 paquets
    seen = []
    encode = model.text_model.news_vectors
    monkeypatch.setattr(model.text_model, "news_vectors", lambda ids: seen.append(ids.tolist()) or encode(ids))
    first = scores(model, [[1.0] * 3] * 2)
    second = scores(model, [[1.0] * 3] * 2)
    assert seen == [[0, 1, 2], [3, 4, 5], [6]]                               # au premier appel seulement
    assert torch.equal(first, second)
    assert "vectors" not in model.state_dict()                               # pas dans model.pt


# --- ses réglages --------------------------------------------------------------------------

def test_build_model_hybrid_ses_reglages_et_ceux_du_texte():
    default = make_model()
    assert (default.gate_shown, default.memory_hours, default.delay_hours) == (100, MEMORY_HOURS, DELAY_HOURS)
    assert default.use_seen_today is False                      # les lancements enregistrés avant n'ont que 3 poids
    model = make_model(gate_shown=5, memory_hours=6, delay_hours=1, use_seen_today=True)
    assert (model.gate_shown, model.memory_hours, model.delay_hours, model.use_seen_today) == (5, 6, 1, True)
    assert model.text_model.user_encoder.fastformer.query.out_features == 8       # dim=8 : pour le texte


def test_data_for_model_avec_les_reglages_du_modele(monkeypatch):
    received = []
    monkeypatch.setattr("newsrec.train.add_popularity",
                        lambda data, news_index, memory_hours, delay_hours: received.append((memory_hours, delay_hours)))
    data_for_model(make_model(memory_hours=6, delay_hours=1), make_data(), NEWS_INDEX)
    assert received == [(6, 1)]


def test_data_for_model_ne_change_rien_pour_les_autres_modeles():
    data = make_data()
    assert data_for_model(build_model("subcategory", data, NEWS_INDEX), data, NEWS_INDEX) is data
