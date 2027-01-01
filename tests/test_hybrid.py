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
from newsrec.models import FastformerModel, HybridModel, TextWithPopularity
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


# --- lecteurs semblables (use_similar_readers) -----------------------------------------------

def test_hybrid_similar_readers_calcule_a_la_main():
    model = make_model(use_seen_today=True, use_similar_readers=True)
    set_weights(model, a=2, b=3, c=1)
    with torch.no_grad():
        model.seen_weight.fill_(-1.5)
        model.similar_weight.fill_(6)
    zeros, similar = torch.zeros(2, 3), torch.tensor([[0.05, 0.0, -0.1], [0.2, 0.0, 0.0]])
    with torch.no_grad():
        inputs = [HISTORY, HISTORY != 0, CANDIDATES, POPULARITY, 100 * torch.ones(2, 3), torch.ones(2, 3)]
        difference = model(*inputs, similar) - model(*inputs, zeros)
    assert torch.allclose(difference, torch.tensor([[0.3, 0.0, -0.6], [1.2, 0.0, 0.0]]), atol=1e-5)      # + 6 × lec


def test_hybrid_ne_demande_la_colonne_que_s_il_s_en_sert():
    assert make_model(use_similar_readers=True).inputs == HybridModel.inputs + ["similar_readers"]
    assert make_model().inputs == HybridModel.inputs                # les autres modèles hybrides ne changent pas
    assert "similar_readers" not in HybridModel.inputs


def test_hybrid_fit_apprend_a_suivre_les_lecteurs_semblables():
    # deux nouveaux articles aussi populaires l'un que l'autre, et deux groupes de lecteurs qui arrivent au hasard :
    # le groupe 0 a lu N2 et clique N5, le groupe 1 a lu N3 et clique N6
    groups = [0, 1] + np.random.default_rng(0).integers(0, 2, 58).tolist()
    rows = []
    for i, group in enumerate(groups):
        rows.append({"impression_id": i, "user_id": f"U{i}", "history": [["N2"], ["N3"]][group],
                     "time": pd.Timestamp("2019-11-14") + pd.Timedelta(minutes=10 * i),
                     "candidates": ["N5", "N6"], "labels": [[1, 0], [0, 1]][group]})
    data = make_data()._replace(valid=pd.DataFrame(rows), train=pd.DataFrame(rows[:2]))

    aucs = {}
    for use_similar_readers in [False, True]:
        model = make_model(use_similar_readers=use_similar_readers)
        model.text_model.news_words[6] = model.text_model.news_words[5]   # le même titre : le texte ne les sépare pas
        model.user_vectors = lambda history, history_mask: torch.eye(4)[history[:, 0]]     # deux goûts bien distincts
        ready = data_for_model(model, data, NEWS_INDEX).valid[10:]
        fit(model, ready, ready, NEWS_INDEX, epochs=5, batch_size=8, lr=0.3, verbose=False)
        aucs[use_similar_readers] = evaluate_model(model, ready, NEWS_INDEX, desc=None).loc["tous", "AUC"]
    assert model.similar_weight.item() > 0                          # cliqué par ceux qui me ressemblent = mieux classé
    assert aucs[True] == 1.0 and aucs[False] < 0.7


def test_hybrid_user_vectors_ceux_du_modele_de_texte():
    model = make_model(candidate_attention=True)
    with torch.no_grad():
        expected = model.text_model.eval().user(HISTORY, HISTORY != 0)
    assert torch.allclose(model.user_vectors(HISTORY, HISTORY != 0), expected, atol=1e-6)
    assert expected[0].abs().sum() > 0 and expected[1].abs().sum() == 0      # historique vide : un vecteur nul


# --- le texte est figé ---------------------------------------------------------------------

def test_hybrid_au_depart_le_score_du_texte_aussi_avec_candidate_attention():
    model, plain = make_model(candidate_attention=True), make_model()
    result = scores(model, [[0.0, 100.0, 900.0], [5000.0, 3.0, 0.0]])
    assert torch.allclose(result, text_scores(model), atol=1e-6)
    plain.text_model.load_state_dict(model.text_model.state_dict(), strict=False)       # les mêmes poids, sans elle
    assert not torch.allclose(result, text_scores(plain), atol=1e-3)


def test_hybrid_seuls_trois_a_cinq_poids_sont_appris():
    def trained(**hybrid_args):
        return [name for name, p in make_model(**hybrid_args).named_parameters() if p.requires_grad]

    assert trained() == ["text_weight", "popularity_weight", "bias"]
    assert trained(use_seen_today=True) == ["text_weight", "popularity_weight", "bias", "seen_weight"]
    assert trained(use_seen_today=True, use_similar_readers=True) == [
        "text_weight", "popularity_weight", "bias", "seen_weight", "similar_weight"]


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
    assert default.use_similar_readers is False
    model = make_model(gate_shown=5, memory_hours=6, delay_hours=1, use_seen_today=True)
    assert (model.gate_shown, model.memory_hours, model.delay_hours, model.use_seen_today) == (5, 6, 1, True)
    assert model.text_model.user_encoder.fastformer.query.out_features == 8       # dim=8 : pour le texte


def test_data_for_model_avec_les_reglages_du_modele(monkeypatch):
    received = []
    monkeypatch.setattr("newsrec.train.add_popularity",
                        lambda data, news_index, memory_hours, delay_hours: received.append((memory_hours, delay_hours)))
    data_for_model(make_model(memory_hours=6, delay_hours=1), make_data(), NEWS_INDEX)
    assert received == [(6, 1)]


def test_data_for_model_ajoute_les_lecteurs_semblables_s_il_s_en_sert(monkeypatch):
    received = []

    def fake_add_similar_readers(data, news_index, model, delay_hours):
        received.append((model, delay_hours, "popularity" in data.valid))
        return data

    monkeypatch.setattr("newsrec.train.add_similar_readers", fake_add_similar_readers)
    data_for_model(make_model(), make_data(), NEWS_INDEX)
    assert received == []
    model = make_model(use_similar_readers=True, delay_hours=1)
    data_for_model(model, make_data(), NEWS_INDEX)
    assert received == [(model, 1, True)]                       # avec le délai du modèle, et la popularité déjà là


def test_data_for_model_ne_change_rien_pour_les_autres_modeles():
    data = make_data()
    assert data_for_model(build_model("subcategory", data, NEWS_INDEX), data, NEWS_INDEX) is data


# --- la popularité en renfort, pendant l'entraînement du modèle de texte ----------------------

def test_text_with_popularity_formule_calculee_a_la_main():
    text_model = make_model().text_model
    trained = TextWithPopularity(text_model, gate_shown=100).eval()
    times_shown = torch.tensor([[0.0, 100.0, 900.0], [0.0, 0.0, 0.0]])
    seen_today = torch.tensor([[0.0, 1.0, 3.0], [0.0, 0.0, 0.0]])
    inputs = [HISTORY, HISTORY != 0, CANDIDATES, POPULARITY, times_shown, seen_today]
    with torch.no_grad():
        t = text_model(HISTORY, HISTORY != 0, CANDIDATES)
        assert torch.equal(trained(*inputs), t)                     # au départ, ses trois poids sont à 0 : le texte
        trained.popularity_weight.fill_(3)
        trained.bias.fill_(1)
        trained.seen_weight.fill_(-1.5)
        result = trained(*inputs)
    expected = [0, 0.5 * (3 * -1.0 + 1) - 1.5 * math.log(2),        # 100 affichages : g = 0,5 ; montré une fois
                0.9 * (3 * 2.0 + 1) - 1.5 * math.log(4)]            # 900 affichages : g = 0,9 ; montré 3 fois
    assert (result - t)[0].tolist() == pytest.approx(expected, abs=1e-5)


def test_text_with_popularity_la_meme_formule_que_l_hybride():
    # le texte appris ainsi est celui dont l'hybride a besoin : avec a = 1 et les mêmes poids, les mêmes scores
    hybrid = make_model(use_seen_today=True)
    trained = TextWithPopularity(hybrid.text_model).eval()
    set_weights(hybrid, a=1, b=0.7, c=-0.5)
    with torch.no_grad():
        hybrid.seen_weight.fill_(-1)
        trained.popularity_weight.fill_(0.7)
        trained.bias.fill_(-0.5)
        trained.seen_weight.fill_(-1)
    times_shown, seen_today = [[3.0, 100.0, 900.0], [20.0, 0.0, 0.0]], [[0.0, 1.0, 3.0], [2.0, 0.0, 0.0]]
    with torch.no_grad():
        result = trained(HISTORY, HISTORY != 0, CANDIDATES, POPULARITY, torch.tensor(times_shown),
                         torch.tensor(seen_today))
    assert torch.allclose(result, scores(hybrid, times_shown, seen_today), atol=1e-5)
