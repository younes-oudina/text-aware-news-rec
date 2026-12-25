"""Tests de newsrec.metrics. Lancer : uv run pytest tests/test_metrics.py

Les valeurs attendues sont calculées à la main (voir les commentaires).
"""

import numpy as np
import pandas as pd
import pytest

from newsrec.metrics import (METRICS, auc, evaluate, evaluate_by_group, impression_metrics, mrr,
                             ndcg, ranked_labels)

# Exemple du notebook 01 (§ 7.2) : classement par score = c1, c2, c5, c3, c4
LABELS = [0, 1, 0, 0, 1]
SCORES = [0.9, 0.8, 0.3, 0.2, 0.5]
RANKED = [0, 1, 1, 0, 0]
NDCG5 = (1 / np.log2(3) + 1 / np.log2(4)) / (1 / np.log2(2) + 1 / np.log2(3))  # ≈ 0,693


# --- auc ----------------------------------------------------------------------------------

def test_auc_exemple_du_notebook():
    # 6 paires (cliqué, non cliqué), 4 bien ordonnées
    assert auc(LABELS, SCORES) == pytest.approx(4 / 6)


def test_auc_classement_parfait_et_inverse():
    assert auc([1, 0, 0], [3, 2, 1]) == pytest.approx(1.0)
    assert auc([1, 0, 0], [1, 2, 3]) == pytest.approx(0.0)


def test_auc_egalites_comptent_pour_un_demi():
    assert auc([1, 0, 0], [5, 5, 5]) == pytest.approx(0.5)
    # paires : (0.5 vs 0.5) -> 1/2, (0.5 vs 0.1) -> 1
    assert auc([1, 0, 0], [0.5, 0.5, 0.1]) == pytest.approx(0.75)


def test_auc_ne_depend_que_de_l_ordre_des_scores():
    scores = np.array(SCORES)
    assert auc(LABELS, 10 * scores + 3) == pytest.approx(auc(LABELS, scores))


def test_auc_accepte_les_tableaux_numpy():
    assert auc(np.array(LABELS), np.array(SCORES)) == pytest.approx(4 / 6)


@pytest.mark.parametrize("labels", [[1, 1, 1], [0, 0, 0]])
def test_auc_sans_cliques_ou_sans_non_cliques(labels):
    with pytest.raises(ValueError):
        auc(labels, [0.3, 0.2, 0.1])


# --- ranked_labels ------------------------------------------------------------------------

def test_ranked_labels_exemple_du_notebook():
    assert list(ranked_labels(LABELS, SCORES)) == RANKED


def test_ranked_labels_sans_egalite_ne_depend_pas_du_hasard():
    results = {tuple(ranked_labels(LABELS, SCORES, np.random.default_rng(seed)))
               for seed in range(20)}
    assert results == {tuple(RANKED)}


def test_ranked_labels_egalites_departagees_au_hasard():
    results = {tuple(ranked_labels([1, 0], [0.0, 0.0], np.random.default_rng(seed)))
               for seed in range(50)}
    assert results == {(1, 0), (0, 1)}


def test_ranked_labels_reproductible_avec_la_meme_graine():
    labels, scores = [1, 0, 0, 1, 0], [1, 1, 1, 1, 1]
    first = ranked_labels(labels, scores, np.random.default_rng(7))
    second = ranked_labels(labels, scores, np.random.default_rng(7))
    assert list(first) == list(second)


# --- mrr ----------------------------------------------------------------------------------

def test_mrr_exemple_du_notebook():
    # cliqués aux rangs 2 et 3
    assert mrr(RANKED) == pytest.approx((1 / 2 + 1 / 3) / 2)


def test_mrr_un_seul_clique():
    assert mrr([1, 0, 0, 0]) == pytest.approx(1.0)
    assert mrr([0, 0, 0, 1]) == pytest.approx(1 / 4)


def test_mrr_moyenne_sur_tous_les_cliques():
    # MRR « classique » (premier cliqué seulement) donnerait 1 ; MIND donne (1 + 1/4) / 2
    assert mrr([1, 0, 0, 1]) == pytest.approx((1 + 1 / 4) / 2)


def test_mrr_sans_clique():
    with pytest.raises(ValueError):
        mrr([0, 0, 0])


# --- ndcg ---------------------------------------------------------------------------------

def test_ndcg_exemple_du_notebook():
    assert ndcg(RANKED, 5) == pytest.approx(NDCG5)


def test_ndcg_classement_ideal_vaut_un():
    assert ndcg([1, 1, 0, 0, 0], 5) == pytest.approx(1.0)
    assert ndcg([1, 0, 0], 1) == pytest.approx(1.0)


def test_ndcg_aucun_clique_dans_les_k_premiers():
    assert ndcg([0, 0, 1], 2) == pytest.approx(0.0)


def test_ndcg_k_plus_grand_que_l_impression():
    # 5 candidats : nDCG@10 = nDCG@5
    assert ndcg(RANKED, 10) == pytest.approx(ndcg(RANKED, 5))


def test_ndcg_coupe_bien_a_k():
    # @2 : seul le cliqué du rang 2 compte ; idéal@2 = 2 cliqués en tête
    expected = (1 / np.log2(3)) / (1 / np.log2(2) + 1 / np.log2(3))
    assert ndcg(RANKED, 2) == pytest.approx(expected)


def test_ndcg_sans_clique():
    with pytest.raises(ValueError):
        ndcg([0, 0, 0], 5)


# --- impression_metrics -------------------------------------------------------------------

def test_impression_metrics_exemple_du_notebook():
    result = impression_metrics(LABELS, SCORES)
    assert list(result) == METRICS
    assert result["AUC"] == pytest.approx(4 / 6)
    assert result["MRR"] == pytest.approx(5 / 12)
    assert result["nDCG@5"] == pytest.approx(NDCG5)
    assert result["nDCG@10"] == pytest.approx(NDCG5)


def test_impression_metrics_longueurs_differentes():
    with pytest.raises(ValueError):
        impression_metrics([1, 0, 0], [0.5, 0.2])


# --- evaluate -----------------------------------------------------------------------------

def make_long():
    """3 impressions : 1 parfaite, 2 à l'envers, 3 sans clic (à ignorer)."""
    return pd.DataFrame({
        "impression_id": [1, 1, 1, 2, 2, 2, 3, 3],
        "label":         [1, 0, 0, 1, 0, 0, 0, 0],
        "score":         [3, 2, 1, 1, 2, 3, 5, 4],
    })


def test_evaluate_moyenne_sur_les_impressions():
    result = evaluate(make_long())
    assert list(result.index) == METRICS + ["impressions"]
    assert result["impressions"] == 2
    # impression 1 : AUC 1, MRR 1,   nDCG 1
    # impression 2 : AUC 0, MRR 1/3, nDCG 1/log2(4) = 0,5
    assert result["AUC"] == pytest.approx(0.5)
    assert result["MRR"] == pytest.approx((1 + 1 / 3) / 2)
    assert result["nDCG@5"] == pytest.approx(0.75)
    assert result["nDCG@10"] == pytest.approx(0.75)


def test_evaluate_ignore_les_impressions_tout_cliquees():
    long = pd.concat([make_long(), pd.DataFrame({"impression_id": [4, 4], "label": [1, 1],
                                                 "score": [1, 2]})])
    assert evaluate(long)["impressions"] == 2


def test_evaluate_ne_depend_pas_de_l_ordre_des_lignes():
    long = make_long()
    shuffled = long.sample(frac=1, random_state=0)
    pd.testing.assert_series_equal(evaluate(long), evaluate(shuffled))


def test_evaluate_colonne_de_score_au_choix():
    long = make_long().rename(columns={"score": "popularite"})
    assert evaluate(long, score_col="popularite")["AUC"] == pytest.approx(0.5)


def test_evaluate_reproductible_avec_egalites():
    long = pd.DataFrame({"impression_id": [1] * 6, "label": [1, 0, 0, 1, 0, 0],
                         "score": [0.0] * 6})
    pd.testing.assert_series_equal(evaluate(long, seed=3), evaluate(long, seed=3))
    assert evaluate(long)["AUC"] == pytest.approx(0.5)


def test_evaluate_aucune_impression_valide():
    long = pd.DataFrame({"impression_id": [1, 1], "label": [0, 0], "score": [1, 2]})
    result = evaluate(long)
    assert result["impressions"] == 0
    assert result[METRICS].isna().all()


# --- evaluate_by_group --------------------------------------------------------------------

def test_evaluate_by_group_filtre_les_candidats_par_groupe():
    long = pd.DataFrame({
        "impression_id": [1, 1, 1, 1, 2, 2],
        "label":         [1, 0, 0, 1, 1, 0],
        "score":         [1, 2, 3, 4, 1, 2],
        "group":         ["cold", "cold", "warm", "warm", "cold", "warm"],
    })
    result = evaluate_by_group(long, "group")
    assert set(result.index) == {"cold", "warm"}
    assert list(result.columns) == METRICS + ["impressions"]
    # cold, impression 1 : labels [1, 0], scores [1, 2] -> AUC 0
    # cold, impression 2 : un seul candidat (cliqué) dans le groupe -> ignorée
    assert result.loc["cold", "AUC"] == pytest.approx(0.0)
    assert result.loc["cold", "impressions"] == 1
    # warm, impression 1 : labels [0, 1], scores [3, 4] -> AUC 1
    # warm, impression 2 : un seul candidat (non cliqué) -> ignorée
    assert result.loc["warm", "AUC"] == pytest.approx(1.0)
    assert result.loc["warm", "impressions"] == 1
