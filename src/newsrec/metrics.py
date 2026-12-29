"""Métriques d'évaluation de MIND : AUC, MRR, nDCG@5, nDCG@10 (explications : metrics.md).

Les tests de tests/test_metrics.py décrivent le comportement attendu :

    uv run pytest tests/test_metrics.py

Conventions (celles du script officiel de MIND, voir notebooks/01_exploration_mind.ipynb, § 7.2) :
- les métriques se calculent pour une impression, puis se moyennent sur les impressions ;
- labels : 1 = cliqué, 0 = non cliqué ; scores : plus grand = classé plus haut ;
- l'AUC compte une égalité de score pour 1/2 ; pour MRR et nDCG, les égalités sont
  départagées au hasard (ranked_labels), sinon l'ordre du fichier fausserait le résultat.

Les entrées `labels` et `scores` peuvent être des listes ou des tableaux numpy à une dimension.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["AUC", "MRR", "nDCG@5", "nDCG@10"]


# --- une impression ----------------------------------------------------------------------

def auc(labels, scores) -> float:
    """Probabilité qu'un article cliqué ait un score plus élevé qu'un article non cliqué.

        AUC = 1 / (|P| |N|) · Σ_{i ∈ P} Σ_{j ∈ N} ( 1[s_i > s_j] + ½ · 1[s_i = s_j] )

    où P = cliqués, N = non cliqués. Un classement parfait donne 1, l'inverse 0, le hasard 0,5.

    Lève ValueError s'il n'y a aucun cliqué ou aucun non-cliqué.
    """

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)

    mask = (labels == 1)
    pos = scores[mask]
    neg = scores[~mask]

    p = pos.size
    n = neg.size
    if p == 0 or n == 0:
        raise ValueError("il faut au moins un cliqué et un non-cliqué")

    x = pos[:, None] > neg[None, :]    # (p, n) : 1[s_i > s_j] pour tous les couples
    y = pos[:, None] == neg[None, :]   # (p, n) : 1[s_i = s_j]

    z = (x + 0.5 * y).sum()

    result = (1/(p*n))*z

    return float(result)


def ranked_labels(labels, scores, rng: np.random.Generator | None = None) -> np.ndarray:
    """Renvoie les étiquettes dans l'ordre des scores décroissants.

    Les égalités de score sont départagées au hasard avec `rng` ;
    si rng vaut None, utiliser np.random.default_rng(0).

    Exemple : labels [0, 1, 0, 0, 1], scores [0.9, 0.8, 0.3, 0.2, 0.5]  ->  [0, 1, 1, 0, 0]

    Indice : np.lexsort trie selon plusieurs clés (la dernière clé est la principale).
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)

    # 1. on mélange les candidats au hasard
    shuffle = rng.permutation(len(scores))
    labels = labels[shuffle]
    scores = scores[shuffle]

    # 2. on trie par score décroissant ; "stable" garde l'ordre du mélange
    #    entre deux scores égaux, donc les égalités sont départagées au hasard
    order = np.argsort(-scores, kind="stable")

    return labels[order]


def mrr(ranked) -> float:
    """MRR d'une impression, à partir des étiquettes déjà classées (sortie de ranked_labels).

        MRR = 1/|P| · Σ_{i ∈ P} 1 / rang(i)        (rang à partir de 1)

    Définition de MIND : moyenne sur TOUS les cliqués, pas seulement le premier.
    Exemple : [0, 1, 1, 0, 0]  ->  (1/2 + 1/3) / 2 = 5/12

    Lève ValueError s'il n'y a aucun cliqué.
    """
    ranked = np.asarray(ranked)

    p = ranked.sum()                       # nombre de cliqués
    if p == 0:
        raise ValueError("aucun article cliqué")

    ranks = np.arange(1, len(ranked) + 1)  # [1, 2, 3, …] : le rang de chaque position
    clicked_ranks = ranks[ranked == 1]     # les rangs des cliqués, ex. [2, 3]

    z = (1 / clicked_ranks).sum()          # 1/2 + 1/3

    result = (1/p)*z

    return float(result)


def ndcg(ranked, k: int) -> float:
    """nDCG@k d'une impression, à partir des étiquettes déjà classées.

        DCG@k  = Σ_{r=1}^{k} y_(r) / log2(r + 1)
        nDCG@k = DCG@k / DCG@k du classement idéal (tous les cliqués en tête)

    Si l'impression a moins de k candidats, on les prend tous.
    Exemple : [0, 1, 1, 0, 0], k = 5  ->  (1/log2 3 + 1/log2 4) / (1/log2 2 + 1/log2 3) ≈ 0,693

    Lève ValueError s'il n'y a aucun cliqué.
    """
    ranked = np.asarray(ranked)

    p = ranked.sum()                                     # nombre de cliqués
    if p == 0:
        raise ValueError("aucun article cliqué")

    ranks = np.arange(1, len(ranked) + 1)                # [1, 2, 3, …]
    clicked_ranks = ranks[ranked == 1]                   # rangs des cliqués, ex. [2, 3]
    clicked_ranks = clicked_ranks[clicked_ranks <= k]    # on ne garde que ceux du top k

    dcg = (1 / np.log2(clicked_ranks + 1)).sum()         # 1/log2(3) + 1/log2(4)

    ideal_ranks = np.arange(1, min(p, k) + 1)            # idéal : les cliqués aux rangs 1, 2, …
    idcg = (1 / np.log2(ideal_ranks + 1)).sum()          # 1/log2(2) + 1/log2(3)

    result = dcg / idcg

    return float(result)


def impression_metrics(labels, scores, rng: np.random.Generator | None = None) -> dict[str, float]:
    """Les quatre métriques d'une impression, sous la forme {"AUC": …, "MRR": …, "nDCG@5": …, "nDCG@10": …}.

    MRR, nDCG@5 et nDCG@10 utilisent le MÊME classement (un seul appel à ranked_labels).

    Lève ValueError si labels et scores n'ont pas la même longueur.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)

    if len(labels) != len(scores):
        raise ValueError("labels et scores n'ont pas la même longueur")

    ranked = ranked_labels(labels, scores, rng)   # un seul classement pour MRR et nDCG

    result = {
        "AUC": auc(labels, scores),
        "MRR": mrr(ranked),
        "nDCG@5": ndcg(ranked, 5),
        "nDCG@10": ndcg(ranked, 10),
    }

    return result


# --- tout un ensemble (valid ou test) ------------------------------------------------------

def evaluate(long: pd.DataFrame, score_col: str = "score", seed: int = 0) -> pd.Series:
    """Moyenne des métriques sur toutes les impressions d'une table au format long.

    long : une ligne par couple (impression, candidat), avec au moins les colonnes
           impression_id, label et score_col (format de newsrec.data.mind.to_long,
           auquel le modèle a ajouté une colonne de scores).

    - Une impression n'est comptée que si elle a au moins un cliqué ET au moins un non-cliqué.
    - L'ordre des lignes ne doit pas changer le résultat.
    - Les égalités sont départagées avec np.random.default_rng(seed) : même seed, même résultat.

    Renvoie une Series d'index METRICS + ["impressions"] (nombre d'impressions comptées).
    Si aucune impression n'est comptée : métriques à NaN et impressions = 0.
    """
    rng = np.random.default_rng(seed)

    # 1. on range les lignes dans un ordre fixe (impression, puis score, puis étiquette) :
    #    mélanger les lignes en entrée ne change donc pas le résultat
    long = long.sort_values(["impression_id", score_col, "label"], kind="stable")

    # 2. les métriques de chaque impression
    rows = []
    for _, impression in long.groupby("impression_id"):
        labels = impression["label"].to_numpy()
        scores = impression[score_col].to_numpy()

        p = labels.sum()          # nombre de cliqués
        n = len(labels) - p       # nombre de non-cliqués
        if p == 0 or n == 0:
            continue              # impression ignorée

        rows.append(impression_metrics(labels, scores, rng))

    # 3. la moyenne sur les impressions
    if len(rows) == 0:
        result = pd.Series(np.nan, index=METRICS)
    else:
        result = pd.DataFrame(rows).mean()   # une ligne par impression -> moyenne par colonne

    result["impressions"] = len(rows)

    return result


def evaluate_by_group(long: pd.DataFrame, group_col: str, score_col: str = "score",
                      seed: int = 0) -> pd.DataFrame:
    """evaluate séparément pour chaque valeur de group_col (par exemple un groupe de popularité).

    Pour un groupe, on ne garde dans chaque impression que les candidats de ce groupe,
    puis on applique evaluate (les impressions sans cliqué ou sans non-cliqué dans le
    groupe sont donc ignorées).

    Renvoie un DataFrame : une ligne par valeur de group_col, colonnes METRICS + ["impressions"].
    """
    rows = {}
    for group, part in long.groupby(group_col, observed=True):   # sans les groupes vides, avec tout pandas
        # part : seulement les candidats de ce groupe, dans chaque impression
        rows[group] = evaluate(part, score_col, seed)

    result = pd.DataFrame(rows).T                        # une ligne par groupe
    result["impressions"] = result["impressions"].astype(int)
    result.index.name = group_col

    return result
