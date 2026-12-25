# Métriques d'évaluation

Les quatre métriques officielles de MIND, celles du [classement du site](https://msnews.github.io/) : **AUC**, **MRR**, **nDCG@5** et **nDCG@10**. Le code est dans [`metrics.py`](metrics.py) et les tests dans [`tests/test_metrics.py`](../../tests/test_metrics.py).

## Principe

Une *impression* est la liste des articles montrés à un utilisateur, chacun avec son étiquette : cliqué (1) ou non (0). Le modèle donne un score à chaque article, et un bon modèle classe les articles cliqués avant les autres. Chaque métrique se calcule **pour une impression**, puis on fait la **moyenne sur les impressions**.

## Exemple

Une impression de 5 articles :

| article | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|
| cliqué | 0 | 1 | 0 | 0 | 1 |
| score | 0,9 | 0,8 | 0,3 | 0,2 | 0,5 |

Classés par score décroissant : c1, c2, c5, c3, c4. Les deux articles cliqués sont aux rangs 2 et 3.

| Métrique | Ce qu'elle mesure | Exemple | Hasard |
|---|---|---|---|
| AUC | probabilité qu'un article cliqué ait un meilleur score qu'un non cliqué | 4 paires bien rangées sur 6 = 0,667 | 0,5 |
| MRR | inverse du rang des articles cliqués, en moyenne | (1/2 + 1/3) / 2 = 0,417 | dépend du nombre d'articles |
| nDCG@k | si les articles cliqués sont dans les k premiers, et à quel rang | 0,693 (nDCG@5 = nDCG@10 ici, car il n'y a que 5 articles) | dépend du nombre d'articles |

## Formules

On note P les articles cliqués, N les non cliqués, $s_i$ le score de l'article $i$ et $\mathrm{rang}(i)$ sa position quand on trie par score décroissant (en partant de 1).

**AUC.** Une égalité de score compte pour ½.

$$\mathrm{AUC} = \frac{1}{|P|\,|N|} \sum_{i \in P} \sum_{j \in N} \Big( \mathbb{1}[s_i > s_j] + \tfrac{1}{2}\,\mathbb{1}[s_i = s_j] \Big)$$

**MRR.** MIND fait la moyenne sur **tous** les articles cliqués, pas seulement sur le premier comme le MRR classique.

$$\mathrm{MRR} = \frac{1}{|P|} \sum_{i \in P} \frac{1}{\mathrm{rang}(i)}$$

**nDCG@k.** Un article cliqué au rang $r \le k$ rapporte $1/\log_2(r+1)$. On divise ce total par le meilleur total possible, obtenu quand tous les articles cliqués sont en tête : 1 veut donc dire un classement parfait. Le projet utilise $k = 5$ et $k = 10$.

$$\mathrm{DCG@}k = \sum_{r=1}^{k} \frac{y_{(r)}}{\log_2(r + 1)}, \qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{DCG@}k \text{ du classement idéal}}$$

Dans l'exemple : $\dfrac{1/\log_2 3 + 1/\log_2 4}{1/\log_2 2 + 1/\log_2 3} = \dfrac{1{,}131}{1{,}631} \approx 0{,}693$.

## Conventions

Ce sont celles du script officiel de MIND (voir le [notebook 01](../../notebooks/01_exploration_mind.ipynb), § 7.2).

- **Égalités de score.** Pour MRR et nDCG, les égalités sont départagées au hasard, avec une graine fixe : même graine, mêmes résultats (`ranked_labels`). Sinon, l'ordre du fichier déciderait du classement. C'est fréquent : la popularité, par exemple, donne le même score à tous les articles jamais cliqués. L'AUC n'a pas ce problème, puisqu'elle compte une égalité pour ½.
- **Impressions ignorées.** Une impression sans article cliqué, ou sans article non cliqué, ne permet pas de calculer ces métriques. `evaluate` la saute, et la colonne `impressions` donne le nombre d'impressions gardées.
- **Ordre des lignes.** Mélanger les lignes de la table ne change pas le résultat.

## Par groupe de popularité

`evaluate_by_group` refait le calcul pour chaque groupe d'articles, définis par leur nombre de clics dans le train : 0, 1–5, 6–20, 21–100, > 100. Dans chaque impression, on ne garde que les candidats du groupe. Le groupe « 0 » (articles jamais cliqués) est celui que le projet cherche à améliorer : la popularité y vaut exactement 0,5, et seul le contenu peut départager ces articles.

On compare les modèles **à l'intérieur** d'un groupe, pas les groupes entre eux. Le nombre de candidats par impression change d'un groupe à l'autre, et le niveau de MRR et de nDCG change avec lui : au hasard, nDCG@10 vaut environ 0,33 dans le groupe « 0 » et 0,57 dans « 1–5 ».

## Repères sur le dev de MIND-small

| Modèle | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| NRMS (vecteurs de mots GloVe) | 0,6563 | 0,3096 | 0,3413 | 0,4052 |
| NRMS + BERT | 0,6860 | 0,3297 | 0,3655 | 0,4278 |
| MINER | 0,6961 | 0,3397 | 0,3762 | 0,4390 |

Ces chiffres viennent de MINER (Li et al., 2022), table 2. Les références sans apprentissage atteignent : hasard 0,50, popularité 0,525 et affinité de catégorie 0,598 d'AUC (notebook 01, § 7.3).

## Utilisation

```python
from newsrec.metrics import evaluate, impression_metrics

impression_metrics([0, 1, 0, 0, 1], [0.9, 0.8, 0.3, 0.2, 0.5])
# AUC 0,667 · MRR 0,417 · nDCG@5 0,693 · nDCG@10 0,693

evaluate(long)   # long : une ligne par (impression, candidat), colonnes impression_id, label, score
```

En pratique, `evaluate_model` (dans [`evaluate.py`](evaluate.py)) calcule les scores du modèle puis appelle ces fonctions, sur l'ensemble des impressions et par groupe.
