# text-aware-news-rec
Text-aware news recommendation for articles with few or no clicks, on MIND-small.

**Données** : MIND ([site officiel](https://msnews.github.io/)). Wu et al. (2020), [*MIND: A Large-scale Dataset for News Recommendation*](https://aclanthology.org/2020.acl-main.331/), ACL.

## Structure

```
text-aware-news-rec/
├── configs/        # un YAML par modèle
├── data/           # MIND-small,
├── scripts/        # téléchargement des données, embeddings des titres
├── src/newsrec/    # prétraitement, modèles, entraînement, évaluation, métriques
├── tests/
├── notebooks/      # EDA, analyse des résultats
├── results/        # tableaux et figures
└── report/         # rapport LaTeX
```

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/younes-oudina/text-aware-news-rec.git && cd text-aware-news-rec
uv sync                         # crée .venv et installe les dépendances
bash scripts/download_data.sh   # télécharge MIND-small dans data/
uv run prepare-data             # prétraitement : train / valid / test + résumé
```

## Prétraitement

Le prétraitement se fait en mémoire, au chargement : les fichiers de `data/` ne sont jamais modifiés et aucun fichier intermédiaire n'est écrit. La commande ci-dessus lance ce prétraitement et affiche un résumé des trois ensembles ; les modèles appellent la même fonction (`load_mind`) au début de leur entraînement.

| Ensemble | Source | Période | Rôle |
|---|---|---|---|
| train | `data/train/` | 9 – 13 nov. 2019 | entraînement |
| valid | `data/train/` | 14 nov. 2019 | suivi pendant l'entraînement |
| test | `data/dev/` | 15 nov. 2019 | évaluation finale, une seule fois |

Paramètres réglables (`DataConfig` dans `src/newsrec/data/mind.py`, ou options de la commande) :

| Option | Défaut | Effet |
|---|---|---|
| `--max-history` | `50` | clics les plus récents gardés dans l'historique (`none` = tout) |
| `--valid-day` | `14` | jour de novembre pris dans `data/train/` pour la validation (`none` = pas de validation) |
| `--drop-empty-history` | désactivé | retire du train les impressions sans historique |
| `--sample-frac` | `1.0` | fraction des impressions gardée, pour des essais rapides |
| `--seed` | `0` | graine du sous-échantillonnage |

```bash
uv run prepare-data --max-history 100 --sample-frac 0.1
```

## Entraînement

`uv run train` charge les données, entraîne le modèle (`fit`, dans `src/newsrec/train.py`) en gardant la meilleure époque sur valid, puis affiche les métriques sur valid ([AUC, MRR, nDCG : explications](src/newsrec/metrics.md)), en tout et par groupe de popularité des articles. Une barre de progression par époque affiche la perte et l'AUC sur valid.

```bash
uv run train --model subcategory --epochs 3 --lr 1e-2   # modèle par sous-catégorie
uv run train --model popularity                         # baseline : rien à entraîner
uv run train --sample-frac 0.1 --epochs 1               # essai rapide sur 10 % des données
uv run train --help                                     # toutes les options
```

`--test` évalue aussi sur le test : à ne faire qu'une fois, à la fin, avec les réglages choisis sur valid.

Chaque lancement est enregistré dans son propre dossier (`--no-save` pour ne rien enregistrer) :

```
results/subcategory_20261225-145519/
├── config.json    # les réglages du lancement
├── history.csv    # une ligne par époque : perte + métriques sur valid
├── valid.csv      # métriques sur valid, en tout et par groupe de popularité (test.csv avec --test)
└── model.pt       # poids de la meilleure époque (ignoré par git)
```

Si l'entraînement est coupé (Ctrl+C, coupure, mise en veille), il reprend au début de l'époque interrompue, avec les réglages enregistrés dans `config.json` : un point de reprise (`checkpoint.pt`) est écrit après chaque époque, puis supprimé à la fin.

```bash
uv run train --resume results/subcategory_20261225-145519
```

Pour recharger un modèle entraîné :

```python
from newsrec.train import load_model
model = load_model("results/subcategory_20261225-145519", data, news_index)
```

**Notebook** : `notebooks/03_training.ipynb` fait la même boucle pas à pas et compare les modèles sur valid (sans rien enregistrer).

**Modèles** : le code est dans `src/newsrec/models/` (un fichier par modèle) ; les modèles entraînés sont dans `results/<modèle>_<date>/model.pt`. Pour en ajouter un : l'écrire dans `src/newsrec/models/<nom>.py`, l'exporter dans `models/__init__.py`, puis l'ajouter à `MODELS` et `build_model` dans `train.py` (et au dictionnaire `models` du notebook 03).

## Utilisation

```bash
uv run python <script>.py    # exécuter dans l'environnement
uv run pytest                # lancer les tests
uv add <paquet>              # ajouter une dépendance
```
