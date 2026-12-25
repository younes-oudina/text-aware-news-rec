# text-aware-news-rec
Text-aware news recommendation for articles with few or no clicks, on MIND-small.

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

## Utilisation

```bash
uv run python <script>.py    # exécuter dans l'environnement
uv run pytest                # lancer les tests
uv add <paquet>              # ajouter une dépendance
```
