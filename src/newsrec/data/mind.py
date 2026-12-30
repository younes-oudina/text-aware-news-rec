"""Lecture et mise en forme de MIND-small, découpé en train / valid / test.

Les fichiers bruts de data/ ne sont jamais modifiés : tout se fait en mémoire.

    data/small/train/behaviors.tsv, 9 – 13 novembre  ->  train
    data/small/train/behaviors.tsv, 14 novembre      ->  valid  (suivi pendant l'entraînement)
    data/small/dev/behaviors.tsv,   15 novembre      ->  test   (évalué une seule fois, à la fin)

En option, MIND-large (MIND entier, dans data/large/) : le même découpage, plus le test officiel
test/behaviors.tsv (16 – 22 novembre), sans étiquettes, noté seulement par Codabench (voir predict.py).

Utilisation :

    from newsrec.data.mind import DataConfig, load_mind
    data = load_mind(DataConfig(max_history=50))
    data.train, data.valid, data.test, data.news

Prétraitement et résumé en ligne de commande :

    uv run prepare-data --max-history 50 --sample-frac 0.1
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data"      # le data/ du projet : MIND et GloVe
# MIND-small par défaut ; MIND-large en option (bash scripts/download_data.sh large)
MIND_DIRS = {"small": DATA_DIR / "small", "large": DATA_DIR / "large"}
DEFAULT_DATA_DIR = MIND_DIRS["small"]
TRAIN_DAYS = range(9, 15)  # jours de novembre 2019 couverts par train/behaviors.tsv

NEWS_COLUMNS = ["news_id", "category", "subcategory", "title", "abstract", "url",
                "title_entities", "abstract_entities"]
BEHAVIOR_COLUMNS = ["impression_id", "user_id", "time", "history", "impressions"]
# lus comme du texte, même dans un morceau où tous les historiques sont vides (sinon : des nombres NaN)
BEHAVIOR_DTYPES = {"history": str, "impressions": str}


@dataclass
class DataConfig:
    """Paramètres réglables du chargement."""

    data_dir: Path = DEFAULT_DATA_DIR
    # Nombre de clics les plus récents gardés dans l'historique ; None = historique complet.
    max_history: int | None = 50
    # Jour de novembre 2019 (9 à 14) pris dans train/ pour la validation ; None = pas de validation.
    valid_day: int | None = 14
    # Retire du train les impressions dont l'historique est vide (jamais de valid ni de test).
    drop_empty_history: bool = False
    # Fraction des impressions gardée dans chaque ensemble, pour des essais rapides.
    sample_frac: float = 1.0
    seed: int = 0

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        if self.max_history is not None and self.max_history < 1:
            raise ValueError("max_history doit être None ou >= 1")
        if self.valid_day is not None and self.valid_day not in TRAIN_DAYS:
            raise ValueError(f"valid_day doit être None ou entre {TRAIN_DAYS[0]} et {TRAIN_DAYS[-1]}")
        if not 0 < self.sample_frac <= 1:
            raise ValueError("sample_frac doit être dans ]0, 1]")


class MindData(NamedTuple):
    news: pd.DataFrame          # une ligne par article, indexée par news_id
    train: pd.DataFrame         # une ligne par impression
    valid: pd.DataFrame | None  # None si valid_day est None
    test: pd.DataFrame


def read_news(data_dir: Path) -> pd.DataFrame:
    """Fusionne les news.tsv de train/, dev/ et test/ s'il existe (un article commun a le même contenu)."""
    splits = ["train", "dev"]
    if (data_dir / "test" / "news.tsv").exists():   # MIND-large : les articles du test officiel
        splits.append("test")
    frames = [pd.read_csv(data_dir / split / "news.tsv", sep="\t", names=NEWS_COLUMNS,
                          quoting=csv.QUOTE_NONE)
              for split in splits]
    news = pd.concat(frames).drop_duplicates("news_id").set_index("news_id")
    news["title"] = news["title"].str.split().str.join(" ")  # espaces multiples -> un seul
    news["abstract"] = news["abstract"].fillna("")
    return news[["category", "subcategory", "title", "abstract"]]


def read_behaviors(path: Path, max_history: int | None = None) -> pd.DataFrame:
    """Lit un behaviors.tsv et met en forme l'historique et les impressions.

    Colonnes renvoyées :
        impression_id, user_id, time
        history     liste des news_id cliqués avant la période, du plus ancien au plus récent
        candidates  liste des news_id affichés dans l'impression
        labels      liste de 0/1, alignée sur candidates (1 = cliqué ; -1 = inconnu, test officiel)
    """
    df = pd.read_csv(path, sep="\t", names=BEHAVIOR_COLUMNS, dtype=BEHAVIOR_DTYPES,
                     quoting=csv.QUOTE_NONE)
    return parse_behaviors(df, max_history)


def read_behaviors_by_chunk(path: Path, max_history: int | None = None, chunksize: int = 100_000):
    """Comme read_behaviors, par morceaux de chunksize impressions (le test officiel ne tient pas en mémoire)."""
    chunks = pd.read_csv(path, sep="\t", names=BEHAVIOR_COLUMNS, dtype=BEHAVIOR_DTYPES,
                         quoting=csv.QUOTE_NONE, chunksize=chunksize)
    for df in chunks:
        yield parse_behaviors(df, max_history)


def parse_behaviors(df: pd.DataFrame, max_history: int | None = None) -> pd.DataFrame:
    """Met en forme les colonnes brutes d'un behaviors.tsv (voir read_behaviors)."""
    df["time"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p")

    history = df["history"].fillna("").str.split()
    if max_history is not None:
        history = history.str[-max_history:]  # les clics les plus récents sont à la fin
    df["history"] = history

    # "N55689-1 N35729-0" -> candidates ["N55689", "N35729"], labels [1, 0]
    # test officiel de MIND-large, sans étiquettes : "N55689 N35729" -> labels [-1, -1]
    pairs = df.pop("impressions").str.split()
    df["candidates"] = pairs.apply(lambda ps: [p.split("-")[0] for p in ps])
    df["labels"] = pairs.apply(lambda ps: [int(p.split("-")[1]) if "-" in p else -1 for p in ps])
    return df


def to_long(behaviors: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par couple (impression, article affiché) : le format de l'évaluation."""
    long = (behaviors[["impression_id", "user_id", "time", "candidates", "labels"]]
            .explode(["candidates", "labels"])
            .rename(columns={"candidates": "news_id", "labels": "label"}))
    long["label"] = long["label"].astype(int)
    return long.reset_index(drop=True)


def build_news_index(news: pd.DataFrame) -> dict[str, int]:
    """news_id -> entier de 1 à len(news), dans l'ordre de `news` ; 0 est réservé au padding.

    La ligne i de la matrice des vecteurs de titres correspond à l'article d'indice i,
    et la ligne 0 est un vecteur nul.
    """
    return {news_id: i for i, news_id in enumerate(news.index, start=1)}


def load_mind(config: DataConfig | None = None) -> MindData:
    """Charge les articles et les trois ensembles train / valid / test."""
    config = config or DataConfig()
    news = read_news(config.data_dir)
    behaviors = read_behaviors(config.data_dir / "train" / "behaviors.tsv", config.max_history)
    test = read_behaviors(config.data_dir / "dev" / "behaviors.tsv", config.max_history)

    if config.valid_day is None:
        train, valid = behaviors, None
    else:
        is_valid = behaviors["time"].dt.day == config.valid_day
        train, valid = behaviors[~is_valid], behaviors[is_valid]

    if config.drop_empty_history:
        train = train[train["history"].str.len() > 0]

    def finish(df):
        if df is None:
            return None
        if config.sample_frac < 1:
            df = df.sample(frac=config.sample_frac, random_state=config.seed).sort_index()
        return df.reset_index(drop=True)

    return MindData(news, finish(train), finish(valid), finish(test))


def summary(data: MindData) -> pd.DataFrame:
    """Quelques chiffres par ensemble, pour vérifier le chargement."""
    rows = {}
    for name in ("train", "valid", "test"):
        df = getattr(data, name)
        if df is None:
            continue
        n_cand = df["candidates"].str.len()
        n_click = df["labels"].apply(sum)
        n_hist = df["history"].str.len()
        rows[name] = {
            "du": df["time"].min().strftime("%d/%m %H:%M"),
            "au": df["time"].max().strftime("%d/%m %H:%M"),
            "impressions": len(df),
            "utilisateurs": df["user_id"].nunique(),
            "clics": int(n_click.sum()),
            "candidats (médiane)": float(n_cand.median()),
            "historique (moyenne)": round(float(n_hist.mean()), 1),
            "historique vide": f"{(n_hist == 0).mean():.1%}",
        }
    return pd.DataFrame(rows)


def _none_or(cast):
    return lambda value: None if value.lower() == "none" else cast(value)


def main():
    defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Prépare MIND-small (lecture, mise en forme, découpage) et résume train / valid / test.")
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--max-history", type=_none_or(int), default=defaults.max_history,
                        help="clics gardés dans l'historique, ou 'none' pour tout garder")
    parser.add_argument("--valid-day", type=_none_or(int), default=defaults.valid_day,
                        help="jour de novembre (9 à 14) pour la validation, ou 'none'")
    parser.add_argument("--drop-empty-history", action="store_true")
    parser.add_argument("--sample-frac", type=float, default=defaults.sample_frac)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    config = DataConfig(**vars(parser.parse_args()))

    print("Configuration :", {k: str(v) for k, v in asdict(config).items()}, "\n")
    data = load_mind(config)
    print(f"Articles : {len(data.news):,}\n")
    print(summary(data).to_string())


if __name__ == "__main__":
    main()
