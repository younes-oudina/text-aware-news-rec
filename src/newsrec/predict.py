"""Prédictions sur le test officiel de MIND-large (16 – 22 novembre, sans étiquettes), pour Codabench.

Le test officiel n'a pas d'étiquettes : seul le classement officiel le note (AUC, MRR, nDCG@5,
nDCG@10, en tout), à partir d'un fichier prediction.zip à y envoyer :
https://www.codabench.org/competitions/13967/

prediction.zip contient prediction.txt : une ligne par impression, dans l'ordre du fichier, avec le
rang de chaque candidat (1 = le premier recommandé), dans l'ordre où ils sont affichés :

    1 [3,1,2]

En ligne de commande (pour un modèle entraîné sur MIND-large : uv run train --mind large) :

    uv run predict fastformer_20270105-101010

Ou depuis Python (le notebook 03) : predict_run("results/fastformer_20270105-101010", data, news_index)
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm   # texte dans le terminal, barre graphique dans un notebook (Colab, Jupyter)

from newsrec.data.mind import (MIND_DIRS, DataConfig, MindData, build_news_index, load_mind,
                               read_behaviors_by_chunk)
from newsrec.device import get_device
from newsrec.evaluate import score_impressions
from newsrec.train import RESULTS_DIR, find_run, load_model, short

CODABENCH = "https://www.codabench.org/competitions/13967/"
NO_HYBRID = ("le modèle hybride a besoin des clics reçus par chaque article juste avant l'affichage, et le test "
             "officiel les cache : envoyer plutôt son modèle de texte")


def ranks(scores) -> np.ndarray:
    """Rang de chaque candidat : 1 = le meilleur score (égalité : le premier affiché passe devant)."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)

    order = np.argsort(-scores, kind="stable")     # positions du meilleur au moins bon
    result = np.empty(n, dtype=int)
    result[order] = np.arange(1, n + 1)            # ex. scores [0.1, 0.9, 0.5] -> rangs [3, 1, 2]
    return result


def write_predictions(model: nn.Module, behaviors_path: Path, news_index: dict[str, int],
                      out_path: Path, max_history: int | None = 50, chunksize: int = 100_000,
                      desc: str | None = "predict") -> int:
    """Écrit prediction.zip pour les impressions de behaviors_path ; renvoie le nombre d'impressions."""
    with open(behaviors_path, "rb") as f:
        n_impressions = sum(1 for _ in f)          # une ligne par impression, pour la barre
    bar = tqdm(total=n_impressions, desc=desc, unit="impression", mininterval=0.5,
               disable=desc is None)

    n = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        with io.TextIOWrapper(z.open("prediction.txt", "w"), encoding="utf-8") as f:
            # par morceaux : les 2,4 millions d'impressions du test officiel ne tiennent pas en mémoire
            for behaviors in read_behaviors_by_chunk(behaviors_path, max_history, chunksize):
                long = score_impressions(model, behaviors, news_index, bar=bar)   # une ligne par candidat

                # les scores de chaque impression, dans l'ordre des candidats
                lengths = behaviors["candidates"].str.len().to_numpy()
                scores = np.split(long["score"].to_numpy(), np.cumsum(lengths)[:-1])

                for impression_id, s in zip(behaviors["impression_id"], scores):
                    line = ",".join(str(r) for r in ranks(s))
                    f.write(f"{impression_id} [{line}]\n")
                n += len(behaviors)
    bar.close()
    return n


def predict_run(run_dir: str | Path, data: MindData, news_index: dict[str, int],
                data_dir: Path = MIND_DIRS["large"], device: str | torch.device = "cpu") -> Path:
    """Recharge le modèle d'un lancement et écrit prediction.zip (test officiel) dans son dossier."""
    run_dir = Path(run_dir)
    behaviors_path = data_dir / "test" / "behaviors.tsv"
    if not behaviors_path.exists():
        raise FileNotFoundError(f"pas de test officiel dans {short(data_dir)} : il n'existe que pour "
                                f"MIND-large (bash scripts/download_data.sh large)")

    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    if config["model"] == "hybrid":
        raise ValueError(NO_HYBRID)
    model = load_model(run_dir, data, news_index).to(device)

    out_path = run_dir / "prediction.zip"
    write_predictions(model, behaviors_path, news_index, out_path, config.get("max_history", 50))
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Écrit les prédictions d'un modèle entraîné sur MIND-large "
                                                 "pour le test officiel (prediction.zip, à envoyer sur Codabench).")
    parser.add_argument("run", help="un modèle (son dernier lancement), ex. fastformer, "
                                    "ou un dossier de results/, ex. fastformer_20270105-101010")
    parser.add_argument("--device", default="auto",
                        help="auto (le GPU s'il y en a un, sinon le CPU), cpu, cuda ou cuda:1…")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="dossier où chercher les lancements")
    args = parser.parse_args()

    # 0. le lancement et ses réglages : il doit avoir été entraîné sur MIND-large
    try:
        run_dir = find_run(args.run, args.results_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    mind = config.get("mind", "small")
    if mind != "large":
        parser.error(f"{short(run_dir)} a été entraîné sur MIND-{mind} : le test officiel est celui de "
                     f"MIND-large (uv run train --mind large)")
    if config["model"] == "hybrid":
        parser.error(NO_HYBRID)
    print(f"lancement : {short(run_dir)}")

    # 1. les données du lancement : il faut ses articles et son train pour recréer le modèle
    data = load_mind(DataConfig(data_dir=MIND_DIRS[mind], max_history=config.get("max_history", 50)))
    news_index = build_news_index(data.news)

    # 2. les prédictions, sur le CPU ou le GPU
    device = get_device(args.device)
    print(f"device : {device}")
    try:
        out_path = predict_run(run_dir, data, news_index, MIND_DIRS[mind], device)
    except FileNotFoundError as error:
        parser.error(str(error))
    print(f"\nenregistré dans {short(out_path)} ; à envoyer sur {CODABENCH}")


if __name__ == "__main__":
    main()
