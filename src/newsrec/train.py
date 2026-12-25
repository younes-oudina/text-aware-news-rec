"""Entraînement d'un modèle sur le train, avec suivi sur valid après chaque époque.

La même boucle sert à tous les modèles : model(history, history_mask, candidates) -> (B, C).

    torch.manual_seed(0)
    model = ...
    history = fit(model, data.train, data.valid, news_index, epochs=3, lr=1e-3)

En ligne de commande (entraînement, évaluation sur valid, enregistrement dans results/) :

    uv run train --model subcategory --epochs 3 --lr 1e-2

Reprendre un entraînement interrompu (il repart au début de l'époque coupée) :

    uv run train --resume results/subcategory_20261225-143005

Recharger un modèle enregistré :

    model = load_model("results/subcategory_20261225-143005", data, news_index)
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from newsrec.data.mind import DataConfig, MindData, build_news_index, load_mind
from newsrec.data.sampling import TrainDataset
from newsrec.evaluate import evaluate_model, train_clicks
from newsrec.metrics import METRICS
from newsrec.models import PopularityModel, SubcategoryModel

MODELS = ["popularity", "subcategory"]
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def softmax_loss(scores: torch.Tensor) -> torch.Tensor:
    """Entropie croisée avec le positif en colonne 0 (avec 1 seul négatif, c'est la perte BPR)."""
    target = torch.zeros(len(scores), dtype=torch.long)   # le positif est toujours en colonne 0
    return F.cross_entropy(scores, target)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    bar: tqdm | None = None) -> float:
    """Une passe sur tout le train ; renvoie la perte moyenne des batchs."""
    model.train()

    losses = []
    for batch in loader:
        scores = model(batch["history"], batch["history_mask"], batch["candidates"])   # (B, K+1)
        loss = softmax_loss(scores)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if bar is not None:                                 # barre de progression : un batch de plus
            bar.set_postfix_str(f"loss={sum(losses) / len(losses):.4f}", refresh=False)
            bar.update(1)

    return float(np.mean(losses))


def fit(model: nn.Module, train: pd.DataFrame, valid: pd.DataFrame | None,
        news_index: dict[str, int], epochs: int = 3, batch_size: int = 128, lr: float = 1e-3,
        n_negatives: int = 4, history_length: int | None = None, seed: int = 0,
        verbose: bool = True, checkpoint: str | Path | None = None) -> pd.DataFrame:
    """Entraîne le modèle et revient à la meilleure époque sur valid (AUC) ; renvoie l'historique.

    checkpoint : fichier de reprise écrit après chaque époque ; s'il existe déjà, l'entraînement
    reprend après la dernière époque terminée, exactement comme s'il n'avait pas été coupé.
    """
    torch.manual_seed(seed)   # même mélange des batchs et mêmes négatifs à chaque lancement

    dataset = TrainDataset(train, news_index, n_negatives, history_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    rows = []
    best_auc = -1.0
    best_state = None
    first_epoch = 1

    # reprise : on recharge tout ce qu'il faut pour continuer à l'identique
    if checkpoint is not None and Path(checkpoint).exists():
        state = torch.load(checkpoint)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])   # Adam garde des moyennes des gradients
        rows = state["rows"]
        best_auc = state["best_auc"]
        best_state = state["best_state"]
        torch.set_rng_state(state["rng"])               # mêmes batchs et mêmes négatifs ensuite
        first_epoch = state["epoch"] + 1
        if verbose:
            print(f"resumed after epoch {state['epoch']}")

    for epoch in range(first_epoch, epochs + 1):
        # une barre par époque : la perte pendant l'entraînement, puis l'AUC sur valid à la fin
        bar = tqdm(total=len(loader), desc=f"epoch {epoch}/{epochs}", unit="batch",
                   mininterval=0.5, disable=not verbose)
        row = {"epoch": epoch, "loss": train_one_epoch(model, loader, optimizer, bar)}

        if valid is not None:
            metrics = evaluate_model(model, valid, news_index, history_length=history_length,
                                     desc="valid" if verbose else None, leave=False)
            for m in METRICS:
                row[m] = float(metrics.loc["tous", m])

            # meilleure époque jusqu'ici (en cas d'égalité, la plus récente) : on garde ses poids
            if row["AUC"] >= best_auc:
                best_auc = row["AUC"]
                best_state = copy.deepcopy(model.state_dict())

        rows.append(row)

        # point de reprise : l'état complet de l'entraînement à la fin de cette époque
        if checkpoint is not None:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rows": rows,
                "best_auc": best_auc,
                "best_state": best_state,
                "rng": torch.get_rng_state(),
            }, checkpoint)

        summary = f"loss={row['loss']:.4f}"
        if valid is not None:
            summary += f", valid AUC={row['AUC']:.4f}"
        bar.set_postfix_str(summary)
        bar.close()

    if best_state is not None:
        model.load_state_dict(best_state)   # on revient aux poids de la meilleure époque

    return pd.DataFrame(rows).set_index("epoch")


def build_model(name: str, data: MindData, news_index: dict[str, int]) -> nn.Module:
    """Crée le modèle `name` ("popularity" ou "subcategory")."""
    if name == "popularity":
        return PopularityModel(train_clicks(data.train), news_index)
    if name == "subcategory":
        return SubcategoryModel(data.news, news_index)
    raise ValueError(f"modèle inconnu : {name} (choix : {', '.join(MODELS)})")


def save_run(run_dir: str | Path, config: dict, model: nn.Module,
             history: pd.DataFrame | None = None,
             results: dict[str, pd.DataFrame] | None = None) -> Path:
    """Enregistre un lancement : config.json, model.pt, history.csv et un CSV par résultat."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)       # les réglages

    torch.save(model.state_dict(), run_dir / "model.pt")       # les poids

    if history is not None:
        history.to_csv(run_dir / "history.csv")                 # une ligne par époque

    if results is not None:
        for name, table in results.items():
            table.to_csv(run_dir / f"{name}.csv")               # ex. valid.csv, test.csv

    return run_dir


def load_model(run_dir: str | Path, data: MindData, news_index: dict[str, int]) -> nn.Module:
    """Recrée le modèle d'un lancement enregistré par save_run et recharge ses poids."""
    run_dir = Path(run_dir)

    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    model = build_model(config["model"], data, news_index)
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    return model


def main():
    parser = argparse.ArgumentParser(description="Entraîne un modèle sur le train, puis l'évalue sur valid (et sur test avec --test).")
    parser.add_argument("--model", choices=MODELS, default="subcategory")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-negatives", type=int, default=4)
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="fraction des impressions gardée, pour un essai rapide")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", action="store_true",
                        help="évalue aussi sur le test (une seule fois, à la fin du projet)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="dossier où chaque lancement crée son sous-dossier")
    parser.add_argument("--no-save", action="store_true",
                        help="n'enregistre rien (et donc pas de reprise possible)")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="reprend un entraînement interrompu, avec les réglages de son config.json")
    args = parser.parse_args()

    # 0. le dossier du lancement et ses réglages
    if args.resume is not None:
        run_dir = args.resume
        with open(run_dir / "config.json", encoding="utf-8") as f:
            config = json.load(f)                  # les réglages du lancement interrompu
        print(f"reprise de {short(run_dir)}")
    else:
        now = datetime.now()
        config = {k: v for k, v in vars(args).items()
                  if k not in ("results_dir", "no_save", "resume")}
        config["date"] = now.isoformat(timespec="seconds")
        run_dir = None
        if not args.no_save:
            # créé dès le départ, pour pouvoir reprendre si l'entraînement est coupé
            run_dir = args.results_dir / f"{config['model']}_{now:%Y%m%d-%H%M%S}"
            run_dir.mkdir(parents=True)
            with open(run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
    checkpoint = None if run_dir is None else run_dir / "checkpoint.pt"

    # 1. les données
    data_config = DataConfig(max_history=config["max_history"], sample_frac=config["sample_frac"],
                             seed=config["seed"])
    data = load_mind(data_config)
    news_index = build_news_index(data.news)
    clicks = train_clicks(data.train)   # pour les groupes de popularité

    # 2. le modèle
    torch.manual_seed(config["seed"])
    model = build_model(config["model"], data, news_index)

    # 3. l'entraînement (la popularité n'a rien à entraîner)
    history = None
    if len(list(model.parameters())) > 0:
        try:
            history = fit(model, data.train, data.valid, news_index, epochs=config["epochs"],
                          batch_size=config["batch_size"], lr=config["lr"],
                          n_negatives=config["n_negatives"], seed=config["seed"],
                          checkpoint=checkpoint)
        except KeyboardInterrupt:                  # Ctrl+C : on dit comment reprendre
            if run_dir is not None:
                print(f"\ninterrompu ; pour reprendre : uv run train --resume {short(run_dir)}")
            raise SystemExit(1)

    # 4. l'évaluation, en tout et par groupe de popularité
    results = {"valid": evaluate_model(model, data.valid, news_index, clicks, desc="valid")}
    if config["test"]:
        results["test"] = evaluate_model(model, data.test, news_index, clicks, desc="test")
    for name, table in results.items():
        print(f"\n{name} :")
        print(table.round(4).to_string())

    # 5. l'enregistrement dans results/<modèle>_<date>/
    if run_dir is not None:
        save_run(run_dir, config, model, history, results)
        if checkpoint.exists():
            checkpoint.unlink()                    # entraînement terminé : plus besoin de reprise
        print(f"\nenregistré dans {short(run_dir)}")


def short(path: Path) -> Path:
    """Chemin relatif au dossier courant quand c'est possible (plus court à l'affichage)."""
    path = Path(path).resolve()
    if path.is_relative_to(Path.cwd()):
        return path.relative_to(Path.cwd())
    return path


if __name__ == "__main__":
    main()
