"""Entraînement d'un modèle sur le train, avec suivi sur valid après chaque époque.

La même boucle sert à tous les modèles : model(history, history_mask, candidates) -> (B, C), avec en plus
la popularité des candidats pour le modèle hybride (model_scores, dans evaluate.py).

    torch.manual_seed(0)
    model = ...
    history = fit(model, data.train, data.valid, news_index, epochs=3, lr=1e-3)

En ligne de commande (entraînement, évaluation sur valid, enregistrement dans results/) :

    uv run train --model subcategory --epochs 3 --lr 1e-2

Ou avec les réglages d'un fichier de configs/ (une option tapée remplace celle du fichier) :

    uv run train --config configs/subcategory.yaml --epochs 1

Sur le GPU s'il y en a un (défaut : --device auto), ou en le forçant : --device cpu, --device cuda.
Arrêt anticipé après 2 époques de suite sans meilleure AUC sur valid : --patience 2.
Un pas plus petit pour BERT : --bert-lr 2e-5 ; partir des poids d'un lancement : --init-from <dossier ou modèle>.
Un pas qui descend en ligne droite jusqu'à 0, sans arrêt anticipé : --lr-decay.
Pour un modèle de texte, la popularité en renfort pendant l'entraînement : --with-popularity
(les deux servent dans configs/fastformer_e5_multi_view.yaml).
Le modèle hybride part toujours d'un modèle de texte déjà entraîné : --config configs/hybrid.yaml.
Sur MIND-small par défaut ; sur MIND-large en option (bash scripts/download_data.sh large) : --mind large.

Reprendre un entraînement interrompu (il repart au début de l'époque coupée) :

    uv run train --resume results/subcategory_20261225-143005

Recharger un modèle enregistré :

    model = load_model("results/subcategory_20261225-143005", data, news_index)

Évaluer un modèle déjà entraîné sur le test (test.csv écrit dans son dossier), son dernier lancement
ou un lancement précis :

    uv run test fastformer
    uv run test fastformer_20261229-220249

Ou depuis Python (le notebook 03) : evaluate_run("results/fastformer_20261229-220249", data, news_index)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm   # texte dans le terminal, barre graphique dans un notebook (Colab, Jupyter)

from newsrec.data.mind import MIND_DIRS, DataConfig, MindData, build_news_index, load_mind
from newsrec.data.popularity import add_popularity
from newsrec.data.sampling import TrainDataset
from newsrec.data.similar_readers import add_similar_readers
from newsrec.device import get_device, model_device, to_device
from newsrec.evaluate import evaluate_model, model_scores, train_clicks
from newsrec.metrics import METRICS
from newsrec.models import (BERT_NAME, E5_NAME, MINILM_NAME, ROBERTA_NAME, HybridModel, PopularityModel,
                            SubcategoryModel, TextWithPopularity, build_fastformer)

MODELS = ["popularity", "subcategory", "fastformer", "fastformer_multi_view", "fastformer_minilm_frozen",
          "fastformer_minilm", "fastformer_minilm_multi_view_frozen", "fastformer_minilm_multi_view",
          "fastformer_bert_frozen", "fastformer_bert",
          "fastformer_roberta_frozen", "fastformer_roberta", "fastformer_roberta_multi_view",
          "fastformer_e5_multi_view", "hybrid"]
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"   # un fichier de réglages par modèle
POPULARITY_LR = 0.01   # le pas des 3 poids de la popularité en renfort (with_popularity), plus grand que celui du texte


def softmax_loss(scores: torch.Tensor) -> torch.Tensor:
    """Entropie croisée avec le positif en colonne 0 (avec 1 seul négatif, c'est la perte BPR)."""
    target = torch.zeros(len(scores), dtype=torch.long, device=scores.device)   # le positif est en colonne 0
    return F.cross_entropy(scores, target)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    bar: tqdm | None = None,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> float:
    """Une passe sur tout le train ; renvoie la perte moyenne des batchs."""
    model.train()
    device = model_device(model)   # le batch doit être là où sont les poids (CPU ou GPU)

    losses = []
    for batch in loader:
        batch = to_device(batch, device)
        scores = model_scores(model, batch)                 # (B, K+1)
        loss = softmax_loss(scores)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()                                # lr_decay : un pas un peu plus petit au batch suivant

        losses.append(loss.item())
        if bar is not None:                                 # barre de progression : un batch de plus
            bar.set_postfix_str(f"loss={sum(losses) / len(losses):.4f}", refresh=False)
            bar.update(1)

    return float(np.mean(losses))


def param_groups(model: nn.Module, lr: float, bert_lr: float | None = None) -> list[dict]:
    """Les poids et leur pas pour Adam : ceux de BERT à bert_lr, les autres à lr (bert_lr = None : tous à lr)."""
    if bert_lr is None:
        return [{"params": list(model.parameters()), "lr": lr}]

    # les poids de BERT : ceux dont le nom contient le module bert, ex. news_encoder.bert.encoder.layer.11…
    bert, others = [], []
    for name, p in model.named_parameters():
        if "bert" in name.split("."):
            bert.append(p)
        else:
            others.append(p)
    if len(bert) == 0:
        raise ValueError("bert_lr : ce modèle n'a pas de BERT")
    return [{"params": bert, "lr": bert_lr}, {"params": others, "lr": lr}]


def fit(model: nn.Module, train: pd.DataFrame, valid: pd.DataFrame | None,
        news_index: dict[str, int], epochs: int = 3, batch_size: int = 128, lr: float = 1e-3,
        n_negatives: int = 4, history_length: int | None = None, weight_decay: float = 0.0,
        seed: int = 0, verbose: bool = True, checkpoint: str | Path | None = None,
        patience: int | None = None, bert_lr: float | None = None,
        lr_decay: bool = False, with_popularity: bool = False) -> pd.DataFrame:
    """Entraîne le modèle et revient à la meilleure époque sur valid (AUC) ; renvoie l'historique.

    patience : arrêt anticipé après patience époques de suite sans meilleure AUC sur valid
    (une égalité compte comme un progrès) ; None : toutes les époques.

    bert_lr : le pas des poids de BERT (ex. 2e-5), le reste garde lr ; None : lr pour tout le modèle.

    lr_decay : les pas descendent en ligne droite, de leur valeur au 1er batch jusqu'à 0 après le dernier. On garde
    alors la dernière époque, et pas la meilleure sur valid : c'est là que le modèle se pose.

    with_popularity (modèle de texte) : pendant l'entraînement, la popularité récente s'ajoute au score du texte
    (TextWithPopularity, models/hybrid.py). L'AUC sur valid et le modèle gardé sont ceux du texte seul.

    checkpoint : fichier de reprise écrit après chaque époque ; s'il existe déjà, l'entraînement
    reprend après la dernière époque terminée, exactement comme s'il n'avait pas été coupé.
    """
    if lr_decay and patience is not None:
        raise ValueError("lr_decay : les pas descendent jusqu'à la dernière époque, sans arrêt anticipé (patience)")
    torch.manual_seed(seed)   # même mélange des batchs et mêmes négatifs à chaque lancement

    dataset = TrainDataset(train, news_index, n_negatives, history_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    groups = param_groups(model, lr, bert_lr)
    trained = model                                # ce que l'on entraîne : le modèle, ou…
    if with_popularity:                            # … le modèle et la popularité, avec ses 3 poids à elle
        trained = TextWithPopularity(model).to(model_device(model))
        popularity_weights = [trained.popularity_weight, trained.bias, trained.seen_weight]
        groups.append({"params": popularity_weights, "lr": POPULARITY_LR})
    optimizer = torch.optim.Adam(groups, lr=lr,
                                 weight_decay=weight_decay)   # régularisation L2 : pénalise les grands poids

    scheduler = None
    if lr_decay:                                   # après k batchs sur n : le pas de départ × (1 - k / n)
        n_batches = epochs * len(loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: 1 - k / n_batches)

    rows = []
    best_auc = -1.0
    best_state = None
    bad_epochs = 0        # époques de suite sans meilleure AUC sur valid (arrêt anticipé)
    first_epoch = 1

    # reprise : on recharge tout ce qu'il faut pour continuer à l'identique
    if checkpoint is not None and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location=model_device(model))   # même s'il vient d'un autre device
        trained.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])   # Adam garde des moyennes des gradients
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])   # le nombre de batchs déjà faits
        rows = state["rows"]
        best_auc = state["best_auc"]
        best_state = state["best_state"]
        bad_epochs = state.get("bad_epochs", 0)         # 0 pour un point de reprise plus ancien
        torch.set_rng_state(state["rng"])               # mêmes batchs et mêmes négatifs ensuite
        first_epoch = state["epoch"] + 1
        if verbose:
            print(f"resumed after epoch {state['epoch']}")

    for epoch in range(first_epoch, epochs + 1):
        # arrêt anticipé : patience époques de suite sans progrès (vérifié aussi après une reprise)
        if patience is not None and bad_epochs >= patience:
            if verbose:
                print(f"early stopping after epoch {epoch - 1}: no better valid AUC for {patience} epochs")
            break

        # une barre par époque : la perte pendant l'entraînement, puis l'AUC sur valid à la fin
        bar = tqdm(total=len(loader), desc=f"epoch {epoch}/{epochs}", unit="batch",
                   mininterval=0.5, disable=not verbose)
        row = {"epoch": epoch, "loss": train_one_epoch(trained, loader, optimizer, bar, scheduler)}

        if valid is not None:
            metrics = evaluate_model(model, valid, news_index, history_length=history_length,
                                     desc="valid" if verbose else None, leave=False)
            for m in METRICS:
                row[m] = float(metrics.loc["tous", m])

            # meilleure époque jusqu'ici (en cas d'égalité, la plus récente) : on garde ses poids
            if row["AUC"] >= best_auc:
                best_auc = row["AUC"]
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

        rows.append(row)

        # point de reprise : l'état complet de l'entraînement à la fin de cette époque
        if checkpoint is not None:
            torch.save({
                "epoch": epoch,
                "model": trained.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "rows": rows,
                "best_auc": best_auc,
                "best_state": best_state,
                "bad_epochs": bad_epochs,
                "rng": torch.get_rng_state(),
            }, checkpoint)

        summary = f"loss={row['loss']:.4f}"
        if valid is not None:
            summary += f", valid AUC={row['AUC']:.4f}"
        bar.set_postfix_str(summary)
        bar.close()

    if best_state is not None and not lr_decay:
        model.load_state_dict(best_state)   # on revient aux poids de la meilleure époque

    return pd.DataFrame(rows).set_index("epoch")


def build_model(name: str, data: MindData, news_index: dict[str, int], **model_args) -> nn.Module:
    """Crée le modèle `name` (un nom de MODELS) ; model_args : ses réglages, ex. dim=32."""
    if name == "popularity":
        return PopularityModel(train_clicks(data.train), news_index, **model_args)
    if name == "subcategory":
        return SubcategoryModel(data.news, news_index, **model_args)
    if name == "fastformer":
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_multi_view":   # titre + abstract + catégorie
        return build_fastformer(data.news, news_index, multi_view=True, **model_args)
    if name == "fastformer_minilm_frozen":   # titres lus par MiniLM-L12 figé, sa sortie calculée une fois
        model_args = {"title_encoder": "bert", "bert_name": MINILM_NAME, "bert_trainable_layers": 0,
                      "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_minilm":       # titres lus par MiniLM-L12 ; bert_name dans model_args le remplace
        model_args = {"title_encoder": "bert", "bert_name": MINILM_NAME, "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_minilm_multi_view_frozen":   # titre (MiniLM figé) + catégorie + sous-catégorie
        model_args = {"title_encoder": "bert", "bert_name": MINILM_NAME, "bert_trainable_layers": 0,
                      "bert_cache": True, "use_abstract": False, "use_subcategory": True, **model_args}
        return build_fastformer(data.news, news_index, multi_view=True, **model_args)
    if name == "fastformer_minilm_multi_view":   # les mêmes vues, avec les dernières couches de MiniLM ajustées
        model_args = {"title_encoder": "bert", "bert_name": MINILM_NAME, "bert_cache": True,
                      "use_abstract": False, "use_subcategory": True, **model_args}
        return build_fastformer(data.news, news_index, multi_view=True, **model_args)
    if name == "fastformer_bert_frozen":     # comme fastformer_minilm_frozen, avec BERT-base
        model_args = {"title_encoder": "bert", "bert_name": BERT_NAME, "bert_trainable_layers": 0,
                      "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_bert":         # comme fastformer_minilm, avec BERT-base
        model_args = {"title_encoder": "bert", "bert_name": BERT_NAME, "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_roberta_frozen":   # comme fastformer_bert_frozen, avec RoBERTa-base
        model_args = {"title_encoder": "bert", "bert_name": ROBERTA_NAME, "bert_trainable_layers": 0,
                      "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_roberta":      # comme fastformer_bert, avec RoBERTa-base
        model_args = {"title_encoder": "bert", "bert_name": ROBERTA_NAME, "bert_cache": True, **model_args}
        return build_fastformer(data.news, news_index, **model_args)
    if name == "fastformer_roberta_multi_view":   # comme fastformer_minilm_multi_view, avec RoBERTa-base
        model_args = {"title_encoder": "bert", "bert_name": ROBERTA_NAME, "bert_cache": True,
                      "use_abstract": False, "use_subcategory": True, **model_args}
        return build_fastformer(data.news, news_index, multi_view=True, **model_args)
    if name == "fastformer_e5_multi_view":   # les mêmes vues avec E5-base, et l'attention guidée par le candidat
        model_args = {"title_encoder": "bert", "bert_name": E5_NAME, "title_prefix": "query: ", "title_length": 34,
                      "bert_cache": True, "use_abstract": False, "use_subcategory": True,
                      "candidate_attention": True, **model_args}
        return build_fastformer(data.news, news_index, multi_view=True, **model_args)
    if name == "hybrid":   # un modèle de texte déjà entraîné (init_from) et figé, plus la popularité récente
        # ses propres réglages ; tous les autres sont ceux du modèle de texte
        names = ["gate_shown", "memory_hours", "delay_hours", "use_seen_today", "use_similar_readers"]
        hybrid_args = {key: model_args.pop(key) for key in names if key in model_args}
        text_name = model_args.pop("text_model", "fastformer_minilm_multi_view")
        text_args = {"bert_cache": False, **model_args}   # chaque article n'est lu qu'une fois : pas de cache
        return HybridModel(build_model(text_name, data, news_index, **text_args), **hybrid_args)
    raise ValueError(f"modèle inconnu : {name} (choix : {', '.join(MODELS)})")


def data_for_model(model: nn.Module, data: MindData, news_index: dict[str, int]) -> MindData:
    """Les données pour ce modèle : pour l'hybride, avec la popularité récente des candidats (et leurs lecteurs)."""
    if isinstance(model, HybridModel):
        data = add_popularity(data, news_index, model.memory_hours, model.delay_hours)
        if model.use_similar_readers:
            data = add_similar_readers(data, news_index, model, model.delay_hours)
    return data


def read_config(path: str | Path) -> tuple[list[str], dict]:
    """Lit un fichier configs/<modèle>.yaml : renvoie les options de uv run train et les réglages du modèle."""
    with open(path, encoding="utf-8") as f:
        settings = yaml.safe_load(f) or {}                    # un fichier vide donne None

    model_args = settings.pop("model_args", None) or {}       # réglages propres au modèle, ex. {"dim": 32}

    # le reste s'écrit comme des options tapées : {"batch_size": 128}  ->  ["--batch-size", "128"]
    # et pour une option sans valeur : {"lr_decay": True}  ->  ["--lr-decay"] (False : rien)
    options = []
    for key, value in settings.items():
        option = "--" + key.replace("_", "-")
        if value is True:
            options.append(option)
        elif value is not False:
            options += [option, str(value)]

    return options, model_args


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

    model = build_model(config["model"], data, news_index, **config.get("model_args", {}))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))   # sur le CPU, même si entraîné sur GPU
    return model


def main():
    parser = argparse.ArgumentParser(description="Entraîne un modèle sur le train, puis l'évalue sur valid (et sur test avec --test).")
    parser.add_argument("--model", choices=MODELS, default="subcategory")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bert-lr", type=float, default=None,
                        help="le pas des couches ajustées de BERT, ex. 2e-5 (défaut : --lr pour tout le modèle)")
    parser.add_argument("--lr-decay", action="store_true",
                        help="les pas descendent en ligne droite jusqu'à 0 ; garde la dernière époque (sans --patience)")
    parser.add_argument("--with-popularity", action="store_true",
                        help="modèle de texte : la popularité récente s'ajoute au score, pendant l'entraînement seulement")
    parser.add_argument("--init-from", metavar="RUN",
                        help="part des poids d'un lancement : son dossier, ou un modèle (son dernier lancement)")
    parser.add_argument("--n-negatives", type=int, default=4)
    parser.add_argument("--patience", type=int, default=None,
                        help="arrêt anticipé : après N époques de suite sans meilleure AUC sur valid (défaut : aucun)")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="régularisation L2 des poids (0 = aucune), ex. 1e-4")
    parser.add_argument("--mind", choices=list(MIND_DIRS), default="small",
                        help="small (défaut) ou large : MIND entier, dans data/large/")
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="fraction des impressions gardée, pour un essai rapide")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto",
                        help="auto (le GPU s'il y en a un, sinon le CPU), cpu, cuda ou cuda:1…")
    parser.add_argument("--test", action="store_true",
                        help="évalue aussi sur le test (une seule fois, à la fin du projet)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="dossier où chaque lancement crée son sous-dossier")
    parser.add_argument("--no-save", action="store_true",
                        help="n'enregistre rien (et donc pas de reprise possible)")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="reprend un entraînement interrompu, avec les réglages de son config.json")
    parser.add_argument("--config", type=Path,
                        help="fichier YAML de réglages, ex. configs/subcategory.yaml (une option tapée le remplace)")

    # avec --config, c'est comme si les réglages du fichier étaient tapés en premier :
    # une option tapée par l'utilisateur vient après, donc c'est elle qui compte
    argv = sys.argv[1:]
    model_args = {}
    config_path = parser.parse_known_args(argv)[0].config
    if config_path is not None:
        options, model_args = read_config(config_path)
        argv = options + argv
    args = parser.parse_args(argv)
    if args.lr_decay and args.patience is not None:
        parser.error("--lr-decay va jusqu'à la dernière époque : pas de --patience avec lui")
    if args.with_popularity and args.model == "hybrid":
        parser.error("--with-popularity est pour un modèle de texte : hybrid a déjà la popularité")

    # 0. le dossier du lancement et ses réglages
    if args.resume is not None:
        run_dir = args.resume
        with open(run_dir / "config.json", encoding="utf-8") as f:
            config = json.load(f)                  # les réglages du lancement interrompu
        print(f"reprise de {short(run_dir)}")
    else:
        now = datetime.now()
        config = {k: v for k, v in vars(args).items()
                  if k not in ("results_dir", "no_save", "resume", "config")}
        config["model_args"] = model_args          # {} sans --config : les valeurs par défaut du modèle
        config["date"] = now.isoformat(timespec="seconds")
        if args.init_from is not None:             # le lancement de départ, choisi maintenant et gardé
            try:
                init_run = find_run(args.init_from, args.results_dir)
            except FileNotFoundError as error:
                parser.error(f"--init-from : {error}")
            if not (init_run / "model.pt").exists():
                parser.error(f"--init-from : pas de model.pt dans {short(init_run)}")
            # ex. fastformer_minilm_frozen_20270105-101010 : le nom du dossier s'il est dans results/
            config["init_from"] = init_run.name if init_run.parent == args.results_dir else str(init_run)
        elif config["model"] == "hybrid":
            parser.error("hybrid part d'un modèle de texte déjà entraîné : --init-from fastformer_minilm_multi_view")
        run_dir = None
        if not args.no_save:
            # créé dès le départ, pour pouvoir reprendre si l'entraînement est coupé
            run_dir = args.results_dir / f"{config['model']}_{now:%Y%m%d-%H%M%S}"
            run_dir.mkdir(parents=True)
            with open(run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
    checkpoint = None if run_dir is None else run_dir / "checkpoint.pt"

    # 1. les données
    data_config = DataConfig(data_dir=MIND_DIRS[config.get("mind", "small")],
                             max_history=config["max_history"], sample_frac=config["sample_frac"],
                             seed=config["seed"])
    data = load_mind(data_config)
    news_index = build_news_index(data.news)
    clicks = train_clicks(data.train)   # pour les groupes de popularité

    # 2. le modèle, sur le CPU ou le GPU
    device = get_device(config.get("device", "auto"))
    print(f"device : {device}")
    torch.manual_seed(config["seed"])
    model = build_model(config["model"], data, news_index, **config.get("model_args", {}))
    if config.get("init_from"):                    # les poids d'un lancement précédent, ex. MiniLM figé
        init_run = find_run(config["init_from"], args.results_dir)
        start = model.text_model if isinstance(model, HybridModel) else model   # hybride : les poids du texte
        start.load_state_dict(torch.load(init_run / "model.pt", map_location="cpu"))
        print(f"poids de départ : {short(init_run)}")
    model = model.to(device)
    data = data_for_model(model, data, news_index)
    if config.get("with_popularity"):              # la popularité en renfort pendant l'entraînement du texte
        data = add_popularity(data, news_index)

    # 3. l'entraînement (la popularité n'a rien à entraîner)
    # modèle hybride : ses 3 à 5 poids s'apprennent sur valid, car son modèle de texte a déjà vu les clics du train
    train = data.valid if isinstance(model, HybridModel) else data.train
    history = None
    if len(list(model.parameters())) > 0:
        try:
            history = fit(model, train, data.valid, news_index, epochs=config["epochs"],
                          batch_size=config["batch_size"], lr=config["lr"],
                          n_negatives=config["n_negatives"],
                          weight_decay=config.get("weight_decay", 0.0), seed=config["seed"],
                          checkpoint=checkpoint, patience=config.get("patience"),
                          bert_lr=config.get("bert_lr"), lr_decay=config.get("lr_decay", False),
                          with_popularity=config.get("with_popularity", False))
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


def evaluate_run(run_dir: str | Path, data: MindData, news_index: dict[str, int],
                 device: str | torch.device = "cpu") -> pd.DataFrame:
    """Recharge le modèle d'un lancement, l'évalue sur le test et écrit test.csv dans son dossier."""
    run_dir = Path(run_dir)
    model = load_model(run_dir, data, news_index).to(device)
    data = data_for_model(model, data, news_index)
    clicks = train_clicks(data.train)   # pour les groupes de popularité

    test = evaluate_model(model, data.test, news_index, clicks, desc="test")
    test.to_csv(run_dir / "test.csv")
    return test


def find_run(name: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Le dossier d'un lancement : son chemin, son nom dans results/, ou le dernier lancement d'un modèle."""
    path = Path(name)
    if path.is_dir():                              # ex. results/fastformer_20261229-220249
        return path
    if (results_dir / name).is_dir():              # ex. fastformer_20261229-220249
        return results_dir / name

    # ex. fastformer : ses lancements terminés (avec model.pt), pas ceux de fastformer_multi_view
    runs = []
    for run in results_dir.glob(f"{name}_*"):
        model = run.name.rsplit("_", 1)[0]         # fastformer_20261229-220249 -> fastformer
        if model == name and (run / "model.pt").exists():
            runs.append(run)
    if not runs:
        raise FileNotFoundError(f"aucun lancement {name} dans {short(results_dir)}")
    return max(runs)                               # le nom finit par la date : le plus grand est le dernier


def run_test():
    parser = argparse.ArgumentParser(description="Évalue un modèle déjà entraîné sur le test et écrit test.csv dans son dossier.")
    parser.add_argument("run", help="un modèle (son dernier lancement), ex. fastformer, "
                                    "ou un dossier de results/, ex. fastformer_20261229-220249")
    parser.add_argument("--device", default="auto",
                        help="auto (le GPU s'il y en a un, sinon le CPU), cpu, cuda ou cuda:1…")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="dossier où chercher les lancements")
    args = parser.parse_args()

    # 0. le lancement et ses réglages
    try:
        run_dir = find_run(args.run, args.results_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    print(f"lancement : {short(run_dir)}")

    # 1. les données entières du lancement (MIND-small ou MIND-large), avec sa longueur d'historique
    data = load_mind(DataConfig(data_dir=MIND_DIRS[config.get("mind", "small")],
                                max_history=config.get("max_history", 50)))
    news_index = build_news_index(data.news)

    # 2. le modèle enregistré, évalué sur le test, sur le CPU ou le GPU
    device = get_device(args.device)
    print(f"device : {device}")
    test = evaluate_run(run_dir, data, news_index, device)
    print("\ntest :")
    print(test.round(4).to_string())
    print(f"\nenregistré dans {short(run_dir / 'test.csv')}")


def short(path: Path) -> Path:
    """Chemin relatif au dossier courant quand c'est possible (plus court à l'affichage)."""
    path = Path(path).resolve()
    if path.is_relative_to(Path.cwd()):
        return path.relative_to(Path.cwd())
    return path


if __name__ == "__main__":
    main()
