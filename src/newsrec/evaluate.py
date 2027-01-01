"""Évaluation d'un modèle sur valid ou test : AUC, MRR, nDCG@5, nDCG@10, en tout et par groupe.

Pas de négatifs tirés : un exemple = une impression avec TOUS ses candidats.
Le modèle s'appelle comme à l'entraînement, par model_scores : model(history, history_mask, candidates)
-> (B, C), avec en plus popularity, times_shown, seen_today… pour le modèle hybride (sa liste inputs).

    clicks = train_clicks(data.train)
    evaluate_model(model, data.valid, news_index, clicks)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm   # texte dans le terminal, barre graphique dans un notebook (Colab, Jupyter)

from newsrec.data.mind import to_long
from newsrec.data.popularity import SIGNAL_COLUMNS
from newsrec.data.sampling import pad
from newsrec.device import model_device, to_device
from newsrec.metrics import evaluate, evaluate_by_group

# Groupes de popularité (clics dans le train), comme dans le notebook 01
BINS = [-1, 0, 5, 20, 100, np.inf]
GROUPS = ["0", "1–5", "6–20", "21–100", "> 100"]

MODEL_INPUTS = ["history", "history_mask", "candidates"]   # ce que reçoit un modèle, sauf s'il a sa liste (inputs)


class EvalDataset(Dataset):
    """Un exemple par impression : l'historique, tous les candidats et leurs étiquettes."""

    def __init__(self, behaviors: pd.DataFrame, news_index: dict[str, int],
                 history_length: int | None = None):
        def to_idx(ids):
            return np.array([news_index[n] for n in ids], dtype=np.int64)

        self.histories = [to_idx(h) for h in behaviors["history"]]
        self.candidates = [to_idx(c) for c in behaviors["candidates"]]
        self.labels = [np.array(y, dtype=np.int64) for y in behaviors["labels"]]
        # popularity, times_shown, seen_today et similar_readers, si elles sont dans les données (modèle hybride)
        self.extra = {key: list(behaviors[key]) for key in SIGNAL_COLUMNS if key in behaviors}

        # par défaut : la taille du plus long historique (comme TrainDataset)
        if history_length is None:
            history_length = max(1, max(len(h) for h in self.histories))
        self.history_length = history_length

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        history, history_mask = pad(self.histories[i], self.history_length)
        candidates = torch.as_tensor(self.candidates[i])
        labels = torch.as_tensor(self.labels[i])
        item = {"history": history, "history_mask": history_mask,
                "candidates": candidates, "labels": labels}
        for key, values in self.extra.items():
            item[key] = torch.as_tensor(values[i])
        return item


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Met des impressions de tailles différentes dans un même batch (complétées par des 0)."""
    B = len(batch)
    C = max(len(item["candidates"]) for item in batch)   # le plus grand nombre de candidats

    candidates = torch.zeros(B, C, dtype=torch.long)
    labels = torch.zeros(B, C, dtype=torch.long)
    for b, item in enumerate(batch):
        n = len(item["candidates"])
        candidates[b, :n] = item["candidates"]
        labels[b, :n] = item["labels"]

    result = {
        "history": torch.stack([item["history"] for item in batch]),             # (B, L)
        "history_mask": torch.stack([item["history_mask"] for item in batch]),   # (B, L)
        "candidates": candidates,                                                # (B, C)
        "candidates_mask": candidates != 0,      # (B, C) les articles sont numérotés à partir de 1
        "labels": labels,                                                        # (B, C)
    }
    for key in SIGNAL_COLUMNS:                   # (B, C) pour le modèle hybride, complétés par des 0
        if key in batch[0]:
            result[key] = torch.zeros(B, C)
            for b, item in enumerate(batch):
                result[key][b, :len(item[key])] = item[key]
    return result


def model_scores(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Les scores du modèle pour un batch, (B, C) : le modèle reçoit ses entrées (model.inputs s'il en a une liste)."""
    keys = getattr(model, "inputs", MODEL_INPUTS)
    for key in keys:
        if key not in batch:
            raise ValueError(f"il manque {key} dans les données : data = data_for_model(model, data, news_index), "
                             f"ou add_popularity(data, news_index) pour un entraînement with_popularity")
    return model(*[batch[key] for key in keys])


def score_impressions(model: nn.Module, behaviors: pd.DataFrame, news_index: dict[str, int],
                      batch_size: int = 64, history_length: int | None = None,
                      bar: tqdm | None = None) -> pd.DataFrame:
    """to_long(behaviors) avec une colonne "score" : la note du modèle pour chaque candidat."""
    dataset = EvalDataset(behaviors, news_index, history_length)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)   # sans shuffle : même ordre

    was_training = model.training
    model.eval()
    device = model_device(model)   # le batch va là où sont les poids (CPU ou GPU)

    scores = []
    with torch.no_grad():
        for batch in loader:
            inputs = to_device(batch, device)
            s = model_scores(model, inputs).cpu()        # (B, C)
            scores.append(s[batch["candidates_mask"]])   # on retire le padding, ligne par ligne
            if bar is not None:
                bar.update(len(s))                         # barre de progression : B impressions de plus

    model.train(was_training)   # on remet le modèle dans son mode d'origine

    long = to_long(behaviors)
    long["score"] = torch.cat(scores).numpy()
    return long


def train_clicks(behaviors: pd.DataFrame) -> pd.Series:
    """Clics de chaque article : dans les impressions + dans les historiques (une fois par utilisateur)."""
    long = to_long(behaviors)
    clicked = long[long["label"] == 1]
    clicks_impressions = clicked["news_id"].value_counts()

    # l'historique est répété à chaque impression du même utilisateur : on le prend une seule fois
    histories = behaviors.drop_duplicates("user_id")["history"]
    clicks_history = histories.explode().dropna().value_counts()

    clicks = clicks_impressions.add(clicks_history, fill_value=0)
    return clicks.astype(int)


def click_groups(news_ids: pd.Series, clicks: pd.Series) -> pd.Series:
    """Groupe de popularité de chaque article ("0", "1–5", …), rangé dans l'ordre de GROUPS."""
    n = news_ids.map(clicks).fillna(0)   # un article absent de clicks : 0 clic
    groups = pd.cut(n, BINS, labels=GROUPS)
    return groups


def evaluate_model(model: nn.Module, behaviors: pd.DataFrame, news_index: dict[str, int],
                   clicks: pd.Series | None = None, batch_size: int = 64,
                   history_length: int | None = None, seed: int = 0,
                   desc: str | None = "evaluate", leave: bool = True) -> pd.DataFrame:
    """Métriques sur toutes les impressions (ligne "tous"), puis par groupe si clicks est donné.

    desc : texte de la barre de progression (None = pas de barre) ; leave=False l'efface à la fin.
    """
    bar = tqdm(total=len(behaviors), desc=desc, unit="impression", leave=leave, position=0,
               mininterval=0.5, disable=desc is None)
    long = score_impressions(model, behaviors, news_index, batch_size, history_length, bar)
    bar.set_postfix_str("computing metrics")

    result = evaluate(long, seed=seed).to_frame("tous").T   # une seule ligne : "tous"

    if clicks is not None:
        long["groupe"] = click_groups(long["news_id"], clicks)
        by_group = evaluate_by_group(long, "groupe", seed=seed)
        result = pd.concat([result, by_group])

    result["impressions"] = result["impressions"].astype(int)

    bar.set_postfix_str(f"AUC={result.loc['tous', 'AUC']:.4f}")
    bar.close()
    return result
