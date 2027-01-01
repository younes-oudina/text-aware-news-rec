"""Lecteurs semblables : ceux qui ont cliqué cet article aujourd'hui ressemblent-ils à cet utilisateur ?

C'est l'interaction entre utilisateurs du modèle hybride (use_similar_readers, dans models/hybrid.py). Le profil
d'un lecteur, c'est son vecteur par le modèle de texte (calculé sur son historique), ramené à la longueur 1, moins
le profil moyen des lecteurs du train : ce qu'il aime plus, ou moins, que les autres.

Pour un candidat affiché à l'instant t, avec les impressions du même jour affichées plus de 30 minutes avant t
(le temps que leurs clics soient connus, comme dans popularity.py) :

    K = son nombre de clics
    r = la ressemblance moyenne (produit scalaire des profils) avec les lecteurs qui l'ont cliqué
    v = la ressemblance moyenne avec tous les lecteurs à qui il a été montré
    similar_readers = K / (K + 10) × (r - v)

    Exemple : 2 clics, r = 0,5 et v = 0,2  ->  2 / 12 × 0,3 = 0,05

> 0 : ceux qui l'ont cliqué me ressemblent plus que ceux qui l'ont vu. K / (K + 10) est une prudence : 0 sans aucun
clic (on ne sait rien), 0,5 avec 10 clics, 0,9 avec 90. Un historique vide n'a pas de profil : il ne compte pas, et
ses candidats ont 0.

L'idée est celle de RALM (Liu et al., 2019, *Real-time Attention Based Look-alike Model for Recommender System*, KDD,
arXiv:1906.05022), qui recommande un article aux lecteurs qui ressemblent à ceux qui l'ont déjà cliqué.

    data = add_popularity(data, news_index)
    data = add_similar_readers(data, news_index, model)      # model : un HybridModel, pour les profils
    data.valid["similar_readers"][0]                         # un nombre par candidat

uv run train et uv run test l'ajoutent eux-mêmes (data_for_model, dans train.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from newsrec.data.mind import MindData
from newsrec.data.popularity import DELAY_HOURS
from newsrec.data.sampling import pad
from newsrec.device import model_device

SMOOTHING = 10        # clics fictifs : avec peu de clics, on reste près de 0
BATCH_SIZE = 256      # lecteurs passés ensemble dans le modèle de texte


def reader_profiles(model: nn.Module, histories: pd.Series, news_index: dict[str, int]) -> np.ndarray:
    """Le vecteur de chaque lecteur par le modèle de texte, ramené à la longueur 1 : (N, dim) ; historique vide : 0."""
    length = max(1, max(len(h) for h in histories))
    history = torch.stack([pad(np.array([news_index[n] for n in h], dtype=np.int64), length)[0]
                           for h in histories])                   # (N, L), complété par des 0

    vectors = []
    for part in history.split(BATCH_SIZE):
        part = part.to(model_device(model))
        vectors.append(model.user_vectors(part, part != 0).cpu())
    vectors = torch.cat(vectors).numpy()                          # (N, dim)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)        # (N, 1)
    return vectors / np.maximum(norms, 1e-9)                      # historique vide : 0 / 1e-9 = 0


def count_similar_readers(profiles: np.ndarray, days: np.ndarray, seconds: np.ndarray, candidates: list[np.ndarray],
                          labels: list[np.ndarray], delay: float) -> list[np.ndarray]:
    """similar_readers pour chaque candidat de chaque impression ; profiles : (N, dim), le lecteur de chacune."""
    n = max(ids.max() for ids in candidates) + 1
    dim = profiles.shape[1]
    has_profile = profiles.any(axis=1)                            # (N,) : False pour un historique vide

    result = [None] * len(candidates)
    for day in np.unique(days):                                   # on repart de zéro chaque jour
        rows = np.flatnonzero(days == day)
        rows = rows[np.argsort(seconds[rows], kind="stable")]     # ses impressions, dans l'ordre du temps

        # quatre compteurs par article
        clicked = np.zeros((n, dim), dtype=np.float32)            # la somme des profils de ceux qui l'ont cliqué
        shown = np.zeros((n, dim), dtype=np.float32)              # la même somme, pour tous ceux qui l'ont vu
        n_clicked = np.zeros(n)
        n_shown = np.zeros(n)

        known = 0                # les `known` premières impressions du jour sont déjà dans les compteurs
        for i in rows:
            # a. on ajoute aux compteurs les impressions devenues assez vieilles pour que leurs clics soient connus
            while seconds[rows[known]] < seconds[i] - delay:
                j = rows[known]
                if has_profile[j]:
                    ids = candidates[j]
                    shown[ids] += profiles[j]
                    n_shown[ids] += 1
                    ids = candidates[j][labels[j] == 1]
                    clicked[ids] += profiles[j]
                    n_clicked[ids] += 1
                known += 1

            # b. on compare cet utilisateur aux lecteurs de chacun de ses candidats
            ids = candidates[i]
            K = n_clicked[ids]                                                         # (C,)
            sum_r = clicked[ids] @ profiles[i]                                         # (C,) : K × r
            v = shown[ids] @ profiles[i] / np.maximum(n_shown[ids], 1)                 # (C,)
            result[i] = ((sum_r - K * v) / (K + SMOOTHING)).astype(np.float32)         # K / (K + 10) × (r - v)
    return result


def add_similar_readers(data: MindData, news_index: dict[str, int], model: nn.Module,
                        delay_hours: float = DELAY_HOURS) -> MindData:
    """Les mêmes données, avec la colonne similar_readers dans valid et test ; model : le HybridModel.

    Pas dans le train : l'hybride n'apprend que sur valid.
    """
    # 1. le profil moyen des lecteurs du train (chacun une fois) : ce que tous les lecteurs ont en commun
    readers = data.train.drop_duplicates("user_id")
    readers = readers[readers["history"].str.len() > 0]
    mean = reader_profiles(model, readers["history"], news_index).mean(axis=0)         # (dim,)

    # 2. les profils de valid et de test, puis leurs lecteurs semblables
    frames = {}
    for name in ["valid", "test"]:
        df = getattr(data, name)
        if df is None:
            continue
        profiles = reader_profiles(model, df["history"], news_index)                   # (N, dim)
        profiles[profiles.any(axis=1)] -= mean                                         # un historique vide reste à 0

        times = df["time"].to_numpy()
        days = times.astype("datetime64[D]").astype(int)
        seconds = (times - times.min()) / np.timedelta64(1, "s")
        candidates = [np.array([news_index[n] for n in ids]) for ids in df["candidates"]]
        labels = [np.array(y) for y in df["labels"]]
        values = count_similar_readers(profiles, days, seconds, candidates, labels, delay_hours * 3600)
        frames[name] = df.assign(similar_readers=values)
    return data._replace(**frames)
