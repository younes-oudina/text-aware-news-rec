"""Exemples d'entraînement, tirés pendant l'entraînement.

Chaque clic du train donne un exemple : l'historique de l'utilisateur, l'article cliqué et
`n_negatives` articles non cliqués de la même impression (Wu et al., 2019 ; MINER, § 3.5).
Les négatifs sont tirés dans __getitem__ : ils changent donc à chaque époque, et rien n'est
écrit sur disque.

    from torch.utils.data import DataLoader
    from newsrec.data.mind import build_news_index, load_mind
    from newsrec.data.sampling import TrainDataset

    data = load_mind()
    news_index = build_news_index(data.news)
    loader = DataLoader(TrainDataset(data.train, news_index), batch_size=128, shuffle=True)
    batch = next(iter(loader))
    batch["history"]       # (128, 50) indices d'articles, 0 = padding
    batch["history_mask"]  # (128, 50) True sur les vrais clics
    batch["candidates"]    # (128, 5)  le positif en colonne 0, puis les 4 négatifs

Le positif est toujours en colonne 0 : la cible de l'entropie croisée vaut 0 pour tout le
batch. Chaque candidat est noté séparément, donc sa position ne renseigne pas le modèle.

Le tirage utilise le générateur de PyTorch : `torch.manual_seed(...)` rend l'entraînement
reproductible, y compris avec plusieurs workers dans le DataLoader (à nombre fixé).

Si les données ont les colonnes popularity, times_shown et seen_today (data/popularity.py, pour le modèle
hybride), le batch les a aussi : (128, 5), un nombre par candidat, dans le même ordre que candidates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from newsrec.data.popularity import POPULARITY_COLUMNS


def pad(ids: np.ndarray, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Ramène une suite d'indices à `length` : garde les plus récents, complète par des 0.

    Renvoie les indices et le masque (True sur les vrais articles).
    """
    ids = ids[-length:]
    out = torch.zeros(length, dtype=torch.long)
    out[:len(ids)] = torch.as_tensor(ids, dtype=torch.long)
    return out, out != 0


class TrainDataset(Dataset):
    """Un exemple par clic : (historique, [positif, négatif_1, …, négatif_K]).

    behaviors       impressions au format de mind.read_behaviors (le train)
    news_index      news_id -> entier (mind.build_news_index)
    n_negatives     K, nombre de non-clics tirés par clic (4 dans MINER ; 1 pour la perte BPR)
    history_length  taille des historiques après padding ; par défaut le plus long historique
                    des données, c'est-à-dire max_history si mind.py l'a appliqué
    """

    def __init__(self, behaviors: pd.DataFrame, news_index: dict[str, int],
                 n_negatives: int = 4, history_length: int | None = None):
        if n_negatives < 1:
            raise ValueError("n_negatives doit être >= 1")
        self.n_negatives = n_negatives

        def to_idx(ids):
            return np.array([news_index[n] for n in ids], dtype=np.int64)

        self.histories = [to_idx(h) for h in behaviors["history"]]
        self.history_length = history_length or max(1, max(map(len, self.histories)))

        self.negatives = []
        clicks = []  # (numéro de l'impression, article cliqué)
        for row, (candidates, labels) in enumerate(zip(behaviors["candidates"], behaviors["labels"])):
            candidates, labels = to_idx(candidates), np.asarray(labels)
            negatives = candidates[labels == 0]
            self.negatives.append(negatives)
            if len(negatives) > 0:  # sans non-clic, pas d'exemple possible (n'arrive pas dans MIND)
                clicks.extend((row, positive) for positive in candidates[labels == 1])
        self.clicks = np.array(clicks, dtype=np.int64).reshape(-1, 2)

        # modèle hybride : les colonnes de popularity.py, rangées comme self.clicks et self.negatives
        self.extra = {}
        for key in POPULARITY_COLUMNS:
            if key in behaviors:
                positives, negatives = [], []
                for values, labels in zip(behaviors[key], behaviors["labels"]):
                    labels = np.asarray(labels)
                    negatives.append(values[labels == 0])
                    if (labels == 0).any():
                        positives.extend(values[labels == 1])
                self.extra[key] = (positives, negatives)

    def __len__(self) -> int:
        return len(self.clicks)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        row, positive = self.clicks[i]
        negatives = self.negatives[row]
        if len(negatives) >= self.n_negatives:
            pick = torch.randperm(len(negatives))[:self.n_negatives]
        else:  # moins de non-clics que demandé : tirage avec remise
            pick = torch.randint(len(negatives), (self.n_negatives,))
        candidates = torch.as_tensor(np.concatenate([[positive], negatives[pick.numpy()]]))
        history, history_mask = pad(self.histories[row], self.history_length)
        item = {"history": history, "history_mask": history_mask, "candidates": candidates}

        for key, (pos_values, neg_values) in self.extra.items():   # les mêmes candidats, dans le même ordre
            values = np.concatenate([[pos_values[i]], neg_values[row][pick.numpy()]])
            item[key] = torch.as_tensor(values, dtype=torch.float32)
        return item
