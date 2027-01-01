"""Modèle hybride : le score du texte, plus la popularité récente des articles, avec une porte.

    modèle de texte figé (ex. fastformer_minilm_multi_view)  ->  t     le score du texte
    data/popularity.py                                       ->  pop   la popularité récente du candidat
                                                                 n     le nombre de fois qu'il a déjà été affiché
                                                                 vu    combien de fois à cet utilisateur aujourd'hui
    data/similar_readers.py                                  ->  lec   ceux qui l'ont cliqué lui ressemblent-ils ?

    porte :  g = n / (n + 100)          jamais affiché -> 0 ; 100 affichages -> 0,5 ; 900 affichages -> 0,9
    score :  a · t  +  g · (b · pop + c)                 avec use_seen_today :       … + d · log(1 + vu)
                                                         avec use_similar_readers :  … + e · lec

La porte dit ce que l'on sait déjà de l'article. Un article tout nouveau (g = 0) est jugé sur son texte seul :
c'est le démarrage à froid. Plus il a été affiché, plus sa popularité compte. L'idée vient de PP-Rec (Qi et al.,
2021, *PP-Rec: News Recommendation with Personalized User Interest and Time-aware News Popularity*, ACL,
arXiv:2106.01300).

Avec use_seen_today, un article déjà montré à cet utilisateur aujourd'hui descend (le poids d appris est négatif) :
on se lasse d'un titre que l'on a déjà vu sans cliquer. Cet effet est étudié par Ma et al. (2016), *User Fatigue in
Online News Recommendation*, WWW, doi:10.1145/2872427.2874813. Les affichages de moins de 30 minutes ne comptent pas :
dans MIND, ils donneraient la réponse (voir data/popularity.py).

Avec use_similar_readers, un article monte quand des lecteurs qui ressemblent à cet utilisateur l'ont cliqué
aujourd'hui (le poids e appris est positif) : c'est l'interaction entre utilisateurs (voir data/similar_readers.py).

Seuls les poids a, b, c (et d, e) sont appris. Au départ a = 1, les autres 0 : le classement est celui du texte.
Le modèle de texte garde les poids de son lancement (init_from), donc ses résultats « texte seul » restent
ceux de ce lancement.

Ces poids s'apprennent sur valid, pas sur le train (voir train.py) : le modèle de texte a déjà vu les
clics du train, il y paraît trop sûr de lui et la popularité y semble inutile.

    uv run train --config configs/hybrid.yaml
    uv run train --config configs/hybrid_roberta_seen_today.yaml    # avec RoBERTa et use_seen_today
    uv run train --config configs/hybrid_roberta_similar_readers.yaml    # et use_similar_readers en plus
    uv run train --config configs/hybrid_e5.yaml                    # le modèle final : E5 et tous les signaux

    model = HybridModel(text_model)
    data = data_for_model(model, data, news_index)           # les colonnes popularity, times_shown, seen_today…
    scores = model(history, history_mask, candidates, popularity, times_shown, seen_today)    # (B, C)

TextWithPopularity sert avant, à l'entraînement du modèle de texte lui-même (uv run train --with-popularity).
"""

from __future__ import annotations

import torch
from torch import nn
from tqdm.auto import tqdm

from newsrec.data.popularity import DELAY_HOURS, MEMORY_HOURS

NEWS_BATCH_SIZE = 256    # articles encodés ensemble par le modèle de texte


class HybridModel(nn.Module):
    """score = a t + g (b pop + c), avec t le score de text_model (figé) et la porte g = n / (n + gate_shown).

    memory_hours et delay_hours : les réglages de add_popularity (data/popularity.py).
    use_seen_today=True ajoute d log(1 + vu), avec vu le nombre de fois que ce candidat a déjà été montré à cet
    utilisateur aujourd'hui, plus de delay_hours avant ; False (défaut) : les trois poids a, b et c, comme les
    premiers lancements enregistrés.
    use_similar_readers=True ajoute e similar_readers, avec la colonne de add_similar_readers (data/similar_readers.py).
    """

    # ce que le modèle reçoit, dans l'ordre de forward (les autres modèles : les trois premiers, voir evaluate.py)
    inputs = ["history", "history_mask", "candidates", "popularity", "times_shown", "seen_today"]

    def __init__(self, text_model: nn.Module, gate_shown: float = 100, memory_hours: float = MEMORY_HOURS,
                 delay_hours: float = DELAY_HOURS, use_seen_today: bool = False, use_similar_readers: bool = False):
        super().__init__()
        self.text_model = text_model
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model.eval()
        self.gate_shown = gate_shown                             # nombre d'affichages qui ouvre la porte à moitié
        self.memory_hours = memory_hours
        self.delay_hours = delay_hours
        self.use_seen_today = use_seen_today
        self.use_similar_readers = use_similar_readers
        if use_similar_readers:
            self.inputs = self.inputs + ["similar_readers"]

        self.text_weight = nn.Parameter(torch.tensor(1.0))         # a
        self.popularity_weight = nn.Parameter(torch.tensor(0.0))   # b
        self.bias = nn.Parameter(torch.tensor(0.0))                # c
        if use_seen_today:
            self.seen_weight = nn.Parameter(torch.tensor(0.0))     # d
        if use_similar_readers:
            self.similar_weight = nn.Parameter(torch.tensor(0.0))  # e

        # le vecteur de chaque article, calculé au premier appel (le texte est figé) ; pas dans model.pt
        self.register_buffer("vectors", None, persistent=False)

    def train(self, mode: bool = True):
        """Le modèle de texte est figé : il reste en mode évaluation (pas de dropout), même à l'entraînement."""
        super().train(mode)
        self.text_model.eval()
        return self

    @torch.no_grad()
    def encode_news(self) -> torch.Tensor:
        """Le vecteur de chaque article par le modèle de texte : (n_articles + 1, dim)."""
        words = self.text_model.news_words
        ids = torch.arange(len(words), device=words.device)
        vectors = []
        for part in tqdm(ids.split(NEWS_BATCH_SIZE), desc="news vectors", unit="batch", mininterval=0.5,
                         leave=False):
            vectors.append(self.text_model.news_vectors(part))
        return torch.cat(vectors)

    @torch.no_grad()
    def user_vectors(self, history: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        """Le vecteur de chaque utilisateur par le modèle de texte (B, dim), pour trouver ceux qui se ressemblent."""
        if self.vectors is None:                                 # au premier appel
            self.vectors = self.encode_news()
        return self.text_model.user_encoder(self.vectors[history], history_mask)

    @torch.no_grad()
    def text_scores(self, history: torch.Tensor, history_mask: torch.Tensor,
                    candidates: torch.Tensor) -> torch.Tensor:
        """Le score du modèle de texte pour chaque candidat : (B, C)."""
        if self.vectors is None:                                 # au premier appel
            self.vectors = self.encode_news()
        return self.text_model.scores(self.vectors[history], history_mask, self.vectors[candidates])   # (B, C)

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor, candidates: torch.Tensor,
                popularity: torch.Tensor, times_shown: torch.Tensor, seen_today: torch.Tensor,
                similar_readers: torch.Tensor | None = None) -> torch.Tensor:
        # popularity, times_shown, seen_today et similar_readers : (B, C), un nombre par candidat
        text = self.text_scores(history, history_mask, candidates)              # (B, C)
        gate = times_shown / (times_shown + self.gate_shown)                    # (B, C) : 0 = tout nouveau, puis vers 1
        result = self.text_weight * text + gate * (self.popularity_weight * popularity + self.bias)
        if self.use_seen_today:
            result = result + self.seen_weight * torch.log1p(seen_today)        # + 0 s'il n'a pas encore été montré
        if self.use_similar_readers:
            result = result + self.similar_weight * similar_readers             # + 0 si personne ne l'a encore cliqué
        return result


class TextWithPopularity(nn.Module):
    """Pour entraîner un modèle de texte avec la popularité en renfort : score = t + g (b pop + c) + d log(1 + vu).

    La formule de HybridModel, mais ici le modèle de texte apprend aussi, sur le train, en même temps que b, c et d.
    Il n'a plus à expliquer les clics que la popularité explique déjà ; il apprend le reste, ce que ce lecteur-là
    préfère (l'idée de PP-Rec). Ces trois poids ne servent qu'à cela : à la fin, seul text_model est gardé.
    """

    inputs = HybridModel.inputs

    def __init__(self, text_model: nn.Module, gate_shown: float = 100):
        super().__init__()
        self.text_model = text_model
        self.gate_shown = gate_shown
        self.popularity_weight = nn.Parameter(torch.tensor(0.0))   # b
        self.bias = nn.Parameter(torch.tensor(0.0))                # c
        self.seen_weight = nn.Parameter(torch.tensor(0.0))         # d

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor, candidates: torch.Tensor,
                popularity: torch.Tensor, times_shown: torch.Tensor, seen_today: torch.Tensor) -> torch.Tensor:
        text = self.text_model(history, history_mask, candidates)               # (B, C)
        gate = times_shown / (times_shown + self.gate_shown)                    # (B, C)
        result = text + gate * (self.popularity_weight * popularity + self.bias)
        return result + self.seen_weight * torch.log1p(seen_today)
