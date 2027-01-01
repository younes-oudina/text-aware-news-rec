"""Fastformer pour MIND : les titres et l'utilisateur encodés par l'attention additive de Fastformer.

Wu et al. (2021), *Fastformer: Additive Attention Can Be All You Need*, arXiv:2108.09084.

    historique de u (50 titres de L mots)        article candidat n (1 titre de L mots)
                  |                                            |
                  +---------- embeddings GloVe ----------------+     chaque mot -> 300 nombres
                  |                                            |
                  +--- Fastformer titre + pooling (partagé) ---+     L × 300 -> 256 par titre
                  |                                            |
       Fastformer user + pooling                               |     50 × 256 -> 256
                  |                                            |
            vecteur user u (256)                   vecteur news h_n (256)
                  +------------- produit scalaire -------------+  -> score

Avec title_encoder="bert", BERT + pooling remplace « GloVe + Fastformer titre » (L tokens -> 256).
Le modèle fastformer_minilm, c'est title_encoder="bert" avec MiniLM-L12 (MINILM_NAME), un petit BERT ;
fastformer_minilm_frozen, le même avec MiniLM figé.
fastformer_bert_frozen et fastformer_bert : les deux mêmes étapes avec BERT-base (BERT_NAME) ;
fastformer_roberta : RoBERTa-base (ROBERTA_NAME), ajusté en une seule étape ; fastformer_roberta_frozen, figé.
Avec bert_cache=True, la sortie des couches figées de BERT est calculée une seule fois pour tous les
articles (le cache) : à chaque batch, seules les couches ajustées sont recalculées.

Avec multi_view=True (le modèle fastformer_multi_view), chaque article est vu par plusieurs vues,
comme dans NAML (Wu et al., 2019, *Neural News Recommendation with Attentive Multi-View Learning*, IJCAI) :

    titre      -> GloVe + Fastformer titre + pooling (ou BERT)     -> r_titre ─┐
    abstract   -> GloVe + Fastformer abstract + pooling (ou BERT)  -> r_abs   ─┼-> attention -> h_n (256)
    catégorie  -> embedding + dense (si use_category)              -> r_cat   ─┘

    h_n = α_titre r_titre + α_abs r_abs + α_cat r_cat, avec des poids α calculés pour chaque article.

use_abstract=False enlève l'abstract, use_subcategory=True ajoute la sous-catégorie. Les modèles
fastformer_minilm_multi_view_frozen et fastformer_minilm_multi_view : titre lu par MiniLM + catégorie
+ sous-catégorie, sans l'abstract, avec les deux mêmes étapes que fastformer_minilm.
fastformer_roberta_multi_view : les mêmes vues avec RoBERTa-base, en une seule étape.
fastformer_e5_multi_view : les mêmes vues avec E5-base (E5_NAME), un BERT-base entraîné à rapprocher les textes qui
parlent de la même chose (Wang et al., 2022, arXiv:2212.03533), et avec candidate_attention=True.

Avec candidate_attention=True, chaque candidat choisit en plus les clics qui lui ressemblent, comme dans DIN (Zhou et
al., 2018, *Deep Interest Network for Click-Through Rate Prediction*, KDD, arXiv:1706.06978) :

    a_i = softmax_i(h_n · W x_i / √dim)        x_i : le vecteur du i-ème clic de l'historique
    u_n = Σ a_i x_i                            l'utilisateur, vu par le candidat n
    score(u, n) = u · h_n + u_n · h_n

    uv run train --config configs/fastformer.yaml          # GloVe (scripts/download_glove.sh)
    uv run train --config configs/fastformer_minilm_frozen.yaml   # MiniLM-L12 figé (1re étape)
    uv run train --config configs/fastformer_minilm.yaml   # ses 2 dernières couches ajustées (2e étape, GPU)
    uv run train --config configs/fastformer_bert_frozen.yaml   # BERT-base figé (1re étape)
    uv run train --config configs/fastformer_bert.yaml     # ses 2 dernières couches ajustées (2e étape, GPU)
    uv run train --config configs/fastformer_roberta.yaml  # RoBERTa-base, 2 couches ajustées, en une étape (GPU)
    uv run train --config configs/fastformer_multi_view.yaml   # titre + abstract + catégorie
    uv run train --config configs/fastformer_minilm_multi_view_frozen.yaml   # MiniLM + catégorie + sous-catégorie
    uv run train --config configs/fastformer_minilm_multi_view.yaml   # puis ses 2 dernières couches ajustées
    uv run train --config configs/fastformer_roberta_multi_view.yaml   # RoBERTa + catégorie + sous-catégorie (GPU)
    uv run train --config configs/fastformer_e5_multi_view.yaml   # E5 + les mêmes vues, popularité en renfort (GPU)

    model = build_fastformer(data.news, news_index, glove_path="data/glove/glove.6B.300d.txt")
    scores = model(history, history_mask, candidates)        # (B, C), comme les autres modèles
"""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from newsrec.data.mind import DATA_DIR
from newsrec.data.text import (build_vocab, encode_categories, encode_titles, encode_titles_bert,
                               load_glove)

PROJECT_DIR = DATA_DIR.parent   # un glove_path relatif part du dossier du projet
GLOVE_TITLE_LENGTH = 20                 # mots par titre : 99 % des titres en ont au plus 20
BERT_TITLE_LENGTH = 32                  # tokens BERT, [CLS] et [SEP] compris : 99 % des titres en ont au plus 29
GLOVE_ABSTRACT_LENGTH = 50              # mots par abstract : 70 % des abstracts en ont au plus 50
BERT_ABSTRACT_LENGTH = 64               # tokens BERT par abstract : 68 % des abstracts en ont au plus 64
MINILM_NAME = "sentence-transformers/all-MiniLM-L12-v2"   # MiniLM-L12 : 12 couches de 384, 33 M de paramètres
BERT_NAME = "bert-base-uncased"         # BERT-base : 12 couches de 768, 110 M de paramètres
ROBERTA_NAME = "roberta-base"           # RoBERTa-base : 12 couches de 768, 125 M de paramètres
E5_NAME = "intfloat/e5-base-v2"         # E5-base : 12 couches de 768, 110 M de paramètres, comme BERT-base
CACHE_BATCH_SIZE = 512                  # titres passés ensemble dans BERT pour remplir le cache


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """softmax de scores sur dim, en ignorant les positions où mask vaut False (leur poids vaut 0).

    Une ligne entièrement masquée (ex. un historique vide) donne des poids tous nuls, sans NaN.
    Exemple : scores [1, 2, 3], mask [True, True, False]  ->  [softmax([1, 2]), 0]
    """
    scores = scores.masked_fill(~mask, float("-inf"))   # padding : exp(-inf) = 0, donc poids 0
    weights = torch.softmax(scores, dim=dim)
    return torch.nan_to_num(weights, nan=0.0)           # ligne entièrement masquée : nan -> 0


class FastAttention(nn.Module):
    """L'attention additive de Fastformer : (B, N, in_dim) et un masque (B, N) -> (B, N, dim).

    Pour chaque tête, avec q_i, k_i, v_i les vecteurs de la position i (seules les positions
    du masque comptent dans les deux moyennes) :
        1. α_i = softmax_i(w_q · q_i / √d_tête)        global_q = Σ α_i q_i
        2. p_i = global_q * k_i                         (produit terme à terme)
        3. β_i = softmax_i(w_k · p_i / √d_tête)        global_k = Σ β_i p_i
        4. u_i = global_k * v_i
        5. sortie_i = out(u_i) + q_i
    Le coût est linéaire en N (pas de matrice N × N comme dans un Transformer).
    """

    def __init__(self, in_dim: int, dim: int, n_heads: int):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) doit être un multiple de n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.query = nn.Linear(in_dim, dim)
        self.key = nn.Linear(in_dim, dim)
        self.value = nn.Linear(in_dim, dim)
        self.w_q = nn.Linear(dim, n_heads)   # étape 1 : un score α par tête pour chaque position
        self.w_k = nn.Linear(dim, n_heads)   # étape 3 : un score β par tête
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x : (B, N, in_dim), mask : (B, N)  ->  (B, N, dim)
        # Indice : q.view(B, N, n_heads, head_dim) sépare les têtes ; α a la forme (B, N, n_heads).
        B, N, in_dim = x.shape
        h, d = self.n_heads, self.head_dim
        Q = self.query(x)   # (B, N, in_dim) -> (B, N, dim)
        K = self.key(x)     # (B, N, in_dim) -> (B, N, dim)
        V = self.value(x)   # (B, N, in_dim) -> (B, N, dim)
        head_mask = mask.unsqueeze(-1)   # (B, N, 1) : le même masque pour toutes les têtes

        # 1. α : une note par tête et par position, puis global_q = Σ α_i q_i
        alpha = masked_softmax(self.w_q(Q) / d ** 0.5, head_mask, dim=1)   # (B, N, h), somme 1 sur N
        Q_heads = Q.view(B, N, h, d)                                        # (B, N, h, d)
        global_q = (alpha.unsqueeze(-1) * Q_heads).sum(dim=1)               # (B, h, d)
        global_q = global_q.reshape(B, 1, h * d)                            # (B, 1, dim)

        # 2. p_i = global_q * k_i
        P = global_q * K                                                    # (B, N, dim)

        # 3. β, puis global_k = Σ β_i p_i
        beta = masked_softmax(self.w_k(P) / d ** 0.5, head_mask, dim=1)    # (B, N, h)
        P_heads = P.view(B, N, h, d)                                        # (B, N, h, d)
        global_k = (beta.unsqueeze(-1) * P_heads).sum(dim=1)                # (B, h, d)
        global_k = global_k.reshape(B, 1, h * d)                            # (B, 1, dim)

        # 4. u_i = global_k * v_i
        U = global_k * V                                                    # (B, N, dim)

        # 5. sortie_i = out(u_i) + q_i
        return self.out(U) + Q


class AttentionPooling(nn.Module):
    """Résume une séquence (B, N, dim) en un vecteur (B, dim) : moyenne pondérée des positions.

    poids_i = softmax_i(query(tanh(proj(x_i)))), sur les positions du masque seulement ;
    une séquence entièrement masquée donne le vecteur nul.
    """

    def __init__(self, dim: int, hidden: int = 200):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.query = nn.Linear(hidden, 1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x : (B, N, dim), mask : (B, N)  ->  (B, dim)
        scores = self.query(torch.tanh(self.proj(x)))     # (B, N, 1) : une note par position
        scores = scores.squeeze(-1)                        # (B, N)
        weights = masked_softmax(scores, mask, dim=1)      # (B, N) : somme 1 sur les positions gardées
        result = (weights.unsqueeze(-1) * x).sum(dim=1)    # (B, dim)
        return result


class TitleEncoder(nn.Module):
    """Fastformer titre + pooling (partagé) : les numéros des mots d'un titre (…, L) -> (…, dim).

    Le mot 0 est le padding : il ne compte pas. Un titre vide donne le vecteur nul.
    """

    def __init__(self, word_vectors: torch.Tensor, dim: int = 256, n_heads: int = 16,
                 dropout: float = 0.2):
        super().__init__()
        # les vecteurs GloVe au départ, puis ajustés pendant l'entraînement (freeze=False)
        self.embedding = nn.Embedding.from_pretrained(word_vectors, freeze=False, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.fastformer = FastAttention(word_vectors.shape[1], dim, n_heads)   # 300 -> 256
        self.pooling = AttentionPooling(dim)

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        # words : (…, L), ex. (B, C, L) pour les candidats ou (B, 50, L) pour l'historique
        shape = words.shape
        flat = words.reshape(-1, shape[-1])          # 1. (M, L) : les M titres à la suite
        mask = flat != 0                              #    (M, L) : True pour un vrai mot
        x = self.embedding(flat)                      # 2. (M, L, 300)
        x = self.dropout(x)
        x = self.fastformer(x, mask)                  # 3. (M, L, dim)
        vectors = self.pooling(x, mask)               #    (M, dim)
        return vectors.reshape(*shape[:-1], -1)       # 4. (…, dim)


class MultiViewEncoder(nn.Module):
    """Plusieurs vues d'un article -> (…, dim), comme NAML : le titre, plus l'abstract, la catégorie
    et la sous-catégorie si on les demande.

    Chaque ligne de words contient le titre (title_length numéros), puis l'abstract, le numéro de la
    catégorie et celui de la sous-catégorie, pour les vues demandées : abstract_encoder=None, n_categories=0
    ou n_subcategories=0 : pas cette vue. Une somme pondérée des vues, avec des poids appris pour chaque
    article ; une vue vide (abstract vide, article de padding) ne compte pas.
    pad_id : le numéro du padding des textes.
    """

    def __init__(self, title_encoder: nn.Module, abstract_encoder: nn.Module | None, title_length: int,
                 dim: int = 256, n_categories: int = 0, category_dim: int = 100, pad_id: int = 0,
                 n_subcategories: int = 0):
        super().__init__()
        self.title_length = title_length
        self.pad_id = pad_id
        self.use_abstract = abstract_encoder is not None
        self.use_category = n_categories > 0
        self.use_subcategory = n_subcategories > 0
        self.title_encoder = title_encoder
        if self.use_abstract:
            self.abstract_encoder = abstract_encoder
        if self.use_category:
            self.category_embedding = nn.Embedding(n_categories + 1, category_dim, padding_idx=0)
            self.category_proj = nn.Linear(category_dim, dim)
        if self.use_subcategory:
            self.subcategory_embedding = nn.Embedding(n_subcategories + 1, category_dim, padding_idx=0)
            self.subcategory_proj = nn.Linear(category_dim, dim)
        self.fusion = AttentionPooling(dim)                        # les poids α des vues

    def forward(self, words: torch.Tensor, frozen: torch.Tensor | None = None) -> torch.Tensor:
        # words : (…, L), les vues à la suite ; frozen : le cache des titres (BertTitleEncoder), ou None
        shape = words.shape
        flat = words.reshape(-1, shape[-1])                     # (M, L)
        title = flat[:, :self.title_length]                     # (M, L_titre)
        rest = flat[:, self.title_length:]                      # abstract | catégorie | sous-catégorie
        if self.use_subcategory:                                # la dernière colonne
            subcategory, rest = rest[:, -1], rest[:, :-1]       # (M,)
        if self.use_category:                                   # celle d'avant
            category, rest = rest[:, -1], rest[:, :-1]          # (M,)
        abstract = rest                                         # (M, L_abstract), vide sans la vue abstract

        # une vue par champ : (M, dim) chacune, et si elle est présente
        if frozen is None:
            views = [self.title_encoder(title)]
        else:
            views = [self.title_encoder(title, frozen)]
        present = [(title != self.pad_id).any(dim=1)]
        if self.use_abstract:
            views.append(self.abstract_encoder(abstract))
            present.append((abstract != self.pad_id).any(dim=1))
        if self.use_category:
            views.append(torch.relu(self.category_proj(self.category_embedding(category))))
            present.append(category != 0)
        if self.use_subcategory:
            views.append(torch.relu(self.subcategory_proj(self.subcategory_embedding(subcategory))))
            present.append(subcategory != 0)

        # somme pondérée des vues présentes
        views = torch.stack(views, dim=1)                       # (M, nombre de vues, dim)
        present = torch.stack(present, dim=1)                   # (M, nombre de vues)
        vectors = self.fusion(views, present)                   # (M, dim)
        return vectors.reshape(*shape[:-1], -1)

    def frozen_states(self, words: torch.Tensor) -> torch.Tensor:
        """Le cache des titres (voir BertTitleEncoder.frozen_states) ; les catégories n'en ont pas besoin."""
        return self.title_encoder.frozen_states(words[:, :self.title_length])


class BertTitleEncoder(nn.Module):
    """BERT + pooling, à la place de GloVe + Fastformer titre : les tokens d'un titre (…, L) -> (…, dim).

    bert : un modèle de type BERT de Hugging Face (BertModel), ex. bert-base-uncased ; ses
    trainable_layers dernières couches sont ajustées, le reste est figé (0 : BERT figé).
    Le token pad_id est le padding : il ne compte pas. Un titre vide donne le vecteur nul.
    """

    def __init__(self, bert: nn.Module, dim: int = 256, trainable_layers: int = 2, pad_id: int = 0):
        super().__init__()
        layers = bert.encoder.layer                  # les couches de BERT (12 pour bert-base)
        if not 0 <= trainable_layers <= len(layers):
            raise ValueError(f"trainable_layers doit être entre 0 et {len(layers)}")

        self.bert = bert
        self.dim = dim
        self.pad_id = pad_id
        self.n_frozen = len(layers) - trainable_layers    # les n_frozen premières couches restent figées
        self.proj = nn.Linear(bert.config.hidden_size, dim)   # 768 -> 256 pour bert-base
        self.pooling = AttentionPooling(dim)

        # BERT figé, sauf ses trainable_layers dernières couches
        for p in self.bert.parameters():
            p.requires_grad = False
        for layer in layers[len(layers) - trainable_layers:]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, tokens: torch.Tensor, frozen: torch.Tensor | None = None) -> torch.Tensor:
        # tokens : (…, L), les numéros des tokens BERT (encode_titles_bert)
        # frozen : (…, L, H), la sortie des couches figées déjà calculée (le cache), ou None
        shape = tokens.shape
        flat = tokens.reshape(-1, shape[-1])         # (M, L)
        mask = flat != self.pad_id                   # (M, L) : True pour un vrai token
        has_tokens = mask.any(dim=1)                 # (M,) : False pour l'article de padding

        # BERT ne voit que les vrais titres ; un titre vide garde le vecteur nul
        vectors = torch.zeros(len(flat), self.dim, device=flat.device)   # (M, dim)
        if has_tokens.any():
            if frozen is None:                       # tout BERT, des tokens jusqu'à la dernière couche
                states = self.bert(input_ids=flat[has_tokens],
                                   attention_mask=mask[has_tokens].long()).last_hidden_state   # (M', L, H)
            else:                                    # seulement les couches ajustées, depuis le cache
                frozen = frozen.reshape(-1, *frozen.shape[-2:])[has_tokens].float()          # (M', L, H)
                states = self.run_layers(frozen, mask[has_tokens], self.bert.encoder.layer[self.n_frozen:])
            x = self.proj(states)                                         # (M', L, dim)
            vectors[has_tokens] = self.pooling(x, mask[has_tokens])       # (M', dim)
        return vectors.reshape(*shape[:-1], -1)      # (…, dim)

    def run_layers(self, states: torch.Tensor, mask: torch.Tensor, layers) -> torch.Tensor:
        """Passe les états (M, L, H) dans des couches de BERT ; mask (M, L) : True pour un vrai token."""
        from transformers.masking_utils import create_bidirectional_mask   # comme dans BertModel

        attention_mask = create_bidirectional_mask(config=self.bert.config, inputs_embeds=states,
                                                   attention_mask=mask)
        for layer in layers:
            states = layer(states, attention_mask)   # (M, L, H)
        return states

    @torch.no_grad()
    def frozen_states(self, tokens: torch.Tensor) -> torch.Tensor:
        """La sortie des couches figées (embeddings compris), sans dropout, pour chaque titre :
        (N, L) -> (N, L, H) en float16 ; un titre vide reste à zéro. C'est le cache, calculé une fois."""
        was_training = self.bert.training
        self.bert.eval()                             # pas de dropout dans le cache

        mask = tokens != self.pad_id                 # (N, L)
        rows = mask.any(dim=1).nonzero().flatten()   # les titres non vides
        states = torch.zeros(*tokens.shape, self.bert.config.hidden_size, dtype=torch.float16,
                             device=tokens.device)   # (N, L, H) : 1,6 Go pour MIND-small (65 239 × 32 × 384)
        for start in tqdm(range(0, len(rows), CACHE_BATCH_SIZE), desc="BERT cache", unit="batch",
                          mininterval=0.5, leave=False):
            part = rows[start:start + CACHE_BATCH_SIZE]
            x = self.bert.embeddings(input_ids=tokens[part])                       # (b, L, H)
            x = self.run_layers(x, mask[part], self.bert.encoder.layer[:self.n_frozen])
            states[part] = x.half()

        self.bert.train(was_training)
        return states


class UserEncoder(nn.Module):
    """Fastformer user + pooling : les vecteurs des titres cliqués (B, N, dim) et leur masque -> (B, dim)."""

    def __init__(self, dim: int = 256, n_heads: int = 16):
        super().__init__()
        self.fastformer = FastAttention(dim, dim, n_heads)
        self.pooling = AttentionPooling(dim)

    def forward(self, news_vectors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # news_vectors : (B, N, dim), mask : (B, N)  ->  (B, dim) ; historique vide -> vecteur nul
        x = self.fastformer(news_vectors, mask)     # (B, N, dim)
        return self.pooling(x, mask)                # (B, dim)


class FastformerModel(nn.Module):
    """score(u, n) = u · h_n, avec h_n = news_encoder(titre de n) et u = UserEncoder(titres de l'historique).

    news_words : (n_articles + 1, L), les numéros des mots (ou des tokens BERT) de chaque titre ;
    news_encoder : TitleEncoder (GloVe + Fastformer), BertTitleEncoder ou MultiViewEncoder, (…, L) -> (…, dim) ;
    candidate_attention=True : + u_n · h_n, avec u_n les clics qui ressemblent le plus au candidat n.
    """

    def __init__(self, news_words: torch.Tensor, news_encoder: nn.Module, dim: int = 256,
                 n_heads: int = 16, bert_cache: bool = False, candidate_attention: bool = False):
        super().__init__()
        self.register_buffer("news_words", news_words)   # suit le modèle sur le CPU ou le GPU
        self.news_encoder = news_encoder
        self.user_encoder = UserEncoder(dim, n_heads)
        self.candidate_attention = candidate_attention
        if candidate_attention:
            self.candidate_query = nn.Linear(dim, dim, bias=False)   # W : pour comparer un clic et un candidat

        # bert_cache (titres lus par BertTitleEncoder) : la sortie des couches figées de BERT pour chaque article,
        # calculée au premier appel ; pas dans model.pt (persistent=False), on la recalcule au chargement
        self.bert_cache = bert_cache
        self.register_buffer("news_states", None, persistent=False)

    def news_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        # ids : (…) numéros d'articles  ->  (…, dim)
        # Chaque article n'est encodé qu'une fois : dans un batch, seuls 36 % des numéros sont
        # différents (le padding 0 et les articles qui reviennent), d'où un calcul 3 fois plus court.
        unique, inverse = torch.unique(ids, return_inverse=True)   # unique[inverse] = ids
        words = self.news_words[unique]                            # (U, L) : U articles différents
        if self.bert_cache:
            if self.news_states is None:                           # au premier appel : le cache
                self.news_states = self.news_encoder.frozen_states(self.news_words)   # (n_articles + 1, L, H)
            vectors = self.news_encoder(words, self.news_states[unique])          # (U, dim)
        else:
            vectors = self.news_encoder(words)                     # (U, dim)
        return vectors[inverse]                                    # (…, dim) : chacun à sa place

    def user(self, history: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        # history, history_mask : (B, N)  ->  (B, dim)
        return self.user_encoder(self.news_vectors(history), history_mask)

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor,
                candidates: torch.Tensor) -> torch.Tensor:
        x = self.news_vectors(history)                 # (B, N, dim)
        h = self.news_vectors(candidates)              # (B, C, dim)
        return self.scores(x, history_mask, h)

    def scores(self, x: torch.Tensor, history_mask: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Les scores (B, C) à partir des vecteurs des clics, x (B, N, dim), et des candidats, h (B, C, dim)."""
        u = self.user_encoder(x, history_mask)         # (B, dim)
        scores = (h * u.unsqueeze(1)).sum(dim=-1)      # (B, C) : u · h_n pour chaque candidat
        if self.candidate_attention:
            q = self.candidate_query(x)                                # (B, N, dim) : W x_i
            a = h @ q.transpose(1, 2) / h.shape[-1] ** 0.5             # (B, C, N) : chaque candidat face à chaque clic
            a = masked_softmax(a, history_mask.unsqueeze(1), dim=-1)   # somme 1 sur les clics
            u_n = a @ x                                                # (B, C, dim) : l'utilisateur vu par le candidat
            scores = scores + (h * u_n).sum(dim=-1)                    # + u_n · h_n
        return scores


def build_fastformer(news: pd.DataFrame, news_index: dict[str, int], title_encoder: str = "glove",
                     glove_path: str | None = None, bert_name: str = BERT_NAME,
                     bert_trainable_layers: int = 2, title_length: int | None = None,
                     word_dim: int = 300, dim: int = 256, n_heads: int = 16, dropout: float = 0.2,
                     multi_view: bool = False, abstract_length: int | None = None,
                     use_abstract: bool = True, use_category: bool = True, use_subcategory: bool = False,
                     category_dim: int = 100, bert_cache: bool = False, seed: int = 0,
                     candidate_attention: bool = False, title_prefix: str = "") -> FastformerModel:
    """Prépare les titres et l'encodeur des articles, puis crée le modèle.

    title_encoder = "glove" (le schéma) : GloVe + Fastformer titre, title_length mots par titre
    (20 par défaut) ; sans glove_path (essais, tests) : des vecteurs de mots tirés au hasard.
    title_encoder = "bert" : BERT (bert_name, de Hugging Face) + pooling, title_length tokens
    par titre (32 par défaut), ses bert_trainable_layers dernières couches ajustées.
    multi_view = True : le titre, plus l'abstract si use_abstract (abstract_length mots, 50 par défaut,
    ou tokens BERT, 64), la catégorie si use_category et la sous-catégorie si use_subcategory, comme
    NAML ; avec BERT, les deux textes passent par le même BERT.
    bert_cache = True (BERT, sans la vue abstract) : la sortie des couches figées est calculée une seule fois.
    candidate_attention = True : chaque candidat choisit en plus les clics qui lui ressemblent (FastformerModel).
    title_prefix (BERT) : un texte placé devant chaque titre, "query: " pour E5.
    """
    if bert_cache and (title_encoder != "bert" or (multi_view and use_abstract)):
        raise ValueError("bert_cache ne marche qu'avec title_encoder='bert', sans la vue abstract")
    if multi_view and not (use_abstract or use_category or use_subcategory):
        raise ValueError("multi_view : il faut au moins une vue en plus du titre")

    if title_encoder == "glove":
        # 1. les mots de chaque titre (et de chaque abstract, s'il a sa vue)
        texts = news["title"]
        if multi_view and use_abstract:
            texts = pd.concat([news["title"], news["abstract"]])
        vocab = build_vocab(texts)
        title_words = encode_titles(news, news_index, vocab, title_length or GLOVE_TITLE_LENGTH)

        # 2. les vecteurs de départ des mots
        if glove_path is None:
            generator = torch.Generator().manual_seed(seed)
            word_vectors = torch.randn(len(vocab) + 1, word_dim, generator=generator) * 0.1
            word_vectors[0] = 0                                        # le padding
        else:
            word_vectors = load_glove(PROJECT_DIR / glove_path, vocab, word_dim, seed)

        # 3. l'encodeur des titres
        news_encoder = TitleEncoder(word_vectors, dim, n_heads, dropout)
        if not multi_view:
            return FastformerModel(title_words, news_encoder, dim, n_heads, candidate_attention=candidate_attention)

        # 4. multi-vues : l'abstract, avec son encodeur mais les mêmes vecteurs de mots
        abstract_encoder = None
        if use_abstract:
            abstract_words = encode_titles(news, news_index, vocab, abstract_length or GLOVE_ABSTRACT_LENGTH,
                                           column="abstract")
            abstract_encoder = TitleEncoder(word_vectors, dim, n_heads, dropout)
            abstract_encoder.embedding = news_encoder.embedding
        pad_id = 0

    elif title_encoder == "bert":
        from transformers import AutoModel, AutoTokenizer   # importé seulement si on s'en sert

        # 1. les tokens BERT de chaque titre (téléchargé au premier lancement)
        tokenizer = AutoTokenizer.from_pretrained(bert_name)
        title_words = encode_titles_bert(news, news_index, tokenizer, title_length or BERT_TITLE_LENGTH,
                                         prefix=title_prefix)

        # 2. BERT pré-entraîné, sans sa couche « pooler » (on fait notre propre pooling) ;
        # use_kernels=False : sinon, sur GPU, transformers télécharge des « kernels » CUDA pour la GELU
        # au passage en mode train, ce qui plante hors ligne (job SLURM) ; la GELU de PyTorch suffit
        bert = AutoModel.from_pretrained(bert_name, add_pooling_layer=False, use_kernels=False)
        news_encoder = BertTitleEncoder(bert, dim, bert_trainable_layers, tokenizer.pad_token_id)
        if not multi_view:
            return FastformerModel(title_words, news_encoder, dim, n_heads, bert_cache, candidate_attention)

        # 3. multi-vues : l'abstract, avec son pooling mais le même BERT
        abstract_encoder = None
        if use_abstract:
            abstract_words = encode_titles_bert(news, news_index, tokenizer,
                                                abstract_length or BERT_ABSTRACT_LENGTH, column="abstract")
            abstract_encoder = BertTitleEncoder(bert, dim, bert_trainable_layers, tokenizer.pad_token_id)
        pad_id = tokenizer.pad_token_id

    else:
        raise ValueError(f"title_encoder inconnu : {title_encoder} (choix : glove, bert)")

    # multi-vues : chaque ligne = titre | abstract | catégorie | sous-catégorie (les vues demandées), puis la fusion
    parts = [title_words]
    if use_abstract:
        parts.append(abstract_words)
    n_categories = 0
    if use_category:
        categories, category_index = encode_categories(news, news_index)
        parts.append(categories[:, None])
        n_categories = len(category_index)
    n_subcategories = 0
    if use_subcategory:
        subcategories, subcategory_index = encode_categories(news, news_index, column="subcategory")
        parts.append(subcategories[:, None])
        n_subcategories = len(subcategory_index)
    news_words = torch.cat(parts, dim=1)
    news_encoder = MultiViewEncoder(news_encoder, abstract_encoder, title_words.shape[1], dim,
                                    n_categories, category_dim, pad_id, n_subcategories)
    return FastformerModel(news_words, news_encoder, dim, n_heads, bert_cache, candidate_attention)
