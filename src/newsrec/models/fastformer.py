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

Avec multi_view=True (le modèle fastformer_multi_view), chaque article est vu par plusieurs vues,
comme dans NAML (Wu et al., 2019, *Neural News Recommendation with Attentive Multi-View Learning*, IJCAI) :

    titre      -> GloVe + Fastformer titre + pooling (ou BERT)     -> r_titre ─┐
    abstract   -> GloVe + Fastformer abstract + pooling (ou BERT)  -> r_abs   ─┼-> attention -> h_n (256)
    catégorie  -> embedding + dense (si use_category)              -> r_cat   ─┘

    h_n = α_titre r_titre + α_abs r_abs + α_cat r_cat, avec des poids α calculés pour chaque article.

    uv run train --config configs/fastformer.yaml          # GloVe (scripts/download_glove.sh)
    uv run train --config configs/fastformer_bert.yaml     # BERT (un GPU est conseillé)
    uv run train --config configs/fastformer_multi_view.yaml   # titre + abstract + catégorie

    model = build_fastformer(data.news, news_index, glove_path="data/glove/glove.6B.300d.txt")
    scores = model(history, history_mask, candidates)        # (B, C), comme les autres modèles
"""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn

from newsrec.data.mind import DEFAULT_DATA_DIR
from newsrec.data.text import (build_vocab, encode_categories, encode_titles, encode_titles_bert,
                               load_glove)

PROJECT_DIR = DEFAULT_DATA_DIR.parent   # un glove_path relatif part du dossier du projet
GLOVE_TITLE_LENGTH = 20                 # mots par titre : 99 % des titres en ont au plus 20
BERT_TITLE_LENGTH = 32                  # tokens BERT, [CLS] et [SEP] compris : 99 % des titres en ont au plus 29
GLOVE_ABSTRACT_LENGTH = 50              # mots par abstract : 70 % des abstracts en ont au plus 50
BERT_ABSTRACT_LENGTH = 64               # tokens BERT par abstract : 68 % des abstracts en ont au plus 64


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
    """Titre, abstract et, avec n_categories > 0, catégorie d'un article -> (…, dim), comme NAML.

    Chaque ligne de words contient le titre (title_length numéros), puis l'abstract, puis le numéro
    de la catégorie s'il y a une vue catégorie. Les deux textes ont chacun leur encodeur (TitleEncoder
    ou BertTitleEncoder), puis une somme pondérée des vues, avec des poids appris pour chaque article ;
    une vue vide (abstract vide, article de padding) ne compte pas. pad_id : le numéro du padding des textes.
    """

    def __init__(self, title_encoder: nn.Module, abstract_encoder: nn.Module, title_length: int,
                 dim: int = 256, n_categories: int = 0, category_dim: int = 100, pad_id: int = 0):
        super().__init__()
        self.title_length = title_length
        self.pad_id = pad_id
        self.use_category = n_categories > 0
        self.title_encoder = title_encoder                         # vue 1
        self.abstract_encoder = abstract_encoder                   # vue 2
        if self.use_category:                                      # vue 3
            self.category_embedding = nn.Embedding(n_categories + 1, category_dim, padding_idx=0)
            self.category_proj = nn.Linear(category_dim, dim)
        self.fusion = AttentionPooling(dim)                        # les poids α des vues

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        shape = words.shape
        flat = words.reshape(-1, shape[-1])                     # (M, L_titre + L_abstract (+ 1))
        title = flat[:, :self.title_length]                     # (M, L_titre)
        if self.use_category:
            abstract = flat[:, self.title_length:-1]            # (M, L_abstract)
            category = flat[:, -1]                              # (M,)
        else:
            abstract = flat[:, self.title_length:]

        # une vue par champ : (M, dim) chacune, et si elle est présente
        views = [self.title_encoder(title), self.abstract_encoder(abstract)]
        present = [(title != self.pad_id).any(dim=1), (abstract != self.pad_id).any(dim=1)]
        if self.use_category:
            views.append(torch.relu(self.category_proj(self.category_embedding(category))))
            present.append(category != 0)

        # somme pondérée des vues présentes
        views = torch.stack(views, dim=1)                       # (M, nombre de vues, dim)
        present = torch.stack(present, dim=1)                   # (M, nombre de vues)
        vectors = self.fusion(views, present)                   # (M, dim)
        return vectors.reshape(*shape[:-1], -1)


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
        self.proj = nn.Linear(bert.config.hidden_size, dim)   # 768 -> 256 pour bert-base
        self.pooling = AttentionPooling(dim)

        # BERT figé, sauf ses trainable_layers dernières couches
        for p in self.bert.parameters():
            p.requires_grad = False
        for layer in layers[len(layers) - trainable_layers:]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens : (…, L), les numéros des tokens BERT (encode_titles_bert)
        shape = tokens.shape
        flat = tokens.reshape(-1, shape[-1])         # (M, L)
        mask = flat != self.pad_id                   # (M, L) : True pour un vrai token
        has_tokens = mask.any(dim=1)                 # (M,) : False pour l'article de padding

        # BERT ne voit que les vrais titres ; un titre vide garde le vecteur nul
        vectors = torch.zeros(len(flat), self.dim, device=flat.device)   # (M, dim)
        if has_tokens.any():
            states = self.bert(input_ids=flat[has_tokens],
                               attention_mask=mask[has_tokens].long()).last_hidden_state   # (M', L, 768)
            x = self.proj(states)                                         # (M', L, dim)
            vectors[has_tokens] = self.pooling(x, mask[has_tokens])       # (M', dim)
        return vectors.reshape(*shape[:-1], -1)      # (…, dim)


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
    news_encoder : TitleEncoder (GloVe + Fastformer), BertTitleEncoder ou MultiViewEncoder, (…, L) -> (…, dim).
    """

    def __init__(self, news_words: torch.Tensor, news_encoder: nn.Module, dim: int = 256,
                 n_heads: int = 16):
        super().__init__()
        self.register_buffer("news_words", news_words)   # suit le modèle sur le CPU ou le GPU
        self.news_encoder = news_encoder
        self.user_encoder = UserEncoder(dim, n_heads)

    def news_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        # ids : (…) numéros d'articles  ->  (…, dim)
        # Chaque article n'est encodé qu'une fois : dans un batch, seuls 36 % des numéros sont
        # différents (le padding 0 et les articles qui reviennent), d'où un calcul 3 fois plus court.
        unique, inverse = torch.unique(ids, return_inverse=True)   # unique[inverse] = ids
        vectors = self.news_encoder(self.news_words[unique])      # (nombre d'articles différents, dim)
        return vectors[inverse]                                    # (…, dim) : chacun à sa place

    def user(self, history: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        # history, history_mask : (B, N)  ->  (B, dim)
        return self.user_encoder(self.news_vectors(history), history_mask)

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor,
                candidates: torch.Tensor) -> torch.Tensor:
        u = self.user(history, history_mask)           # (B, dim)
        h = self.news_vectors(candidates)              # (B, C, dim)
        scores = (h * u.unsqueeze(1)).sum(dim=-1)      # (B, C) : u · h_n pour chaque candidat
        return scores


def build_fastformer(news: pd.DataFrame, news_index: dict[str, int], title_encoder: str = "glove",
                     glove_path: str | None = None, bert_name: str = "bert-base-uncased",
                     bert_trainable_layers: int = 2, title_length: int | None = None,
                     word_dim: int = 300, dim: int = 256, n_heads: int = 16, dropout: float = 0.2,
                     multi_view: bool = False, abstract_length: int | None = None,
                     use_category: bool = True, category_dim: int = 100,
                     seed: int = 0) -> FastformerModel:
    """Prépare les titres et l'encodeur des articles, puis crée le modèle.

    title_encoder = "glove" (le schéma) : GloVe + Fastformer titre, title_length mots par titre
    (20 par défaut) ; sans glove_path (essais, tests) : des vecteurs de mots tirés au hasard.
    title_encoder = "bert" : BERT (bert_name, de Hugging Face) + pooling, title_length tokens
    par titre (32 par défaut), ses bert_trainable_layers dernières couches ajustées.
    multi_view = True : titre + abstract (abstract_length mots, 50 par défaut, ou tokens BERT, 64),
    plus la catégorie si use_category, comme NAML ; avec BERT, les deux textes passent par le même BERT.
    """
    if title_encoder == "glove":
        # 1. les mots de chaque titre (et de chaque abstract en multi-vues)
        texts = news["title"]
        if multi_view:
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
            return FastformerModel(title_words, news_encoder, dim, n_heads)

        # 4. multi-vues : l'abstract, avec son encodeur mais les mêmes vecteurs de mots
        abstract_words = encode_titles(news, news_index, vocab, abstract_length or GLOVE_ABSTRACT_LENGTH,
                                       column="abstract")
        abstract_encoder = TitleEncoder(word_vectors, dim, n_heads, dropout)
        abstract_encoder.embedding = news_encoder.embedding
        pad_id = 0

    elif title_encoder == "bert":
        from transformers import AutoModel, AutoTokenizer   # importé seulement si on s'en sert

        # 1. les tokens BERT de chaque titre (téléchargé au premier lancement)
        tokenizer = AutoTokenizer.from_pretrained(bert_name)
        title_words = encode_titles_bert(news, news_index, tokenizer, title_length or BERT_TITLE_LENGTH)

        # 2. BERT pré-entraîné, sans sa couche « pooler » (on fait notre propre pooling)
        bert = AutoModel.from_pretrained(bert_name, add_pooling_layer=False)
        news_encoder = BertTitleEncoder(bert, dim, bert_trainable_layers, tokenizer.pad_token_id)
        if not multi_view:
            return FastformerModel(title_words, news_encoder, dim, n_heads)

        # 3. multi-vues : l'abstract, avec son pooling mais le même BERT
        abstract_words = encode_titles_bert(news, news_index, tokenizer,
                                            abstract_length or BERT_ABSTRACT_LENGTH, column="abstract")
        abstract_encoder = BertTitleEncoder(bert, dim, bert_trainable_layers, tokenizer.pad_token_id)
        pad_id = tokenizer.pad_token_id

    else:
        raise ValueError(f"title_encoder inconnu : {title_encoder} (choix : glove, bert)")

    # multi-vues : chaque ligne = titre | abstract (| catégorie), puis la fusion des vues
    parts = [title_words, abstract_words]
    n_categories = 0
    if use_category:
        categories, category_index = encode_categories(news, news_index)
        parts.append(categories[:, None])
        n_categories = len(category_index)
    news_words = torch.cat(parts, dim=1)
    news_encoder = MultiViewEncoder(news_encoder, abstract_encoder, title_words.shape[1], dim,
                                    n_categories, category_dim, pad_id)
    return FastformerModel(news_words, news_encoder, dim, n_heads)
