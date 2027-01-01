"""Préparation des articles pour un modèle de texte : mots, vocabulaire, vecteurs GloVe, tokens BERT, catégories.

    uv run pytest tests/test_text.py

    vocab = build_vocab(data.news["title"])                        # mot -> numéro, à partir de 1
    words = encode_titles(data.news, news_index, vocab, 20)       # (n_articles + 1, 20)
    abstracts = encode_titles(data.news, news_index, vocab, 50, column="abstract")
    categories, category_index = encode_categories(data.news, news_index)   # (n_articles + 1,)
    vectors = load_glove("data/glove/glove.6B.300d.txt", vocab)    # (len(vocab) + 1, 300)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    tokens = encode_titles_bert(data.news, news_index, tokenizer, 32)   # (n_articles + 1, 32)

20 mots par titre : 99 % des titres de MIND-small en ont au plus 20 (10,7 en moyenne).
Le numéro 0 est réservé au padding, comme pour les articles (build_news_index).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import torch


def tokenize(title: str) -> list[str]:
    """Les mots du titre, en minuscules ; seuls les lettres et les chiffres comptent.

    Exemple : "Biden's Plan: 3 things!"  ->  ["biden", "s", "plan", "3", "things"]
    """
    return re.findall(r"\w+", title.lower())


def build_vocab(titles: Iterable[str], min_count: int = 1) -> dict[str, int]:
    """Numéro de chaque mot vu au moins min_count fois dans les titres, à partir de 1 (0 = padding).

    Ordre des numéros : du mot le plus fréquent au moins fréquent ; à égalité, ordre alphabétique.
    Exemple : ["a b", "b c", "b"]  ->  {"b": 1, "a": 2, "c": 3}
    """
    counts = Counter()
    for title in titles:
        counts.update(tokenize(title))

    words = [word for word, count in counts.items() if count >= min_count]
    words.sort(key=lambda word: (-counts[word], word))   # le plus fréquent d'abord, puis a, b, c…

    vocab = {}
    for number, word in enumerate(words, start=1):
        vocab[word] = number
    return vocab


def encode_titles(news: pd.DataFrame, news_index: dict[str, int], vocab: dict[str, int],
                  title_length: int = 20, column: str = "title") -> torch.Tensor:
    """Les numéros des mots de chaque titre (ou d'une autre colonne de texte, ex. column="abstract") :
    un tenseur (len(news_index) + 1, title_length).

    - la ligne news_index[news_id] contient le texte de l'article news_id (vide : que des 0) ;
    - les mots absents du vocabulaire sont sautés ;
    - un titre trop long est coupé à title_length mots, un titre trop court complété par des 0 ;
    - la ligne 0 (l'article de padding) ne contient que des 0.

    Exemple, title_length = 4 : "Dogs love dogs" avec {"dogs": 1, "love": 2}  ->  [1, 2, 1, 0]
    """
    words = torch.zeros(len(news_index) + 1, title_length, dtype=torch.long)

    for news_id, title in news[column].items():
        numbers = [vocab[word] for word in tokenize(title) if word in vocab]   # mots inconnus sautés
        numbers = numbers[:title_length]                                        # puis coupé
        row = news_index[news_id]
        words[row, :len(numbers)] = torch.tensor(numbers, dtype=torch.long)

    return words


def load_glove(path: str | Path, vocab: dict[str, int], dim: int = 300,
               seed: int = 0) -> torch.Tensor:
    """Les vecteurs GloVe des mots du vocabulaire : un tenseur (len(vocab) + 1, dim).

    Le fichier a une ligne par mot : le mot puis ses dim nombres, séparés par des espaces.
    - ligne vocab[mot] : le vecteur du fichier ;
    - mot absent du fichier : un vecteur tiré au hasard, N(0, 0,1), avec torch.Generator().manual_seed(seed) ;
    - ligne 0 (padding) : que des 0 ;
    - les mots du fichier qui ne sont pas dans le vocabulaire sont ignorés.
    """
    generator = torch.Generator().manual_seed(seed)
    vectors = torch.randn(len(vocab) + 1, dim, generator=generator) * 0.1   # les mots absents du fichier
    vectors[0] = 0                                                         # le padding

    with open(path, encoding="utf-8") as f:
        for line in f:
            word, numbers = line.rstrip().split(" ", 1)
            if word not in vocab:
                continue                       # la plupart des 400 000 mots de GloVe
            vectors[vocab[word]] = torch.tensor([float(x) for x in numbers.split(" ")])

    return vectors


def encode_categories(news: pd.DataFrame, news_index: dict[str, int],
                      column: str = "category") -> tuple[torch.Tensor, dict[str, int]]:
    """Le numéro de la catégorie de chaque article : un tenseur (len(news_index) + 1,), et le numéro de chaque catégorie.

    Les catégories sont numérotées à partir de 1, dans l'ordre alphabétique ; la ligne 0 (l'article de padding) vaut 0.
    Exemple : catégories ["sports", "news", "sports"]  ->  {"news": 1, "sports": 2}, tenseur [0, 2, 1, 2]
    """
    names = sorted(news[column].unique())
    category_index = {}
    for number, name in enumerate(names, start=1):
        category_index[name] = number

    categories = torch.zeros(len(news_index) + 1, dtype=torch.long)
    for news_id, name in news[column].items():
        categories[news_index[news_id]] = category_index[name]

    return categories, category_index


def encode_titles_bert(news: pd.DataFrame, news_index: dict[str, int], tokenizer,
                       title_length: int = 32, column: str = "title", prefix: str = "") -> torch.Tensor:
    """Les numéros des tokens BERT de chaque titre (ou d'une autre colonne, ex. column="abstract") :
    un tenseur (len(news_index) + 1, title_length).

    Chaque ligne : [CLS] les tokens du texte [SEP], puis le token de padding de BERT
    (tokenizer.pad_token_id, 0 pour bert-base-uncased) ; un texte trop long est coupé, [SEP] gardé.
    Un texte vide et la ligne 0 (l'article de padding) ne contiennent que des tokens de padding.
    prefix : un texte placé devant chaque titre, ex. "query: " pour E5, qui a été entraîné avec.
    """
    tokens = torch.full((len(news_index) + 1, title_length), tokenizer.pad_token_id, dtype=torch.long)

    texts = news[column].tolist()
    encoded = tokenizer([prefix + text for text in texts], max_length=title_length, truncation=True,
                        padding="max_length")

    for news_id, text, numbers in zip(news.index, texts, encoded["input_ids"]):
        if not text.strip():
            continue                        # texte vide : pas même [CLS] [SEP], la vue ne comptera pas
        row = news_index[news_id]
        tokens[row] = torch.tensor(numbers, dtype=torch.long)

    return tokens
