"""Préparation des titres pour un modèle de texte : mots, vocabulaire, vecteurs GloVe, tokens BERT.

    uv run pytest tests/test_text.py

    vocab = build_vocab(data.news["title"])                        # mot -> numéro, à partir de 1
    words = encode_titles(data.news, news_index, vocab, 20)       # (n_articles + 1, 20)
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
                  title_length: int = 20) -> torch.Tensor:
    """Les numéros des mots de chaque titre : un tenseur (len(news_index) + 1, title_length).

    - la ligne news_index[news_id] contient le titre de l'article news_id ;
    - les mots absents du vocabulaire sont sautés ;
    - un titre trop long est coupé à title_length mots, un titre trop court complété par des 0 ;
    - la ligne 0 (l'article de padding) ne contient que des 0.

    Exemple, title_length = 4 : "Dogs love dogs" avec {"dogs": 1, "love": 2}  ->  [1, 2, 1, 0]
    """
    words = torch.zeros(len(news_index) + 1, title_length, dtype=torch.long)

    for news_id, title in news["title"].items():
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


def encode_titles_bert(news: pd.DataFrame, news_index: dict[str, int], tokenizer,
                       title_length: int = 32) -> torch.Tensor:
    """Les numéros des tokens BERT de chaque titre : un tenseur (len(news_index) + 1, title_length).

    Chaque ligne : [CLS] les tokens du titre [SEP], puis le token de padding de BERT
    (tokenizer.pad_token_id, 0 pour bert-base-uncased) ; un titre trop long est coupé, [SEP] gardé.
    La ligne 0 (l'article de padding) ne contient que des tokens de padding.
    """
    tokens = torch.full((len(news_index) + 1, title_length), tokenizer.pad_token_id, dtype=torch.long)

    titles = news["title"].tolist()
    encoded = tokenizer(titles, max_length=title_length, truncation=True, padding="max_length")

    for news_id, numbers in zip(news.index, encoded["input_ids"]):
        row = news_index[news_id]
        tokens[row] = torch.tensor(numbers, dtype=torch.long)

    return tokens
