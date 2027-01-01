"""Tests de newsrec.data.text. Lancer : uv run pytest tests/test_text.py

Pas besoin de MIND, du vrai fichier GloVe ni de BERT : des titres écrits à la main, un petit
fichier GloVe à 3 dimensions écrit dans un dossier temporaire et le tokenizer du BERT minuscule
de tests/conftest.py.
"""

import pandas as pd
import torch
from transformers import AutoTokenizer

from newsrec.data.text import (build_vocab, encode_categories, encode_titles, encode_titles_bert,
                               load_glove, tokenize)


# --- tokenize -----------------------------------------------------------------------------

def test_tokenize_minuscules_sans_ponctuation():
    assert tokenize("Biden's Plan: 3 things!") == ["biden", "s", "plan", "3", "things"]


def test_tokenize_titre_vide():
    assert tokenize("") == []


# --- build_vocab --------------------------------------------------------------------------

def test_build_vocab_du_plus_frequent_au_moins_frequent():
    # b : 3 fois, a et c : 1 fois (a avant c, ordre alphabétique)
    assert build_vocab(["a b", "b c", "b"]) == {"b": 1, "a": 2, "c": 3}


def test_build_vocab_egalite_ordre_alphabetique():
    assert build_vocab(["zebra apple", "mango"]) == {"apple": 1, "mango": 2, "zebra": 3}


def test_build_vocab_min_count():
    assert build_vocab(["a b", "b c", "b"], min_count=2) == {"b": 1}


def test_build_vocab_passe_par_tokenize():
    assert build_vocab(["Dogs, dogs!"]) == {"dogs": 1}


# --- encode_titles ------------------------------------------------------------------------

NEWS = pd.DataFrame({"title": ["Dogs love dogs", "Cats", "A very strange long title"],
                     "abstract": ["Dogs love parks", "", "A long title"],
                     "category": ["sports", "news", "sports"]},
                    index=pd.Index(["N1", "N2", "N3"], name="news_id"))
NEWS_INDEX = {"N1": 1, "N2": 2, "N3": 3}
VOCAB = {"dogs": 1, "love": 2, "cats": 3, "a": 4, "very": 5, "long": 6, "title": 7}   # sans "strange"


def test_encode_titles_forme_et_ligne_de_padding():
    words = encode_titles(NEWS, NEWS_INDEX, VOCAB, title_length=3)
    assert words.shape == (4, 3)                 # 3 articles + la ligne 0 du padding
    assert words.dtype == torch.long
    assert words[0].tolist() == [0, 0, 0]


def test_encode_titles_complete_par_des_zeros():
    words = encode_titles(NEWS, NEWS_INDEX, VOCAB, title_length=4)
    assert words[1].tolist() == [1, 2, 1, 0]     # dogs love dogs
    assert words[2].tolist() == [3, 0, 0, 0]     # cats


def test_encode_titles_saute_les_mots_inconnus_puis_coupe():
    # "strange" n'est pas dans le vocabulaire : a very long title, coupé à 3 mots
    words = encode_titles(NEWS, NEWS_INDEX, VOCAB, title_length=3)
    assert words[3].tolist() == [4, 5, 6]


def test_encode_titles_suit_news_index():
    words = encode_titles(NEWS, {"N1": 3, "N2": 2, "N3": 1}, VOCAB, title_length=4)
    assert words[3].tolist() == [1, 2, 1, 0]     # N1 est maintenant à la ligne 3


# --- load_glove ---------------------------------------------------------------------------

def test_encode_titles_une_autre_colonne():
    words = encode_titles(NEWS, NEWS_INDEX, VOCAB, title_length=4, column="abstract")
    assert words[1].tolist() == [1, 2, 0, 0]                        # "Dogs love parks" : parks inconnu
    assert words[2].tolist() == [0, 0, 0, 0]                        # abstract vide
    assert words[3].tolist() == [4, 6, 7, 0]                        # "A long title"


# --- encode_categories --------------------------------------------------------------------

def test_encode_categories_ordre_alphabetique_et_padding():
    categories, category_index = encode_categories(NEWS, NEWS_INDEX)
    assert category_index == {"news": 1, "sports": 2}
    assert categories.tolist() == [0, 2, 1, 2]                      # ligne 0 : l'article de padding
    assert categories.dtype == torch.long


def test_encode_categories_suit_news_index():
    categories, _ = encode_categories(NEWS, {"N1": 2, "N2": 1, "N3": 3})
    assert categories.tolist() == [0, 1, 2, 2]                      # N2 (news) est à la ligne 1


# --- load_glove ---------------------------------------------------------------------------

def write_glove(tmp_path):
    """Un petit fichier GloVe : 3 mots à 3 dimensions (zebra n'est pas dans le vocabulaire)."""
    path = tmp_path / "glove.txt"
    path.write_text("dogs 0.1 0.2 0.3\nlove 0.4 0.5 0.6\nzebra 1 1 1\n", encoding="utf-8")
    return path


def test_load_glove_vecteurs_du_fichier(tmp_path):
    vectors = load_glove(write_glove(tmp_path), {"dogs": 1, "love": 2, "cats": 3}, dim=3)
    assert vectors.shape == (4, 3)               # 3 mots + la ligne 0 du padding
    assert vectors.dtype == torch.float32
    assert torch.allclose(vectors[1], torch.tensor([0.1, 0.2, 0.3]))
    assert torch.allclose(vectors[2], torch.tensor([0.4, 0.5, 0.6]))
    assert torch.equal(vectors[0], torch.zeros(3))


def test_load_glove_mot_absent_tire_au_hasard(tmp_path):
    path = write_glove(tmp_path)
    vocab = {"dogs": 1, "love": 2, "cats": 3}    # cats n'est pas dans le fichier
    a = load_glove(path, vocab, dim=3, seed=0)
    b = load_glove(path, vocab, dim=3, seed=0)
    c = load_glove(path, vocab, dim=3, seed=1)
    assert torch.isfinite(a[3]).all() and a[3].abs().sum() > 0
    assert torch.equal(a, b)                     # même graine, mêmes vecteurs
    assert not torch.equal(a[3], c[3])


# --- encode_titles_bert -------------------------------------------------------------------
# tokenizer de tests/conftest.py : [PAD] = 0, [UNK] = 1, [CLS] = 2, [SEP] = 3, dogs = 5,
# love = 6, cats = 8 ; "a", "very", "strange", "long", "title" n'y sont pas : [UNK]

def test_encode_titles_bert_cls_titre_sep_puis_padding(tiny_bert_dir):
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokens = encode_titles_bert(NEWS, NEWS_INDEX, tokenizer, title_length=6)
    assert tokens.shape == (4, 6)                                   # 3 articles + le padding
    assert tokens.dtype == torch.long
    assert tokens[1].tolist() == [2, 5, 6, 5, 3, 0]                 # [CLS] dogs love dogs [SEP]
    assert tokens[2].tolist() == [2, 8, 3, 0, 0, 0]                 # [CLS] cats [SEP]
    assert tokens[0].tolist() == [0] * 6                            # l'article de padding


def test_encode_titles_bert_coupe_en_gardant_sep(tiny_bert_dir):
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokens = encode_titles_bert(NEWS, NEWS_INDEX, tokenizer, title_length=4)
    assert tokens[1].tolist() == [2, 5, 6, 3]                       # [CLS] dogs love [SEP]
    assert tokens[3].tolist() == [2, 1, 1, 3]                       # [CLS] a very [SEP] -> [UNK]


def test_encode_titles_bert_prefixe_devant_chaque_titre(tiny_bert_dir):
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokens = encode_titles_bert(NEWS, NEWS_INDEX, tokenizer, title_length=6, prefix="rain ")      # rain = 18
    assert tokens[1].tolist() == [2, 18, 5, 6, 5, 3]                # [CLS] rain dogs love dogs [SEP]
    assert tokens[2].tolist() == [2, 18, 8, 3, 0, 0]                # [CLS] rain cats [SEP]
    assert tokens[0].tolist() == [0] * 6                            # l'article de padding : pas même le préfixe
    empty = encode_titles_bert(NEWS, NEWS_INDEX, tokenizer, title_length=6, column="abstract", prefix="rain ")
    assert empty[2].tolist() == [0] * 6                             # un texte vide non plus


def test_encode_titles_bert_suit_news_index(tiny_bert_dir):
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokens = encode_titles_bert(NEWS, {"N1": 3, "N2": 2, "N3": 1}, tokenizer, title_length=6)
    assert tokens[3].tolist() == [2, 5, 6, 5, 3, 0]                 # N1 est à la ligne 3
    assert tokens[2].tolist() == [2, 8, 3, 0, 0, 0]


def test_encode_titles_bert_une_autre_colonne_texte_vide_en_padding(tiny_bert_dir):
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokens = encode_titles_bert(NEWS, NEWS_INDEX, tokenizer, title_length=6, column="abstract")
    assert tokens[1].tolist() == [2, 5, 6, 7, 3, 0]                 # [CLS] dogs love parks [SEP]
    assert tokens[2].tolist() == [0] * 6                            # abstract vide : pas même [CLS] [SEP]
