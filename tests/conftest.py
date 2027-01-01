"""Ce qui sert à plusieurs fichiers de tests : un tout petit BERT et un tout petit MIND, sans rien télécharger."""

import pytest
import torch

# les mots des titres fabriqués dans les tests (les autres deviennent [UNK])
TINY_BERT_WORDS = ["dogs", "love", "parks", "cats", "sleep", "all", "day", "stocks", "fall",
                   "again", "new", "phone", "released", "rain", "expected", "tomorrow"]


@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory):
    """Un BERT minuscule tiré au hasard (2 couches de 16 nombres) et son tokenizer, enregistrés
    comme un modèle de Hugging Face : build_fastformer(bert_name=str(tiny_bert_dir)) le charge."""
    from transformers import BertConfig, BertModel, BertTokenizer

    folder = tmp_path_factory.mktemp("tiny_bert")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + TINY_BERT_WORDS   # [PAD] = 0, [CLS] = 2, [SEP] = 3
    tokenizer = BertTokenizer(vocab={word: number for number, word in enumerate(words)})
    tokenizer.save_pretrained(folder)

    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=2,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    BertModel(config, add_pooling_layer=False).save_pretrained(folder)
    return folder


@pytest.fixture(autouse=True)
def tiny_minilm(tiny_bert_dir):
    """Dans tous les tests, les modèles fastformer_minilm, _bert, _roberta et _e5 chargent le BERT minuscule au lieu
    de MiniLM (130 Mo à télécharger), BERT-base (420 Mo), RoBERTa-base (500 Mo) et E5-base (420 Mo).
    Un MonkeyPatch à part : monkeypatch.undo() dans un test ne l'enlève pas."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("newsrec.train.MINILM_NAME", str(tiny_bert_dir))
        patch.setattr("newsrec.train.BERT_NAME", str(tiny_bert_dir))
        patch.setattr("newsrec.train.ROBERTA_NAME", str(tiny_bert_dir))
        patch.setattr("newsrec.train.E5_NAME", str(tiny_bert_dir))
        yield


# Un tout petit MIND-large : 7 articles, le train (13 et 14 novembre), le dev (15 novembre)
# et le test officiel (16 – 18 novembre), sans étiquettes, avec N7 qui n'apparaît que là.
TINY_NEWS = {
    "N1": "sports\tgolf\tDogs love parks", "N2": "sports\tnba\tCats sleep all day",
    "N3": "sports\tgolf\tStocks fall again", "N4": "news\tmovies\tNew phone released",
    "N5": "sports\tnba\tRain expected tomorrow", "N6": "news\tmovies\tDogs sleep again",
    "N7": "sports\tgolf\tCats love rain",
}
TINY_SPLITS = {
    "train": (["N1", "N2", "N3", "N4", "N5"], [
        "1\tU1\t11/13/2019 8:00:00 AM\tN2 N3\tN1-1 N4-0 N5-0",
        "2\tU2\t11/13/2019 9:00:00 AM\tN1\tN1-1 N2-0",
        "3\tU1\t11/14/2019 8:00:00 AM\tN2 N3\tN1-1 N5-0",
        "4\tU3\t11/14/2019 9:00:00 AM\t\tN4-1 N2-0",          # historique vide
    ]),
    "dev": (["N4", "N5", "N6"], [
        "1\tU1\t11/15/2019 8:00:00 AM\tN2 N3\tN6-0 N1-1 N4-0",
        "2\tU2\t11/15/2019 9:00:00 AM\tN1 N4\tN5-1 N6-0",
    ]),
    "test": (["N5", "N6", "N7"], [                               # le test officiel : sans étiquettes
        "1\tU1\t11/16/2019 8:00:00 AM\tN2 N3\tN7 N1 N5",
        "2\tU4\t11/17/2019 9:00:00 AM\tN6\tN2 N7",
        "3\tU2\t11/18/2019 10:00:00 AM\tN1\tN4",
    ]),
}


def write_tiny_mind(folder, splits=("train", "dev", "test")):
    """Écrit news.tsv et behaviors.tsv de chaque ensemble dans folder/<ensemble>/, au format de MIND."""
    for split in splits:
        news_ids, behaviors = TINY_SPLITS[split]
        (folder / split).mkdir(parents=True)
        news = [f"{n}\t{TINY_NEWS[n]}\tabstract of {n}\thttps://x\t[]\t[]" for n in news_ids]
        (folder / split / "news.tsv").write_text("\n".join(news) + "\n", encoding="utf-8")
        (folder / split / "behaviors.tsv").write_text("\n".join(behaviors) + "\n", encoding="utf-8")
    return folder


@pytest.fixture
def tiny_mind_dir(tmp_path):
    """Le dossier d'un tout petit MIND-large (train, dev et test officiel)."""
    return write_tiny_mind(tmp_path / "large")
