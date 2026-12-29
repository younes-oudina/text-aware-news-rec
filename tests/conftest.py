"""Ce qui sert à plusieurs fichiers de tests : un tout petit BERT, sans rien télécharger."""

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
