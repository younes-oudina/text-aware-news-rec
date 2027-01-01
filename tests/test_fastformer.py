"""Tests de newsrec.models.fastformer. Lancer : uv run pytest tests/test_fastformer.py

Pas besoin de MIND, de GloVe ni de BERT : de petits vecteurs de mots tirés au hasard, des
titres fabriqués, des couches réglées à la main (identité, poids nuls) pour calculer les sorties
attendues à la main, et le BERT minuscule de tests/conftest.py.
"""

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModel

from newsrec.data.text import build_vocab
from newsrec.models.fastformer import (AttentionPooling, BertTitleEncoder, FastAttention,
                                       FastformerModel, MultiViewEncoder, TitleEncoder,
                                       UserEncoder, build_fastformer, masked_softmax)
from newsrec.train import fit

DIM, HEADS = 8, 2   # petites tailles pour des tests rapides


def random_word_vectors(n_words=10, word_dim=12):
    torch.manual_seed(0)
    vectors = torch.randn(n_words + 1, word_dim)
    vectors[0] = 0                               # le mot 0 est le padding
    return vectors


def identity_attention(dim, n_heads=1):
    """FastAttention avec query = key = value = out = identité et w_q = w_k = 0 (α et β uniformes)."""
    attention = FastAttention(dim, dim, n_heads)
    with torch.no_grad():
        for layer in [attention.query, attention.key, attention.value, attention.out]:
            layer.weight.copy_(torch.eye(dim))
            layer.bias.zero_()
        for layer in [attention.w_q, attention.w_k]:
            layer.weight.zero_()
            layer.bias.zero_()
    return attention


# --- masked_softmax -----------------------------------------------------------------------

def test_masked_softmax_sans_masque_est_le_softmax():
    scores = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 5.0]])
    mask = torch.ones(2, 3, dtype=torch.bool)
    assert torch.allclose(masked_softmax(scores, mask), torch.softmax(scores, dim=-1))


def test_masked_softmax_positions_masquees_a_zero():
    weights = masked_softmax(torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[True, True, False]]))
    expected = torch.softmax(torch.tensor([1.0, 2.0]), dim=0)
    assert torch.allclose(weights[0, :2], expected)
    assert weights[0, 2] == 0


def test_masked_softmax_ligne_entierement_masquee():
    weights = masked_softmax(torch.tensor([[1.0, 2.0]]), torch.tensor([[False, False]]))
    assert torch.equal(weights, torch.zeros(1, 2))   # pas de NaN


# --- FastAttention ------------------------------------------------------------------------

def test_fast_attention_n_heads_divise_dim():
    with pytest.raises(ValueError):
        FastAttention(12, 10, n_heads=3)


def test_fast_attention_calcul_a_la_main():
    # q = k = v = x = [[1, 2], [3, 4]] ; α uniforme -> global_q = [2, 3]
    # p = [2, 3] * x = [[2, 6], [6, 12]] ; β uniforme -> global_k = [4, 9]
    # u = [4, 9] * x = [[4, 18], [12, 36]] ; sortie = u + q = [[5, 20], [15, 40]]
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    out = identity_attention(2)(x, torch.ones(1, 2, dtype=torch.bool))
    assert torch.allclose(out, torch.tensor([[[5.0, 20.0], [15.0, 40.0]]]))


def test_fast_attention_ignore_les_positions_masquees():
    # même calcul : la 3e position est masquée, elle ne compte dans aucune des deux moyennes
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, -7.0]]])
    out = identity_attention(2)(x, torch.tensor([[True, True, False]]))
    assert torch.allclose(out[0, :2], torch.tensor([[5.0, 20.0], [15.0, 40.0]]))


def test_fast_attention_chaque_tete_a_son_alpha():
    # 2 têtes d'une dimension ; la tête 0 regarde la position 0, la tête 1 la position 1 :
    # global_q = [x_00, x_11] = [1, 1] ; p = x ; β uniforme -> global_k = [0,5 ; 0,5]
    # u = [0,5 ; 0,5] * x ; sortie = u + q = [[1,5 ; 0], [0 ; 1,5]]
    attention = identity_attention(2, n_heads=2)
    with torch.no_grad():
        attention.w_q.weight.copy_(torch.tensor([[100.0, 0.0], [0.0, 100.0]]))
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    out = attention(x, torch.ones(1, 2, dtype=torch.bool))
    assert torch.allclose(out, torch.tensor([[[1.5, 0.0], [0.0, 1.5]]]), atol=1e-4)


def fast_attention_by_hand(attention, x, mask):
    """Les 5 étapes de FastAttention pour une séquence x (N, in_dim), tête par tête (lent mais lisible)."""
    d = attention.head_dim
    kept = mask                                          # les positions qui comptent
    q, k, v = attention.query(x), attention.key(x), attention.value(x)   # (N, dim)

    # 1. α par tête, puis global_q
    scores_q = attention.w_q(q) / math.sqrt(d)           # (N, n_heads)
    global_q = torch.zeros(q.shape[1])
    for head in range(attention.n_heads):
        cols = slice(head * d, (head + 1) * d)
        alpha = torch.softmax(scores_q[kept, head], dim=0)
        global_q[cols] = (alpha[:, None] * q[kept, cols]).sum(0)

    # 2. p = global_q * k
    p = global_q * k

    # 3. β par tête, puis global_k
    scores_k = attention.w_k(p) / math.sqrt(d)
    global_k = torch.zeros(q.shape[1])
    for head in range(attention.n_heads):
        cols = slice(head * d, (head + 1) * d)
        beta = torch.softmax(scores_k[kept, head], dim=0)
        global_k[cols] = (beta[:, None] * p[kept, cols]).sum(0)

    # 4. et 5.
    u = global_k * v
    return attention.out(u) + q


def test_fast_attention_suit_les_formules():
    # des poids tirés au hasard, 2 têtes de 4 dimensions, la dernière position masquée
    torch.manual_seed(0)
    attention = FastAttention(6, DIM, HEADS)
    x = torch.randn(2, 5, 6)
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    with torch.no_grad():
        out = attention(x, mask)
        for b in range(2):
            expected = fast_attention_by_hand(attention, x[b], mask[b])
            assert torch.allclose(out[b][mask[b]], expected[mask[b]], atol=1e-5)


def test_fast_attention_forme():
    attention = FastAttention(12, DIM, HEADS)                       # 12 -> 8, comme 300 -> 256
    out = attention(torch.randn(3, 5, 12), torch.ones(3, 5, dtype=torch.bool))
    assert out.shape == (3, 5, DIM)


def test_fast_attention_sequence_vide_sans_nan():
    out = FastAttention(12, DIM, HEADS)(torch.randn(1, 4, 12), torch.zeros(1, 4, dtype=torch.bool))
    assert torch.isfinite(out).all()


# --- AttentionPooling ---------------------------------------------------------------------

def test_pooling_poids_uniformes_donne_la_moyenne():
    pooling = AttentionPooling(2, hidden=3)
    with torch.no_grad():
        pooling.query.weight.zero_()                                # tous les scores à 0
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [50.0, 50.0]]])
    out = pooling(x, torch.tensor([[True, True, False]]))           # la 3e position ne compte pas
    assert torch.allclose(out, torch.tensor([[2.0, 3.0]]))


def test_pooling_suit_la_formule():
    torch.manual_seed(0)
    pooling = AttentionPooling(DIM, hidden=5)
    x = torch.randn(1, 4, DIM)
    mask = torch.tensor([[True, True, True, False]])
    with torch.no_grad():
        # poids_i = softmax_i(query(tanh(proj(x_i)))) sur les 3 premières positions
        scores = pooling.query(torch.tanh(pooling.proj(x[0, :3]))).squeeze(-1)    # (3,)
        weights = torch.softmax(scores, dim=0)
        expected = (weights[:, None] * x[0, :3]).sum(0)
        assert torch.allclose(pooling(x, mask)[0], expected, atol=1e-6)


def test_pooling_forme_et_sequence_vide():
    pooling = AttentionPooling(DIM)
    out = pooling(torch.randn(3, 5, DIM), torch.tensor([[True] * 5, [True, False, False, False, False],
                                                        [False] * 5]))
    assert out.shape == (3, DIM)
    assert torch.equal(out[2], torch.zeros(DIM))                    # séquence vide -> vecteur nul


# --- TitleEncoder et UserEncoder ----------------------------------------------------------

def test_title_encoder_forme():
    encoder = TitleEncoder(random_word_vectors(), DIM, HEADS).eval()
    words = torch.randint(1, 11, (2, 3, 5))                         # (B, C, L)
    assert encoder(words).shape == (2, 3, DIM)


def test_title_encoder_part_des_vecteurs_donnes_et_les_ajuste():
    vectors = random_word_vectors()
    encoder = TitleEncoder(vectors, DIM, HEADS)
    assert torch.equal(encoder.embedding.weight, vectors)
    assert encoder.embedding.weight.requires_grad


def test_title_encoder_le_padding_ne_change_rien():
    encoder = TitleEncoder(random_word_vectors(), DIM, HEADS).eval()
    with torch.no_grad():
        short = encoder(torch.tensor([[3, 4]]))
        padded = encoder(torch.tensor([[3, 4, 0, 0]]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_title_encoder_dropout_seulement_en_entrainement():
    encoder = TitleEncoder(random_word_vectors(), DIM, HEADS, dropout=0.5)
    words = torch.randint(1, 11, (4, 5))
    with torch.no_grad():
        encoder.train()
        assert not torch.allclose(encoder(words), encoder(words))   # le dropout tire au hasard
        encoder.eval()
        assert torch.equal(encoder(words), encoder(words))


def test_title_encoder_titre_vide_sans_nan():
    encoder = TitleEncoder(random_word_vectors(), DIM, HEADS).eval()
    with torch.no_grad():
        assert torch.isfinite(encoder(torch.zeros(2, 5, dtype=torch.long))).all()


def test_user_encoder_ignore_les_positions_masquees():
    encoder = UserEncoder(DIM, HEADS).eval()
    vectors = torch.randn(1, 4, DIM)
    mask = torch.tensor([[True, True, False, False]])
    changed = vectors.clone()
    changed[0, 2:] = 99.0                                           # seulement là où c'est masqué
    with torch.no_grad():
        assert torch.allclose(encoder(vectors, mask), encoder(changed, mask), atol=1e-5)
        assert encoder(vectors, mask).shape == (1, DIM)


def test_user_encoder_historique_vide_vecteur_nul():
    encoder = UserEncoder(DIM, HEADS).eval()
    with torch.no_grad():
        out = encoder(torch.randn(2, 3, DIM), torch.zeros(2, 3, dtype=torch.bool))
    assert torch.equal(out, torch.zeros(2, DIM))


# --- FastformerModel ----------------------------------------------------------------------

NEWS = pd.DataFrame({"title": ["Dogs love parks", "Cats sleep all day", "Stocks fall again",
                               "Dogs love parks", "New phone released", "Rain expected tomorrow"],
                     "abstract": ["Dogs run in the park", "", "Markets drop again",
                                  "A city park opens", "", "Clouds and wind"],
                     "category": ["lifestyle", "lifestyle", "finance", "news", "tech", "weather"],
                     "subcategory": ["pets", "sleep", "markets", "parks", "phones", "forecast"]},
                    index=pd.Index([f"N{i}" for i in range(1, 7)], name="news_id"))
NEWS_INDEX = {f"N{i}": i for i in range(1, 7)}


def small_model():
    torch.manual_seed(0)
    return build_fastformer(NEWS, NEWS_INDEX, title_length=4, word_dim=12, dim=DIM, n_heads=HEADS)


def batch():
    """2 impressions : un historique avec du padding et un historique vide ; 3 candidats, dont un 0."""
    history = torch.tensor([[2, 3, 0], [0, 0, 0]])
    candidates = torch.tensor([[1, 4, 5], [6, 2, 0]])
    return history, history != 0, candidates


def test_model_un_score_par_candidat():
    model = small_model().eval()
    with torch.no_grad():
        scores = model(*batch())
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()


def test_model_score_est_le_produit_scalaire():
    model = small_model().eval()
    history, history_mask, candidates = batch()
    with torch.no_grad():
        u = model.user(history, history_mask)                       # (2, DIM)
        h = model.news_vectors(candidates)                          # (2, 3, DIM)
        expected = (h * u[:, None, :]).sum(-1)
        assert torch.allclose(model(history, history_mask, candidates), expected, atol=1e-5)


def test_model_meme_titre_meme_score():
    model = small_model().eval()                                    # N1 et N4 ont le même titre
    with torch.no_grad():
        scores = model(*batch())
    assert torch.allclose(scores[0, 0], scores[0, 1])


def test_model_memes_scores_en_mode_evaluation():
    model = small_model().eval()                                    # le dropout est coupé
    with torch.no_grad():
        assert torch.equal(model(*batch()), model(*batch()))


# --- candidate_attention : chaque candidat choisit les clics qui lui ressemblent -----------

def test_candidate_attention_calculee_a_la_main():
    model = FastformerModel(torch.zeros(1, 1), torch.nn.Identity(), dim=2, n_heads=1, candidate_attention=True).eval()
    c = math.sqrt(2) * math.log(3)                                  # divisé par √dim = √2 : il reste ln 3
    with torch.no_grad():
        model.candidate_query.weight.copy_(c * torch.tensor([[1.0, 0.0], [1.0, 0.0]]))    # W x = c (x_1, x_1)
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]])        # 2 clics, puis du padding (masqué)
    mask = torch.tensor([[True, True, False]])
    h = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])                    # 2 candidats

    with torch.no_grad():
        result = model.scores(x, mask, h)
        model.candidate_attention = False
        without = model.scores(x, mask, h)                          # u · h_n seulement
    # candidat (1, 0) : softmax(ln 3, 0) = (3/4, 1/4)     -> u_n = (0,75 ; 0,25) -> + 1 × 0,75
    # candidat (0, 2) : softmax(2 ln 3, 0) = (9/10, 1/10) -> u_n = (0,9 ; 0,1)   -> + 2 × 0,1
    assert torch.allclose(result - without, torch.tensor([[0.75, 0.2]]), atol=1e-5)


def attention_model(**kwargs):
    torch.manual_seed(0)
    return build_fastformer(NEWS, NEWS_INDEX, title_length=4, word_dim=12, dim=DIM, n_heads=HEADS,
                            candidate_attention=True, **kwargs)


def test_candidate_attention_historique_vide_et_padding():
    model = attention_model().eval()
    history, mask, candidates = batch()
    with torch.no_grad():
        scores = model(history, mask, candidates)
        longer = torch.cat([history, torch.zeros(2, 4, dtype=torch.long)], dim=1)       # 4 places de padding en plus
        assert torch.allclose(model(longer, longer != 0, candidates), scores, atol=1e-5)
    assert scores[1].tolist() == [0, 0, 0]                          # historique vide : pas de NaN
    assert scores[0].abs().min() > 0


def test_candidate_attention_apprend_avec_le_reste():
    model = attention_model()
    model(*batch()).sum().backward()
    assert model.candidate_query.weight.grad.abs().sum() > 0


def test_candidate_attention_absente_par_defaut(tiny_bert_dir):
    # les modèles enregistrés avant n'ont pas ce poids : ils doivent se recharger comme avant
    for views in [{}, {"multi_view": True}]:
        for titles in [{"word_dim": 12}, {"title_encoder": "bert", "bert_name": str(tiny_bert_dir)}]:
            args = {"dim": DIM, "n_heads": HEADS, **views, **titles}
            without = build_fastformer(NEWS, NEWS_INDEX, **args)
            with_it = build_fastformer(NEWS, NEWS_INDEX, **args, candidate_attention=True)
            assert set(with_it.state_dict()) - set(without.state_dict()) == {"candidate_query.weight"}
            assert with_it.candidate_query.weight.shape == (DIM, DIM)


def make_behaviors(n, seed=0):
    """n impressions de 6 candidats : N1 cliqué, les autres non (comme dans tests/test_train.py)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        candidates = [str(c) for c in rng.permutation(list(NEWS_INDEX))]
        rows.append({"impression_id": i, "user_id": f"U{i % 3}", "time": pd.Timestamp("2019-11-14"),
                     "history": ["N2", "N3"], "candidates": candidates,
                     "labels": [int(c == "N1") for c in candidates]})
    return pd.DataFrame(rows)


def test_model_apprend_avec_fit():
    model = small_model()
    history = fit(model, make_behaviors(32), None, NEWS_INDEX, epochs=5, batch_size=8, lr=1e-2,
                  verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]
    assert history["loss"].iloc[0] < 2 * math.log(5)                # perte de départ raisonnable


# --- build_fastformer ---------------------------------------------------------------------

def test_build_fastformer_sans_glove():
    model = small_model()
    vocab = build_vocab(NEWS["title"])
    assert isinstance(model, FastformerModel)
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 4)       # title_length = 4
    assert model.news_encoder.embedding.weight.shape == (len(vocab) + 1, 12)
    assert torch.equal(model.news_encoder.embedding.weight[0], torch.zeros(12))


def test_build_fastformer_avec_glove(tmp_path):
    path = tmp_path / "glove.txt"
    path.write_text("dogs 0.1 0.2 0.3\nparks 0.4 0.5 0.6\n", encoding="utf-8")
    model = build_fastformer(NEWS, NEWS_INDEX, glove_path=str(path), title_length=4, word_dim=3,
                             dim=DIM, n_heads=HEADS)
    vocab = build_vocab(NEWS["title"])
    weight = model.news_encoder.embedding.weight
    assert torch.allclose(weight[vocab["dogs"]], torch.tensor([0.1, 0.2, 0.3]))
    assert torch.allclose(weight[vocab["parks"]], torch.tensor([0.4, 0.5, 0.6]))


def test_build_fastformer_glove_path_relatif_au_projet(tmp_path, monkeypatch):
    (tmp_path / "glove.txt").write_text("dogs 0.1 0.2 0.3\n", encoding="utf-8")
    monkeypatch.setattr("newsrec.models.fastformer.PROJECT_DIR", tmp_path)   # le dossier du projet
    model = build_fastformer(NEWS, NEWS_INDEX, glove_path="glove.txt", title_length=4, word_dim=3,
                             dim=DIM, n_heads=HEADS)
    vocab = build_vocab(NEWS["title"])
    weight = model.news_encoder.embedding.weight
    assert torch.allclose(weight[vocab["dogs"]], torch.tensor([0.1, 0.2, 0.3]))


def test_build_fastformer_longueur_des_titres_par_defaut(tiny_bert_dir):
    glove = build_fastformer(NEWS, NEWS_INDEX, word_dim=12, dim=DIM, n_heads=HEADS)
    bert = build_fastformer(NEWS, NEWS_INDEX, title_encoder="bert", bert_name=str(tiny_bert_dir),
                            dim=DIM, n_heads=HEADS)
    assert glove.news_words.shape[1] == 20                          # mots
    assert bert.news_words.shape[1] == 32                           # tokens BERT


def test_build_fastformer_title_encoder_inconnu():
    with pytest.raises(ValueError):
        build_fastformer(NEWS, NEWS_INDEX, title_encoder="word2vec")


# --- news_vectors : chaque article n'est encodé qu'une fois (torch.unique) -----------------

def test_model_news_vectors_comme_sans_unique():
    model = small_model().eval()
    ids = torch.tensor([[1, 4, 1, 0], [0, 0, 6, 1]])                # des articles répétés et du padding
    with torch.no_grad():
        direct = model.news_encoder(model.news_words[ids])          # chaque place encodée, sans unique
        assert torch.allclose(model.news_vectors(ids), direct, atol=1e-6)


# --- BertTitleEncoder : BERT à la place de GloVe + Fastformer titre ------------------------
# Le BERT minuscule de tests/conftest.py : 2 couches de 16 nombres, 21 tokens ;
# [PAD] = 0, [CLS] = 2, [SEP] = 3, dogs = 5, love = 6, parks = 7.

def tiny_bert(tiny_bert_dir):
    return AutoModel.from_pretrained(tiny_bert_dir, add_pooling_layer=False)


def test_bert_title_encoder_forme(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM).eval()
    tokens = torch.randint(2, 21, (2, 3, 5))                        # (B, C, L), sans padding
    with torch.no_grad():
        assert encoder(tokens).shape == (2, 3, DIM)


def test_bert_title_encoder_le_padding_ne_change_rien(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM).eval()
    with torch.no_grad():
        short = encoder(torch.tensor([[2, 5, 6, 3]]))               # [CLS] dogs love [SEP]
        padded = encoder(torch.tensor([[2, 5, 6, 3, 0, 0]]))
    assert torch.allclose(short, padded, atol=1e-5)


def test_bert_title_encoder_titre_vide_vecteur_nul(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM).eval()
    with torch.no_grad():
        out = encoder(torch.tensor([[2, 5, 3, 0], [0, 0, 0, 0]]))   # un titre, puis l'article de padding
    assert torch.isfinite(out).all()
    assert torch.equal(out[1], torch.zeros(DIM))


def test_bert_title_encoder_seules_les_dernieres_couches_sont_ajustees(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM, trainable_layers=1)
    layers = encoder.bert.encoder.layer
    assert not any(p.requires_grad for p in encoder.bert.embeddings.parameters())
    assert not any(p.requires_grad for p in layers[0].parameters())
    assert all(p.requires_grad for p in layers[1].parameters())     # la dernière couche
    assert all(p.requires_grad for p in encoder.proj.parameters())
    assert all(p.requires_grad for p in encoder.pooling.parameters())

    frozen = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM, trainable_layers=0)
    assert not any(p.requires_grad for p in frozen.bert.parameters())

    with pytest.raises(ValueError):
        BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM, trainable_layers=3)   # il n'y en a que 2


def bert_model(tiny_bert_dir, **kwargs):
    torch.manual_seed(0)
    return build_fastformer(NEWS, NEWS_INDEX, title_encoder="bert", bert_name=str(tiny_bert_dir),
                            title_length=6, dim=DIM, n_heads=HEADS, **kwargs)


def test_build_fastformer_avec_bert(tiny_bert_dir):
    model = bert_model(tiny_bert_dir).eval()
    assert isinstance(model.news_encoder, BertTitleEncoder)
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 6)       # title_length = 6
    assert model.news_words[1].tolist() == [2, 5, 6, 7, 3, 0]       # [CLS] dogs love parks [SEP]
    assert model.news_words[0].tolist() == [0] * 6
    with torch.no_grad():
        scores = model(*batch())
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()


def test_build_fastformer_avec_bert_et_un_prefixe(tiny_bert_dir):
    model = bert_model(tiny_bert_dir, title_prefix="rain ")
    assert model.news_words[1].tolist() == [2, 18, 5, 6, 7, 3]      # [CLS] rain dogs love parks [SEP]


def test_build_fastformer_bert_sans_kernels_du_hub(tiny_bert_dir):
    # avec les kernels, model.train() sur GPU les télécharge : plantage hors ligne (job SLURM)
    for multi_view in (False, True):
        model = bert_model(tiny_bert_dir, multi_view=multi_view)
        encoder = model.news_encoder.title_encoder if multi_view else model.news_encoder
        assert encoder.bert.use_kernels is False
        model.train()
        assert encoder.bert.use_kernels is False


def test_model_bert_apprend_avec_fit_sans_toucher_aux_couches_figees(tiny_bert_dir):
    model = bert_model(tiny_bert_dir, bert_trainable_layers=1)
    layers = model.news_encoder.bert.encoder.layer
    frozen_before = copy.deepcopy(layers[0].state_dict())
    trained_before = copy.deepcopy(layers[1].state_dict())

    history = fit(model, make_behaviors(32), None, NEWS_INDEX, epochs=5, batch_size=8, lr=1e-2,
                  verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]
    for name, value in layers[0].state_dict().items():
        assert torch.equal(value, frozen_before[name])              # la couche figée n'a pas bougé
    assert any(not torch.equal(value, trained_before[name])         # la dernière couche, si
               for name, value in layers[1].state_dict().items())


# --- bert_cache : la sortie des couches figées de BERT, calculée une fois -----------------

TOKENS = torch.tensor([[2, 5, 6, 7, 3, 0],      # [CLS] dogs love parks [SEP]
                       [0, 0, 0, 0, 0, 0],      # l'article de padding : titre vide
                       [2, 8, 9, 3, 0, 0]])     # [CLS] cats sleep [SEP]


def test_bert_title_encoder_couches_a_la_main_comme_bert(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM).eval()
    tokens = TOKENS[[0, 2]]
    mask = tokens != 0
    with torch.no_grad():
        expected = encoder.bert(input_ids=tokens, attention_mask=mask.long()).last_hidden_state
        x = encoder.bert.embeddings(input_ids=tokens)
        x = encoder.run_layers(x, mask, encoder.bert.encoder.layer)   # les 2 couches, une par une
    assert torch.allclose(x, expected, atol=1e-6)


def test_bert_title_encoder_frozen_states_couches_figees_en_float16(tiny_bert_dir):
    encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM, trainable_layers=1)   # 1 couche figée sur 2
    encoder.train()
    states = encoder.frozen_states(TOKENS)
    assert states.shape == (3, 6, 16)                     # (N, L, H) : H = 16 pour le BERT minuscule
    assert states.dtype == torch.float16
    assert torch.equal(states[1], torch.zeros(6, 16, dtype=torch.float16))   # titre vide : zéro
    assert encoder.bert.training                          # le mode entraînement est remis

    # la sortie de la couche 1, sans dropout (calculée ici en mode évaluation)
    encoder.eval()
    with torch.no_grad():
        x = encoder.bert.embeddings(input_ids=TOKENS[[0, 2]])
        x = encoder.run_layers(x, TOKENS[[0, 2]] != 0, encoder.bert.encoder.layer[:1])
    assert torch.allclose(states[[0, 2]].float(), x, atol=1e-2)


def test_bert_title_encoder_depuis_le_cache_comme_sans_cache(tiny_bert_dir):
    for trainable in [0, 1, 2]:
        encoder = BertTitleEncoder(tiny_bert(tiny_bert_dir), DIM, trainable_layers=trainable).eval()
        layers = encoder.bert.encoder.layer
        with torch.no_grad():
            direct = encoder(TOKENS)                                  # tout BERT
            cached = encoder(TOKENS, encoder.frozen_states(TOKENS))   # les couches ajustées seulement

            # la sortie exacte des couches figées (float32) : sans l'écart du float16, le résultat est
            # le même à 1e-6 près ; le BERT minuscule change peu à chaque couche, d'où ce test serré
            x = encoder.bert.embeddings(input_ids=TOKENS[[0, 2]])
            x = encoder.run_layers(x, TOKENS[[0, 2]] != 0, layers[:encoder.n_frozen])
            exact = torch.zeros(3, 6, 16)
            exact[[0, 2]] = x
            from_exact = encoder(TOKENS, exact)
        assert torch.allclose(from_exact, direct, atol=1e-6)
        assert torch.allclose(cached, direct, atol=1e-2)          # le cache est en float16
        assert torch.equal(cached[1], torch.zeros(DIM))           # titre vide : vecteur nul


def test_model_bert_cache_memes_scores_que_sans_cache(tiny_bert_dir):
    direct = bert_model(tiny_bert_dir, bert_trainable_layers=1).eval()
    cached = bert_model(tiny_bert_dir, bert_trainable_layers=1, bert_cache=True).eval()
    assert cached.news_states is None                     # calculé au premier appel seulement
    with torch.no_grad():
        expected = direct(*batch())
        scores = cached(*batch())
    assert torch.allclose(scores, expected, atol=1e-2)
    assert cached.news_states.shape == (len(NEWS_INDEX) + 1, 6, 16)   # tous les articles, une fois

    # le même cache ensuite, et il n'est pas dans model.pt (on le recalcule au chargement)
    states = cached.news_states
    with torch.no_grad():
        cached(*batch())
    assert cached.news_states is states
    assert "news_states" not in cached.state_dict()


def test_model_bert_cache_apprend_sans_toucher_aux_couches_figees(tiny_bert_dir):
    model = bert_model(tiny_bert_dir, bert_trainable_layers=1, bert_cache=True)
    layers = model.news_encoder.bert.encoder.layer
    frozen_before = copy.deepcopy(layers[0].state_dict())
    trained_before = copy.deepcopy(layers[1].state_dict())

    history = fit(model, make_behaviors(32), None, NEWS_INDEX, epochs=5, batch_size=8, lr=1e-2,
                  verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]
    for name, value in layers[0].state_dict().items():
        assert torch.equal(value, frozen_before[name])              # la couche figée n'a pas bougé
    assert any(not torch.equal(value, trained_before[name])         # la dernière couche, si
               for name, value in layers[1].state_dict().items())


def test_bert_cache_seulement_avec_bert_sans_la_vue_abstract(tiny_bert_dir):
    with pytest.raises(ValueError, match="bert_cache"):
        build_fastformer(NEWS, NEWS_INDEX, dim=DIM, n_heads=HEADS, bert_cache=True)        # GloVe
    with pytest.raises(ValueError, match="bert_cache"):
        bert_model(tiny_bert_dir, multi_view=True, bert_cache=True)                        # avec l'abstract


# --- MultiViewEncoder : titre, abstract et catégorie (fastformer_multi_view) ---------------
# catégories de NEWS par ordre alphabétique : finance = 1, lifestyle = 2, news = 3, tech = 4, weather = 5

def multi_view_model():
    torch.manual_seed(0)
    return build_fastformer(NEWS, NEWS_INDEX, title_length=4, abstract_length=5, word_dim=12,
                            dim=DIM, n_heads=HEADS, multi_view=True)


def test_build_fastformer_multi_view_titre_abstract_categorie():
    model = multi_view_model()
    vocab = build_vocab(list(NEWS["title"]) + list(NEWS["abstract"]))
    assert isinstance(model.news_encoder, MultiViewEncoder)
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 4 + 5 + 1)    # titre | abstract | catégorie
    row = model.news_words[1].tolist()                                    # N1
    assert row[:4] == [vocab["dogs"], vocab["love"], vocab["parks"], 0]
    assert row[4:9] == [vocab["dogs"], vocab["run"], vocab["in"], vocab["the"], vocab["park"]]
    assert row[9] == 2                                                    # lifestyle
    assert model.news_words[2, 4:9].tolist() == [0] * 5                   # N2 : abstract vide
    assert model.news_words[0].tolist() == [0] * 10                       # l'article de padding
    weight = model.news_encoder.title_encoder.embedding.weight
    assert weight.shape[0] == len(vocab) + 1                              # les mots des abstracts aussi


def test_multi_view_les_deux_textes_ont_les_memes_vecteurs_de_mots():
    encoder = multi_view_model().news_encoder
    assert encoder.abstract_encoder.embedding is encoder.title_encoder.embedding


def test_multi_view_poids_egaux_donne_la_moyenne_des_vues():
    model = multi_view_model().eval()
    encoder = model.news_encoder
    words = model.news_words[torch.tensor([1, 3])]                        # N1 et N3 : les trois vues
    with torch.no_grad():
        encoder.fusion.query.weight.zero_()                               # tous les α égaux : 1/3
        r_title = encoder.title_encoder(words[:, :4])
        r_abstract = encoder.abstract_encoder(words[:, 4:9])
        r_category = torch.relu(encoder.category_proj(encoder.category_embedding(words[:, 9])))
        expected = (r_title + r_abstract + r_category) / 3
        assert torch.allclose(encoder(words), expected, atol=1e-6)


def test_multi_view_abstract_vide_moyenne_des_deux_autres_vues():
    model = multi_view_model().eval()
    encoder = model.news_encoder
    words = model.news_words[torch.tensor([2])]                           # N2 : abstract vide
    with torch.no_grad():
        encoder.fusion.query.weight.zero_()                               # α égaux entre les vues présentes
        r_title = encoder.title_encoder(words[:, :4])
        r_category = torch.relu(encoder.category_proj(encoder.category_embedding(words[:, 9])))
        assert torch.allclose(encoder(words), (r_title + r_category) / 2, atol=1e-6)   # pas / 3


def test_multi_view_un_abstract_vide_ne_compte_pas():
    model = multi_view_model().eval()
    encoder = model.news_encoder
    empty = model.news_words[torch.tensor([2])]                           # N2 : abstract vide
    full = model.news_words[torch.tensor([1])]                            # N1 : abstract présent
    with torch.no_grad():
        before_empty, before_full = encoder(empty), encoder(full)
        for layer in [encoder.abstract_encoder.fastformer, encoder.abstract_encoder.pooling]:
            for p in layer.parameters():                                  # la vue abstract seulement
                p.add_(1.0)
        assert torch.allclose(encoder(empty), before_empty, atol=1e-6)
        assert not torch.allclose(encoder(full), before_full, atol=1e-6)


def test_multi_view_article_de_padding_vecteur_nul():
    model = multi_view_model().eval()
    with torch.no_grad():
        out = model.news_encoder(model.news_words[torch.tensor([0])])
    assert torch.equal(out, torch.zeros(1, DIM))


def test_multi_view_scores_et_apprentissage():
    model = multi_view_model().eval()
    with torch.no_grad():
        scores = model(*batch())
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()
    history = fit(model, make_behaviors(32), None, NEWS_INDEX, epochs=5, batch_size=8, lr=1e-2,
                  verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]


def test_multi_view_sans_categorie(tiny_bert_dir):
    torch.manual_seed(0)
    model = build_fastformer(NEWS, NEWS_INDEX, title_length=4, abstract_length=5, word_dim=12,
                             dim=DIM, n_heads=HEADS, multi_view=True, use_category=False).eval()
    encoder = model.news_encoder
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 4 + 5)        # titre | abstract
    assert not hasattr(encoder, "category_embedding")
    words = model.news_words[torch.tensor([1, 3])]
    with torch.no_grad():
        encoder.fusion.query.weight.zero_()                               # α égaux : 1/2 chacun
        expected = (encoder.title_encoder(words[:, :4]) + encoder.abstract_encoder(words[:, 4:])) / 2
        assert torch.allclose(encoder(words), expected, atol=1e-6)


# --- le multi-vues avec BERT : titre et abstract par le même BERT --------------------------

def bert_multi_view_model(tiny_bert_dir, **kwargs):
    torch.manual_seed(0)
    return build_fastformer(NEWS, NEWS_INDEX, title_encoder="bert", bert_name=str(tiny_bert_dir),
                            title_length=6, abstract_length=7, dim=DIM, n_heads=HEADS,
                            multi_view=True, **kwargs)


def test_multi_view_bert_tokens_et_meme_bert(tiny_bert_dir):
    model = bert_multi_view_model(tiny_bert_dir)
    encoder = model.news_encoder
    assert isinstance(encoder, MultiViewEncoder)
    assert isinstance(encoder.title_encoder, BertTitleEncoder)
    assert encoder.abstract_encoder.bert is encoder.title_encoder.bert   # un seul BERT
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 6 + 7 + 1)    # titre | abstract | catégorie
    assert model.news_words[1, :6].tolist() == [2, 5, 6, 7, 3, 0]        # [CLS] dogs love parks [SEP]
    assert model.news_words[2, 6:13].tolist() == [0] * 7                 # N2 : abstract vide, que du padding
    assert model.news_words[1, 13].item() == 2                           # lifestyle


def test_multi_view_bert_abstract_vide_ne_compte_pas(tiny_bert_dir):
    model = bert_multi_view_model(tiny_bert_dir).eval()
    encoder = model.news_encoder
    empty = model.news_words[torch.tensor([2])]                          # N2 : abstract vide
    full = model.news_words[torch.tensor([1])]
    with torch.no_grad():
        before_empty, before_full = encoder(empty), encoder(full)
        for layer in [encoder.abstract_encoder.proj, encoder.abstract_encoder.pooling]:
            for p in layer.parameters():                                 # la vue abstract seulement
                p.add_(1.0)
        assert torch.allclose(encoder(empty), before_empty, atol=1e-6)
        assert not torch.allclose(encoder(full), before_full, atol=1e-6)


def test_multi_view_bert_apprend_avec_fit(tiny_bert_dir):
    model = bert_multi_view_model(tiny_bert_dir, bert_trainable_layers=1, use_category=False)
    assert model.news_words.shape[1] == 6 + 7                            # sans la catégorie
    history = fit(model, make_behaviors(32), None, NEWS_INDEX, epochs=5, batch_size=8, lr=1e-2,
                  verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]


# ---------- RoBERTa : le padding est le token 1, pas 0 ----------

def save_tiny_roberta(folder):
    """Un RoBERTa minuscule tiré au hasard (3 couches de 16 nombres), qui lit les titres lettre par lettre."""
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
    letters = "abcdefghijklmnopqrstuvwxyzĠ"                       # Ġ : l'espace, chez RoBERTa
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"] + list(letters) + [c.upper() for c in letters[:26]]
    RobertaTokenizer(vocab={t: i for i, t in enumerate(tokens)}, merges=[]).save_pretrained(folder)
    torch.manual_seed(0)
    config = RobertaConfig(vocab_size=len(tokens), hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=40, initializer_range=0.5)
    RobertaModel(config, add_pooling_layer=False).save_pretrained(folder)


def test_build_fastformer_avec_roberta_padding_1(tmp_path):
    save_tiny_roberta(tmp_path)
    news = NEWS.copy()
    empty = news.index[-1]
    news.loc[empty, "title"] = ""
    model = build_fastformer(news, NEWS_INDEX, title_encoder="bert", bert_name=str(tmp_path), dim=DIM,
                             n_heads=HEADS, title_length=12, bert_trainable_layers=1, bert_cache=True).eval()
    assert model.news_encoder.pad_id == 1
    assert model.news_words[0].tolist() == [1] * 12               # l'article de padding
    assert model.news_words[NEWS_INDEX[empty]].tolist() == [1] * 12
    assert model.news_words[1][0] == 0                            # <s>, un vrai token qui vaut 0

    ids = torch.arange(len(NEWS_INDEX) + 1)
    with torch.no_grad():
        cached = model.news_vectors(ids)
        model.bert_cache = False
        full = model.news_vectors(ids)
    torch.testing.assert_close(cached, full, atol=2e-3, rtol=0)   # le cache est en float16
    assert (full[0] == 0).all() and (full[NEWS_INDEX[empty]] == 0).all()
    assert full[1].abs().max() > 0.01


def test_multi_view_avec_roberta_la_categorie_1_n_est_pas_un_padding(tmp_path):
    # chez RoBERTa le padding des titres est 1, mais 1 est aussi une vraie catégorie (finance, N3)
    save_tiny_roberta(tmp_path)
    news = NEWS.copy()
    news.loc["N3", "title"] = ""
    model = build_fastformer(news, NEWS_INDEX, title_encoder="bert", bert_name=str(tmp_path), dim=DIM,
                             n_heads=HEADS, title_length=12, bert_trainable_layers=1, bert_cache=True,
                             multi_view=True, use_abstract=False, use_subcategory=True).eval()
    encoder = model.news_encoder
    n3 = NEWS_INDEX["N3"]
    assert model.news_words[0].tolist() == [1] * 12 + [0, 0]      # l'article de padding : 1 (titre), 0 (catégories)
    assert model.news_words[n3].tolist() == [1] * 12 + [1, 2]     # pas de titre, finance = 1, markets = 2

    torch.nn.init.zeros_(encoder.fusion.query.weight)             # poids égaux entre les vues présentes
    ids = torch.arange(len(NEWS_INDEX) + 1)
    with torch.no_grad():
        cached = model.news_vectors(ids)
        model.bert_cache = False
        full = model.news_vectors(ids)
        r_cat = torch.relu(encoder.category_proj(encoder.category_embedding(torch.tensor(1))))
        r_sub = torch.relu(encoder.subcategory_proj(encoder.subcategory_embedding(torch.tensor(2))))
    torch.testing.assert_close(cached, full, atol=2e-3, rtol=0)   # le cache est en float16
    assert (full[0] == 0).all()
    torch.testing.assert_close(full[n3], (r_cat + r_sub) / 2, atol=1e-6, rtol=0)   # sans le titre, vide


# --- multi-vues sans abstract : titre (BERT) + catégorie + sous-catégorie -------------------

def category_model(tiny_bert_dir, **kwargs):
    return bert_model(tiny_bert_dir, multi_view=True, use_abstract=False, use_subcategory=True, **kwargs)


def test_multi_view_titre_categorie_sous_categorie(tiny_bert_dir):
    model = category_model(tiny_bert_dir)
    encoder = model.news_encoder
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 6 + 1 + 1)     # titre | catégorie | sous-catégorie
    # catégories : finance 1, lifestyle 2, news 3, tech 4, weather 5
    assert model.news_words[:, 6].tolist() == [0, 2, 2, 1, 3, 4, 5]
    # sous-catégories : forecast 1, markets 2, parks 3, pets 4, phones 5, sleep 6
    assert model.news_words[:, 7].tolist() == [0, 4, 6, 2, 3, 5, 1]
    assert encoder.category_embedding.weight.shape == (5 + 1, 100)
    assert encoder.subcategory_embedding.weight.shape == (6 + 1, 100)
    assert not hasattr(encoder, "abstract_encoder")


def test_multi_view_sans_abstract_poids_egaux_donne_la_moyenne_des_trois_vues(tiny_bert_dir):
    model = category_model(tiny_bert_dir).eval()
    encoder = model.news_encoder
    torch.nn.init.zeros_(encoder.fusion.query.weight)                     # toutes les notes à 0 : poids 1/3
    words = model.news_words[1:]
    with torch.no_grad():
        r_title = encoder.title_encoder(words[:, :6])
        r_cat = torch.relu(encoder.category_proj(encoder.category_embedding(words[:, 6])))
        r_sub = torch.relu(encoder.subcategory_proj(encoder.subcategory_embedding(words[:, 7])))
        out = encoder(words)
        padding = encoder(model.news_words[:1])
    torch.testing.assert_close(out, (r_title + r_cat + r_sub) / 3, atol=1e-6, rtol=0)
    assert torch.equal(padding, torch.zeros(1, DIM))                      # l'article de padding


def test_multi_view_meme_titre_autre_sous_categorie_autre_vecteur(tiny_bert_dir):
    words = category_model(tiny_bert_dir).news_words[1:2]
    encoder = category_model(tiny_bert_dir).eval().news_encoder
    other = words.clone()
    other[0, 7] = 1                                                       # une autre sous-catégorie
    with torch.no_grad():
        assert not torch.allclose(encoder(words), encoder(other))


@pytest.mark.parametrize("trainable", [0, 1])
def test_multi_view_sans_abstract_cache_comme_sans_cache(tiny_bert_dir, trainable):
    model = category_model(tiny_bert_dir, bert_trainable_layers=trainable, bert_cache=True).eval()
    ids = torch.arange(len(NEWS_INDEX) + 1)
    with torch.no_grad():
        cached = model.news_vectors(ids)
        model.bert_cache = False
        full = model.news_vectors(ids)
    assert model.news_states.shape == (len(NEWS_INDEX) + 1, 6, 16)        # le cache : les titres seulement
    torch.testing.assert_close(cached, full, atol=2e-3, rtol=0)
    assert "news_states" not in model.state_dict()

    # les vraies sorties des couches figées, en float32 : exactement pareil
    encoder, words = model.news_encoder, model.news_words[1:]
    with torch.no_grad():
        states = encoder.title_encoder.bert.embeddings(input_ids=words[:, :6])
        layers = encoder.title_encoder.bert.encoder.layer[:encoder.title_encoder.n_frozen]
        states = encoder.title_encoder.run_layers(states, words[:, :6] != 0, layers)
        torch.testing.assert_close(encoder(words, states), encoder(words), atol=1e-6, rtol=0)


def test_multi_view_sans_abstract_apprend_les_categories_pas_les_couches_figees(tiny_bert_dir):
    model = category_model(tiny_bert_dir, bert_trainable_layers=0, bert_cache=True)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    history, mask, candidates = batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    torch.nn.functional.cross_entropy(model(history, mask, candidates), torch.zeros(2, dtype=torch.long)).backward()
    optimizer.step()
    for name, p in model.named_parameters():
        if ".bert." in name:
            assert torch.equal(p, before[name])                           # MiniLM figé
    for name in ["category_embedding", "subcategory_embedding", "category_proj", "subcategory_proj"]:
        assert not torch.equal(getattr(model.news_encoder, name).weight, before[f"news_encoder.{name}.weight"])


def test_multi_view_glove_sans_abstract():
    model = build_fastformer(NEWS, NEWS_INDEX, title_length=4, word_dim=12, dim=DIM, n_heads=HEADS,
                             multi_view=True, use_abstract=False, use_category=False, use_subcategory=True)
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 4 + 1)         # titre | sous-catégorie
    vocab = build_vocab(list(NEWS["title"]))
    assert model.news_encoder.title_encoder.embedding.weight.shape[0] == len(vocab) + 1   # sans les abstracts


def test_multi_view_au_moins_une_vue_en_plus_du_titre():
    with pytest.raises(ValueError, match="au moins une vue"):
        build_fastformer(NEWS, NEWS_INDEX, multi_view=True, use_abstract=False, use_category=False)
