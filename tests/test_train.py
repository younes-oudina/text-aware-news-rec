"""Tests de newsrec.train. Lancer : uv run pytest tests/test_train.py

Pas besoin des données MIND : des impressions fabriquées où N1 est toujours cliqué, et un
modèle minuscule qui apprend un score par article.
"""

import json
import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import newsrec.train
from newsrec.data.mind import MindData
from newsrec.data.sampling import TrainDataset
from newsrec.evaluate import evaluate_model, train_clicks
from newsrec.metrics import METRICS
from newsrec.models import PopularityModel, SubcategoryModel
from newsrec.train import (build_model, fit, load_model, main, save_run, softmax_loss,
                           train_one_epoch)

NEWS_INDEX = {f"N{i}": i for i in range(1, 7)}


def make_behaviors(n, seed=0):
    """n impressions de 6 candidats dans un ordre au hasard : N1 cliqué, N2 … N6 non cliqués."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        candidates = [str(c) for c in rng.permutation(list(NEWS_INDEX))]
        rows.append({
            "impression_id": i,
            "user_id": f"U{i % 3}",
            "time": pd.Timestamp("2019-11-14"),
            "history": ["N2", "N3"],
            "candidates": candidates,
            "labels": [int(c == "N1") for c in candidates],
        })
    return pd.DataFrame(rows)


def make_data():
    """Un petit MindData : 6 articles de 3 sous-catégories, train / valid / test fabriqués."""
    news = pd.DataFrame({"subcategory": ["golf", "nba", "golf", "movies", "nba", "golf"]},
                        index=pd.Index(list(NEWS_INDEX), name="news_id"))
    return MindData(news, make_behaviors(20), make_behaviors(10, seed=1),
                    make_behaviors(10, seed=2))


class BiasModel(nn.Module):
    """score = un nombre appris par article (au départ 0 pour tous)."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Embedding(len(NEWS_INDEX) + 1, 1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, history, history_mask, candidates):
        return self.bias(candidates).squeeze(-1)   # (B, C)


# --- softmax_loss -------------------------------------------------------------------------

def test_softmax_loss_positif_tres_au_dessus():
    scores = torch.tensor([[10.0, 0.0, 0.0]])
    assert softmax_loss(scores).item() < 1e-3


def test_softmax_loss_scores_egaux_vaut_ln_k_plus_1():
    scores = torch.zeros(8, 5)                     # 8 exemples : le positif et 4 négatifs
    assert softmax_loss(scores).item() == pytest.approx(math.log(5))


def test_softmax_loss_un_negatif_est_bpr():
    scores = torch.tensor([[2.0, 0.5], [-1.0, 1.0]])
    bpr = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()   # -log σ(s+ − s−)
    assert softmax_loss(scores).item() == pytest.approx(bpr.item())


# --- train_one_epoch ----------------------------------------------------------------------

def test_train_one_epoch_perte_moyenne_et_poids_modifies():
    torch.manual_seed(0)
    model = BiasModel()
    loader = DataLoader(TrainDataset(make_behaviors(8), NEWS_INDEX), batch_size=4, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    before = model.bias.weight.detach().clone()

    loss = train_one_epoch(model, loader, optimizer)

    assert isinstance(loss, float)
    # 1er batch : tous les scores à 0 -> ln 5 ; 2e batch : déjà mieux -> la moyenne est sous ln 5
    assert 0 < loss < math.log(5)
    assert not torch.equal(model.bias.weight, before)


def test_train_one_epoch_met_le_modele_en_mode_train():
    model = BiasModel().eval()
    loader = DataLoader(TrainDataset(make_behaviors(4), NEWS_INDEX), batch_size=4)
    train_one_epoch(model, loader, torch.optim.Adam(model.parameters(), lr=0.1))
    assert model.training


# --- fit ----------------------------------------------------------------------------------

def test_fit_historique():
    history = fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                  epochs=3, batch_size=8, lr=0.1, verbose=False)
    assert list(history.index) == [1, 2, 3]
    assert list(history.columns) == ["loss"] + METRICS


def test_fit_le_modele_apprend():
    history = fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                  epochs=5, batch_size=8, lr=0.1, verbose=False)
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]
    assert history["AUC"].iloc[-1] == pytest.approx(1.0)    # N1 passe en tête de chaque impression


def test_fit_sans_valid():
    model = BiasModel()
    history = fit(model, make_behaviors(20), None, NEWS_INDEX, epochs=2, batch_size=8, lr=0.1,
                  verbose=False)
    assert list(history.columns) == ["loss"]
    assert model.bias.weight[NEWS_INDEX["N1"]].item() > 0  # le modèle a quand même appris


def test_fit_reproductible():
    def run():
        model = BiasModel()
        history = fit(model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                      epochs=2, batch_size=8, lr=0.1, seed=3, verbose=False)
        return history, model.bias.weight.detach()

    history_1, weights_1 = run()
    history_2, weights_2 = run()
    pd.testing.assert_frame_equal(history_1, history_2)
    assert torch.equal(weights_1, weights_2)


def test_fit_revient_a_la_meilleure_epoque(monkeypatch):
    # faux evaluate_model : AUC 0,6 puis 0,8 puis 0,7, et on note les poids à chaque époque
    aucs = iter([0.6, 0.8, 0.7])
    weights = []

    def fake_evaluate_model(model, behaviors, news_index, **kwargs):
        weights.append(model.bias.weight.detach().clone())
        auc = next(aucs)
        return pd.DataFrame({m: [auc] for m in METRICS + ["impressions"]}, index=["tous"])

    monkeypatch.setattr("newsrec.train.evaluate_model", fake_evaluate_model)

    model = BiasModel()
    history = fit(model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                  epochs=3, batch_size=8, lr=0.1, verbose=False)

    assert history["AUC"].tolist() == [0.6, 0.8, 0.7]
    assert torch.equal(model.bias.weight, weights[1])        # les poids de l'époque 2
    assert not torch.equal(model.bias.weight, weights[2])    # et pas ceux de la dernière


def test_fit_affiche_une_barre_par_epoque(capsys):
    fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
        epochs=2, batch_size=8, lr=0.1)
    bars = capsys.readouterr().err                 # tqdm écrit sur la sortie d'erreur
    for epoch in ["epoch 1/2", "epoch 2/2"]:
        assert epoch in bars
    assert "loss=" in bars and "valid AUC=" in bars


def test_fit_sans_verbose_n_affiche_rien(capsys):
    fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
        epochs=2, batch_size=8, lr=0.1, verbose=False)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


# --- build_model --------------------------------------------------------------------------

def test_build_model():
    data = make_data()
    assert isinstance(build_model("popularity", data, NEWS_INDEX), PopularityModel)
    assert isinstance(build_model("subcategory", data, NEWS_INDEX), SubcategoryModel)
    with pytest.raises(ValueError):
        build_model("bert", data, NEWS_INDEX)


# --- save_run et load_model ---------------------------------------------------------------

def test_save_run_cree_les_fichiers(tmp_path):
    model = BiasModel()
    history = pd.DataFrame({"epoch": [1, 2], "loss": [1.5, 1.4], "AUC": [0.6, 0.7]})
    history = history.set_index("epoch")
    valid = pd.DataFrame({"AUC": [0.7, 0.5]}, index=["tous", "0"])

    run_dir = save_run(tmp_path / "run", {"model": "subcategory", "lr": 0.01}, model,
                       history, {"valid": valid})

    assert run_dir == tmp_path / "run"
    files = sorted(f.name for f in run_dir.iterdir())
    assert files == ["config.json", "history.csv", "model.pt", "valid.csv"]
    assert json.loads((run_dir / "config.json").read_text()) == {"model": "subcategory", "lr": 0.01}
    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "history.csv", index_col="epoch"), history)
    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "valid.csv", index_col=0), valid)


def test_save_run_sans_historique_ni_resultats(tmp_path):
    run_dir = save_run(tmp_path / "run", {"model": "popularity"}, BiasModel())
    assert sorted(f.name for f in run_dir.iterdir()) == ["config.json", "model.pt"]


def test_load_model_retrouve_les_poids(tmp_path):
    data = make_data()
    model = build_model("subcategory", data, NEWS_INDEX)
    fit(model, data.train, data.valid, NEWS_INDEX, epochs=2, batch_size=8, lr=0.1, verbose=False)
    save_run(tmp_path / "run", {"model": "subcategory"}, model)

    torch.manual_seed(123)                   # un autre tirage au départ : les poids doivent venir du fichier
    loaded = load_model(tmp_path / "run", data, NEWS_INDEX)

    assert isinstance(loaded, SubcategoryModel)
    assert torch.equal(loaded.subcat.weight, model.subcat.weight)


def test_load_model_popularity(tmp_path):
    data = make_data()
    model = build_model("popularity", data, NEWS_INDEX)
    save_run(tmp_path / "run", {"model": "popularity"}, model)
    loaded = load_model(tmp_path / "run", data, NEWS_INDEX)
    assert isinstance(loaded, PopularityModel)
    assert torch.equal(loaded.counts, model.counts)


# --- la commande uv run train -------------------------------------------------------------

def run_main(monkeypatch, tmp_path, *options):
    """Lance main() avec ces options, sur make_data() au lieu de MIND, et enregistre dans tmp_path."""
    monkeypatch.setattr("newsrec.train.load_mind", lambda config: make_data())
    monkeypatch.setattr(sys, "argv", ["train", "--results-dir", str(tmp_path), *options])
    main()
    return sorted(tmp_path.iterdir())        # les dossiers créés


def test_main_enregistre_un_dossier_par_lancement(monkeypatch, tmp_path):
    runs = run_main(monkeypatch, tmp_path, "--epochs", "2", "--lr", "0.1", "--batch-size", "8")
    assert len(runs) == 1
    run_dir = runs[0]
    assert run_dir.name.startswith("subcategory_")
    assert sorted(f.name for f in run_dir.iterdir()) == ["config.json", "history.csv",
                                                         "model.pt", "valid.csv"]
    config = json.loads((run_dir / "config.json").read_text())
    assert config["model"] == "subcategory"
    assert config["epochs"] == 2 and config["lr"] == 0.1
    assert "date" in config
    assert len(pd.read_csv(run_dir / "history.csv")) == 2          # une ligne par époque
    assert list(pd.read_csv(run_dir / "valid.csv", index_col=0).columns) == METRICS + ["impressions"]


def test_main_le_modele_recharge_donne_les_memes_resultats(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "2", "--lr", "0.1", "--batch-size", "8")[0]
    data = make_data()
    model = load_model(run_dir, data, NEWS_INDEX)
    saved = pd.read_csv(run_dir / "valid.csv", index_col=0)
    again = evaluate_model(model, data.valid, NEWS_INDEX, train_clicks(data.train))
    assert saved["AUC"].tolist() == pytest.approx(again["AUC"].tolist(), nan_ok=True)


def test_main_popularity_sans_historique(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--model", "popularity")[0]
    assert sorted(f.name for f in run_dir.iterdir()) == ["config.json", "model.pt", "valid.csv"]


def test_main_avec_test(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1", "--test")[0]
    assert (run_dir / "test.csv").exists()


def test_main_no_save(monkeypatch, tmp_path):
    assert run_main(monkeypatch, tmp_path, "--epochs", "1", "--no-save") == []


# --- point de reprise et --resume ---------------------------------------------------------

def fit_small(model, epochs, checkpoint=None):
    """fit sur les petites données, toujours avec les mêmes réglages."""
    data = make_data()
    return fit(model, data.train, data.valid, NEWS_INDEX, epochs=epochs, batch_size=8, lr=0.1,
               seed=3, verbose=False, checkpoint=checkpoint)


def cut_at_evaluation(monkeypatch, n):
    """Fait planter evaluate_model à son n-ième appel, comme un Ctrl+C pendant l'époque n."""
    real = newsrec.train.evaluate_model
    calls = []

    def evaluate_then_cut(*args, **kwargs):
        calls.append(1)
        if len(calls) == n:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr("newsrec.train.evaluate_model", evaluate_then_cut)


def test_fit_ecrit_un_point_de_reprise_apres_chaque_epoque(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    fit_small(BiasModel(), epochs=2, checkpoint=checkpoint)
    state = torch.load(checkpoint)
    assert state["epoch"] == 2
    assert len(state["rows"]) == 2
    assert set(state) == {"epoch", "model", "optimizer", "rows", "best_auc", "best_state", "rng"}


def test_fit_reprend_apres_une_coupure_comme_sans_coupure(monkeypatch, tmp_path):
    reference = BiasModel()
    history_reference = fit_small(reference, epochs=4)          # sans coupure

    checkpoint = tmp_path / "checkpoint.pt"
    cut_at_evaluation(monkeypatch, 3)                           # coupé pendant l'époque 3
    with pytest.raises(KeyboardInterrupt):
        fit_small(BiasModel(), epochs=4, checkpoint=checkpoint)
    monkeypatch.undo()
    assert torch.load(checkpoint)["epoch"] == 2                 # les époques 1 et 2 sont sauvées

    model = BiasModel()
    nn.init.normal_(model.bias.weight)                          # nouveau départ : poids différents
    history = fit_small(model, epochs=4, checkpoint=checkpoint) # reprise à l'époque 3

    pd.testing.assert_frame_equal(history, history_reference)
    assert torch.equal(model.bias.weight, reference.bias.weight)


def test_fit_reprise_d_un_entrainement_deja_fini(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    reference = BiasModel()
    history_reference = fit_small(reference, epochs=2, checkpoint=checkpoint)

    model = BiasModel()
    history = fit_small(model, epochs=2, checkpoint=checkpoint)   # rien à refaire
    pd.testing.assert_frame_equal(history, history_reference)
    assert torch.equal(model.bias.weight, reference.bias.weight)


def test_fit_reprise_affiche_un_message(tmp_path, capsys):
    checkpoint = tmp_path / "checkpoint.pt"
    fit_small(BiasModel(), epochs=1, checkpoint=checkpoint)
    data = make_data()
    fit(BiasModel(), data.train, data.valid, NEWS_INDEX, epochs=2, batch_size=8, lr=0.1, seed=3,
        checkpoint=checkpoint)
    assert capsys.readouterr().out.startswith("resumed after epoch 1")


def test_main_cree_le_dossier_des_le_depart_et_supprime_le_checkpoint_a_la_fin(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "2", "--lr", "0.1",
                       "--batch-size", "8")[0]
    assert not (run_dir / "checkpoint.pt").exists()


def test_main_interrompu_puis_resume(monkeypatch, tmp_path, capsys):
    options = ["--epochs", "3", "--lr", "0.1", "--batch-size", "8"]
    reference_dir = run_main(monkeypatch, tmp_path / "sans_coupure", *options)[0]

    # 1er lancement : coupé pendant l'époque 2
    cut_at_evaluation(monkeypatch, 2)
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "coupe", *options)
    run_dir = sorted((tmp_path / "coupe").iterdir())[0]
    assert sorted(f.name for f in run_dir.iterdir()) == ["checkpoint.pt", "config.json"]
    assert "--resume" in capsys.readouterr().out                # le message dit comment reprendre

    # 2e lancement : --resume, sans répéter les réglages
    monkeypatch.undo()
    run_main(monkeypatch, tmp_path / "coupe", "--resume", str(run_dir))

    assert sorted(f.name for f in run_dir.iterdir()) == ["config.json", "history.csv",
                                                         "model.pt", "valid.csv"]
    for name in ["history.csv", "valid.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(run_dir / name, index_col=0),
                                      pd.read_csv(reference_dir / name, index_col=0))
