"""Tests de newsrec.train. Lancer : uv run pytest tests/test_train.py

Pas besoin des données MIND : des impressions fabriquées où N1 est toujours cliqué, et un
modèle minuscule qui apprend un score par article.
"""

import copy
import json
import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader

import newsrec.train
from newsrec.data.mind import MIND_DIRS, MindData
from newsrec.data.popularity import add_popularity
from newsrec.data.sampling import TrainDataset
from newsrec.device import model_device
from newsrec.evaluate import evaluate_model, model_scores, train_clicks
from newsrec.metrics import METRICS
from newsrec.models import HybridModel, PopularityModel, SubcategoryModel
from newsrec.models.fastformer import (BERT_NAME, E5_NAME, MINILM_NAME, ROBERTA_NAME, BertTitleEncoder,
                                       MultiViewEncoder)
from newsrec.train import (CONFIGS_DIR, MODELS, POPULARITY_LR, build_model, data_for_model, evaluate_run, find_run,
                           fit, load_model, main, param_groups, read_config, run_test, save_run, softmax_loss,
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
            "time": pd.Timestamp("2019-11-14") + pd.Timedelta(hours=i),   # une impression par heure
            "history": ["N2", "N3"],
            "candidates": candidates,
            "labels": [int(c == "N1") for c in candidates],
        })
    return pd.DataFrame(rows)


def make_data():
    """Un petit MindData : 6 articles de 3 sous-catégories, train / valid / test fabriqués."""
    news = pd.DataFrame({"category": ["sports", "sports", "sports", "entertainment", "sports", "sports"],
                         "subcategory": ["golf", "nba", "golf", "movies", "nba", "golf"],
                         "title": ["Dogs love parks", "Cats sleep all day", "Stocks fall again",
                                   "Dogs love parks", "New phone released", "Rain expected tomorrow"],
                         "abstract": ["Dogs run in the park", "", "Markets drop again",
                                      "A city park opens", "", "Clouds and wind"]},
                        index=pd.Index(list(NEWS_INDEX), name="news_id"))
    return MindData(news, make_behaviors(20), make_behaviors(10, seed=1),
                    make_behaviors(12, seed=2))    # 12 impressions de test, 10 de valid : on les distingue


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


def scripted_auc(monkeypatch, aucs):
    """Remplace evaluate_model dans fit : l'AUC de chaque époque vient de aucs (None : coupure)."""
    aucs = iter(aucs)

    def fake_evaluate_model(model, behaviors, news_index, **kwargs):
        auc = next(aucs)
        if auc is None:
            raise KeyboardInterrupt                          # coupure pendant cette évaluation
        return pd.DataFrame({m: [auc] for m in METRICS + ["impressions"]}, index=["tous"])

    monkeypatch.setattr("newsrec.train.evaluate_model", fake_evaluate_model)


def fit_with_patience(**kwargs):
    return fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
               epochs=6, batch_size=8, lr=0.1, patience=2, verbose=False, **kwargs)


def test_fit_arret_anticipe_apres_patience_epoques_sans_progres(monkeypatch):
    # époque 2 : la meilleure (0,7) ; époques 3 et 4 : moins bien -> arrêt, l'époque 5 n'a pas lieu
    scripted_auc(monkeypatch, [0.6, 0.7, 0.65, 0.68, 0.9, 0.95])
    history = fit_with_patience()
    assert history["AUC"].tolist() == [0.6, 0.7, 0.65, 0.68]


def test_fit_arret_anticipe_une_egalite_compte_comme_un_progres(monkeypatch):
    # époque 3 : égalité avec la meilleure, le compteur repart de 0 ; arrêt après les époques 4 et 5
    scripted_auc(monkeypatch, [0.7, 0.6, 0.7, 0.6, 0.6, 0.9])
    history = fit_with_patience()
    assert history["AUC"].tolist() == [0.7, 0.6, 0.7, 0.6, 0.6]


def test_fit_sans_patience_toutes_les_epoques(monkeypatch):
    scripted_auc(monkeypatch, [0.7, 0.6, 0.5, 0.4])
    history = fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                  epochs=4, batch_size=8, lr=0.1, verbose=False)
    assert len(history) == 4


def test_fit_arret_anticipe_revient_a_la_meilleure_epoque(monkeypatch):
    weights = []
    aucs = iter([0.6, 0.7, 0.65, 0.68])

    def fake_evaluate_model(model, behaviors, news_index, **kwargs):
        weights.append(model.bias.weight.detach().clone())
        auc = next(aucs)
        return pd.DataFrame({m: [auc] for m in METRICS + ["impressions"]}, index=["tous"])

    monkeypatch.setattr("newsrec.train.evaluate_model", fake_evaluate_model)
    model = BiasModel()
    fit(model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX, epochs=6, batch_size=8,
        lr=0.1, patience=2, verbose=False)
    assert torch.equal(model.bias.weight, weights[1])        # les poids de l'époque 2


def test_fit_arret_anticipe_affiche_un_message(monkeypatch, capsys):
    scripted_auc(monkeypatch, [0.6, 0.7, 0.65, 0.68])
    fit(BiasModel(), make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX, epochs=6,
        batch_size=8, lr=0.1, patience=2)
    assert "early stopping after epoch 4" in capsys.readouterr().out


def test_fit_arret_anticipe_reprise_comme_sans_coupure(monkeypatch, tmp_path):
    scripted_auc(monkeypatch, [0.6, 0.7, 0.65, 0.68])
    model = BiasModel()
    full = fit(model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX, epochs=6,
               batch_size=8, lr=0.1, patience=2, verbose=False)

    # coupure pendant l'évaluation de l'époque 3, puis reprise depuis le point de l'époque 2
    checkpoint = tmp_path / "checkpoint.pt"
    scripted_auc(monkeypatch, [0.6, 0.7, None, 0.65, 0.68])
    with pytest.raises(KeyboardInterrupt):
        fit_with_patience(checkpoint=checkpoint)
    resumed_model = BiasModel()
    resumed = fit(resumed_model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX,
                  epochs=6, batch_size=8, lr=0.1, patience=2, verbose=False, checkpoint=checkpoint)
    pd.testing.assert_frame_equal(resumed, full)
    assert torch.equal(resumed_model.bias.weight, model.bias.weight)

    # reprise d'un entraînement déjà arrêté : plus aucune époque (aucune évaluation possible ici)
    scripted_auc(monkeypatch, [])
    again = fit_with_patience(checkpoint=checkpoint)
    pd.testing.assert_frame_equal(again, full)


# --- lr_decay : les pas descendent jusqu'à 0 ------------------------------------------------

def record_rates(monkeypatch):
    """Note les pas d'Adam à chaque batch (un par groupe de poids), sans rien changer à l'entraînement."""
    rates = []
    step = torch.optim.Adam.step

    def recorded_step(optimizer, *args, **kwargs):
        rates.append([group["lr"] for group in optimizer.param_groups])
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", recorded_step)
    return rates


def test_fit_lr_decay_les_pas_descendent_en_ligne_droite(monkeypatch):
    rates = record_rates(monkeypatch)
    args = {"epochs": 2, "batch_size": 8, "lr": 0.6, "verbose": False}
    fit(BiasModel(), make_behaviors(20), None, NEWS_INDEX, **args, lr_decay=True)
    # 20 clics par paquets de 8 : 3 batchs par époque, 6 en tout ; après k batchs, 0,6 × (1 - k / 6)
    assert [rate for rate, in rates] == pytest.approx([0.6, 0.5, 0.4, 0.3, 0.2, 0.1])

    rates.clear()
    fit(BiasModel(), make_behaviors(20), None, NEWS_INDEX, **args)
    assert [rate for rate, in rates] == [0.6] * 6                # sans lr_decay : toujours le même pas


def test_fit_lr_decay_garde_la_derniere_epoque(monkeypatch):
    aucs = iter([0.6, 0.8, 0.7])                                 # la meilleure sur valid : l'époque 2
    weights = []

    def fake_evaluate_model(model, behaviors, news_index, **kwargs):
        weights.append(model.bias.weight.detach().clone())
        auc = next(aucs)
        return pd.DataFrame({m: [auc] for m in METRICS + ["impressions"]}, index=["tous"])

    monkeypatch.setattr("newsrec.train.evaluate_model", fake_evaluate_model)
    model = BiasModel()
    history = fit(model, make_behaviors(20), make_behaviors(10, seed=1), NEWS_INDEX, epochs=3, batch_size=8,
                  lr=0.1, lr_decay=True, verbose=False)
    assert history["AUC"].tolist() == [0.6, 0.8, 0.7]
    assert torch.equal(model.bias.weight, weights[2])            # les poids de l'époque 3
    assert not torch.equal(model.bias.weight, weights[1])


def test_lr_decay_et_patience_ne_vont_pas_ensemble(monkeypatch, tmp_path, capsys):
    with pytest.raises(ValueError, match="patience"):
        fit(BiasModel(), make_behaviors(20), None, NEWS_INDEX, lr_decay=True, patience=2)
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "runs", "--lr-decay", "--patience", "2")
    assert "pas de --patience" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()                      # rien n'a été lancé


# --- with_popularity : la popularité en renfort pendant l'entraînement ------------------------

def with_signals(behaviors, popularity_n1):
    """Les colonnes de la popularité, écrites à la main : popularity_n1 pour N1, l'opposé pour les autres articles."""
    popularity = [np.array([popularity_n1 if c == "N1" else -popularity_n1 for c in candidates], dtype=np.float32)
                  for candidates in behaviors["candidates"]]
    return behaviors.assign(popularity=popularity, times_shown=[np.full(len(p), 900.0) for p in popularity],
                            seen_today=[np.zeros(len(p)) for p in popularity])


def test_fit_with_popularity_le_modele_n_apprend_que_le_reste():
    # N1 est toujours cliqué, et sa popularité le dit déjà : le modèle a moins à apprendre
    train = with_signals(make_behaviors(20), popularity_n1=10)
    weights = {}
    for with_popularity in [False, True]:
        model = BiasModel()
        fit(model, train, None, NEWS_INDEX, epochs=20, batch_size=8, lr=0.1, with_popularity=with_popularity,
            verbose=False)
        weights[with_popularity] = model.bias.weight[NEWS_INDEX["N1"]].item()
    assert 0 < weights[True] < 0.8 * weights[False]


def test_fit_with_popularity_evalue_et_garde_le_modele_seul():
    # dans valid, la popularité dit le contraire du train : si elle comptait, l'AUC serait 0
    train = with_signals(make_behaviors(20), popularity_n1=2)
    valid = with_signals(make_behaviors(10, seed=1), popularity_n1=-2)
    model = BiasModel()
    history = fit(model, train, valid, NEWS_INDEX, epochs=2, batch_size=8, lr=1e-4, with_popularity=True,
                  verbose=False)
    assert history["AUC"].tolist() == [1.0, 1.0]
    assert set(model.state_dict()) == {"bias.weight"}            # les 3 poids de la popularité ne sont pas gardés


def test_fit_with_popularity_ses_poids_ont_leur_propre_pas(monkeypatch):
    rates = record_rates(monkeypatch)
    train = with_signals(make_behaviors(20), popularity_n1=2)
    fit(small_minilm(), train, None, NEWS_INDEX, epochs=1, batch_size=10, lr=0.6, bert_lr=0.06, lr_decay=True,
        with_popularity=True, verbose=False)
    # 2 batchs : les pas de départ, puis la moitié ; dans l'ordre : MiniLM, le reste du modèle, la popularité
    assert POPULARITY_LR == 0.01
    assert rates == [pytest.approx([0.06, 0.6, 0.01]), pytest.approx([0.03, 0.3, 0.005])]


def test_fit_with_popularity_sans_les_colonnes_message_clair():
    with pytest.raises(ValueError, match="add_popularity"):
        fit(BiasModel(), make_behaviors(20), None, NEWS_INDEX, epochs=1, with_popularity=True, verbose=False)


# --- les barres de progression --------------------------------------------------------------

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


def test_build_model_avec_les_reglages_du_modele():
    model = build_model("subcategory", make_data(), NEWS_INDEX, dim=4)
    assert model.subcat.weight.shape == (3 + 1, 4)     # 3 sous-catégories + le padding, dim = 4
    with pytest.raises(TypeError):
        build_model("popularity", make_data(), NEWS_INDEX, dim=4)   # la popularité n'a pas de dim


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


def test_main_mind_small_par_defaut_mind_large_en_option(monkeypatch, tmp_path):
    configs = []                                        # le DataConfig reçu par load_mind
    monkeypatch.setattr("newsrec.train.load_mind", lambda config: configs.append(config) or make_data())
    for folder, options in [("small", []), ("large", ["--mind", "large"])]:
        monkeypatch.setattr(sys, "argv", ["train", "--epochs", "1", "--results-dir", str(tmp_path / folder),
                                          *options])
        main()
    assert configs[0].data_dir == MIND_DIRS["small"]
    assert configs[1].data_dir == MIND_DIRS["large"]
    run_dir = sorted((tmp_path / "large").iterdir())[0]
    assert read_run_config(run_dir)["mind"] == "large"


# --- la commande uv run test --------------------------------------------------------------

def make_runs(tmp_path, names):
    """Des dossiers de lancement terminés (avec un model.pt vide), pour find_run."""
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.pt").touch()


def test_find_run_dernier_lancement_du_modele(tmp_path):
    make_runs(tmp_path, ["fastformer_20261229-154657", "fastformer_20261229-220249",
                         "fastformer_multi_view_20261230-090000"])
    (tmp_path / "fastformer_20261230-100000").mkdir()    # en cours : pas encore de model.pt
    assert find_run("fastformer", tmp_path) == tmp_path / "fastformer_20261229-220249"
    assert find_run("fastformer_multi_view", tmp_path) == tmp_path / "fastformer_multi_view_20261230-090000"


def test_find_run_par_nom_de_dossier_ou_chemin(tmp_path):
    make_runs(tmp_path, ["fastformer_20261229-154657", "fastformer_20261229-220249"])
    assert find_run("fastformer_20261229-154657", tmp_path) == tmp_path / "fastformer_20261229-154657"
    assert find_run(str(tmp_path / "fastformer_20261229-154657")) == tmp_path / "fastformer_20261229-154657"


def test_find_run_introuvable(tmp_path):
    make_runs(tmp_path, ["fastformer_multi_view_20261230-090000"])    # pas un lancement de fastformer
    with pytest.raises(FileNotFoundError):
        find_run("fastformer", tmp_path)


def test_evaluate_run_ecrit_test_csv_et_le_renvoie(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1", "--lr", "0.1", "--batch-size", "8")[0]
    data = make_data()
    test = evaluate_run(run_dir, data, NEWS_INDEX)
    assert test.loc["tous", "impressions"] == 12    # le test de make_data, pas le valid (10)
    again = evaluate_model(load_model(run_dir, data, NEWS_INDEX), data.test, NEWS_INDEX, train_clicks(data.train))
    assert test["AUC"].tolist() == pytest.approx(again["AUC"].tolist(), nan_ok=True)
    saved = pd.read_csv(run_dir / "test.csv", index_col=0)
    assert saved["AUC"].tolist() == pytest.approx(test["AUC"].tolist(), nan_ok=True)


def run_test_command(monkeypatch, tmp_path, *options):
    """Lance run_test() avec ces options, sur make_data() au lieu de MIND, avec les lancements de tmp_path."""
    configs = []                                        # le DataConfig reçu par load_mind
    monkeypatch.setattr("newsrec.train.load_mind", lambda config: configs.append(config) or make_data())
    monkeypatch.setattr(sys, "argv", ["test", "--results-dir", str(tmp_path), *options])
    run_test()
    return configs[0]


def test_run_test_redonne_le_test_csv_de_train_test(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1", "--lr", "0.1", "--batch-size", "8", "--test")[0]
    expected = pd.read_csv(run_dir / "test.csv", index_col=0)
    assert expected.loc["tous", "impressions"] == 12    # le test de make_data, pas le valid (10)
    (run_dir / "test.csv").unlink()

    run_test_command(monkeypatch, tmp_path, "subcategory")

    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "test.csv", index_col=0), expected)


def test_run_test_garde_l_historique_du_lancement_et_tout_le_test(monkeypatch, tmp_path):
    run_main(monkeypatch, tmp_path, "--epochs", "1", "--max-history", "7", "--sample-frac", "0.5")
    config = run_test_command(monkeypatch, tmp_path, "subcategory")
    assert config.max_history == 7
    assert config.sample_frac == 1.0      # le test entier, même après un essai sur une partie des données


def test_run_test_lit_les_donnees_du_lancement(monkeypatch, tmp_path):
    run_main(monkeypatch, tmp_path, "--epochs", "1", "--mind", "large")
    config = run_test_command(monkeypatch, tmp_path, "subcategory")
    assert config.data_dir == MIND_DIRS["large"]


def test_run_test_lancement_introuvable(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_test_command(monkeypatch, tmp_path, "fastformer")
    assert "aucun lancement fastformer" in capsys.readouterr().err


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
    assert set(state) == {"epoch", "model", "optimizer", "scheduler", "rows", "best_auc", "best_state",
                          "bad_epochs", "rng"}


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


def test_fit_reprise_comme_sans_coupure_avec_lr_decay_et_with_popularity(monkeypatch, tmp_path):
    data = add_popularity(make_data(), NEWS_INDEX)

    def run(model, checkpoint=None):
        return fit(model, data.train, data.valid, NEWS_INDEX, epochs=4, batch_size=8, lr=0.1, seed=3, verbose=False,
                   checkpoint=checkpoint, lr_decay=True, with_popularity=True)

    reference = BiasModel()
    history_reference = run(reference)                          # sans coupure

    checkpoint = tmp_path / "checkpoint.pt"
    cut_at_evaluation(monkeypatch, 3)                           # coupé pendant l'époque 3
    with pytest.raises(KeyboardInterrupt):
        run(BiasModel(), checkpoint)
    monkeypatch.undo()

    model = BiasModel()
    nn.init.normal_(model.bias.weight)                          # nouveau départ : poids différents
    history = run(model, checkpoint)                            # reprise à l'époque 3, avec les pas déjà descendus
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


# --- fichiers de réglages : --config configs/<modèle>.yaml ---------------------------------

def write_config(path, text):
    """Écrit un petit fichier YAML de réglages et renvoie son chemin."""
    path.write_text(text, encoding="utf-8")
    return path


def read_run_config(run_dir):
    return json.loads((run_dir / "config.json").read_text())


def test_read_config(tmp_path):
    path = write_config(tmp_path / "c.yaml",
                        "model: subcategory\nbatch_size: 8\nlr: 1e-2\nmodel_args:\n  dim: 4\n")
    options, model_args = read_config(path)
    assert options == ["--model", "subcategory", "--batch-size", "8", "--lr", "1e-2"]
    assert model_args == {"dim": 4}


def test_read_config_fichier_vide(tmp_path):
    assert read_config(write_config(tmp_path / "c.yaml", "")) == ([], {})


def test_read_config_une_option_sans_valeur(tmp_path):
    path = write_config(tmp_path / "c.yaml", "lr_decay: true\nwith_popularity: false\nepochs: 3\n")
    assert read_config(path) == (["--lr-decay", "--epochs", "3"], {})       # true : l'option ; false : rien


def test_main_avec_config(monkeypatch, tmp_path):
    path = write_config(tmp_path / "c.yaml", "epochs: 2\nlr: 0.1\nbatch_size: 8\n"
                                             "model_args:\n  dim: 4\n")
    run_dir = run_main(monkeypatch, tmp_path / "runs", "--config", str(path))[0]

    config = read_run_config(run_dir)
    assert config["epochs"] == 2 and config["lr"] == 0.1 and config["batch_size"] == 8
    assert config["model_args"] == {"dim": 4}
    assert len(pd.read_csv(run_dir / "history.csv")) == 2              # 2 époques, comme le fichier
    assert load_model(run_dir, make_data(), NEWS_INDEX).subcat.weight.shape[1] == 4


def test_main_une_option_tapee_remplace_le_fichier(monkeypatch, tmp_path):
    path = write_config(tmp_path / "c.yaml", "epochs: 3\nlr: 0.1\nbatch_size: 8\n")

    # l'option tapée gagne, qu'elle soit écrite avant ou après --config
    after = run_main(monkeypatch, tmp_path / "apres", "--config", str(path), "--epochs", "1")[0]
    before = run_main(monkeypatch, tmp_path / "avant", "--epochs", "1", "--config", str(path))[0]

    for run_dir in [after, before]:
        config = read_run_config(run_dir)
        assert config["epochs"] == 1       # tapé
        assert config["lr"] == 0.1         # pris dans le fichier


def test_main_sans_config_garde_les_valeurs_par_defaut(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1")[0]
    config = read_run_config(run_dir)
    assert config["lr"] == 1e-3 and config["batch_size"] == 128 and config["n_negatives"] == 4
    assert config["model_args"] == {}
    assert "config" not in config


def test_main_config_avec_un_reglage_inconnu(monkeypatch, tmp_path, capsys):
    path = write_config(tmp_path / "c.yaml", "epochs: 1\ndimm: 4\n")   # faute de frappe
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "runs", "--config", str(path))
    assert "--dimm" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()                            # rien n'a été lancé


def test_main_resume_garde_les_reglages_du_modele(monkeypatch, tmp_path):
    path = write_config(tmp_path / "c.yaml", "epochs: 2\nlr: 0.1\nbatch_size: 8\n"
                                             "model_args:\n  dim: 4\n")
    cut_at_evaluation(monkeypatch, 2)                                   # coupé pendant l'époque 2
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "runs", "--config", str(path))
    run_dir = sorted((tmp_path / "runs").iterdir())[0]

    # sans --config : dim = 4 doit venir du config.json, sinon le point de reprise ne se recharge pas
    monkeypatch.undo()
    run_main(monkeypatch, tmp_path / "runs", "--resume", str(run_dir))
    assert len(pd.read_csv(run_dir / "history.csv")) == 2
    assert load_model(run_dir, make_data(), NEWS_INDEX).subcat.weight.shape[1] == 4


CONFIG_FILES = [path for path in sorted(CONFIGS_DIR.glob("*.yaml")) if path.read_text().strip()]


def save_text_run(run_dir, name, model_args):
    """Un lancement du modèle de texte `name`, avec les réglages qu'un modèle hybride a pour lui."""
    text_args = {key: value for key, value in model_args.items()
                 if key not in ["text_model", "gate_shown", "memory_hours", "delay_hours", "use_seen_today",
                                "use_similar_readers"]}
    model = build_model(name, make_data(), NEWS_INDEX, **text_args)
    return save_run(run_dir, {"model": name, "model_args": text_args}, model)


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_les_fichiers_de_configs_sont_valides(monkeypatch, tmp_path, tiny_bert_dir, path):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert settings["model"] in MODELS

    # pas de gros fichiers dans les tests : vecteurs de mots au hasard au lieu de GloVe,
    # et le BERT minuscule de conftest.py au lieu de bert-base-uncased
    model_args = settings.get("model_args") or {}
    if "glove_path" in model_args:
        model_args["glove_path"] = None
    if "bert_name" in model_args:
        model_args["bert_name"] = str(tiny_bert_dir)
    init_from = settings.pop("init_from", None)   # pas de lancement précédent dans tmp_path (voir les tests d'init_from)
    if settings["model"] == "hybrid":             # sauf pour hybrid, qui part toujours d'un modèle de texte
        save_text_run(tmp_path / "text", init_from, model_args)
        settings["init_from"] = str(tmp_path / "text")
    light = tmp_path / path.name
    light.write_text(yaml.safe_dump(settings), encoding="utf-8")

    run_dir = run_main(monkeypatch, tmp_path / "runs", "--config", str(light), "--epochs", "1")[0]
    config = read_run_config(run_dir)
    assert config["model"] == settings["model"]
    assert config["model_args"] == model_args


# --- régularisation : --weight-decay -------------------------------------------------------

def test_fit_weight_decay_garde_des_poids_plus_petits():
    data = make_data()
    sizes = {}
    for weight_decay in [0.0, 1.0]:
        model = BiasModel()
        fit(model, data.train, data.valid, NEWS_INDEX, epochs=3, batch_size=8, lr=0.1,
            weight_decay=weight_decay, verbose=False)
        sizes[weight_decay] = model.bias.weight.norm().item()
    assert sizes[1.0] < sizes[0.0]


def test_main_patience(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1", "--batch-size", "8", "--patience", "2")[0]
    assert read_run_config(run_dir)["patience"] == 2
    run_dir = run_main(monkeypatch, tmp_path / "sans", "--epochs", "1", "--batch-size", "8")[0]
    assert read_run_config(run_dir)["patience"] is None          # sans l'option : pas d'arrêt anticipé


def test_main_lr_decay_et_with_popularity(monkeypatch, tmp_path):
    options = ["--epochs", "2", "--lr", "0.1", "--batch-size", "8"]
    run_dir = run_main(monkeypatch, tmp_path / "avec", *options, "--lr-decay", "--with-popularity")[0]
    config = read_run_config(run_dir)
    assert config["lr_decay"] is True and config["with_popularity"] is True

    # le même entraînement, avec fit : les deux options sont bien arrivées, et les colonnes de la popularité aussi
    data = add_popularity(make_data(), NEWS_INDEX)
    torch.manual_seed(0)
    model = build_model("subcategory", data, NEWS_INDEX)
    fit(model, data.train, data.valid, NEWS_INDEX, epochs=2, lr=0.1, batch_size=8, lr_decay=True, with_popularity=True,
        verbose=False)
    saved = torch.load(run_dir / "model.pt")
    assert set(saved) == set(model.state_dict())
    assert all(torch.equal(saved[key], value) for key, value in model.state_dict().items())

    without = run_main(monkeypatch, tmp_path / "sans", *options)[0]
    config = read_run_config(without)
    assert config["lr_decay"] is False and config["with_popularity"] is False       # par défaut : ni l'un ni l'autre
    assert not torch.equal(torch.load(without / "model.pt")["subcat.weight"], saved["subcat.weight"])


def test_main_lr_decay_et_with_popularity_interrompu_puis_resume(monkeypatch, tmp_path):
    options = ["--epochs", "3", "--lr", "0.1", "--batch-size", "8", "--lr-decay", "--with-popularity"]
    complete = run_main(monkeypatch, tmp_path / "complet", *options)[0]
    cut_at_evaluation(monkeypatch, 2)                                  # coupé pendant l'époque 2
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "coupe", *options)
    run_dir = list((tmp_path / "coupe").iterdir())[0]
    monkeypatch.undo()
    run_main(monkeypatch, tmp_path / "coupe", "--resume", str(run_dir))      # les deux options : dans config.json
    for name in ["history.csv", "valid.csv"]:
        assert (run_dir / name).read_text() == (complete / name).read_text()
    assert torch.equal(torch.load(run_dir / "model.pt")["subcat.weight"],
                       torch.load(complete / "model.pt")["subcat.weight"])


def test_main_weight_decay(monkeypatch, tmp_path):
    options = ["--epochs", "2", "--lr", "0.1", "--batch-size", "8"]
    without = run_main(monkeypatch, tmp_path / "sans", *options)[0]
    typed = run_main(monkeypatch, tmp_path / "tape", *options, "--weight-decay", "1.0")[0]
    path = write_config(tmp_path / "c.yaml", "weight_decay: 1e-4\n")   # 1e-4 : lu comme du texte par YAML
    from_file = run_main(monkeypatch, tmp_path / "fichier", *options, "--config", str(path))[0]

    assert read_run_config(without)["weight_decay"] == 0.0             # par défaut : aucune
    assert read_run_config(typed)["weight_decay"] == 1.0
    assert read_run_config(from_file)["weight_decay"] == 1e-4

    def size(run_dir):
        return load_model(run_dir, make_data(), NEWS_INDEX).subcat.weight.norm()
    assert size(typed) < size(without)                                 # fit a bien reçu la valeur


# --- device (CPU ou GPU) ------------------------------------------------------------------
# Pas de GPU ici : le device "meta" de PyTorch joue le rôle d'un autre device que le CPU.

def test_softmax_loss_sur_le_device_des_scores():
    loss = softmax_loss(torch.zeros(2, 3, device="meta"))   # erreur si la cible restait sur le CPU
    assert loss.device.type == "meta"


class DeviceSpy(nn.Module):
    """Note le device de ses entrées ; ses scores restent calculés sur le CPU."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.devices = set()

    def forward(self, history, history_mask, candidates):
        self.devices |= {history.device.type, history_mask.device.type, candidates.device.type}
        return torch.zeros(candidates.shape) + self.bias     # (B, C)


def test_train_one_epoch_envoie_le_batch_sur_le_device_du_modele(monkeypatch):
    monkeypatch.setattr("newsrec.train.model_device", lambda model: torch.device("meta"))
    model = DeviceSpy()
    loader = DataLoader(TrainDataset(make_behaviors(4), NEWS_INDEX), batch_size=2)
    train_one_epoch(model, loader, torch.optim.Adam(model.parameters()))
    assert model.devices == {"meta"}


def test_main_device_par_defaut_auto(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)   # comme une machine sans GPU
    run_dir = run_main(monkeypatch, tmp_path / "auto", "--epochs", "1")[0]
    assert read_run_config(run_dir)["device"] == "auto"
    assert "device : cpu" in capsys.readouterr().out

    run_dir = run_main(monkeypatch, tmp_path / "cpu", "--epochs", "1", "--device", "cpu")[0]
    assert read_run_config(run_dir)["device"] == "cpu"


def test_main_met_le_modele_sur_le_device_demande(monkeypatch, tmp_path):
    asked = []
    seen = []

    def fake_get_device(name):
        asked.append(name)
        return torch.device("meta")

    def fake_fit(model, *args, **kwargs):
        seen.append(model_device(model).type)
        raise KeyboardInterrupt              # on s'arrête là : rien ne peut vraiment tourner sur meta

    monkeypatch.setattr("newsrec.train.get_device", fake_get_device)
    monkeypatch.setattr("newsrec.train.fit", fake_fit)
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, "--epochs", "1", "--device", "cuda:1")
    assert asked == ["cuda:1"]
    assert seen == ["meta"]                  # le modèle est sur le device avant l'entraînement


# --- tous les modèles de MODELS : ce que chacun doit respecter ------------------------------
# Un modèle ajouté à MODELS (et à build_model) passe automatiquement ces tests.

def contract_batch():
    """2 impressions : un historique avec du padding et un historique vide ; 3 candidats, dont un 0."""
    history = torch.tensor([[2, 3, 0], [0, 0, 0]])
    candidates = torch.tensor([[1, 4, 5], [6, 2, 0]])
    return {"history": history, "history_mask": history != 0, "candidates": candidates,
            "popularity": torch.tensor([[0.5, -1.0, 0.0], [2.0, 0.1, 0.0]]),      # pour le modèle hybride
            "times_shown": torch.tensor([[3.0, 100.0, 0.0], [20.0, 0.0, 0.0]]),
            "seen_today": torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])}


@pytest.mark.parametrize("name", MODELS)
def test_modele_un_score_fini_par_candidat(name):
    model = build_model(name, make_data(), NEWS_INDEX).eval()
    with torch.no_grad():
        scores = model_scores(model, contract_batch())
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("name", MODELS)
def test_modele_memes_scores_en_mode_evaluation(name):
    model = build_model(name, make_data(), NEWS_INDEX).eval()
    with torch.no_grad():
        assert torch.equal(model_scores(model, contract_batch()), model_scores(model, contract_batch()))


@pytest.mark.parametrize("name", MODELS)
def test_modele_entraine_evalue_puis_recharge(name, tmp_path):
    data = make_data()
    torch.manual_seed(0)
    model = build_model(name, data, NEWS_INDEX)
    data = data_for_model(model, data, NEWS_INDEX)            # la popularité, pour le modèle hybride
    if len(list(model.parameters())) > 0:                     # une référence n'a rien à entraîner
        history = fit(model, data.train, data.valid, NEWS_INDEX, epochs=1, batch_size=8, lr=0.1,
                      verbose=False)
        assert np.isfinite(history["loss"]).all()

    valid = evaluate_model(model, data.valid, NEWS_INDEX, desc=None)
    assert 0 <= valid.loc["tous", "AUC"] <= 1

    save_run(tmp_path / "run", {"model": name}, model)
    loaded = load_model(tmp_path / "run", data, NEWS_INDEX)
    pd.testing.assert_frame_equal(evaluate_model(loaded, data.valid, NEWS_INDEX, desc=None), valid)


def test_build_model_fastformer_multi_view_active_les_vues():
    multi_view = build_model("fastformer_multi_view", make_data(), NEWS_INDEX)
    single = build_model("fastformer", make_data(), NEWS_INDEX)
    assert isinstance(multi_view.news_encoder, MultiViewEncoder)
    assert not isinstance(single.news_encoder, MultiViewEncoder)


def test_build_model_fastformer_minilm_lit_les_titres_avec_minilm():
    model = build_model("fastformer_minilm", make_data(), NEWS_INDEX, bert_trainable_layers=1,
                        dim=8, n_heads=2)
    encoder = model.news_encoder
    assert isinstance(encoder, BertTitleEncoder)
    assert encoder.bert.config.hidden_size == 16      # le BERT minuscule de conftest.py, à la place de MiniLM
    assert encoder.proj.out_features == 8             # dim=8 est passé à build_fastformer
    first_layer = [p.requires_grad for p in encoder.bert.encoder.layer[0].parameters()]
    assert not any(first_layer)                       # 1 couche ajustée sur 2 : la première reste figée


def test_build_model_fastformer_minilm_bert_name_le_remplace(tmp_path, tiny_bert_dir):
    from transformers import AutoTokenizer, BertConfig, BertModel

    # un autre BERT minuscule, de taille 8 au lieu de 16
    other = tmp_path / "autre_bert"
    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_dir)
    tokenizer.save_pretrained(other)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=8, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16, max_position_embeddings=64)
    BertModel(config, add_pooling_layer=False).save_pretrained(other)

    model = build_model("fastformer_minilm", make_data(), NEWS_INDEX, bert_name=str(other),
                        bert_trainable_layers=1, dim=8, n_heads=2)
    assert model.news_encoder.bert.config.hidden_size == 8


def test_build_model_fastformer_minilm_multi_view_titre_categorie_sous_categorie():
    for name, trained in [("fastformer_minilm_multi_view_frozen", False), ("fastformer_minilm_multi_view", True)]:
        model = build_model(name, make_data(), NEWS_INDEX, title_length=6, dim=8, n_heads=2)
        encoder = model.news_encoder
        assert isinstance(encoder, MultiViewEncoder)
        assert isinstance(encoder.title_encoder, BertTitleEncoder)
        assert encoder.title_encoder.bert.config.hidden_size == 16      # le BERT minuscule, à la place de MiniLM
        assert (encoder.use_abstract, encoder.use_category, encoder.use_subcategory) == (False, True, True)
        assert model.news_words.shape == (len(NEWS_INDEX) + 1, 6 + 1 + 1)   # titre | catégorie | sous-catégorie
        assert model.bert_cache
        assert any(p.requires_grad for p in encoder.title_encoder.bert.parameters()) == trained


def test_build_model_fastformer_roberta_multi_view_roberta_et_les_trois_vues(monkeypatch, tmp_path, tiny_bert_dir):
    # un autre modèle que MiniLM pour RoBERTa, pour voir lequel est chargé (hidden 8 et 16)
    from transformers import AutoTokenizer, BertConfig, BertModel
    other = tmp_path / "other"
    AutoTokenizer.from_pretrained(tiny_bert_dir).save_pretrained(other)
    BertModel(BertConfig(vocab_size=21, hidden_size=8, num_hidden_layers=3, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=64),
              add_pooling_layer=False).save_pretrained(other)
    monkeypatch.setattr("newsrec.train.ROBERTA_NAME", str(other))

    model = build_model("fastformer_roberta_multi_view", make_data(), NEWS_INDEX, title_length=6, dim=8, n_heads=2)
    encoder = model.news_encoder
    assert isinstance(encoder, MultiViewEncoder)
    assert encoder.title_encoder.bert.config.hidden_size == 8               # RoBERTa, pas MiniLM (16)
    assert (encoder.use_abstract, encoder.use_category, encoder.use_subcategory) == (False, True, True)
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 6 + 1 + 1)       # titre | catégorie | sous-catégorie
    assert model.bert_cache
    trained = [any(p.requires_grad for p in layer.parameters()) for layer in encoder.title_encoder.bert.encoder.layer]
    assert trained == [False, True, True]                                   # les 2 dernières couches


def test_build_model_fastformer_e5_multi_view_e5_son_prefixe_et_l_attention_guidee(monkeypatch, tmp_path,
                                                                                   tiny_bert_dir):
    # un autre modèle que MiniLM pour E5, pour voir lequel est chargé (hidden 8 et 16)
    from transformers import AutoTokenizer, BertConfig, BertModel
    other = tmp_path / "other"
    AutoTokenizer.from_pretrained(tiny_bert_dir).save_pretrained(other)
    BertModel(BertConfig(vocab_size=21, hidden_size=8, num_hidden_layers=3, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=64),
              add_pooling_layer=False).save_pretrained(other)
    monkeypatch.setattr("newsrec.train.E5_NAME", str(other))

    model = build_model("fastformer_e5_multi_view", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    encoder = model.news_encoder
    assert isinstance(encoder, MultiViewEncoder)
    assert encoder.title_encoder.bert.config.hidden_size == 8               # E5, pas MiniLM (16)
    assert (encoder.use_abstract, encoder.use_category, encoder.use_subcategory) == (False, True, True)
    assert model.bert_cache and model.candidate_attention
    trained = [any(p.requires_grad for p in layer.parameters()) for layer in encoder.title_encoder.bert.encoder.layer]
    assert trained == [False, True, True]                                   # les 2 dernières couches

    # « query: » devant le titre (deux mots inconnus du petit tokenizer : 1), et 2 tokens de plus par titre
    assert model.news_words.shape == (len(NEWS_INDEX) + 1, 34 + 1 + 1)      # titre | catégorie | sous-catégorie
    assert model.news_words[1, :8].tolist() == [2, 1, 1, 5, 6, 7, 3, 0]     # [CLS] query : dogs love parks [SEP]


def test_param_groups_multi_view_les_categories_ont_le_lr_normal():
    model = build_model("fastformer_minilm_multi_view", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    bert, others = param_groups(model, lr=1e-3, bert_lr=2e-5)
    assert (bert["lr"], others["lr"]) == (2e-5, 1e-3)
    bert_ids = {id(p) for p in model.news_encoder.title_encoder.bert.parameters()}
    assert {id(p) for p in bert["params"]} == bert_ids
    assert any(p is model.news_encoder.subcategory_embedding.weight for p in others["params"])


def test_build_model_fastformer_minilm_frozen_minilm_fige_avec_cache():
    model = build_model("fastformer_minilm_frozen", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    assert not any(p.requires_grad for p in model.news_encoder.bert.parameters())   # MiniLM figé
    assert model.bert_cache
    assert build_model("fastformer_minilm", make_data(), NEWS_INDEX, dim=8, n_heads=2).bert_cache


def small_minilm():
    torch.manual_seed(0)
    return build_model("fastformer_minilm", make_data(), NEWS_INDEX, bert_trainable_layers=1,
                       dim=8, n_heads=2)


def test_param_groups_bert_a_part():
    model = small_minilm()
    groups = param_groups(model, lr=1e-3, bert_lr=2e-5)
    bert_ids = {id(p) for p in model.news_encoder.bert.parameters()}
    assert [g["lr"] for g in groups] == [2e-5, 1e-3]
    assert {id(p) for p in groups[0]["params"]} == bert_ids                    # tout MiniLM
    assert not any(id(p) in bert_ids for p in groups[1]["params"])           # le reste
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(list(model.parameters()))

    single = param_groups(model, lr=1e-3)                                    # sans bert_lr : un seul pas
    assert len(single) == 1 and single[0]["lr"] == 1e-3
    with pytest.raises(ValueError, match="bert_lr"):
        param_groups(SubcategoryModel(make_data().news, NEWS_INDEX), lr=1e-3, bert_lr=2e-5)


def test_fit_bert_lr_nul_fige_minilm_mais_pas_le_reste():
    model = small_minilm()
    layer = model.news_encoder.bert.encoder.layer[1]         # la couche ajustée
    layer_before = copy.deepcopy(layer.state_dict())
    proj_before = model.news_encoder.proj.weight.detach().clone()

    fit(model, make_data().train, None, NEWS_INDEX, epochs=1, batch_size=8, lr=0.1, bert_lr=0.0,
        verbose=False)
    for name, value in layer.state_dict().items():
        assert torch.equal(value, layer_before[name])        # pas de 0 : MiniLM ne bouge pas
    assert not torch.equal(model.news_encoder.proj.weight, proj_before)   # la projection, si


def record_fit(monkeypatch, options=None):
    """Remplace fit : note les poids du modèle au début (et ses options dans `options`), sans entraîner."""
    starts = []

    def fake_fit(model, *args, **kwargs):
        starts.append({k: v.clone() for k, v in model.state_dict().items()})
        if options is not None:
            options.update(kwargs)
        return pd.DataFrame({"loss": [1.0], "AUC": [0.5]}, index=pd.Index([1], name="epoch"))

    monkeypatch.setattr("newsrec.train.fit", fake_fit)
    return starts


def test_main_bert_lr_dans_config_et_pour_fit(monkeypatch, tmp_path):
    options = {}
    record_fit(monkeypatch, options)
    run_dir = run_main(monkeypatch, tmp_path, "--model", "fastformer_minilm", "--bert-lr", "2e-5")[0]
    assert read_run_config(run_dir)["bert_lr"] == 2e-5
    assert options["bert_lr"] == 2e-5                        # fit le reçoit


def test_main_init_from_part_des_poids_du_dernier_lancement(monkeypatch, tmp_path):
    frozen = run_main(monkeypatch, tmp_path, "--model", "fastformer_minilm_frozen", "--epochs", "1",
                      "--batch-size", "8", "--lr", "0.1")[0]
    starts = record_fit(monkeypatch)
    runs = run_main(monkeypatch, tmp_path, "--model", "fastformer_minilm", "--epochs", "1",
                    "--init-from", "fastformer_minilm_frozen")
    run_dir = [run for run in runs if run != frozen][0]

    # le dossier exact est gardé dans config.json, pour pouvoir refaire (et reprendre) le lancement
    assert read_run_config(run_dir)["init_from"] == frozen.name
    trained = torch.load(frozen / "model.pt")
    assert starts[0].keys() == trained.keys()
    for name, value in trained.items():
        assert torch.equal(starts[0][name], value)          # le départ = les poids du lancement figé


def test_main_init_from_un_dossier_precis(monkeypatch, tmp_path):
    frozen = run_main(monkeypatch, tmp_path, "--model", "fastformer_minilm_frozen", "--epochs", "1",
                      "--batch-size", "8")[0]
    record_fit(monkeypatch)
    runs = run_main(monkeypatch, tmp_path, "--model", "fastformer_minilm", "--init-from", str(frozen))
    run_dir = [run for run in runs if run != frozen][0]
    assert read_run_config(run_dir)["init_from"] == frozen.name


def test_main_init_from_introuvable(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "runs", "--model", "fastformer_minilm",
                 "--init-from", "fastformer_minilm_frozen")
    assert "--init-from" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()                  # rien n'a été lancé


def test_main_sans_init_from(monkeypatch, tmp_path):
    run_dir = run_main(monkeypatch, tmp_path, "--epochs", "1", "--batch-size", "8")[0]
    assert read_run_config(run_dir)["init_from"] is None


def test_fastformer_minilm_yaml_prend_minilm_l12():
    assert MINILM_NAME == "sentence-transformers/all-MiniLM-L12-v2"
    for name in ["fastformer_minilm_frozen", "fastformer_minilm", "fastformer_minilm_multi_view_frozen",
                 "fastformer_minilm_multi_view"]:
        settings = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        assert settings["model"] == name
        assert settings["model_args"]["bert_name"] == MINILM_NAME

    # les deux étapes : MiniLM figé, puis ses 2 dernières couches, en partant des poids figés
    frozen = yaml.safe_load((CONFIGS_DIR / "fastformer_minilm_frozen.yaml").read_text(encoding="utf-8"))
    tuned = yaml.safe_load((CONFIGS_DIR / "fastformer_minilm.yaml").read_text(encoding="utf-8"))
    assert frozen["model_args"]["bert_trainable_layers"] == 0
    assert tuned["model_args"]["bert_trainable_layers"] == 2
    assert tuned["init_from"] == "fastformer_minilm_frozen"
    assert tuned["bert_lr"] < tuned["lr"]


@pytest.mark.parametrize("family, constant", [("bert", "BERT_NAME"), ("roberta", "ROBERTA_NAME")])
def test_build_model_fastformer_bert_et_roberta_leur_modele_de_langue(monkeypatch, tmp_path, tiny_bert_dir,
                                                                      family, constant):
    # un autre modèle que MiniLM pour cette famille, pour voir lequel est chargé (hidden 8 et 16)
    from transformers import AutoTokenizer, BertConfig, BertModel
    other = tmp_path / "other"
    AutoTokenizer.from_pretrained(tiny_bert_dir).save_pretrained(other)
    BertModel(BertConfig(vocab_size=21, hidden_size=8, num_hidden_layers=3, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=64),
              add_pooling_layer=False).save_pretrained(other)
    monkeypatch.setattr(f"newsrec.train.{constant}", str(other))

    frozen = build_model(f"fastformer_{family}_frozen", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    tuned = build_model(f"fastformer_{family}", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    minilm = build_model("fastformer_minilm", make_data(), NEWS_INDEX, dim=8, n_heads=2)
    assert frozen.news_encoder.bert.config.hidden_size == tuned.news_encoder.bert.config.hidden_size == 8
    assert minilm.news_encoder.bert.config.hidden_size == 16
    assert frozen.bert_cache and tuned.bert_cache

    trained = [any(p.requires_grad for p in layer.parameters()) for layer in tuned.news_encoder.bert.encoder.layer]
    assert trained == [False, True, True]                                      # les 2 dernières couches
    assert not any(p.requires_grad for p in frozen.news_encoder.bert.parameters())   # BERT figé


@pytest.mark.parametrize("family", ["bert", "roberta", "minilm_multi_view"])
def test_main_la_2e_etape_part_des_poids_de_la_1re(monkeypatch, tmp_path, family):
    frozen = run_main(monkeypatch, tmp_path, "--model", f"fastformer_{family}_frozen", "--epochs", "1",
                      "--lr", "0.1", "--batch-size", "8")[0]
    starts = record_fit(monkeypatch)
    run_main(monkeypatch, tmp_path, "--model", f"fastformer_{family}",
             "--init-from", f"fastformer_{family}_frozen")
    expected = torch.load(frozen / "model.pt")
    assert all(torch.equal(starts[0][key], expected[key]) for key in expected)


@pytest.mark.parametrize("family, name", [("bert", BERT_NAME), ("roberta", ROBERTA_NAME)])
def test_yaml_bert_et_roberta_comme_minilm_sauf_le_modele_de_langue(family, name):
    assert name == {"bert": "bert-base-uncased", "roberta": "roberta-base"}[family]
    for step in ["_frozen", ""]:
        bert, minilm = [yaml.safe_load((CONFIGS_DIR / f"fastformer_{f}{step}.yaml").read_text(encoding="utf-8"))
                        for f in [family, "minilm"]]
        assert bert["model"] == f"fastformer_{family}{step}"
        assert bert["model_args"]["bert_name"] == name
        if step == "":
            # BERT part de son run figé ; RoBERTa se lance seul, en une étape
            assert bert.pop("init_from", None) == {"bert": "fastformer_bert_frozen", "roberta": None}[family]
            minilm.pop("init_from")

        # tout le reste est pareil : l'écart entre les deux vient du modèle de langue
        for settings in (bert, minilm):
            settings.pop("model")
            settings["model_args"].pop("bert_name")
        assert bert == minilm


def test_yaml_minilm_multi_view_comme_minilm_plus_les_deux_vues():
    for step in ["_frozen", ""]:
        multi, minilm = [yaml.safe_load((CONFIGS_DIR / f"{name}{step}.yaml").read_text(encoding="utf-8"))
                         for name in ["fastformer_minilm_multi_view", "fastformer_minilm"]]
        assert multi.pop("model") == f"fastformer_minilm_multi_view{step}"
        minilm.pop("model")
        if step == "":
            assert multi.pop("init_from") == "fastformer_minilm_multi_view_frozen"
            minilm.pop("init_from")
        views = {key: multi["model_args"].pop(key) for key in
                 ["use_abstract", "use_category", "use_subcategory", "category_dim"]}
        assert views == {"use_abstract": False, "use_category": True, "use_subcategory": True, "category_dim": 100}
        assert multi == minilm                               # l'écart entre les deux vient des vues


def test_yaml_roberta_multi_view_comme_minilm_multi_view_sauf_le_modele_de_langue():
    roberta, minilm = [yaml.safe_load((CONFIGS_DIR / f"fastformer_{f}_multi_view.yaml").read_text(encoding="utf-8"))
                       for f in ["roberta", "minilm"]]
    assert roberta["model"] == "fastformer_roberta_multi_view"
    assert roberta["model_args"]["bert_name"] == ROBERTA_NAME
    assert "init_from" not in roberta                        # une seule étape, sans run figé avant
    minilm.pop("init_from")
    for settings in (roberta, minilm):
        settings.pop("model")
        settings["model_args"].pop("bert_name")
    assert roberta == minilm                                 # l'écart entre les deux vient du modèle de langue


def test_yaml_e5_multi_view_comme_roberta_multi_view_sauf_la_nouvelle_recette():
    e5, roberta = [yaml.safe_load((CONFIGS_DIR / f"fastformer_{f}_multi_view.yaml").read_text(encoding="utf-8"))
                   for f in ["e5", "roberta"]]
    assert E5_NAME == "intfloat/e5-base-v2"
    assert (e5.pop("model"), roberta.pop("model")) == ("fastformer_e5_multi_view", "fastformer_roberta_multi_view")

    # 1. E5, avec son préfixe (2 tokens de plus par titre), et l'attention guidée par le candidat
    text = {key: e5["model_args"].pop(key) for key in ["bert_name", "title_prefix", "title_length",
                                                       "candidate_attention"]}
    assert text == {"bert_name": E5_NAME, "title_prefix": "query: ", "title_length": 34, "candidate_attention": True}
    roberta["model_args"].pop("bert_name")
    assert roberta["model_args"].pop("title_length") == 34 - 2

    # 2. l'entraînement : la popularité en renfort, et des pas qui descendent pendant 3 époques, sans patience
    recipe = {key: e5.pop(key) for key in ["epochs", "lr_decay", "with_popularity"]}
    assert recipe == {"epochs": 3, "lr_decay": True, "with_popularity": True}
    assert (roberta.pop("epochs"), roberta.pop("patience")) == (8, 3)
    assert e5 == roberta                                     # tout le reste est pareil


# --- le modèle hybride : texte (figé) + popularité, avec une porte -----------------------------

TEXT_ARGS = {"word_dim": 12, "dim": 8, "n_heads": 2}      # un petit Fastformer comme modèle de texte


def hybrid_config(tmp_path, **settings):
    """Un petit hybrid.yaml, avec fastformer comme modèle de texte."""
    settings = {"model": "hybrid", "epochs": 2, "lr": 0.1, "batch_size": 8,
                "model_args": {"text_model": "fastformer", "gate_shown": 5, "memory_hours": 6,
                               "delay_hours": 1, **TEXT_ARGS}, **settings}
    return write_config(tmp_path / "hybrid.yaml", yaml.safe_dump(settings))


def run_hybrid(monkeypatch, tmp_path, *options, **settings):
    """Un lancement de fastformer, puis un lancement de hybrid qui part de lui ; les deux dossiers."""
    torch.manual_seed(123)      # pas la graine de main (0) : le texte doit venir du fichier, pas d'un tirage identique
    text_run = save_run(tmp_path / "runs" / "fastformer_20270101-000000",
                        {"model": "fastformer", "model_args": TEXT_ARGS},
                        build_model("fastformer", make_data(), NEWS_INDEX, **TEXT_ARGS))
    runs = run_main(monkeypatch, tmp_path / "runs", "--config", str(hybrid_config(tmp_path, **settings)),
                    "--init-from", "fastformer", *options)
    return text_run, [run for run in runs if run.name.startswith("hybrid_")][0]


def test_main_hybrid_garde_le_texte_et_apprend_trois_poids(monkeypatch, tmp_path):
    text_run, run_dir = run_hybrid(monkeypatch, tmp_path)
    config = read_run_config(run_dir)
    assert config["init_from"] == text_run.name
    assert config["model_args"]["memory_hours"] == 6                     # les réglages de la popularité aussi

    text = torch.load(text_run / "model.pt")
    hybrid = torch.load(run_dir / "model.pt")
    assert set(hybrid) == {f"text_model.{key}" for key in text} | {"text_weight", "popularity_weight", "bias"}
    for key, value in text.items():
        assert torch.equal(hybrid[f"text_model.{key}"], value)           # le texte n'a pas bougé
    assert hybrid["popularity_weight"] != 0                              # la popularité, si


def test_main_hybrid_apprend_sur_valid_les_autres_modeles_sur_le_train(monkeypatch, tmp_path):
    received = []

    def fake_fit(model, train, valid, *args, **kwargs):
        received.append((len(train), len(valid)))
        return pd.DataFrame({"loss": [1.0], "AUC": [0.5]}, index=pd.Index([1], name="epoch"))

    monkeypatch.setattr("newsrec.train.fit", fake_fit)
    run_hybrid(monkeypatch, tmp_path)
    run_main(monkeypatch, tmp_path / "autre", "--model", "subcategory")
    assert received == [(10, 10), (20, 10)]                              # make_data : 20 impressions de train, 10 de valid


def make_data_by_reader():
    """make_data(), mais chaque lecteur a son historique et son article préféré, qu'il clique à chaque fois."""
    tastes = {"U0": (["N2"], "N1"), "U1": (["N3"], "N4"), "U2": (["N5"], "N6")}
    data = make_data()
    frames = {}
    for name in ["train", "valid", "test"]:
        df = getattr(data, name)
        frames[name] = df.assign(history=[tastes[user][0] for user in df["user_id"]],
                                 labels=[[int(c == tastes[user][1]) for c in candidates]
                                         for user, candidates in zip(df["user_id"], df["candidates"])])
    return data._replace(**frames)


@pytest.mark.parametrize("signals", [[], ["use_seen_today"], ["use_seen_today", "use_similar_readers"]])
def test_main_hybrid_recharge_et_run_test_comme_train_test(monkeypatch, tmp_path, signals):
    by_reader = make_data_by_reader()                                # avec make_data, tous les lecteurs se ressemblent
    monkeypatch.setattr(sys.modules[__name__], "make_data", lambda: by_reader)
    model_args = {"text_model": "fastformer", "gate_shown": 5, "memory_hours": 6, "delay_hours": 1, **TEXT_ARGS,
                  **{signal: True for signal in signals}}            # [] : aucun réglage écrit, comme les premiers
    _, run_dir = run_hybrid(monkeypatch, tmp_path, "--test", model_args=model_args)
    valid = pd.read_csv(run_dir / "valid.csv", index_col=0)
    expected = pd.read_csv(run_dir / "test.csv", index_col=0)

    data = make_data()
    model = load_model(run_dir, data, NEWS_INDEX)
    assert isinstance(model, HybridModel)
    assert (model.gate_shown, model.memory_hours, model.delay_hours) == (5, 6, 1)
    weights = torch.load(run_dir / "model.pt")
    assert model.use_seen_today == ("use_seen_today" in signals) == ("seen_weight" in weights)
    assert model.use_similar_readers == ("use_similar_readers" in signals) == ("similar_weight" in weights)
    assert weights.get("similar_weight", 1) != 0                     # appris : la colonne n'est pas que des 0
    data = data_for_model(model, data, NEWS_INDEX)
    again = evaluate_model(model, data.valid, NEWS_INDEX, train_clicks(data.train), desc=None)
    assert again["AUC"].tolist() == pytest.approx(valid["AUC"].tolist(), nan_ok=True)

    (run_dir / "test.csv").unlink()
    run_test_command(monkeypatch, tmp_path / "runs", "hybrid")           # uv run test hybrid ajoute la popularité
    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "test.csv", index_col=0), expected)


def test_main_hybrid_sans_init_from_message_clair(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path / "runs", "--config", str(hybrid_config(tmp_path)))
    assert "--init-from" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()                              # rien n'a été lancé


def test_main_hybrid_refuse_with_popularity(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_hybrid(monkeypatch, tmp_path, "--with-popularity")
    assert "hybrid a déjà la popularité" in capsys.readouterr().err
    assert [run.name for run in (tmp_path / "runs").iterdir()] == ["fastformer_20270101-000000"]   # rien n'a été lancé


def test_main_hybrid_interrompu_puis_resume(monkeypatch, tmp_path):
    _, complete = run_hybrid(monkeypatch, tmp_path / "complet", epochs=3)
    cut_at_evaluation(monkeypatch, 2)                                    # coupé pendant l'époque 2
    with pytest.raises(SystemExit):
        run_hybrid(monkeypatch, tmp_path / "coupe", epochs=3)
    run_dir = [run for run in (tmp_path / "coupe" / "runs").iterdir() if run.name.startswith("hybrid_")][0]
    monkeypatch.undo()
    run_main(monkeypatch, tmp_path / "coupe" / "runs", "--resume", str(run_dir))

    a, b = torch.load(complete / "model.pt"), torch.load(run_dir / "model.pt")
    for key in ["text_weight", "popularity_weight", "bias"]:
        assert torch.equal(a[key], b[key])                               # comme sans coupure


@pytest.mark.parametrize("name, expected, signals", [
    ("hybrid", "fastformer_minilm_multi_view", []),
    ("hybrid_roberta", "fastformer_roberta_multi_view", []),
    ("hybrid_roberta_seen_today", "fastformer_roberta_multi_view", ["use_seen_today"]),
    ("hybrid_roberta_similar_readers", "fastformer_roberta_multi_view", ["use_seen_today", "use_similar_readers"]),
    ("hybrid_e5", "fastformer_e5_multi_view", ["use_seen_today", "use_similar_readers"])])
def test_yaml_hybrid_le_modele_de_texte_avec_ses_reglages(name, expected, signals):
    hybrid = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    args = hybrid["model_args"]
    text_model = args.pop("text_model")
    assert hybrid["init_from"] == text_model == expected
    text = yaml.safe_load((CONFIGS_DIR / f"{text_model}.yaml").read_text(encoding="utf-8"))
    assert hybrid["max_history"] == text["max_history"]
    popularity = {key: args.pop(key) for key in ["gate_shown", "memory_hours", "delay_hours"]}
    assert popularity == {"gate_shown": 100, "memory_hours": 3, "delay_hours": 0.5}
    assert [key for key in ["use_seen_today", "use_similar_readers"] if args.pop(key, False)] == signals
    assert args.pop("bert_cache") is False and text["model_args"].pop("bert_cache") is True
    assert args == text["model_args"]                                    # sinon, ses poids ne se rechargent pas


def test_yaml_hybrid_roberta_seen_today_ne_change_que_ce_reglage():
    configs = {name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
               for name in ["hybrid_roberta", "hybrid_roberta_seen_today"]}
    assert configs["hybrid_roberta_seen_today"]["model_args"].pop("use_seen_today") is True
    assert configs["hybrid_roberta_seen_today"] == configs["hybrid_roberta"]   # l'écart entre les deux vient de lui


def test_yaml_hybrid_roberta_similar_readers_ce_reglage_et_un_plus_grand_pas():
    similar, seen = [yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
                     for name in ["hybrid_roberta_similar_readers", "hybrid_roberta_seen_today"]]
    assert similar["model_args"].pop("use_similar_readers") is True
    # son poids va de 0 à 6, les autres restent sous 1 : avec les pas d'avant, il n'arrive qu'à mi-chemin
    assert (similar.pop("lr"), similar.pop("epochs")) == (0.01, 5)
    assert (seen.pop("lr"), seen.pop("epochs")) == (0.003, 3)
    assert similar == seen


def test_yaml_hybrid_e5_comme_hybrid_roberta_similar_readers_sauf_le_texte():
    e5, roberta = [yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
                   for name in ["hybrid_e5", "hybrid_roberta_similar_readers"]]
    for settings in (e5, roberta):                           # les réglages du texte : vérifiés plus haut, avec son YAML
        text = settings.pop("init_from")
        assert settings["model_args"].pop("text_model") == text
        for key in yaml.safe_load((CONFIGS_DIR / f"{text}.yaml").read_text(encoding="utf-8"))["model_args"]:
            settings["model_args"].pop(key)
    assert e5 == roberta                                     # les mêmes signaux, et le même entraînement
