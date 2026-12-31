"""Tests de newsrec.predict. Lancer : uv run pytest tests/test_predict.py

Pas besoin de MIND-large : le tout petit MIND de conftest.py, et un faux modèle dont on connaît
les scores (score = numéro de l'article).
"""

import json
import sys
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from newsrec.data.mind import DataConfig, build_news_index, load_mind
from newsrec.predict import main as predict_main
from newsrec.predict import predict_run, ranks, write_predictions
from newsrec.train import main as train_main
from newsrec.train import save_run


class IndexModel(nn.Module):
    """score = numéro de l'article dans news_index : le plus grand numéro est recommandé en premier."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))     # pour que le modèle ait un device

    def forward(self, history, history_mask, candidates):
        return candidates.float()                      # (B, C)


def read_prediction(path):
    """Les lignes de prediction.txt, dans prediction.zip."""
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["prediction.txt"]
        return z.read("prediction.txt").decode("utf-8").splitlines()


# --- ranks --------------------------------------------------------------------------------

def test_ranks_le_meilleur_score_a_le_rang_1():
    assert ranks([0.1, 0.9, 0.5]).tolist() == [3, 1, 2]


def test_ranks_egalite_le_premier_affiche_passe_devant():
    assert ranks([0.5, 0.5, 0.7]).tolist() == [2, 3, 1]


def test_ranks_beaucoup_d_egalites_restent_dans_l_ordre_affiche():
    # 0, 1, 0, 1, … (40 scores) : les vingt 1 d'abord, dans l'ordre affiché, puis les vingt 0
    # (le tri par défaut de numpy, non stable, mélange ici les égalités)
    scores = [0.0, 1.0] * 20
    expected = []
    for i in range(40):
        if i % 2 == 1:
            expected.append(1 + i // 2)      # positions 1, 3, 5, … -> rangs 1, 2, 3, …, 20
        else:
            expected.append(21 + i // 2)     # positions 0, 2, 4, … -> rangs 21, 22, …, 40
    assert ranks(scores).tolist() == expected


def test_ranks_un_seul_candidat():
    assert ranks([-4.0]).tolist() == [1]


# --- write_predictions --------------------------------------------------------------------

NEWS_INDEX = {f"N{i}": i for i in range(1, 8)}


def test_write_predictions_une_ligne_par_impression(tiny_mind_dir, tmp_path):
    out = tmp_path / "prediction.zip"
    n = write_predictions(IndexModel(), tiny_mind_dir / "test" / "behaviors.tsv", NEWS_INDEX, out, desc=None)
    assert n == 3
    # impression 1 : N7 N1 N5 -> scores 7, 1, 5 -> rangs 1, 3, 2
    # impression 2 : N2 N7    -> scores 2, 7    -> rangs 2, 1
    # impression 3 : N4       -> rang 1
    assert read_prediction(out) == ["1 [1,3,2]", "2 [2,1]", "3 [1]"]


def test_write_predictions_par_morceaux_meme_fichier(tiny_mind_dir, tmp_path):
    path = tiny_mind_dir / "test" / "behaviors.tsv"
    write_predictions(IndexModel(), path, NEWS_INDEX, tmp_path / "a.zip", chunksize=1, desc=None)
    write_predictions(IndexModel(), path, NEWS_INDEX, tmp_path / "b.zip", chunksize=100, desc=None)
    assert read_prediction(tmp_path / "a.zip") == read_prediction(tmp_path / "b.zip")


def test_write_predictions_barre_de_progression(tiny_mind_dir, tmp_path, capsys):
    write_predictions(IndexModel(), tiny_mind_dir / "test" / "behaviors.tsv", NEWS_INDEX,
                      tmp_path / "prediction.zip")
    assert "predict" in capsys.readouterr().err


# --- predict_run et la commande uv run predict --------------------------------------------

def train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir, mind="large", *options):
    """uv run train --mind <mind> sur le tout petit MIND (les deux noms pointent vers lui) ; le dossier créé."""
    dirs = {"small": tiny_mind_dir, "large": tiny_mind_dir}
    monkeypatch.setattr("newsrec.train.MIND_DIRS", dirs)
    monkeypatch.setattr("newsrec.predict.MIND_DIRS", dirs)
    results = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["train", "--model", "subcategory", "--epochs", "1", "--mind", mind,
                                      "--results-dir", str(results), *options])
    train_main()
    return sorted(results.iterdir())[0]


def test_predict_run_ecrit_prediction_zip_dans_le_dossier(monkeypatch, tmp_path, tiny_mind_dir):
    run_dir = train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir)
    data = load_mind(DataConfig(data_dir=tiny_mind_dir))
    out = predict_run(run_dir, data, build_news_index(data.news), tiny_mind_dir)

    assert out == run_dir / "prediction.zip"
    lines = read_prediction(out)
    assert [line.split()[0] for line in lines] == ["1", "2", "3"]       # dans l'ordre du fichier
    first = json.loads(lines[0].split(" ", 1)[1])                       # "[3,1,2]" -> [3, 1, 2]
    assert sorted(first) == [1, 2, 3]                                   # un rang par candidat


def test_predict_run_garde_l_historique_du_lancement(monkeypatch, tmp_path, tiny_mind_dir):
    run_dir = train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir, "large", "--max-history", "7")
    received = []
    monkeypatch.setattr("newsrec.predict.write_predictions",
                        lambda model, path, news_index, out, max_history: received.append(max_history))
    data = load_mind(DataConfig(data_dir=tiny_mind_dir))
    predict_run(run_dir, data, build_news_index(data.news), tiny_mind_dir)
    assert received == [7]


def test_predict_run_sans_test_officiel(monkeypatch, tmp_path, tiny_mind_dir):
    run_dir = train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir)
    data = load_mind(DataConfig(data_dir=tiny_mind_dir))
    with pytest.raises(FileNotFoundError, match="MIND-large"):
        predict_run(run_dir, data, build_news_index(data.news), tmp_path / "sans_test")


def test_main_predict_de_bout_en_bout(monkeypatch, tmp_path, tiny_mind_dir, capsys):
    run_dir = train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir)
    assert json.loads((run_dir / "config.json").read_text())["mind"] == "large"

    monkeypatch.setattr(sys, "argv", ["predict", "subcategory", "--results-dir", str(tmp_path / "results")])
    predict_main()

    assert len(read_prediction(run_dir / "prediction.zip")) == 3
    assert "codabench" in capsys.readouterr().out


def test_predict_refuse_le_modele_hybride(monkeypatch, tmp_path, tiny_mind_dir, capsys):
    # il a besoin des clics du jour, cachés dans le test officiel ; le refus vient avant de charger le modèle
    run_dir = tmp_path / "results" / "hybrid_20270101-000000"
    save_run(run_dir, {"model": "hybrid", "mind": "large"}, IndexModel())
    data = load_mind(DataConfig(data_dir=tiny_mind_dir))
    with pytest.raises(ValueError, match="hybride"):
        predict_run(run_dir, data, build_news_index(data.news), tiny_mind_dir)

    monkeypatch.setattr(sys, "argv", ["predict", "hybrid", "--results-dir", str(tmp_path / "results")])
    with pytest.raises(SystemExit):
        predict_main()
    assert "hybride" in capsys.readouterr().err
    assert not (run_dir / "prediction.zip").exists()


def test_main_predict_refuse_un_modele_de_mind_small(monkeypatch, tmp_path, tiny_mind_dir, capsys):
    train_on_tiny_mind(monkeypatch, tmp_path, tiny_mind_dir, mind="small")
    monkeypatch.setattr(sys, "argv", ["predict", "subcategory", "--results-dir", str(tmp_path / "results")])
    with pytest.raises(SystemExit):
        predict_main()
    assert "MIND-small" in capsys.readouterr().err
