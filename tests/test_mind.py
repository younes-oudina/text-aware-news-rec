"""Tests de newsrec.data.mind. Lancer : uv run pytest tests/test_mind.py

Pas besoin des données MIND : un tout petit MIND-large écrit à la main (tiny_mind_dir, dans conftest.py).
"""

import pandas as pd
import pytest

from conftest import write_tiny_mind
from newsrec.data.mind import (DATA_DIR, DEFAULT_DATA_DIR, MIND_DIRS, DataConfig, load_mind,
                               read_behaviors, read_behaviors_by_chunk, read_news)


def test_mind_dirs_small_par_defaut_et_large_en_option():
    assert MIND_DIRS["small"] == DATA_DIR / "small" == DEFAULT_DATA_DIR == DataConfig().data_dir
    assert MIND_DIRS["large"] == DATA_DIR / "large"


# --- read_behaviors -----------------------------------------------------------------------

def test_read_behaviors_candidats_et_etiquettes(tiny_mind_dir):
    df = read_behaviors(tiny_mind_dir / "train" / "behaviors.tsv")
    assert df["candidates"][0] == ["N1", "N4", "N5"]       # "N1-1 N4-0 N5-0"
    assert df["labels"][0] == [1, 0, 0]
    assert df["history"][0] == ["N2", "N3"]
    assert df["history"][3] == []                          # historique vide
    assert df["time"][0] == pd.Timestamp("2019-11-13 08:00:00")


def test_read_behaviors_garde_les_clics_les_plus_recents(tiny_mind_dir):
    df = read_behaviors(tiny_mind_dir / "train" / "behaviors.tsv", max_history=1)
    assert df["history"][0] == ["N3"]                      # "N2 N3" : N3 est le plus récent


def test_read_behaviors_test_officiel_sans_etiquettes(tiny_mind_dir):
    df = read_behaviors(tiny_mind_dir / "test" / "behaviors.tsv")
    assert df["candidates"][0] == ["N7", "N1", "N5"]       # "N7 N1 N5" : pas de -0 / -1
    assert df["labels"][0] == [-1, -1, -1]                 # inconnu
    assert df["labels"][2] == [-1]


def test_read_behaviors_par_morceaux_comme_d_un_coup(tiny_mind_dir):
    path = tiny_mind_dir / "train" / "behaviors.tsv"
    chunks = list(read_behaviors_by_chunk(path, max_history=1, chunksize=3))
    assert [len(c) for c in chunks] == [3, 1]              # 4 impressions, par morceaux de 3
    together = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(together, read_behaviors(path, max_history=1))


# --- read_news et load_mind ---------------------------------------------------------------

def test_read_news_ajoute_les_articles_du_test_officiel(tiny_mind_dir):
    news = read_news(tiny_mind_dir)
    assert list(news.index) == ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]   # N7 : seulement dans test/
    assert news.loc["N7", "title"] == "Cats love rain"
    assert list(news.columns) == ["category", "subcategory", "title", "abstract"]


def test_read_news_sans_test_officiel(tmp_path):
    folder = write_tiny_mind(tmp_path / "small", splits=("train", "dev"))   # comme MIND-small
    assert list(read_news(folder).index) == ["N1", "N2", "N3", "N4", "N5", "N6"]


def test_load_mind_le_test_reste_le_dev_du_15_novembre(tiny_mind_dir):
    data = load_mind(DataConfig(data_dir=tiny_mind_dir))
    assert data.train["time"].dt.day.tolist() == [13, 13]
    assert data.valid["time"].dt.day.tolist() == [14, 14]
    assert data.test["time"].dt.day.tolist() == [15, 15]  # pas le test officiel (16 – 18), sans étiquettes
    assert len(data.news) == 7


@pytest.mark.parametrize("day", [13, 14])
def test_load_mind_jour_de_validation(tiny_mind_dir, day):
    data = load_mind(DataConfig(data_dir=tiny_mind_dir, valid_day=day))
    assert set(data.valid["time"].dt.day) == {day}
    assert day not in set(data.train["time"].dt.day)
