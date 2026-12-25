"""Tests of newsrec.models. Run: uv run pytest tests/test_models.py"""

import pandas as pd
import pytest
import torch

from newsrec.data.mind import build_news_index
from newsrec.models import PopularityModel, SubcategoryModel

NEWS = pd.DataFrame({"subcategory": ["golf", "nba", "golf", "movies"]},
                    index=pd.Index(["N1", "N2", "N3", "N4"], name="news_id"))
NEWS_INDEX = build_news_index(NEWS)   # N1 -> 1, N2 -> 2, N3 -> 3, N4 -> 4


# --- PopularityModel ----------------------------------------------------------------------

def test_popularity_scores_are_click_counts():
    model = PopularityModel(pd.Series({"N1": 5, "N3": 2}), NEWS_INDEX)
    candidates = torch.tensor([[1, 2, 3], [3, 4, 1]])
    history = torch.zeros(2, 3, dtype=torch.long)
    scores = model(history, history != 0, candidates)
    assert scores.tolist() == [[5, 0, 2], [2, 0, 5]]   # N2 and N4: never clicked -> 0


def test_popularity_ignores_the_user():
    model = PopularityModel(pd.Series({"N1": 5, "N3": 2}), NEWS_INDEX)
    candidates = torch.tensor([[1, 2, 3], [1, 2, 3]])
    history = torch.tensor([[2, 4], [0, 0]])
    scores = model(history, history != 0, candidates)
    assert torch.equal(scores[0], scores[1])


def test_popularity_skips_unknown_articles_and_has_nothing_to_train():
    model = PopularityModel(pd.Series({"N1": 5, "N99": 7}), NEWS_INDEX)
    assert model.counts.tolist() == [0, 5, 0, 0, 0]
    assert list(model.parameters()) == []


# --- SubcategoryModel ---------------------------------------------------------------------

def test_subcategory_index_of_each_article():
    model = SubcategoryModel(NEWS, NEWS_INDEX)
    # subcategories in alphabetical order: golf -> 1, movies -> 2, nba -> 3 ; 0 = padding
    assert model.news_subcat.tolist() == [0, 1, 3, 1, 2]


def test_subcategory_output_shape():
    model = SubcategoryModel(NEWS, NEWS_INDEX, dim=8)
    history = torch.tensor([[1, 2, 0], [4, 0, 0]])
    scores = model(history, history != 0, torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]))
    assert scores.shape == (2, 4)


def test_subcategory_same_subcategory_same_score():
    model = SubcategoryModel(NEWS, NEWS_INDEX)
    history = torch.tensor([[2, 4]])
    scores = model(history, history != 0, torch.tensor([[1, 3]]))   # N1 and N3: both golf
    assert scores[0, 0].item() == pytest.approx(scores[0, 1].item())


def test_subcategory_padding_is_ignored_in_the_history():
    model = SubcategoryModel(NEWS, NEWS_INDEX)
    short = torch.tensor([[2, 4]])
    padded = torch.tensor([[2, 4, 0, 0, 0]])
    user_short = model.user(short, short != 0)
    user_padded = model.user(padded, padded != 0)
    assert torch.allclose(user_short, user_padded)


def test_subcategory_empty_history_gives_zero_scores():
    model = SubcategoryModel(NEWS, NEWS_INDEX)
    history = torch.zeros(1, 3, dtype=torch.long)
    scores = model(history, history != 0, torch.tensor([[1, 2]]))
    assert scores.tolist() == [[0.0, 0.0]]


def test_subcategory_has_parameters_to_train():
    model = SubcategoryModel(NEWS, NEWS_INDEX)
    assert sum(p.numel() for p in model.parameters()) > 0
