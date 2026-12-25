"""Subcategory model: an article is represented only by the vector of its subcategory."""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn


class SubcategoryModel(nn.Module):
    """article = vector of its subcategory ; user = mean of the history vectors ; score = dot product."""

    def __init__(self, news: pd.DataFrame, news_index: dict[str, int], dim: int = 32):
        super().__init__()
        # article index -> subcategory index (0 = padding)
        subcategories = {s: i for i, s in enumerate(sorted(news["subcategory"].unique()), start=1)}
        ids = torch.tensor([news_index[n] for n in news.index])
        news_subcat = torch.zeros(len(news_index) + 1, dtype=torch.long)
        news_subcat[ids] = torch.tensor(news["subcategory"].map(subcategories).to_numpy())
        self.register_buffer("news_subcat", news_subcat)

        self.subcat = nn.Embedding(len(subcategories) + 1, dim, padding_idx=0)
        nn.init.normal_(self.subcat.weight, std=0.1)

    def news_vectors(self, ids):                            # (…) -> (…, dim)
        return self.subcat(self.news_subcat[ids])

    def user(self, history, history_mask):                  # (B, L) -> (B, dim)
        h = self.news_vectors(history)
        m = history_mask.unsqueeze(-1)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)       # mean over the real clicks only

    def forward(self, history, history_mask, candidates):   # -> (B, C) one score per candidate
        return torch.einsum("bkd,bd->bk", self.news_vectors(candidates),
                            self.user(history, history_mask))
