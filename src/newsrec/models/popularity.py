"""Popularity baseline: every candidate is scored by its number of clicks in the training data."""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn


class PopularityModel(nn.Module):
    """score = clicks of the article in the training data (0 if never clicked); ignores the user.

    Nothing to train: evaluate it directly with evaluate_model.
    """

    def __init__(self, clicks: pd.Series, news_index: dict[str, int]):
        super().__init__()
        counts = torch.zeros(len(news_index) + 1)   # index 0 = padding
        for news_id, n in clicks.items():
            if news_id in news_index:
                counts[news_index[news_id]] = n
        self.register_buffer("counts", counts)

    def forward(self, history, history_mask, candidates):
        return self.counts[candidates]   # (B, C)
