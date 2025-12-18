from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int,
        num_filters: int,
        kernel_sizes: List[int],
        dropout: float,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, kernel_size=(k, embed_dim)) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, L]
        x = self.embedding(input_ids)  # [B, L, E]
        x = x.unsqueeze(1)  # [B, 1, L, E]
        xs = []
        for conv in self.convs:
            h = F.relu(conv(x)).squeeze(3)  # [B, F, L-k+1]
            h = F.max_pool1d(h, kernel_size=h.size(2)).squeeze(2)  # [B, F]
            xs.append(h)
        out = torch.cat(xs, dim=1)  # [B, F*len(K)]
        out = self.dropout(out)
        return self.fc(out)
