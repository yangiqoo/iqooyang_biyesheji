from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..heads import attation




class GestureLSTM(nn.Module):
    """
    输入:
        x: (B, T, C)
    输出:
        logits: (B, num_classes)

    结构:
        BiLSTM -> Temporal Attention -> MLP Classifier
    """

    def __init__(
        self,
        input_size: int = 63,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 14,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()

        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * 2 if bidirectional else hidden_size

        self.att = attation.MultiHeadQueryPooling(out_dim)           #<-------------------------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):# x: (B, T, C)

        out, _ = self.lstm(x)  # (B, T, H)

        context, attn_weights = self.att(out)  # context: (B, H)
        # context = out.mean(dim=1)

        logits = self.classifier(context)   #  分类

        if return_attention:
            return logits, attn_weights
        return logits