from __future__ import annotations
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#帧填充，降低无效的填充帧的权重
def masked_softmax(logits, mask=None, dim=-1):
    """
    logits: (B, T) or similar
    mask:   same shape, True means valid
    """
    if mask is not None:
        logits = logits.masked_fill(~mask, -1e9)
    logits = logits - logits.max(dim=dim, keepdim=True).values
    return torch.softmax(logits, dim=dim)


class AdditiveTemporalAttention(nn.Module):

    def __init__(self, input_dim, attn_dim=128, attn_drop=0.1, use_layernorm=True):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim) if use_layernorm else nn.Identity()
        self.proj = nn.Linear(input_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x, mask=None, conf=None, conf_scale=0.0):
        """
        x:    (B, T, D)
        mask: (B, T), True=valid
        conf: (B, T), optional confidence in [0,1]
        """
        h = self.norm(x)
        e = self.score(torch.tanh(self.proj(h))).squeeze(-1)  # (B, T)

        if conf is not None and conf_scale > 0:
            e = e + conf_scale * torch.log(conf.clamp_min(1e-6))

        attn = masked_softmax(e, mask=mask, dim=1)
        attn = self.attn_drop(attn)

        context = torch.sum(x * attn.unsqueeze(-1), dim=1)   # (B, D)
        return context, attn


class GatedTemporalAttention(nn.Module):
    """
    时长变化、噪声帧更稳
    """
    def __init__(self, input_dim, attn_dim=128, attn_drop=0.1, use_layernorm=True):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim) if use_layernorm else nn.Identity()
        self.v_proj = nn.Linear(input_dim, attn_dim)
        self.u_proj = nn.Linear(input_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x, mask=None, conf=None, conf_scale=0.0):
        """
        x:    (B, T, D)
        mask: (B, T), True=valid
        conf: (B, T), optional confidence in [0,1]
        """
        h = self.norm(x)

        v = torch.tanh(self.v_proj(h))
        u = torch.sigmoid(self.u_proj(h))
        g = v * u

        e = self.score(g).squeeze(-1)   # (B, T)

        if conf is not None and conf_scale > 0:
            e = e + conf_scale * torch.log(conf.clamp_min(1e-6))

        attn = masked_softmax(e, mask=mask, dim=1)
        attn = self.attn_drop(attn)

        context = torch.sum(x * attn.unsqueeze(-1), dim=1)
        return context, attn



class MultiHeadQueryPooling(nn.Module):
    
    def __init__(self, input_dim, num_heads=4, dropout=0.1, use_layernorm=True):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim) if use_layernorm else nn.Identity()
        self.query = nn.Parameter(torch.randn(1, 1, input_dim))
        self.mha = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            
        )

    def forward(self, x, mask=None):

        h = self.norm(x)
        B = h.size(0)
        q = self.query.expand(B, 1, -1)  # (B, 1, D)

        # PyTorch中 key_padding_mask: True 表示要屏蔽
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask

        out, attn = self.mha(
            query=q,
            key=h,
            value=h,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True
        )
        # out:  (B, 1, D)
        # attn: (B, 1, T)
        return out.squeeze(1), attn.squeeze(1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        pe = pe.unsqueeze(0)  # (1, T, D)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, T, D)
        """
        return x + self.pe[:, :x.size(1)]



    """
    1层自注意力块
    用于第三种增强方案
    """
class SelfAttentionBlock(nn.Module):
    def __init__(self, input_dim, num_heads=4, ff_mult=4, dropout=0.1, max_len=512):
        super().__init__()
        self.pos_enc = SinusoidalPositionalEncoding(input_dim, max_len=max_len)

        self.norm1 = nn.LayerNorm(input_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(input_dim)
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, input_dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * ff_mult, input_dim)
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        x = self.pos_enc(x)

        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask

        h = self.norm1(x)
        attn_out, attn_map = self.attn(
            query=h,
            key=h,
            value=h,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )
        x = x + self.drop1(attn_out)

        h2 = self.norm2(x)
        x = x + self.drop2(self.ffn(h2))

        return x, attn_map