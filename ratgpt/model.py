import math

import torch
from torch import nn
from torch.nn import functional as F

from .collision import RatLinear, mm
from .config import CONTEXT, DIM, HEADS


class RatGPT(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, DIM)
        self.pos = nn.Parameter(torch.randn(CONTEXT, DIM) * 0.08)
        self.norm1 = nn.LayerNorm(DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.norm3 = nn.LayerNorm(DIM)
        self.q = RatLinear(DIM, DIM, '01 / Query')
        self.k = RatLinear(DIM, DIM, '02 / Key')
        self.v = RatLinear(DIM, DIM, '03 / Value')
        self.o = RatLinear(DIM, DIM, '06 / Attention output')
        self.f1 = RatLinear(DIM, DIM * 2, '07 / Feed-forward expand')
        self.f2 = RatLinear(DIM * 2, DIM, '08 / Feed-forward contract')
        self.head = RatLinear(DIM, vocab_size, '09 / Vocabulary logits')

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids) + self.pos[:T]
        z = self.norm1(x)
        split = lambda t: t.reshape(B, T, HEADS, DIM // HEADS).transpose(1, 2)
        q, k, v = (split(self.q(z)), split(self.k(z)), split(self.v(z)))
        scores = mm(q, k.transpose(-1, -2), '04 / QK attention') / math.sqrt(DIM // HEADS)
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        att = scores.masked_fill(mask, float('-inf')).softmax(-1)
        mix = mm(att, v, '05 / Attention × value').transpose(1, 2).reshape(B, T, DIM)
        x = x + self.o(mix)
        x = x + self.f2(F.gelu(self.f1(self.norm2(x))))
        return self.head(self.norm3(x))
