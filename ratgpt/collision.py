import math

import numpy as np
import torch
from torch import nn

from .config import BITS, CAPTURE_ALL_SLICES


MAXQ = (1 << BITS) - 1
BIT = torch.arange(BITS, dtype=torch.int32)
WEIGHT = (1 << BIT[:, None] + BIT[None, :]).reshape(-1).to(torch.int32)
CAPTURE = False
KNOCKOUT = False
CURRENT = []
PHASE = 'forward'
STATS = {'gates': 0, 'rats': 0, 'collisions': 0, 'calls': 0}

def quant(x):
    s = x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-10) / MAXQ
    return ((x.detach() / s).round().clamp(-MAXQ, MAXQ).to(torch.int32), s)

def rat_kernel(a, b, name='', count=True):
    qa, sa = quant(a)
    qb, sb = quant(b)
    batch = torch.broadcast_shapes(qa.shape[:-2], qb.shape[:-2])
    m, k = qa.shape[-2:]
    n = qb.shape[-1]
    qa = qa.expand(*batch, m, k)
    qb = qb.expand(*batch, k, n)
    aa = qa.abs()
    bb = qb.abs()
    abit = (aa.unsqueeze(-1) >> BIT & 1).bool().unsqueeze(-2).unsqueeze(-1)
    bbit = (bb.unsqueeze(-1) >> BIT & 1).bool().unsqueeze(-2).unsqueeze(-5)
    xa = torch.where(abit, -1, -2) + abit.to(torch.int32)
    xb = torch.where(bbit, 1, 2) - bbit.to(torch.int32)
    hit = xa.eq(xb)
    if KNOCKOUT:
        hit.zero_()
    sign = torch.where((qa.unsqueeze(-1) < 0) ^ (qb.unsqueeze(-3) < 0), -1, 1).to(torch.int32)
    deposited = (hit.flatten(-2).to(torch.int32) * WEIGHT).sum(-1, dtype=torch.int32)
    result = (deposited * sign).sum(-2, dtype=torch.int32).float() * sa * sb
    if count:
        STATS['gates'] += hit.numel()
        STATS['calls'] += 1
        rats = int(abit.sum()) * n * BITS + int(bbit.sum()) * m * BITS
        STATS['rats'] += rats
        STATS['collisions'] += int(hit.sum())
    if CAPTURE and count:
        slices = []
        indices = list(np.ndindex(tuple(batch))) if batch and CAPTURE_ALL_SLICES else [(0,) * len(batch)]
        for idx in indices:
            qs = qa[idx]
            qt = qb[idx]
            ss = sa.expand(*batch, 1, 1)[idx].item()
            st = sb.expand(*batch, 1, 1)[idx].item()
            slices.append(dict(a=qs.tolist(), b=qt.tolist(), scaleA=ss, scaleB=st, out=result[idx].tolist(), idx=list(idx)))
        CURRENT.append(dict(name=name, phase=PHASE, **slices[0], slices=slices, gates=hit.numel(), rats=rats, hits=int(hit.sum()), disabled=KNOCKOUT))
    return result

class RatMM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, a, b, name):
        ctx.save_for_backward(a, b)
        ctx.name = name
        return rat_kernel(a, b, name)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        ga = rat_kernel(g, b.transpose(-1, -2), ctx.name + ' / dA').sum_to_size(a.shape) if ctx.needs_input_grad[0] else None
        gb = rat_kernel(a.transpose(-1, -2), g, ctx.name + ' / dB').sum_to_size(b.shape) if ctx.needs_input_grad[1] else None
        return (ga, gb, None)

def mm(a, b, name):
    return RatMM.apply(a, b, name)

class RatLinear(nn.Module):

    def __init__(self, i, o, name):
        super().__init__()
        self.w = nn.Parameter(torch.randn(i, o) * (0.65 / math.sqrt(i)))
        self.b = nn.Parameter(torch.zeros(o))
        self.name = name

    def forward(self, x):
        return mm(x, self.w, self.name) + self.b
