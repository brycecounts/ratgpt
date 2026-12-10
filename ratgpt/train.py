import torch
from torch.nn import functional as F

from . import collision
from .config import CONTEXT, GENERATE_WORDS, LEARNING_RATE, SEED, STEPS
from .data import Corpus, batch, tokenize
from .model import RatGPT


def train(text, steps=STEPS, progress=None):
    if steps < 1:
        raise ValueError('steps must be positive')
    corpus = Corpus(text)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    collision.CAPTURE = False
    collision.KNOCKOUT = False
    model = RatGPT(len(corpus.vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.001)
    for step in range(steps):
        x, y = batch(corpus.train)
        opt.zero_grad(set_to_none=True)
        z = model(x)
        loss = F.cross_entropy(z.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if progress and (step % 10 == 0 or step == steps - 1):
            progress((step + 1) / steps)
    return model.eval(), corpus


@torch.no_grad()
def generate(model, corpus, prompt, n=GENERATE_WORDS):
    ids = [2] + corpus.encode(tokenize(prompt))
    text = prompt.strip()
    for _ in range(n):
        collision.CAPTURE = True
        collision.CURRENT = []
        try:
            z = model(torch.tensor([ids[-CONTEXT:]]))[0, -1]
            ops = collision.CURRENT
        finally:
            collision.CAPTURE = False
            collision.CURRENT = []
        z[:3] = -float('inf')
        nxt = int(z.argmax())
        if nxt == 3:
            return
        word = corpus.vocab[nxt]
        text += ('' if not text or word in '.,!?;:' else ' ') + word
        ids.append(nxt)
        yield text, ops, nxt
