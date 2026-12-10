import random
import re
from collections import Counter

import torch

from .config import BATCH, CONTEXT, SEED


SENTENCES = [
    'the rat runs through the maze',
    'the rat finds the cheese',
    'the rat follows the light',
    'the rat learns the way',
    'the rat remembers the maze',
    'the rat wants the cheese',
    'the mouse runs through the maze',
    'the mouse finds the cheese',
    'the mouse follows the light',
    'the mouse learns the way',
    'the mouse remembers the maze',
    'the mouse wants the cheese',
    'the colony learns from the rats',
    'the colony remembers the way',
    'the colony finds the cheese',
    'the little rat is curious',
    'the little mouse is curious',
    'the little rat is clever',
    'the clever rat opens the gate',
    'the clever mouse opens the gate',
    'the gate leads to the cheese',
    'the light leads to the maze',
    'the maze leads to the cheese',
    'the rats work together',
    'the mice work together',
    'the rats learn together',
    'the mice learn together',
    'the rat says hello',
    'the mouse says hello',
    'hello little rat',
    'hello little mouse',
    'the rat thinks about cheese',
    'the mouse thinks about cheese',
    'the rats build a machine',
    'the machine learns from the rats',
    'the machine speaks in words',
    'the machine remembers the words',
    'a rat is a curious animal',
    'a mouse is a curious animal',
    'a rat can learn a maze',
    'a mouse can learn a maze',
    'a rat can open a gate',
    'a mouse can open a gate',
]
DEFAULT = '\n'.join(s + '.' for s in SENTENCES)


def tokenize(text):
    return re.findall(r"[\w]+(?:['’-][\w]+)*|[^\w\s]", text.lower())


class Corpus:
    def __init__(self, text=DEFAULT):
        self.text = text
        parts = [tokenize(s) for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
        if not parts or not any(parts):
            raise ValueError('Corpus is empty')
        counts = Counter(w for part in parts for w in part)
        self.vocab = ['<pad>', '<unk>', '<bos>', '<eos>'] + sorted(w for w, _ in counts.most_common(256))
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        seqs = [[2] + self.encode(part) + [3] for part in parts]
        seqs *= max(14 if text == DEFAULT else 1, 1 + (20 * CONTEXT) // sum(map(len, seqs)))
        random.Random(SEED).shuffle(seqs)
        ids = [w for seq in seqs for w in seq]
        cut = min(len(ids) - CONTEXT - 1, int(len(ids) * .9))
        self.train = torch.tensor(ids[:cut])
        self.val = torch.tensor(ids[cut:])

    def encode(self, words):
        return [self.stoi.get(w, 1) for w in words]


def batch(source, bs=BATCH):
    ix = torch.randint(0, len(source) - CONTEXT, (bs,))
    t = source[ix[:, None] + torch.arange(CONTEXT + 1)]
    return t[:, :-1], t[:, 1:]
