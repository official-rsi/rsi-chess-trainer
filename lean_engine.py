"""PICK_RAW=2: a step takes two batches of the stream together, chooses from both (pick.py) and learns once, so the fixed cost of a step (rounding of all weights, optimizer) is paid half as often."""

import os


def joined(loader):
    k = int(os.environ.get("PICK_RAW", "1"))
    if k <= 1:
        yield from loader
        return
    import torch
    import torch.nn.functional as F

    it = iter(loader)
    while True:
        b = []
        for _ in range(k):
            try:
                b.append(next(it))
            except StopIteration:
                return
        out = []
        for x in zip(*b):
            if x[0].dim() == 2 and x[0].dtype == torch.int32:
                w = max(y.shape[1] for y in x)
                x = [
                    F.pad(y, (0, w - y.shape[1]), value=-1) if y.shape[1] < w else y
                    for y in x
                ]
            out.append(torch.cat(tuple(x), 0))
        yield tuple(out)
