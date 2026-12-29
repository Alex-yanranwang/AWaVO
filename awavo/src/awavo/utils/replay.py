"""Storage for complete on-policy batches, with a transition capacity."""
from collections import deque
import random

import torch


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = 0
        self.batches = deque()

    def add(self, *batch):
        size = len(batch[0])
        if size > self.capacity:
            return
        while self.rows + size > self.capacity:
            self.rows -= len(self.batches.popleft()[0])
        self.batches.append(tuple(x.detach().cpu() for x in batch))
        self.rows += size

    def sample(self, count, device):
        # Sample one recent trajectory batch, then random transitions within it.
        batch = self.batches[-random.randint(1, min(8, len(self.batches)))]
        ix = torch.randint(len(batch[0]), (count,))
        return tuple(x[ix].to(device) for x in batch)
