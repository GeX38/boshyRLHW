"""Compact prioritized experience replay with batched sum-tree operations."""

from collections import deque

import numpy as np


class Replay:
    def __init__(self, capacity, n_actions, rng, alpha=0.6):
        self.capacity = capacity
        self.rng = rng
        self.alpha = alpha
        self.base = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.base, dtype=np.float64)
        self.data = [None] * capacity
        self.pos = 0
        self.size = 0
        self.maximum = 1.0

    def __len__(self):
        return self.size

    def _set(self, idx, p):
        idx = np.asarray(idx) + self.base
        p = np.asarray(p)
        # Recompute parent sums after updating leaves.
        self.tree[idx] = p
        while np.any(idx > 1):
            idx = np.unique(idx // 2)
            self.tree[idx] = self.tree[idx * 2] + self.tree[idx * 2 + 1]

    def add(self, transition):
        self.data[self.pos] = transition
        self._set(np.array([self.pos]), np.array([self.maximum]))
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, beta):
        total = self.tree[1]
        values = (np.arange(batch) + self.rng.random(batch)) * total / batch
        idx = np.ones(batch, dtype=np.int64)
        while idx[0] < self.base:
            left = idx * 2
            mass = self.tree[left]
            right = values >= mass
            values -= mass * right
            idx = left + right
        p = self.tree[idx] / total
        w = (self.size * p) ** (-beta)
        w /= w.max()
        idx -= self.base
        return [self.data[i] for i in idx], idx, w.astype(np.float32)

    def update(self, idx, errors):
        p = (np.abs(errors) + 1e-3) ** self.alpha
        self.maximum = max(self.maximum, float(p.max()))
        self._set(idx, p)


class NStep:
    def __init__(self, n, gamma):
        self.n = n
        self.gamma = gamma
        self.queue = deque()

    def push(self, s, a, r, nxt, terminated, truncated):
        self.queue.append((s, a, r, nxt, terminated))
        out = []
        while len(self.queue) >= self.n or ((terminated or truncated) and self.queue):
            seq = list(self.queue)[: self.n]
            ret = sum((self.gamma**i) * x[2] for i, x in enumerate(seq))
            out.append(
                (
                    seq[0][0],
                    seq[0][1],
                    ret,
                    seq[-1][3],
                    0.0 if seq[-1][4] else self.gamma ** len(seq),
                )
            )
            self.queue.popleft()
        return out
