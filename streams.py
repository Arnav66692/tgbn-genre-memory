"""Causal query stream. Model code receives only completed listening periods and IDs."""

from pathlib import Path

import numpy as np

G = 513
USERS = 1000
WEEK = 7 * 86400


class Data:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as src:
            for key in (
                "dates",
                "split",
                "ep",
                "ei",
                "ew",
                "ec",
                "qp",
                "user",
                "yp",
                "yi",
                "yw",
            ):
                setattr(self, key, src[key])
        assert np.all(np.diff(self.dates) > 0)

    def events(self, day):
        start, end = self.ep[day : day + 2]
        return self.ei[start:end], self.ew[start:end], self.ec[start:end]

    def query(self, day):
        start, end = self.qp[day : day + 2]
        return self.user[start:end]

    def target(self, day):
        a, b = self.qp[day : day + 2]
        i, j = self.yp[a], self.yp[b]
        y = np.zeros((b - a, G))
        idx = np.repeat(np.arange(b - a), np.diff(self.yp[a : b + 1]))
        y[idx, self.yi[i:j]] = self.yw[i:j]
        return y

    def sparse(self, day):
        """Diagnostic only. Fewer than four active weeks in eight mature weeks."""
        now = int(self.dates[day])
        a, b = np.searchsorted(self.dates, [now - 9 * WEEK, now - WEEK], side="right")
        active = np.zeros((USERS, 8), dtype=bool)
        for earlier in range(a, b):
            age = now - self.dates[earlier]
            active[self.query(earlier), age // WEEK - 1] = True
        return active[self.query(day)].sum(1) < 4


def unit(x):
    return x / np.maximum(x.sum(1, keepdims=True), 1e-10)


def balanced(index, w):
    listeners = index // G
    mass = np.bincount(listeners, weights=w, minlength=USERS)
    return w / np.sqrt(1 + mass[listeners])


class Simple:
    """The first three-timescale event-only candidate."""

    def __init__(self):
        self.history = [np.zeros((USERS, G)) for _ in range(3)]

    def update(self, index, weight, count):
        adjusted = balanced(index, weight)
        for h, days in zip(self.history, (7, 35, 140)):
            h *= 2 ** (-1 / days)
            h.flat[index] += adjusted

    def predict(self, ids):
        result = sum(w * unit(h[ids]) for w, h in zip((0.5, 0.6, 0.9), self.history))
        return result + 0.03 * unit(self.history[-1].sum(0, keepdims=True))
