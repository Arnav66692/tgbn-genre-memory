"""Multiscale listening histories and candidate features. No label input."""

import numpy as np

from streams import G, USERS, unit


def ideal_dcg(x):
    """Best possible linear-gain DCG at ten, one value per row."""
    best = np.sort(np.partition(x, -10, axis=1)[:, -10:], axis=1)[:, ::-1]
    return (best / np.log2(np.arange(2, 12))).sum(1)


def ratio(a, b):
    return a / np.maximum(b, 1e-9)


class Memory:
    """Ingest one complete day at a time and rank at its right endpoint."""

    def __init__(self):
        self.history = {}
        self.last = np.full((USERS, G), -1000, dtype=np.int32)
        self.first = self.last.copy()
        self.day = -1
        self.weekdays = np.zeros((7, USERS, G))
        self.weekend = np.zeros((2, USERS, G))
        self.active_short = np.zeros((USERS, G))
        self.active_long = np.zeros((USERS, G))
        self.previous = np.zeros((USERS, G))
        self.last_share = np.zeros((USERS, G))
        self.active_days = np.zeros(USERS)
        self.intensity = np.zeros((USERS, G))
        self.recurrence = np.zeros((USERS, G))

    def update(self, index, weight, count):
        """Index contains one entry per distinct (user, genre) in this day."""
        self.day += 1
        d = self.day
        listener = index // G
        totals = np.bincount(listener, weights=weight, minlength=USERS)
        active = np.flatnonzero(totals > 0)
        mass = totals[listener]
        balanced = weight / np.sqrt(1 + mass)
        soft_share = weight / (1 + mass)
        share = weight / mass
        first = self.first.flat[index] < 0
        self.first.flat[index[first]] = d
        self.last.flat[index] = d

        # The first interval ends Tuesday 2005-02-15 at local midnight.
        # Weekday memories have a half-life of ten occurrences of that weekday.
        self.weekdays[d % 7] *= 2 ** (-1 / 10)
        self.weekdays[d % 7].flat[index] += balanced
        weekend = int(d % 7 >= 5)
        self.weekend[weekend] *= 2 ** (-1 / (36 if weekend else 90))
        self.weekend[weekend].flat[index] += balanced

        # These two clocks advance only when the user was active.
        self.active_short[active] *= 2 ** (-1 / 3)
        self.active_long[active] *= 2 ** (-1 / 55)
        self.active_short.flat[index] += balanced
        self.active_long.flat[index] += balanced
        self.active_days[active] += 1
        self.intensity *= 2 ** (-1 / 120)
        self.intensity.flat[index] += weight**0.7 / (1 + mass) ** 0.25
        self.recurrence *= 2 ** (-1 / 40)
        self.recurrence.flat[index] += self.previous.flat[index] > 0
        self.previous[active] = 0
        self.previous.flat[index] = share
        self.last_share.flat[index] = share

        for name, half_life, increment in [
            ("b7", 7, balanced),
            ("b35", 35, balanced),
            ("b140", 140, balanced),
            ("b2", 2, balanced),
            ("b600", 600, balanced),
            ("raw", 140, weight),
            ("n", 140, soft_share),
            ("p", 140, count),
            ("d14", 14, 1),
            ("d140", 140, 1),
            ("d1000", 1000, 1),
            ("root", 70, np.sqrt(soft_share)),
            ("sq", 140, soft_share**2),
            ("hi", 140, weight**2),
            ("count2", 140, count**2),
        ]:
            if name not in self.history:
                self.history[name] = np.zeros((USERS, G))
            h = self.history[name]
            h *= 2 ** (-1 / half_life)
            h.flat[index] += increment

    def shortlist(self, ids, k):
        h = self.history
        fast, medium, slow = [unit(h[key][ids]) for key in ("b7", "b35", "b140")]
        prior = unit(h["b140"].sum(0, keepdims=True))
        base = 0.5 * fast + 0.6 * medium + 0.9 * slow + 0.03 * prior
        candidates = np.argpartition(-base, k - 1, axis=1)[:, :k]
        return candidates, base, prior

    def similarities(self, ids):
        """Compare square-root profiles. Exclude self and downweight tiny histories."""
        hist = unit(self.history["b140"])
        roots = np.sqrt(hist).astype(np.float32)
        sim = np.dot(roots[ids], roots.T)
        assert np.isfinite(sim).all() and sim.min() >= 0 and sim.max() <= 1.00001
        sim[np.arange(len(ids)), ids] = 0
        sim *= np.minimum(self.history["d140"].sum(1)[None, :] / 40, 1)
        return sim

    def features(self, ids, k):
        h = self.history
        candidates, base, prior = self.shortlist(ids, k)
        row = np.arange(len(ids))[:, None]
        listener = ids[:, None]

        def pick(matrix):
            return matrix[row, candidates]

        def repeat(x):
            return np.broadcast_to(x[:, None], candidates.shape)

        b = pick(base)
        reference = b / np.maximum(ideal_dcg(base)[:, None], 1e-6)
        feat = {
            "base": b,
            "reference": reference,
            "head": repeat(base.max(1)),
            "popularity": prior[0, candidates],
            "recent": self.day - self.last[listener, candidates],
            "first": self.day - self.first[listener, candidates],
            "user_recent": repeat(self.day - self.last[ids].max(1)),
            "breadth": repeat((self.first[ids] >= 0).sum(1)),
            "head_ratio": b / np.maximum(base.max(1)[:, None], 1e-8),
        }
        for key, values in h.items():
            if key in ("sq", "hi", "count2"):
                continue
            amount = values[listener, candidates]
            total = values[ids].sum(1)
            feat[key] = amount / np.maximum(total[:, None], 1e-8)
            if key in ("b7", "b140", "d140", "raw", "p", "n", "d1000", "d14"):
                feat[key + "_amount"] = amount
                feat[key + "_mass"] = repeat(total)
        for key in ("b7", "d140", "p", "d1000"):
            feat["pop_" + key] = unit(h[key].sum(0, keepdims=True))[0, candidates]
        for key, num, den in [
            ("edge_weight", "raw", "p"),
            ("day_plays", "p", "d140"),
            ("day_mass", "raw", "d140"),
            ("mean_frac", "n", "d140"),
            ("heaviness", "hi", "raw"),
            ("typical", "sq", "n"),
            ("num_play", "count2", "p"),
            ("rate", "d14", "d140"),
            ("growth", "b7", "b140"),
        ]:
            feat[key] = ratio(
                h[num][listener, candidates], h[den][listener, candidates]
            )
        feat["pop_ratio"] = b / (prior[0, candidates] + 0.0001)

        sim = self.similarities(ids)
        feat["max_similarity"] = repeat(sim.max(1))
        weights = unit(sim**12)
        for name, key in [
            ("neighbor", "b140"),
            ("neighbor_recent", "b7"),
            ("neighbor_days", "d140"),
        ]:
            profiles = unit(h[key]).astype(np.float32)
            feat[name] = pick(np.dot(weights, profiles))
        feat["neighbor_ratio"] = b / (feat["neighbor"] + 0.001)
        for name, matrix in [
            ("last_day", self.previous),
            ("last_genre", self.last_share),
            ("streak", self.recurrence),
            ("intensity", self.intensity),
            ("active_short", self.active_short),
            ("active_long", self.active_long),
        ]:
            feat[name] = pick(unit(matrix[ids]))
        for offset in range(7):
            feat["weekday_" + str(offset)] = pick(
                unit(self.weekdays[(self.day - offset) % 7, ids])
            )
        is_weekend = int((self.day + 1) % 7 >= 5)
        feat["day_type"] = pick(unit(self.weekend[is_weekend, ids]))
        feat["active_days"] = repeat(self.active_days[ids])
        feat["repeat"] = ratio(
            self.recurrence[listener, candidates], h["d140"][listener, candidates]
        )
        feat["acceleration"] = feat["b7"] / (feat["b140"] + 0.002)
        feat["shift"] = repeat(np.abs(unit(h["b7"][ids]) - unit(h["b140"][ids])).sum(1))
        feat["mean_mass"] = repeat(ratio(h["raw"][ids].sum(1), h["d140"][ids].sum(1)))
        feat["avg_plays"] = repeat(ratio(h["p"][ids].sum(1), h["d140"][ids].sum(1)))
        feat["exposure"] = h["d1000"][listener, candidates] / np.maximum(
            self.active_days[ids, None], 1
        )
        feat["interest"] = feat["b140"] / (feat["d140"] + 0.001)
        x = np.stack(list(feat.values()), axis=2, dtype=np.float32)
        assert np.isfinite(x).all() and x.min() >= 0
        return x, reference, candidates
