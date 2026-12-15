"""A shared neural score correction with a pooled shortlist context."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from memory import Memory, ideal_dcg
from streams import G

K = 22
DIM = 78
WIDTH = 48
EPOCHS = 12
BATCH = 256
WARMUP = 30
PURGE = 8
STRIDE = 2


@dataclass
class Transform:
    scale: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit_transform(cls, examples):
        """Fit exclusively on training rows and standardize them in place."""
        rows = examples.reshape(-1, DIM)
        sample = rows[::19]
        scales = []
        for column in sample.T:
            positive = column[column > 0]
            q = np.quantile(positive, 0.25) if len(positive) else 1.0
            scales.append(1 / max(q, 1e-7))
        scale = np.array(scales, np.float32)
        rows *= scale
        np.log1p(rows, out=rows)
        mean = rows.mean(0, dtype=np.float64).astype(np.float32)
        std = rows[::7].std(0, dtype=np.float64).clip(min=0.01).astype(np.float32)
        rows -= mean
        rows /= std
        return cls(scale, mean, std)

    def apply(self, x):
        return (np.log1p(x * self.scale) - self.mean) / self.std


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(DIM, WIDTH), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH // 2), nn.SiLU(), nn.Linear(WIDTH // 2, 1)
        )

    def forward(self, x):
        h = self.encode(x)
        context = h.mean(1, keepdim=True).expand_as(h)
        return self.head(torch.cat((h, context), 2)).squeeze(-1)


def training_data(data):
    """The model sees alternating training dates after warmup, with a purge at the end."""
    end = int(np.count_nonzero(data.split == 0))
    assert not data.split[:end].any() and end > WARMUP + PURGE
    selected = range(WARMUP, end - PURGE, STRIDE)
    n = sum(len(data.query(day)) for day in selected)
    x = np.empty((n, K, DIM), np.float32)
    reference = np.empty((n, K), np.float32)
    utility = np.empty((n, K), np.float32)
    memory = Memory()
    a = 0
    for day in range(end):
        memory.update(*data.events(day))
        if day not in selected:
            continue
        users = data.query(day)
        b = a + len(users)
        x[a:b], reference[a:b], candidates = memory.features(users, K)
        truth = data.target(day)
        # The denominator belongs to the full target vector, including genres
        # outside the shortlist. Unobserved candidates get no relevance.
        utility[a:b] = (
            np.take_along_axis(truth, candidates, 1) / ideal_dcg(truth)[:, None]
        )
        a = b
    assert a == n
    transform = Transform.fit_transform(x)
    tensors = (
        torch.from_numpy(x),
        torch.from_numpy(reference).clamp(min=1e-7).log(),
        torch.from_numpy(utility),
    )
    return tensors, transform, memory


def fit(tensors, seed):
    torch.manual_seed(seed)
    model = Ranker()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00015
    )
    x, offsets, gains = tensors
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            scores = offsets[batch] + model(x[batch])
            loss = -(gains[batch] * torch.log_softmax(scores, 1)).sum(1).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model, transform, memory, ids):
    x, reference, candidates = memory.features(ids, K)
    inp = torch.from_numpy(transform.apply(x))
    logits = np.log(reference.clip(min=1e-7)) + model(inp).numpy()
    assert np.isfinite(logits).all() and logits.min() > -1e4
    full = np.full((len(ids), G), -1e4)
    np.put_along_axis(full, candidates, logits, axis=1)
    return full
