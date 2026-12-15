"""Stream official tgbn-genre v1 into sparse daily blocks, using py-tgb 2.3.0.

No model features are made from labels. Only the query schedule and ID mapping are
needed before prediction. The evaluation code reads relevance after prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")
from tgb.nodeproppred.dataset import NodePropPredDataset
from tgb.utils.info import DATA_NUM_CLASSES, DATA_VERSION_DICT
from tgb.utils.pre_process import load_edgelist_datetime, load_label_dict

NAME = "tgbn-genre"
G = DATA_NUM_CLASSES[NAME]
USERS = 1000
N_EDGES = 17_858_395
BATCH = 200
EDGE_SHA = "d28c03e21bdadedf431ea11cbb3fd702066cb8e2a58b3c6497a3193b2bc7ea66"
PREFIX_SHA = "e35cc5b33a08029186b9e8b206de373c9ae11e6250addb50bb39cb98044f0b44"
ARCHIVE_ETAG = "6257d49c4403d4b696e3cc0ec509b444"


def check_files(edges, labels, full):
    if hashlib.sha256(edges.read_bytes()).hexdigest() != EDGE_SHA:
        raise ValueError("Wrong edge archive member")
    if full:
        digest = hashlib.md5(usedforsecurity=False)
        for part in edges, labels:
            with part.open("rb") as f:
                for chunk in iter(lambda: f.read(2**20), b""):
                    digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_ETAG:
            raise ValueError("Unexpected full archive ETag")
    elif hashlib.sha256(labels.read_bytes()).hexdigest() != PREFIX_SHA:
        raise ValueError("Expected the validation-only byte range")


def lines(path):
    """Decode newline-complete rows from a complete or partial deflated ZIP member."""
    with path.open("rb") as f:
        header = f.read(30)
        if header[:4] != b"PK\x03\x04" or struct.unpack_from("<H", header, 8)[0] != 8:
            raise ValueError("Expected a deflated ZIP member")
        f.read(sum(struct.unpack_from("<HH", header, 26)))
        dec = zlib.decompressobj(-15)
        tail = b""
        for block in iter(lambda: f.read(65536), b""):
            rows = (tail + dec.decompress(block)).split(b"\n")
            tail = rows.pop()
            yield from rows
            if dec.eof:
                if tail:
                    yield tail
                break


def rows(path):
    data = lines(path)
    if next(data).strip() != b"ts,user_id,genre,weight":
        raise ValueError("Unexpected header")
    return data


def batch_ends(t):
    """Last timestamp of each TemporalDataLoader batch, including partial batches."""
    return t[np.minimum(np.arange(0, len(t), BATCH) + BATCH - 1, len(t) - 1)]


def schedule(ds, edges, full):
    # Only split metadata across the complete archive. No test event values used here.
    t = np.fromiter((int(r[:10]) for r in rows(edges)), np.int64)
    assert len(t) == N_EDGES
    masks = ds.generate_splits({"timestamps": t})
    bounds = []
    triggers = []
    start = 0
    for mask in masks[: 3 if full else 2]:
        end = start + int(mask.sum())
        # PyG uses counts and slices, TGB uses masks. Check equivalence.
        assert mask[start:end].all()
        bounds.append(int(t[start:end].max()))
        triggers.append(batch_ends(t[start:end]))
        start = end
    assert bounds[:2] == [1216427761, 1230448624]
    return bounds, triggers, start


def query_times(labels, stop, full):
    times = []
    for r in rows(labels):
        t = int(r[:10])
        if t > stop and not full:
            break
        if not times or t != times[-1]:
            assert not times or t > times[-1]
            times.append(t)
    else:
        if not full:
            raise ValueError("Insufficient label prefix")
    return np.asarray(times, dtype=np.int64)


def match_queries(times, triggers):
    """One pending label per triggered batch in the TGB moving-average example."""
    split = []
    for k, group in enumerate(triggers):
        for q in group:
            if len(split) < len(times) and q > times[len(split)]:
                split.append(k)
    if split.count(0) != 1250 or split.count(1) != 163:
        raise ValueError("Unexpected train or validation query schedule")
    return np.array(split, dtype=np.int8)


def csv_blocks(file, source, count, limit, *, by_time=False):
    """Write bounded CSV blocks for the unmodified TGB parsing functions."""
    header = b"ts,user_id,genre,weight\r\n"
    block = []
    last = None
    for i, row in enumerate(source):
        if count is not None and i >= count:
            break
        ts = row[:10]
        if len(block) >= limit and (not by_time or last != ts):
            file.write_bytes(header + b"\n".join(block) + b"\n")
            yield str(file)
            block.clear()
        block.append(row)
        last = ts
    if block:
        file.write_bytes(header + b"\n".join(block) + b"\n")
        yield str(file)


def aggregate(keys, weights, counts):
    order = keys.argsort(kind="stable")
    key = keys[order]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(key))]
    return (
        key[start],
        np.add.reduceat(weights[order], start),
        np.add.reduceat(counts[order], start),
    )


def read_events(path, tmp, times, size):
    users, genres, parts = {}, {}, []
    n = 0
    for block in csv_blocks(tmp, rows(path), size, 400_000):
        df, _, u_map, g_map = load_edgelist_datetime(block, label_size=G)
        n += len(df)
        # Map first-appearance IDs from each chunk back to archive order.
        uu = np.array(
            [users.setdefault(name, len(users)) for name in u_map], dtype=np.int64
        )
        gg = np.array(
            [genres.setdefault(name, len(genres)) for name in g_map], dtype=np.int64
        )
        uid = uu[df.u.to_numpy(dtype=np.int64) - G]
        gid = gg[df.i.to_numpy(dtype=np.int64)]
        # An event exactly at the prediction time enters only the NEXT query.
        day = np.searchsorted(times, df.ts.to_numpy(dtype=np.int64), side="right")
        keep = day < len(times)
        key = ((day[keep] * USERS + uid[keep]) * G + gid[keep]).astype(np.int32)
        if len(key):
            parts.append(
                aggregate(key, df.w.to_numpy()[keep], np.ones(len(key), np.int32))
            )
    assert n == size and len(users) <= USERS and len(genres) == G
    key, weight, count = aggregate(*(np.concatenate(a) for a in zip(*parts)))
    ptr = np.searchsorted(key // (USERS * G), np.arange(len(times) + 1))
    return (
        users,
        genres,
        dict(ep=ptr, ei=key % (USERS * G), ew=weight, ec=count.astype(np.int32)),
    )


def read_labels(ds, path, tmp, times, users, genres):
    # The label loader uses IDs offset by 513. Allocate cold-start users after
    # all observed users. Nothing but the ID is used for a cold user's history.
    user_ids = {k: v + G for k, v in users.items()}

    def selected():
        for row in rows(path):
            if int(row[:10]) > times[-1]:
                return
            u = row.split(b",", 2)[1].decode()
            user_ids.setdefault(u, G + len(user_ids))
            yield row

    ds.label_ts = times
    ds.reset_label_time()
    sizes, ids, nz, values, lengths = [], [], [], [], []
    for block in csv_blocks(tmp, selected(), None, 200_000, by_time=True):
        ds.label_dict = load_label_dict(block, user_ids, genres)
        for day in ds.label_dict:
            query_t, query_u, y = ds.find_next_labels_batch(day)
            assert np.all(query_t == day) and len(y) == len(np.unique(query_u))
            assert np.all(y >= 0) and np.allclose(y.sum(1), 1.0, atol=1e-12, rtol=0)
            sizes.append(len(y))
            ids.append(query_u - G)
            row, col = np.nonzero(y)
            nz.append(col.astype(np.int16))
            values.append(y[row, col])
            lengths.append(np.bincount(row, minlength=len(y)))
    assert len(user_ids) <= USERS and len(sizes) == len(times)
    return dict(
        qp=np.r_[0, np.cumsum(sizes)],
        user=np.concatenate(ids).astype(np.int32),
        yp=np.r_[0, np.cumsum(np.concatenate(lengths))],
        yi=np.concatenate(nz),
        yw=np.concatenate(values),
    )


def prepare(root, full):
    edges = root / "edges.def"
    labels = root / ("labels-full.def" if full else "labels.def")
    check_files(edges, labels, full)
    assert DATA_VERSION_DICT[NAME] == 1 and G == 513
    meta = dict(dir_name=str(root.resolve()), fname=str(edges), nodefile=str(labels))
    ds = NodePropPredDataset(
        name=NAME, meta_dict=meta, download=False, preprocess=False
    )
    bounds, triggers, size = schedule(ds, edges, full)
    dates = query_times(labels, bounds[-1], full)
    split = match_queries(dates, triggers)
    times = dates[: len(split)]
    assert (split == np.searchsorted(bounds, times)).all()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp) / "chunk.csv"
        users, genres, events = read_events(edges, tmp, times, size)
        targets = read_labels(ds, labels, tmp, times, users, genres)
    summary = dict(
        bounds=bounds,
        edges=size,
        days=np.bincount(split).tolist(),
        queries=[
            int(np.diff(targets["qp"])[split == s].sum()) for s in range(len(bounds))
        ],
        users=len(users),
        genres=len(genres),
        untriggered_dates=len(dates) - len(times),
    )
    assert summary["queries"][:2] == [187722, 36620]
    dest = root / ("full.npz" if full else "val.npz")
    np.savez(dest, dates=times, split=split, **events, **targets)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--include-test", action="store_true", help="Final protocol only")
    args = p.parse_args()
    prepare(args.root, args.include_test)
