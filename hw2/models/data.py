"""Чтение словарей Дзена и разбиение trainRatings без доступа к меткам теста."""

import csv
import gzip
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
import pandas as pd


@dataclass(frozen=True)
class Config:
    seed: int = 42
    users: int = 12_000
    min_likes: int = 10
    history_fraction: float = 0.60
    fit_fraction: float = 0.20


def ratings(field):
    # В CSV есть только строковые ключи из цифр со знаком и числовые оценки.
    return orjson.loads(field.replace("'", '"'))


def records(path):
    csv.field_size_limit(2**28)
    with gzip.open(path / "user_ratings.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader)[1:] != ["userId", "trainRatings", "testRatings"]:
            raise ValueError("Неизвестный формат user_ratings.gz")
        for _, uid, train, test in reader:
            yield int(uid), train, test


def sample(path: Path, cfg: Config):
    """Два потоковых прохода, в памяти остаётся только подвыборка."""
    eligible = []
    items, suitable_items = set(), set()
    distribution = Counter()
    n_events = 0
    for n_users, (uid, train, _) in enumerate(records(path), 1):
        row = ratings(train)
        counts = Counter(row.values())
        distribution.update(counts)
        items.update(row)
        if counts[1] >= cfg.min_likes:
            eligible.append(uid)
            suitable_items.update(row)
            n_events += len(row)

    if set(distribution) != {0, 1}:
        raise ValueError("Ожидались бинарные оценки")
    rng = np.random.default_rng(cfg.seed)
    chosen = sorted(
        rng.choice(sorted(eligible), size=cfg.users, replace=False).tolist()
    )
    user_idx = {u: i for i, u in enumerate(chosen)}
    parts = []
    sealed_test = {}
    for uid, train, test in records(path):
        if uid not in user_idx:
            continue
        u = user_idx[uid]
        sealed_test[u] = test
        row = ratings(train)
        keys = sorted(row)
        n = len(keys)
        order = np.random.default_rng([cfg.seed, u, 1]).permutation(n)
        split = np.full(n, 2, dtype=np.int8)
        first = int(cfg.history_fraction * n)
        split[order[:first]] = 0
        split[order[first : first + int(cfg.fit_fraction * n)]] = 1
        parts.append(
            pd.DataFrame(
                {
                    "u": np.full(n, u, dtype=np.int32),
                    "item": np.asarray(keys, dtype=np.int64),
                    "y": np.fromiter((row[k] for k in keys), dtype=np.int8),
                    "split": split,
                }
            )
        )
    events = pd.concat(parts, ignore_index=True)
    assert len(sealed_test) == cfg.users and not events.duplicated(["u", "item"]).any()
    stats = pd.DataFrame(
        [
            ("Все", n_users, len(items), distribution.total()),
            (
                f"От {cfg.min_likes} единиц",
                len(eligible),
                len(suitable_items),
                n_events,
            ),
            ("Подвыборка", cfg.users, events.item.nunique(), len(events)),
        ],
        columns=["Этап (train)", "Пользователи", "Объекты", "Оценки"],
    ).set_index("Этап (train)")
    return events, sealed_test, stats, distribution


def catalog(events, path, min_positive):
    """Плотные индексы объектов определяются только по H."""
    history = events[events.split == 0]
    counts = history.groupby("item").y.sum()
    ids = counts.index[counts >= min_positive]
    meta = pd.read_csv(
        path / "item_meta.gz",
        usecols=["itemId", "title", "content"],
        dtype={"itemId": "int64"},
        keep_default_na=False,
    ).set_index("itemId")
    assert meta.index.is_unique
    selected = meta.reindex(ids).fillna("")
    shown = events.copy()
    shown["i"] = ids.get_indexer(events.item).astype("int32")
    return shown, selected, len(meta)


def interactions(events, n_users, n_items):
    from scipy.sparse import csr_matrix

    def matrix(frame):
        mat = csr_matrix(
            (np.ones(len(frame), dtype="float32"), (frame.u, frame.i)),
            shape=(n_users, n_items),
        )
        mat.sort_indices()
        return mat

    inside = events[events.i >= 0]
    h = inside[inside.split == 0]
    return matrix(h[h.y == 1]), matrix(h), matrix(inside[inside.y == 1]), matrix(inside)
