"""Бустинг для релевантности, аттрактивности и персональной выдачи."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

REL = ["rp3", "word", "char", "common", "cosine", "observed", "src_count", "dst_count"]
ATTR = REL + ["rel", "conditional", "dst_total", "src_rate", "dst_rate", "length"]


@dataclass(frozen=True)
class RankConfig:
    control_fraction: float = 0.25
    max_train_pairs: int = 400_000
    trees: int = 85
    learning_rate: float = 0.09
    leaves: int = 15
    min_leaf: int = 60
    keep: float = 0.60
    limit: int = 100
    k: int = 10


def booster(cfg, seed):
    return HistGradientBoostingClassifier(
        max_iter=cfg.trees,
        learning_rate=cfg.learning_rate,
        max_leaf_nodes=cfg.leaves,
        min_samples_leaf=cfg.min_leaf,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def predict(model, pairs, features):
    scores = np.empty(len(pairs), np.float32)
    for start in range(0, len(pairs), 200_000):
        part = slice(start, start + 200_000)
        scores[part] = model.predict_proba(pairs.iloc[part][features])[:, 1]
    return scores


def relevance(pairs, n, cfg, seed):
    rng = np.random.default_rng(seed)
    held = rng.random(n) < cfg.control_fraction
    control = held[pairs.src]
    eligible = ~control & ~held[pairs.dst] & (pairs.label.to_numpy() >= 0)
    train = np.flatnonzero(eligible)
    if len(train) > cfg.max_train_pairs:
        train = rng.choice(train, cfg.max_train_pairs, replace=False)
    subset = pairs.iloc[train]
    model = booster(cfg, seed).fit(subset[REL], subset.label)
    pairs["rel"] = predict(model, pairs, REL)
    # Внутри каждой опоры порядок при равенстве оценок задаёт dst.
    groups = pairs.groupby("src", sort=False).rel
    rank = groups.rank(ascending=False, method="first")
    pairs["keep"] = rank <= np.ceil(cfg.keep * groups.transform("size"))
    return control, train


def lookup(pairs, n):
    """Индекс строк таблицы пар по опоре. Пустая позиция помечена -1."""
    counts = np.bincount(pairs.src, minlength=n)
    index = np.full((n, counts.max()), -1, dtype=np.int32)
    rows = np.arange(len(pairs), dtype=np.int32)
    assert pairs.src.is_monotonic_increasing
    index[pairs.src, rows - np.repeat(counts.cumsum() - counts, counts)] = rows
    return index


def row(matrix, u):
    return matrix.indices[matrix.indptr[u] : matrix.indptr[u + 1]]


def examples(pairs, index, likes, events, split):
    """Только реально выставленные 0/1. Пара в двух группах даёт два примера."""
    held = events[(events.split == split) & (events.i >= 0)]
    labels = np.full(likes.shape[1], -1, dtype=np.int8)
    dst = pairs.dst.to_numpy()
    keep = pairs.keep.to_numpy()
    chunks = []
    for u, data in held.groupby("u", sort=True):
        candidates = data.i.to_numpy()
        labels[candidates] = data.y.to_numpy()
        ids = index[row(likes, u)].ravel()
        ids = ids[ids >= 0]
        ids = ids[keep[ids] & (labels[dst[ids]] >= 0)]
        chunks.append(
            pd.DataFrame(
                {
                    "u": np.full(len(ids), u, np.int32),
                    "pair": ids,
                    "y": labels[dst[ids]],
                }
            )
        )
        labels[candidates] = -1
    return pd.concat(chunks, ignore_index=True)


def attractiveness(pairs, train, cfg, seed):
    model = booster(cfg, seed)
    model.fit(pairs[ATTR].iloc[train.pair], train.y)
    # Считаем оценку и для отброшенных пар, чтобы проверить эффект фильтра.
    pairs["attr"] = predict(model, pairs, ATTR)


def user_features(pairs, index, likes, seen, pool, users):
    """Агрегаты по всем опорам, вернувшим один из M лучших кандидатов."""
    dst = pairs.dst.to_numpy()
    keep = pairs.keep.to_numpy()
    values = {
        k: pairs[k].to_numpy() for k in ["rel", "attr", "rp3", "dst_rate", "dst_count"]
    }
    n, m = len(users), pool.shape[1]
    result = np.zeros((n, m, 12), dtype=np.float32)
    position = np.full(likes.shape[1], -1, dtype=np.int32)
    for j, u in enumerate(users):
        valid = pool[u][pool[u] >= 0]
        position[valid] = np.arange(len(valid))
        anchors = row(likes, u)
        ids = index[anchors].ravel()
        ids = ids[ids >= 0]
        ids = ids[keep[ids] & (position[dst[ids]] >= 0)]
        p = position[dst[ids]]
        count = np.bincount(p, minlength=m)
        result[j, :, 0] = count
        result[j, :, 1] = len(anchors)
        result[j, :, 2] = len(anchors) / max(1, len(row(seen, u)))
        for k, name in enumerate(("rel", "attr", "rp3")):
            weights = values[name][ids]
            result[j, :, 3 + 2 * k] = np.bincount(p, weights=weights, minlength=m)
            np.maximum.at(result[j, :, 4 + 2 * k], p, weights)
        result[j, :, 9] = result[j, :, 5] / np.maximum(1, count)
        result[j, p, 10] = values["dst_rate"][ids]
        result[j, p, 11] = values["dst_count"][ids]
        position[valid] = -1
    return result


def train_final(features, pool, users, events, cfg, seed):
    held = events[(events.split == 1) & (events.i >= 0)]
    labels = pd.Series(
        held.y.to_numpy(), index=pd.MultiIndex.from_frame(held[["u", "i"]])
    )
    keys = pd.MultiIndex.from_arrays(
        [np.repeat(users, pool.shape[1]), pool[users].ravel()]
    )
    y = labels.reindex(keys).to_numpy()
    mask = np.isfinite(y)
    x = features.reshape(len(y), -1)
    model = booster(cfg, seed).fit(x[mask], y[mask])
    return model, np.bincount(y[mask].astype(int))


def rerank(model, features, pool, k):
    score = model.predict_proba(features.reshape(-1, features.shape[-1]))[:, 1].reshape(
        pool.shape
    )
    # Дополнение популярными объектами всегда идёт после персональных кандидатов.
    score[features[:, :, 0] == 0] = -np.inf
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(pool, order, axis=1)
