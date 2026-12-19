"""Граф RP3β, поиск по заголовкам и признаки направленных пар."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class ListConfig:
    min_positive: int = 2
    graph_k: int = 80
    text_k: int = 15
    beta: float = 0.30
    body_chars: int = 1500
    body_threshold: float = 0.10
    batch: int = 512


def word_matrix(texts):
    # Усечение сближает некоторые словоформы русского языка.
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b[^\W\d_]{4,6}",
        min_df=2,
        max_df=0.05,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return vectorizer.fit_transform(texts).sorted_indices()


def best(row, pos, k):
    left, right = row.indptr[pos : pos + 2]
    items, values = row.indices[left:right], row.data[left:right]
    if len(values) > k:
        boundary = np.partition(values, -k)[-k]
        mask = values >= boundary
        items, values = items[mask], values[mask]
    return items[np.lexsort((items, -values))[:k]]


def generate(likes, title, cfg):
    """Два перехода i→u→j после выбора опоры. Произведение по блокам строк."""
    n = title.shape[0]
    user_to_item = normalize(likes, norm="l1")
    item_to_user = normalize(likes.T.tocsr(), norm="l1")
    penalty = np.asarray(likes.sum(axis=0)).ravel() ** (-cfg.beta)
    walk = user_to_item.multiply(penalty).tocsr()
    transpose = title.T.tocsr()
    chunks = []
    for left in range(0, n, cfg.batch):
        right = min(left + cfg.batch, n)
        graph = item_to_user[left:right] @ walk
        text = title[left:right] @ transpose
        for mat in (graph, text):
            mat.setdiag(0, k=left)
            mat.eliminate_zeros()
        neighbours = [
            np.union1d(best(graph, r, cfg.graph_k), best(text, r, cfg.text_k))
            for r in range(right - left)
        ]
        rows = np.repeat(
            np.arange(right - left, dtype=np.int32), list(map(len, neighbours))
        )
        cols = np.concatenate(neighbours).astype(np.int32)
        chunks.append(
            pd.DataFrame(
                {
                    "src": rows + left,
                    "dst": cols,
                    "rp3": np.asarray(graph[rows, cols]).ravel(),
                    "word": np.asarray(text[rows, cols]).ravel(),
                }
            )
        )
    pairs = pd.concat(chunks, ignore_index=True)
    assert (pairs.src != pairs.dst).all()
    return pairs


def dot_pairs(pairs, x, y, block=20_000):
    """Скалярные произведения только для отобранных пар."""
    result = np.empty(len(pairs), np.float32)
    a, b = pairs.src.to_numpy(), pairs.dst.to_numpy()
    for start in range(0, len(pairs), block):
        part = slice(start, start + block)
        xy = x[a[part]].multiply(y[b[part]])
        result[part] = np.asarray(xy.sum(axis=1)).ravel()
    return result


def build_pairs(meta, likes, seen, cfg):
    title = word_matrix(meta.title)
    pairs = generate(likes, title, cfg)
    letters = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 3), min_df=3, max_df=0.15, dtype=np.float32
    ).fit_transform(meta.title)
    letters.sort_indices()
    pairs["char"] = dot_pairs(pairs, letters, letters)
    body = word_matrix(meta.content.str.slice(0, cfg.body_chars))
    with_text = np.diff(body.indptr) > 0
    similarity = dot_pairs(pairs, body, body)
    src, dst = pairs.src.to_numpy(), pairs.dst.to_numpy()
    # -1 обозначает отсутствие разметки. Текст статьи не используется в признаках.
    pairs["label"] = np.where(
        with_text[src] & with_text[dst], similarity >= cfg.body_threshold, -1
    ).astype("int8")
    positive = likes.T.tocsr()
    exposure = seen.T.tocsr()
    count = np.diff(positive.indptr).astype("float32")
    total = np.diff(exposure.indptr).astype("float32")
    rate = (count + 30 * (likes.nnz / seen.nnz)) / (total + 30)
    pairs["common"] = dot_pairs(pairs, positive, positive)
    pairs["cosine"] = pairs.common / np.sqrt(count[src] * count[dst])
    pairs["observed"] = dot_pairs(pairs, positive, exposure)
    pairs["conditional"] = (pairs.common + 10 * rate[dst]) / (pairs.observed + 10)
    pairs["src_count"] = count[src]
    pairs["dst_count"] = count[dst]
    pairs["dst_total"] = total[dst]
    pairs["src_rate"] = rate[src]
    pairs["dst_rate"] = rate[dst]
    pairs["length"] = meta.title.str.len().to_numpy(dtype=np.float32)[dst]
    return pairs
