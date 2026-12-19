"""Единая аудитория и метрики, в том числе для целей за пределами списков."""

import numpy as np
import pandas as pd

from .data import ratings
from .ranking import row


def validation_targets(events):
    valid = events[(events.split == 2) & (events.y == 1)]
    inside = valid[valid.i >= 0]
    targets = inside.groupby("u").i.agg(set).to_dict()
    return targets, audit(
        events.u.nunique(),
        valid.u.nunique(),
        len(valid),
        len(inside),
        inside.u.nunique(),
        targets,
    )


def test_targets(sealed_test, ids, known):
    code = {int(key): i for i, key in enumerate(ids)}
    targets = {}
    raw = raw_users = inside = inside_users = 0
    for u, field in sealed_test.items():
        relevant = {int(i) for i, y in ratings(field).items() if y == 1}
        raw += len(relevant)
        raw_users += bool(relevant)
        mapped = {code[i] for i in relevant if i in code}
        inside += len(mapped)
        inside_users += bool(mapped)
        novel = mapped.difference(row(known, u))
        if novel:
            targets[u] = novel
    return targets, audit(
        len(sealed_test), raw_users, raw, inside, inside_users, targets
    )


def audit(total, raw_users, raw, inside, inside_users, targets):
    counts = pd.DataFrame(
        [
            ("Все пользователи", total, raw),
            ("Есть единицы", raw_users, raw),
            ("Единицы в каталоге", inside_users, inside),
            ("Без просмотренных", len(targets), sum(map(len, targets.values()))),
        ],
        columns=["Этап", "Пользователи", "Цели"],
    ).set_index("Этап")
    counts["Ушло пользователей"] = -counts["Пользователи"].diff().fillna(0).astype(int)
    counts["Ушло целей"] = -counts["Цели"].diff().fillna(0).astype(int)
    return counts


def group_ndcg(pairs, val, k):
    """Порядок оценивается среди объектов с известными оценками V."""
    data = pairs.iloc[val.pair][["src", "dst", "rel", "attr"]].reset_index(drop=True)
    data["u"] = val.u
    data["y"] = val.y
    group = ["u", "src"]
    stat = data.groupby(group).y.agg(["sum", "size"])
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = np.r_[0, discount.cumsum()][stat["sum"].clip(upper=k)]
    for method in ["rel", "attr"]:
        ranked = data.sort_values([method, "dst"], ascending=[False, True])
        pos = ranked.groupby(group).cumcount().to_numpy()
        ranked["gain"] = ranked.y * np.r_[discount, 0.0][np.minimum(pos, k)]
        dcg = ranked.groupby(group).gain.sum().reindex(stat.index)
        stat[method] = dcg / np.where(ideal > 0, ideal, np.nan)
    return stat


def recommend(pairs, index, likes, seen, variants, k, popularity=None):
    """Пул из списков известных опор. Не получает оценочных данных.

    variants: имя → (столбец весов, применять ли фильтр).
    Если popularity задан, добавляем отдельный baseline и дополняем короткие списки.
    """
    n_users, n_items = likes.shape
    dst, keep = pairs.dst.to_numpy(), pairs.keep.to_numpy()
    scores = {key: pairs[col].to_numpy() for key, (col, _) in variants.items()}
    keys = list(variants)
    if popularity is not None:
        keys.append("Популярность")
    outputs = {key: np.full((n_users, k), -1, dtype=np.int32) for key in keys}
    lengths = np.zeros((n_users, 2), dtype=np.int32)
    blocked = np.zeros(n_items, dtype=bool)
    for u in range(n_users):
        blocked[row(seen, u)] = True
        ids = index[row(likes, u)].ravel()
        ids = ids[ids >= 0]
        ids = ids[~blocked[dst[ids]]]
        if popularity is not None:
            popular = popularity[~blocked[popularity]][:k]
            outputs["Популярность"][u] = popular
        for filtered in (False, True):
            subset = ids[keep[ids]] if filtered else ids
            candidates, inverse = np.unique(dst[subset], return_inverse=True)
            lengths[u, int(filtered)] = len(candidates)
            for key, (_, flag) in variants.items():
                if flag != filtered:
                    continue
                total = np.bincount(inverse, weights=scores[key][subset])
                order = np.argsort(-total, kind="stable")[:k]
                rec = candidates[order]
                if len(rec) < k and popularity is not None:
                    extra = popular[~np.isin(popular, rec)]
                    rec = np.r_[rec, extra][:k]
                outputs[key][u, : len(rec)] = rec
        blocked[row(seen, u)] = False
    return outputs, lengths


def evaluate(outputs, targets, k):
    """Макросредние. Знаменатели определены до генерации кандидатов."""
    discount = 1 / np.log2(2 + np.arange(k))
    ideal = np.r_[0, discount.cumsum()]
    users = sorted(targets)
    counts = np.array([len(targets[u]) for u in users])
    metrics = {}
    for key, top in outputs.items():
        hits = np.array([[item in targets[u] for item in top[u, :k]] for u in users])
        metrics[key] = pd.DataFrame(
            {
                f"NDCG@{k}": (hits @ discount) / ideal[np.minimum(counts, k)],
                f"Recall@{k}": hits.sum(axis=1) / counts,
                "Попадания": hits.sum(axis=1),
            },
            index=users,
        )
    summary = pd.DataFrame({key: df.mean() for key, df in metrics.items()}).T
    summary["Попадания"] = [df["Попадания"].sum() for df in metrics.values()]
    return summary, metrics


def missed_targets(pairs, index, likes, targets):
    """Потери от генерации и фильтра до отсечения top-k. Только для аудита."""
    dst, keep = pairs.dst.to_numpy(), pairs.keep.to_numpy()
    counts = []
    for u, truth in targets.items():
        ids = index[row(likes, u)].ravel()
        ids = ids[ids >= 0]
        raw = len(truth.intersection(dst[ids]))
        filtered = len(truth.intersection(dst[ids[keep[ids]]]))
        counts.append([len(truth), raw, filtered])
    frame = pd.DataFrame(counts, columns=["Допустимы", "В пуле", "После фильтра"])
    return pd.DataFrame(
        {"Цели": frame.sum(), "Пользователи с целью": (frame > 0).sum()}
    )
