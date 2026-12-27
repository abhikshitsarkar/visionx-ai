"""Metrics without extra dependencies. Positive class = AI-generated (label 1)."""

from __future__ import annotations

import math


def roc_auc(labels: list[int], scores: list[float]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def at_threshold(labels: list[int], scores: list[float], threshold: float) -> dict:
    tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= threshold)
    fn = sum(1 for y, s in zip(labels, scores) if y == 1 and s < threshold)
    fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= threshold)
    tn = sum(1 for y, s in zip(labels, scores) if y == 0 and s < threshold)
    div = lambda a, b: a / b if b else None  # noqa: E731
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    f1 = div(2 * precision * recall, precision + recall) if precision and recall else None
    return {
        "threshold": threshold,
        "accuracy": div(tp + tn, len(labels)),
        "precision_ai": precision,
        "recall_ai": recall,
        "specificity_real": div(tn, tn + fp),
        "false_alarm_rate_on_real": div(fp, fp + tn),
        "f1_ai": f1,
        "confusion": {"real_as_real": tn, "real_as_ai": fp, "ai_as_real": fn, "ai_as_ai": tp},
        "count": len(labels),
    }


def summary(labels: list[int], scores: list[float], threshold: float = 0.5) -> dict:
    out = at_threshold(labels, scores, threshold)
    out["roc_auc"] = roc_auc(labels, scores)
    eps = 1e-7
    out["log_loss"] = (
        -sum(
            y * math.log(min(max(s, eps), 1 - eps)) + (1 - y) * math.log(1 - min(max(s, eps), 1 - eps))
            for y, s in zip(labels, scores)
        )
        / len(labels)
        if labels
        else None
    )
    return out


def threshold_for_false_alarm(labels: list[int], scores: list[float], rate: float) -> float:
    """Smallest threshold so that at most `rate` of REAL images score at or above it."""
    real = sorted((s for y, s in zip(labels, scores) if y == 0), reverse=True)
    if not real:
        return 0.5
    k = int(math.floor(rate * len(real)))
    return min(0.999, (real[k] + 1e-6) if k < len(real) else 0.5)


def threshold_for_miss(labels: list[int], scores: list[float], rate: float) -> float:
    """Largest threshold so that at most `rate` of AI images score at or below it."""
    fake = sorted(s for y, s in zip(labels, scores) if y == 1)
    if not fake:
        return 0.5
    k = int(math.floor(rate * len(fake)))
    return max(0.001, (fake[k] - 1e-6) if k < len(fake) else 0.5)
