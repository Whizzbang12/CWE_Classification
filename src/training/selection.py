"""Choose pseudo-labels from teacher probabilities.

A selector sees only probabilities and the labeled class counts. It never sees true labels or whether a function is vulnerable.
All selectors choose the same total number of functions, so that one step-matched supervised model can be compared with every SSL arm.
"""

import numpy as np

PSEUDO_FRACTION = 0.2


def target_count(number_of_vulnerable_unlabeled, fraction=PSEUDO_FRACTION):
    return int(fraction * number_of_vulnerable_unlabeled)


def _most_confident(confidence, k):
    """Positions of the k largest values. Ties keep the earlier position, as pandas nlargest does."""
    return np.argsort(-confidence, kind="stable")[:k]


def global_top(probabilities, k, **_):
    """The method of the original study: the most confident functions over all classes."""
    return _most_confident(probabilities.max(axis=1), k)


def class_quota(probabilities, k, labeled_counts, alpha=1 / 3, **_):
    """Class-aware selection in the style of CReST, with a fixed total.

    Classes are ranked by their labeled count. The class at rank l (0 = largest) gets the sampling rate (n[L-1-l] / n[0]) ** alpha, so rare classes get a higher rate.
    The rate is applied to the functions that the teacher assigns to the class, and the quotas are then scaled to sum to k.
    The final quota rule is a research choice that still needs approval.
    """
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    counts = np.asarray(labeled_counts, dtype=float)
    order = np.argsort(-counts, kind="stable")
    sorted_counts = counts[order]
    rate = np.empty(len(counts))
    rate[order] = (sorted_counts[::-1] / sorted_counts[0]) ** alpha
    available = np.bincount(predicted, minlength=len(counts)).astype(float)
    wanted = rate * available
    k = min(k, int(available.sum()))
    quota = np.zeros(len(counts), dtype=int)
    # Hand out k places in proportion to the wanted counts. A class cannot get more than it has.
    while quota.sum() < k:
        open_classes = (quota < available) & (wanted > 0)
        if not open_classes.any():
            break
        share = np.where(open_classes, wanted, 0)
        share = share / share.sum() * (k - quota.sum())
        step = np.minimum(np.floor(share).astype(int), (available - quota).astype(int))
        if step.sum() == 0:
            for c in np.argsort(-share, kind="stable"):
                if quota.sum() >= k:
                    break
                if open_classes[c]:
                    quota[c] += 1
        else:
            quota += step
    chosen = [np.flatnonzero(predicted == c)[_most_confident(confidence[predicted == c], quota[c])] for c in range(len(counts)) if quota[c] > 0]
    chosen = np.concatenate(chosen) if chosen else np.empty(0, dtype=int)
    if len(chosen) < k:
        rest = np.setdiff1d(np.arange(len(confidence)), chosen)
        chosen = np.concatenate([chosen, rest[_most_confident(confidence[rest], k - len(chosen))]])
    return chosen[np.argsort(-confidence[chosen], kind="stable")]


SELECTORS = {"global_top": global_top, "class_quota": class_quota}


def pseudo_label_statistics(predicted_ids, true_ids, rare_ids, vulnerable=None):
    """Quality of chosen pseudo-labels. This is for reporting only and must not change the selection.

    `true_ids` is -1 for a function without a CWE (a non-vulnerable function). Such a function always counts as a wrong pseudo-label.
    """
    predicted_ids, true_ids = np.asarray(predicted_ids), np.asarray(true_ids)
    correct = predicted_ids == true_ids
    rare = np.isin(predicted_ids, list(rare_ids))
    stats = {"pseudo_rows": int(len(predicted_ids)), "pseudo_precision": float(correct.mean()) if len(correct) else None}
    for name, mask in [("rare", rare), ("common", ~rare)]:
        stats[f"pseudo_rows_{name}"] = int(mask.sum())
        stats[f"pseudo_precision_{name}"] = float(correct[mask].mean()) if mask.any() else None
    if vulnerable is not None:
        vulnerable = np.asarray(vulnerable, dtype=bool)
        stats["pseudo_nonvulnerable"] = int((~vulnerable).sum())
        stats["pseudo_nonvulnerable_share"] = float((~vulnerable).mean()) if len(vulnerable) else None
        stats["pseudo_precision_vulnerable_only"] = float(correct[vulnerable].mean()) if vulnerable.any() else None
    return stats
