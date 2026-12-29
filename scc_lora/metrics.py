import numpy as np


MAX_THRESHOLD_CANDIDATES = 100


def _f1_counts(true_positives, predicted_positives, positives):
    precision = true_positives / predicted_positives if predicted_positives else 0.0
    recall = true_positives / positives if positives else np.nan
    total = predicted_positives + positives
    f1 = 2 * true_positives / total if total else 0.0
    return precision, recall, f1


def _paper_threshold(truth, scores):
    """Select the score at the first maximum of the paper's positive-F1 rank scan."""
    positives = int(truth.sum())
    if not positives:
        return np.nextafter(scores.max(), np.inf)

    # Match the original evaluator's sort and rank order, including tied scores.
    # The final >= comparison includes all samples tied at the chosen score.
    order = np.argsort(-scores)
    tp = np.cumsum(truth[order])
    precision = tp / np.arange(1, scores.size + 1)
    recall = tp / positives
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return scores[order[np.argmax(f1)]]


def optimize_threshold_by_f1(y_true, y_score, search="paper"):
    """Select a threshold using positive-class F1, then score the resulting predictions."""
    truth = np.asarray(y_true, dtype=bool)
    scores = np.asarray(y_score, dtype=np.float64)
    if not scores.size:
        raise ValueError("Threshold search requires at least one score.")
    if search == "paper":
        threshold = _paper_threshold(truth, scores)
        predicted = scores >= threshold
        precision, recall, f1 = _f1_counts(
            int(np.count_nonzero(predicted & truth)), int(predicted.sum()), int(truth.sum())
        )
        return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1}
    if search != "quantile":
        raise ValueError(f"Unknown threshold search: {search}")

    candidates = np.unique(scores)
    if candidates.size > MAX_THRESHOLD_CANDIDATES:
        quantiles = np.linspace(0.0, 1.0, MAX_THRESHOLD_CANDIDATES)
        candidates = np.unique(np.quantile(scores, quantiles))

    # Score the two original endpoint cases directly from their known counts.
    eps = np.finfo(float).eps * 10.0
    positives = int(truth.sum())
    lower = candidates[0] - eps
    upper = candidates[-1] + eps
    best = dict(zip(("threshold", "precision", "recall", "f1"),
                    (float(lower), *_f1_counts(positives, scores.size, positives))))

    def consider(threshold, counts):
        nonlocal best
        precision, recall, f1 = counts
        recall_order = -1.0 if np.isnan(recall) else recall
        best_recall_order = -1.0 if np.isnan(best["recall"]) else best["recall"]
        tied_f1 = abs(f1 - best["f1"]) <= 1e-15
        better = f1 > best["f1"] + 1e-15
        if tied_f1:
            if recall_order > best_recall_order + 1e-15:
                better = True
            elif abs(recall_order - best_recall_order) <= 1e-15:
                better = precision > best["precision"] + 1e-15 or (
                    abs(precision - best["precision"]) <= 1e-15 and threshold < best["threshold"]
                )
        if better:
            best = {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1}

    for threshold in candidates:
        predicted = scores >= threshold
        tp = int(np.count_nonzero(predicted & truth))
        consider(threshold, _f1_counts(tp, int(predicted.sum()), positives))
    consider(upper, _f1_counts(0, 0, positives))
    return best


def fit_thresholds(probabilities, targets, labels, search="paper"):
    return {
        name: optimize_threshold_by_f1(targets[:, column], probabilities[:, column], search)["threshold"]
        for column, name in enumerate(labels)
    }


def _ranking_metrics(scores, truth):
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    # Keep the end of every tied-score group, which is a single threshold.
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    true_positives = np.cumsum(truth[order])[ends]
    false_positives = ends + 1 - true_positives
    positives, negatives = true_positives[-1], false_positives[-1]
    previous_true = np.r_[0, true_positives[:-1]]
    auroc = np.sum(np.diff(false_positives, prepend=0) * (true_positives + previous_true))
    auroc = auroc / (2.0 * positives * negatives)
    ap = np.sum((true_positives - previous_true) / positives * true_positives / (ends + 1))
    return float(auroc), float(ap)


def _binary_f1(truth, predicted):
    return _f1_counts(int(np.count_nonzero(truth & predicted)),
                      int(predicted.sum()), int(truth.sum()))[2]


def compute_metrics(probabilities, targets, labels, thresholds):
    predictions = probabilities.astype(np.float64) >= np.array([thresholds[k] for k in labels])
    targets = targets.astype(bool)
    per_class = {}
    weighted_f1_by_class = np.zeros(len(labels))
    for column, name in enumerate(labels):
        y = targets[:, column]
        score = probabilities[:, column]
        pred = predictions[:, column]
        row = dict.fromkeys(("auroc", "ap", "precision", "recall"), 0.0)
        row["accuracy"] = float(np.mean(y == pred))
        positives = int(y.sum())
        if 0 < positives < y.size:
            row["auroc"], row["ap"] = _ranking_metrics(score, y)
            row["precision"], row["recall"], positive_f1 = _f1_counts(
                int(np.count_nonzero(y & pred)), int(pred.sum()), positives,
            )
            # Weight both outcomes within each finding, then average across findings.
            weighted_f1_by_class[column] = (
                positives * positive_f1 + (y.size - positives) * _binary_f1(~y, ~pred)
            ) / y.size
        per_class[name] = row

    result = {
        f"macro_{metric}": float(np.mean([row[metric] for row in per_class.values()]))
        for metric in ("auroc", "ap", "precision", "recall", "accuracy")
    }
    result.update(
        weighted_f1=float(weighted_f1_by_class.mean()),
        micro_accuracy=float(np.mean(targets == predictions)),
        subset_accuracy=float(np.mean(np.all(targets == predictions, axis=1))),
        hamming_loss=float(np.mean(targets != predictions)),
        per_class=per_class,
    )
    return result
