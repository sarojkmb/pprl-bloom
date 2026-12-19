"""Linkage quality from an all-pairs similarity matrix and a set of true links.

Conventions (stated in the paper):
- best F1 / AP: the decision threshold is swept over all scores; best F1 is an oracle
  quantity because the threshold is chosen with knowledge of the true links.
- at_threshold(): precision / recall / F1 at a threshold fixed in advance (e.g. chosen on
  a disjoint calibration split), which is what an operator without labels would get.
- MBM (mutual best match): pair (i, j) is predicted when j is i's highest-scoring candidate
  and i is j's, and the score is >= t. Records may stay unmatched. Ties in argmax are broken
  by the lowest index. This is a greedy one-to-one rule, not a global assignment.
"""
import numpy as np


def _labels(shape, rows, cols, dedup):
    lab = np.zeros(shape, dtype=bool)
    lab[rows, cols] = True
    if dedup:
        lab[cols, rows] = True
    return lab


def _pairs(S, lab, dedup):
    if dedup:  # each unordered pair once, no self pairs
        iu = np.triu_indices(S.shape[0], k=1)
        return S[iu], lab[iu]
    return S.ravel(), lab.ravel()


def _sweep(scores, labels):
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp = np.cumsum(y); fp = np.cumsum(~y)
    P = labels.sum()
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp, s = tp[last], fp[last], s[last]
    prec = tp / (tp + fp); rec = tp / P
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    i = int(np.argmax(f1))
    return dict(f1=float(f1[i]), precision=float(prec[i]), recall=float(rec[i]),
                threshold=float(s[i]), ap=ap)


def at_threshold(S, rows, cols, t, dedup=False):
    lab = _labels(S.shape, rows, cols, dedup)
    sc, y = _pairs(S, lab, dedup)
    pred = sc >= t
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); P = int(y.sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / P
    return dict(f1_t=2 * p * r / (p + r) if p + r else 0.0, precision_t=p, recall_t=r, t=t)


def mbm(S, rows, cols):
    ra = S.argmax(1); cb = S.argmax(0)
    i = np.where(cb[ra] == np.arange(S.shape[0]))[0]
    sc = S[i, ra[i]]
    truth = set(zip(rows.tolist(), cols.tolist()))
    ok = np.array([(a, b) in truth for a, b in zip(i.tolist(), ra[i].tolist())], dtype=bool)
    order = np.argsort(-sc, kind="stable")
    tp = np.cumsum(ok[order]); fp = np.cumsum(~ok[order]); P = len(rows)
    if not len(tp):
        return dict(f1_mbm=0.0)
    prec = tp / (tp + fp); rec = tp / P
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
    return dict(f1_mbm=float(f1.max()))


def evaluate(S, rows=None, cols=None, dedup=False):
    """Default truth: the diagonal (row i of A matches row i of B)."""
    if rows is None:
        rows = cols = np.arange(S.shape[0])
    lab = _labels(S.shape, rows, cols, dedup)
    out = _sweep(*_pairs(S, lab, dedup))
    if not dedup:
        out.update(mbm(S, rows, cols))
    return out
