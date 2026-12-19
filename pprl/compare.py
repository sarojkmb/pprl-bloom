"""All-pairs similarity: Dice on packed Bloom filters and on plaintext q-gram sets."""
import numpy as np
from scipy import sparse

from .encode import pack, qgrams


def dice_bits(A, B, chunk=250):
    """Dice coefficient for every (a, b) pair. A, B: bool (n, L). Returns float32 (nA, nB).

    Pairs where both filters are empty get similarity 0.
    """
    pa, pb = pack(A), pack(B)
    ca = np.bitwise_count(pa).sum(1).astype(np.float32)
    cb = np.bitwise_count(pb).sum(1).astype(np.float32)
    out = np.empty((len(pa), len(pb)), dtype=np.float32)
    for s in range(0, len(pa), chunk):
        inter = np.bitwise_count(pa[s:s + chunk, None, :] & pb[None, :, :]).sum(2)
        den = ca[s:s + chunk, None] + cb[None, :]
        out[s:s + chunk] = np.divide(2 * inter, den, out=np.zeros_like(den), where=den > 0)
    return out


def _gram_matrix(df, fields, q, vocab):
    rows, cols = [], []
    for r, row in enumerate(df[fields].itertuples(index=False)):
        for f, v in zip(fields, row):
            for g in qgrams(v, q):
                cols.append(vocab.setdefault((f, g), len(vocab)))
                rows.append(r)
    return rows, cols


def dice_plain(A, B, fields, q=2):
    """Dice on plaintext q-gram sets (field-tagged). Same similarity a CLK approximates."""
    vocab = {}
    ra, ca_ = _gram_matrix(A, fields, q, vocab)
    rb, cb_ = _gram_matrix(B, fields, q, vocab)
    V = len(vocab)
    MA = sparse.csr_matrix((np.ones(len(ra), np.float32), (ra, ca_)), shape=(len(A), V))
    MB = sparse.csr_matrix((np.ones(len(rb), np.float32), (rb, cb_)), shape=(len(B), V))
    MA.data[:] = 1; MB.data[:] = 1  # duplicates within a set collapse to 1
    MA.sum_duplicates(); MB.sum_duplicates(); MA.data[:] = 1; MB.data[:] = 1
    inter = (MA @ MB.T).toarray().astype(np.float32)
    na = np.asarray(MA.sum(1)).ravel().astype(np.float32)
    nb = np.asarray(MB.sum(1)).ravel().astype(np.float32)
    den = na[:, None] + nb[None, :]
    return np.divide(2 * inter, den, out=np.zeros_like(den), where=den > 0)


def field_level(sims_by_field, masks_a, masks_b):
    """Average per-field Dice over fields that are non-empty in BOTH records.

    sims_by_field: list of (nA, nB) arrays; masks_*: list of bool arrays (field present).
    """
    num = np.zeros_like(sims_by_field[0])
    den = np.zeros_like(sims_by_field[0])
    for S, ma, mb in zip(sims_by_field, masks_a, masks_b):
        both = (ma[:, None] & mb[None, :]).astype(np.float32)
        num += S * both
        den += both
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
