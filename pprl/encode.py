"""Q-gram extraction and Bloom-filter encodings (CLK and field-level), plus hardening."""
import hashlib
import hmac

import numpy as np


def qgrams(s, q=2):
    """Padded q-grams of a string, as a set. Empty string -> empty set."""
    if not s:
        return set()
    p = "_" * (q - 1) + s + "_" * (q - 1)
    return {p[i:i + q] for i in range(len(p) - q + 1)}


class Encoder:
    """Keyed double hashing (Schnell et al., 2009): position_i = (h1 + i*h2) mod L.

    h1 and h2 come from HMAC-SHA256 under a secret key, with the field name mixed in
    so the same q-gram in different fields maps to different bits.
    """

    def __init__(self, key=b"secret", q=2):
        self.key = key
        self.q = q
        self._cache = {}

    def _h(self, field, gram):
        k = (field, gram)
        v = self._cache.get(k)
        if v is None:
            d = hmac.new(self.key, f"{field}\x00{gram}".encode(), hashlib.sha256).digest()
            v = (int.from_bytes(d[:8], "big"), int.from_bytes(d[8:16], "big") | 1)
            self._cache[k] = v
        return v

    def positions(self, field, value, L, k):
        pos = []
        for g in qgrams(value, self.q):
            h1, h2 = self._h(field, g)
            pos.extend((h1 + i * h2) % L for i in range(k))
        return pos

    def clk(self, df, fields, L=1024, k=20):
        """Record-level cryptographic long-term key: all fields hashed into one filter."""
        bits = np.zeros((len(df), L), dtype=bool)
        for r, row in enumerate(df[fields].itertuples(index=False)):
            for f, v in zip(fields, row):
                p = self.positions(f, v, L, k)
                if p:
                    bits[r, p] = True
        return bits

    def field_bf(self, df, field, L=256, k=20):
        """One Bloom filter per record for a single field."""
        bits = np.zeros((len(df), L), dtype=bool)
        for r, v in enumerate(df[field]):
            p = self.positions(field, v, L, k)
            if p:
                bits[r, p] = True
        return bits


# ---------------------------------------------------------------- hardening
def xor_fold(bits):
    """XOR-fold: split the filter in half and XOR the halves (Schnell et al., 2016)."""
    L = bits.shape[1]
    return bits[:, : L // 2] ^ bits[:, L // 2:]


def blip(bits, p, seed=0):
    """BLIP / randomized response: flip each bit independently with probability p."""
    rng = np.random.default_rng(seed)
    return bits ^ (rng.random(bits.shape) < p)


def pack(bits):
    """bool (n, L) -> uint64 (n, ceil(L/64)) for fast popcount comparison."""
    n, L = bits.shape
    pad = (-L) % 64
    if pad:
        bits = np.hstack([bits, np.zeros((n, pad), dtype=bool)])
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint64)
