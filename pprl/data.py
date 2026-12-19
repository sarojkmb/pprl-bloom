"""Datasets: the Febrl-4 benchmark and a controlled corruption generator."""
import random
import string

import numpy as np
import pandas as pd
from recordlinkage.datasets import load_febrl3, load_febrl4

# Quasi-identifiers used for linkage. soc_sec_id is left out on purpose:
# it is a near-unique key and would make linkage trivial.
FIELDS = ["given_name", "surname", "street_number", "address_1", "address_2",
          "suburb", "postcode", "state", "date_of_birth"]
TEXT_FIELDS = ["given_name", "surname", "address_1", "address_2", "suburb"]


def normalize(df):
    out = df[FIELDS].copy()
    for f in FIELDS:
        out[f] = (out[f].fillna("").astype(str).str.lower().str.strip()
                  .str.replace(r"\s+", " ", regex=True))
    return out


def febrl4():
    """Febrl-4: 5,000 originals (A), 5,000 corrupted duplicates (B), 5,000 true links.

    Returns A, B (normalized, positionally aligned so that row i of A matches row i of B).
    """
    a, b = load_febrl4()
    a = a.sort_index()
    key = a.index.str.replace("-org", "", regex=False)
    b = b.copy()
    b.index = b.index.str.replace(r"-dup-\d+", "", regex=True)
    b = b.loc[key]
    return normalize(a).reset_index(drop=True), normalize(b).reset_index(drop=True)


def febrl3():
    """Febrl-3: one file of 5,000 records (2,000 originals, 3,000 duplicates, up to 5 per
    original) for deduplication. Returns the normalized frame and the true pairs (i < j)."""
    d = load_febrl3().sort_index()
    ent = d.index.str.extract(r"rec-(\d+)-")[0].to_numpy()
    groups = {}
    for i, e in enumerate(ent):
        groups.setdefault(e, []).append(i)
    rows, cols = [], []
    for g in groups.values():
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                rows.append(g[x]); cols.append(g[y])
    return normalize(d).reset_index(drop=True), np.array(rows), np.array(cols)


# ---------------------------------------------------------------- corruption
# Error model (stated in the paper). Each record receives exactly m operations. Every
# operation is drawn from the types that can still change the record, so none is a no-op:
#   typo       - one edit (insert/delete/substitute/transpose) in a non-empty text field,
#                field chosen uniformly; the same field may be hit more than once;
#   missing    - a non-empty field, chosen uniformly from all nine, is blanked; later
#                operations cannot touch it (typos need a non-empty field);
#   swap_names - given and family names exchanged; at most once per record, so it cannot
#                be undone by a second swap; needs both names present;
#   date       - one digit changed or day/month exchanged in a present date of birth.
def _typo(s, rng):
    i = rng.randrange(len(s))
    op = rng.choice(["ins", "del", "sub", "swap"])
    c = rng.choice(string.ascii_lowercase)
    if op == "ins":
        return s[:i] + c + s[i:]
    if op == "del" and len(s) > 1:
        return s[:i] + s[i + 1:]
    if op == "swap" and len(s) > 1:
        i = min(i, len(s) - 2)
        if s[i] != s[i + 1]:
            return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    c2 = rng.choice([x for x in string.ascii_lowercase if x != s[i]])
    return s[:i] + c2 + s[i + 1:]


def _date_err(s, rng):
    if rng.random() < 0.5 and s[4:6] != s[6:8] and int(s[6:8]) <= 12:
        return s[:4] + s[6:8] + s[4:6]
    i = rng.randrange(8)
    d = rng.choice([x for x in "0123456789" if x != s[i]])
    return s[:i] + d + s[i + 1:]


ERROR_TYPES = ["typo", "missing", "swap_names", "date"]
# A skewed mix closer to what registries report: typos dominate, swaps are rare.
REALISTIC_MIX = {"typo": 0.60, "missing": 0.20, "date": 0.15, "swap_names": 0.05}


def corrupt(a, n_errors, types=ERROR_TYPES, weights=None, seed=0, fields=None):
    """Copy of A where every record gets exactly n_errors effective errors, all inside
    `fields` (default: all nine), so that every error is visible to a linkage on `fields`."""
    fields = fields or FIELDS
    text = [f for f in TEXT_FIELDS if f in fields]
    rng = random.Random(seed)
    w = dict(zip(types, weights)) if weights is not None else {t: 1.0 for t in types}
    out = []
    for r in a.to_dict("records"):
        r = dict(r); swapped = False
        for _ in range(n_errors):
            ok = []
            if any(r[f] for f in text): ok.append("typo")
            if any(r[f] for f in fields): ok.append("missing")
            if not swapped and "surname" in fields and r["given_name"] and r["surname"]: ok.append("swap_names")
            if "date_of_birth" in fields and len(r["date_of_birth"]) == 8 and r["date_of_birth"].isdigit(): ok.append("date")
            ok = [t for t in ok if t in w]
            if not ok:
                break
            t = rng.choices(ok, weights=[w[x] for x in ok])[0]
            if t == "typo":
                f = rng.choice([f for f in text if r[f]]); r[f] = _typo(r[f], rng)
            elif t == "missing":
                f = rng.choice([f for f in fields if r[f]]); r[f] = ""
            elif t == "swap_names":
                r["given_name"], r["surname"] = r["surname"], r["given_name"]; swapped = True
            else:
                r["date_of_birth"] = _date_err(r["date_of_birth"], rng)
        out.append(r)
    return pd.DataFrame(out, columns=FIELDS)


# Quasi-identifier subset typical of health-data linkage: name, date of birth, postcode.
QID = ["given_name", "surname", "date_of_birth", "postcode"]
