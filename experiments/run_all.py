"""Run every experiment and write CSVs to results/.

Usage:  python experiments/run_all.py                 # everything except the long E2 sweep
        python experiments/run_all.py --only E2       # CLK / field-level parameter sweep (~30 min)
        python experiments/run_all.py --only E1 E5    # any subset of E1 E2 E2m E2b E3 E4 E5
        python experiments/run_all.py --quick         # 1 seed, smaller grids (smoke test)

Experiments
  E1   main comparison on Febrl-4 (full and QID attribute sets), with threshold calibration
       on a disjoint half and a 50%-overlap condition (unmatched records)
  E2   CLK (L, k) sweep and field-level k sweep, Febrl-4 full set
  E2m  match / non-match Dice and fill-rate distribution (collision floor)
  E2b  CLK sweep on a second dataset: Febrl-3 deduplication
  E3   controlled errors on the QID set: uniform mix, skewed "realistic" mix, single types
  E4   hardening (XOR folding, BLIP) on the QID set
  E5   surname frequency attack with oracle and independent auxiliary data
"""
import argparse
import os
import platform
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pprl.compare import dice_bits, dice_plain, field_level  # noqa: E402
from pprl.data import (ERROR_TYPES, FIELDS, QID, REALISTIC_MIX, corrupt,  # noqa: E402
                       febrl3, febrl4)
from pprl.encode import Encoder, blip, qgrams, xor_fold  # noqa: E402
from pprl.evaluate import at_threshold, evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
CLK_COMMON = dict(L=1024, k=20)
FIELD_L = 256


def key(seed):
    return f"secret-key-{seed}".encode()


# ------------------------------------------------------------------ parameter rules
def k_rule(A, fields, L, per_field=False):
    """k = (L / n) ln 2 (expected fill 1/2). n = mean q-grams per record, or per non-empty
    attribute pooled over attributes (shared k)."""
    if per_field:
        n = np.mean([len(qgrams(v)) for f in fields for v in A[f] if v])
    else:
        n = np.mean([sum(len(qgrams(v)) for v in r) for r in A[fields].itertuples(index=False)])
    return max(1, int(round(L / n * np.log(2)))), float(n)


def k_per_attribute(A, fields, L):
    """Separate half-fill k for each attribute from that attribute's mean q-gram count."""
    out = {}
    for f in fields:
        n = np.mean([len(qgrams(v)) for v in A[f] if v])
        out[f] = max(1, int(round(L / n * np.log(2))))
    return out


def configs(A, fields):
    kc, nc = k_rule(A, fields, 1024)
    kf, nf = k_rule(A, fields, FIELD_L, per_field=True)
    return dict(L=1024, k=kc), dict(L=FIELD_L, k=kf), nc, nf


# ------------------------------------------------------------------ methods
def _fill_stats(bits):
    per = bits.mean(1)
    return float(per.mean()), float(per.std())


def m_plain_record(A, B, fields, **_):
    return dice_plain(A, B, fields), {}


def m_plain_field(A, B, fields, **_):
    sims = [dice_plain(A, B, [f]) for f in fields]
    ma = [(A[f] != "").to_numpy() for f in fields]
    mb = [(B[f] != "").to_numpy() for f in fields]
    return field_level(sims, ma, mb), {}


def m_clk(A, B, fields, seed=0, L=1024, k=20, q=2, harden=None, p=0.0, **_):
    e = Encoder(key(seed), q=q)
    a, b = e.clk(A, fields, L, k), e.clk(B, fields, L, k)
    fill_pre = _fill_stats(a)[0]
    if harden == "xor":
        a, b = xor_fold(a), xor_fold(b)
    elif harden == "blip":
        a, b = blip(a, p, seed), blip(b, p, seed + 1000)
    f, fsd = _fill_stats(a)
    return dice_bits(a, b), dict(fill=f, fill_sd=fsd, fill_before_hardening=fill_pre)


def m_field_bf(A, B, fields, seed=0, L=FIELD_L, k=10, harden=None, p=0.0, **_):
    e = Encoder(key(seed))
    kf = k if isinstance(k, dict) else {f: k for f in fields}
    fa = [e.field_bf(A, f, L, kf[f]) for f in fields]
    fb = [e.field_bf(B, f, L, kf[f]) for f in fields]
    ma = [x.any(1) for x in fa]; mb = [x.any(1) for x in fb]
    fills = {f"fill_{f}": float(x[m].mean(1).mean()) for f, x, m in zip(fields, fa, ma) if m.any()}
    if harden == "blip":
        fa = [blip(x, p, seed + i) for i, x in enumerate(fa)]
        fb = [blip(x, p, seed + 1000 + i) for i, x in enumerate(fb)]
    S = field_level([dice_bits(x, y) for x, y in zip(fa, fb)], ma, mb)
    allf = np.concatenate([x[m].mean(1) for x, m in zip(fa, ma) if m.any()])
    return S, dict(fill=float(allf.mean()), fill_sd=float(allf.std()), **fills)


METHODS = {"plain_record": m_plain_record, "plain_field": m_plain_field,
           "clk": m_clk, "field_bf": m_field_bf}


def run(method, A, B, fields, **kw):
    t = time.perf_counter()
    S, extra = METHODS[method](A, B, fields, **kw)
    extra["seconds"] = time.perf_counter() - t
    return S, extra


def tag(kw):
    kw = dict(kw)
    if isinstance(kw.get("k"), dict):
        kw["k"] = "per-attr"
    return kw


def show(exp, row):
    print(f"  {exp:<4} {row.get('fieldset', ''):<4} {row['method']:<12} {str(row.get('config', '')):<16}"
          f" seed={row.get('seed', 0)} F1={row['f1']:.4f} AP={row['ap']:.4f}"
          + (f" F1@t={row['f1_t']:.4f}" if 'f1_t' in row else "")
          + (f" fill={row['fill']:.2f}" if row.get('fill') is not None else ""), flush=True)


# ------------------------------------------------------------------ calibration helper
def calibrate(S, rows, cols, seed):
    """Split the A side into two random halves (B rows follow their true partners; unmatched
    A records stay in their half). Choose the best-F1 threshold on half 1 and apply it
    unchanged to half 2."""
    rng = np.random.default_rng(100 + seed)
    a = rng.permutation(S.shape[0]); halves = (np.sort(a[: len(a) // 2]), np.sort(a[len(a) // 2:]))
    partner = dict(zip(rows.tolist(), cols.tolist()))
    res = []
    for h in halves:
        bi = np.array(sorted(partner[i] for i in h if i in partner))
        Sh = S[np.ix_(h, bi)]
        pa = {v: i for i, v in enumerate(h)}; pb = {v: i for i, v in enumerate(bi)}
        r = np.array([pa[i] for i in h if i in partner]); c = np.array([pb[partner[i]] for i in h if i in partner])
        res.append((Sh, r, c))
    t = evaluate(*res[0])["threshold"]
    test = at_threshold(*res[1], t)
    return dict(f1_t=test["f1_t"], precision_t=test["precision_t"], recall_t=test["recall_t"],
                t=t, f1_oracle_test=evaluate(*res[1])["f1"])


# ------------------------------------------------------------------ E1
def e1(A, B, seeds):
    rows = []
    for fields, fs in ((FIELDS, "full"), (QID, "qid")):
        clk_h, fbf, nc, nf = configs(A, fields)
        kpa = k_per_attribute(A, fields, FIELD_L)
        print(f"  [{fs}] q-grams/record={nc:.1f} -> CLK k={clk_h['k']}; q-grams/attribute={nf:.1f}"
              f" -> shared field k={fbf['k']}; per-attribute k={kpa}")
        specs = [("plain_record", "plaintext_rec", {}, [0]), ("plain_field", "plaintext_fld", {}, [0]),
                 ("clk", "clk_common", CLK_COMMON, seeds), ("clk", "clk_half", clk_h, seeds),
                 ("field_bf", "field_shared_k", fbf, seeds),
                 ("field_bf", "field_per_attr_k", dict(L=FIELD_L, k=kpa), seeds)]
        for method, cfg, kw, sd in specs:
            for s in sd:
                S, extra = run(method, A, B, fields, seed=s, **kw)
                for overlap in (1.0, 0.5):
                    if overlap == 1.0:
                        Sx, r, c = S, np.arange(len(A)), np.arange(len(A))
                    else:  # keep a random half of B, so half of A's records have no partner
                        keep = np.sort(np.random.default_rng(200 + s).permutation(len(B))[: len(B) // 2])
                        Sx, r, c = S[:, keep], keep, np.arange(len(keep))
                    row = dict(exp="E1", fieldset=fs, method=method, config=cfg, seed=s, overlap=overlap,
                               **tag(kw), **extra, **evaluate(Sx, r, c), **calibrate(Sx, r, c, s))
                    rows.append(row); show("E1", row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E2
def e2(A, B, seeds, Ls, ks, fks):
    rows = []
    for L in Ls:
        for k in ks:
            for s in seeds:
                S, extra = run("clk", A, B, FIELDS, seed=s, L=L, k=k)
                row = dict(exp="E2", fieldset="full", method="clk", seed=s, L=L, k=k, **extra, **evaluate(S))
                rows.append(row); show("E2", row)
    for q in (2, 3):
        for s in seeds:
            S, extra = run("clk", A, B, FIELDS, seed=s, L=1024, k=20, q=q)
            rows.append(dict(exp="E2q", method="clk", seed=s, L=1024, k=20, q=q, **extra, **evaluate(S)))
    d = pd.DataFrame(rows)
    rows = []
    for k in fks:
        for s in seeds:
            S, extra = run("field_bf", A, B, FIELDS, seed=s, L=FIELD_L, k=k)
            row = dict(exp="E2f", fieldset="full", method="field_bf", seed=s, L=FIELD_L, k=k,
                       **extra, **evaluate(S))
            rows.append(row); show("E2f", row)
    return d, pd.DataFrame(rows)


def e2m(A, B, seeds, settings=((1024, 2), (1024, 5), (1024, 10), (1024, 20), (1024, 30))):
    """Collision floor: mean Dice of matches / non-matches, and the fill-rate distribution."""
    rows = []
    off = ~np.eye(len(A), dtype=bool)
    S = dice_plain(A, B, FIELDS)
    s_plain = float(S[off].mean())
    rows.append(dict(exp="E2m", method="plain_record", match=float(np.diag(S).mean()), nonmatch=s_plain))
    ngrams = np.array([sum(len(qgrams(v)) for v in r) for r in A[FIELDS].itertuples(index=False)])
    for L, k in settings:
        for s in seeds:
            e = Encoder(key(s))
            a, b = e.clk(A, FIELDS, L, k), e.clk(B, FIELDS, L, k)
            per = a.mean(1)
            S = dice_bits(a, b)
            f = float(per.mean())
            rows.append(dict(exp="E2m", method="clk", L=L, k=k, seed=s, fill=f, fill_sd=float(per.std()),
                             fill_p05=float(np.percentile(per, 5)), fill_p95=float(np.percentile(per, 95)),
                             fill_vs_length_spearman=float(pd.Series(per).corr(pd.Series(ngrams), "spearman")),
                             match=float(np.diag(S).mean()), nonmatch=float(S[off].mean()),
                             nonmatch_model=s_plain + (1 - s_plain) * f))
    df = pd.DataFrame(rows)
    df["margin"] = df.match - df.nonmatch
    print(df.groupby(["method", "L", "k"], dropna=False)[
        ["fill", "fill_sd", "fill_p05", "fill_p95", "match", "nonmatch", "nonmatch_model", "margin"]].mean().round(3))
    return df


def e2b(seeds, Ls, ks):
    """Second dataset: Febrl-3 deduplication (all 12.5M unordered pairs)."""
    D, r, c = febrl3()
    rows = []
    row = dict(exp="E2b", method="plain_record", **evaluate(dice_plain(D, D, FIELDS), r, c, dedup=True))
    rows.append(row); print(f"  E2b plaintext F1={row['f1']:.4f} AP={row['ap']:.4f}")
    for L in Ls:
        for k in ks:
            for s in seeds:
                a = Encoder(key(s)).clk(D, FIELDS, L, k)
                row = dict(exp="E2b", method="clk", L=L, k=k, seed=s, fill=float(a.mean(1).mean()),
                           **evaluate(dice_bits(a, a), r, c, dedup=True))
                rows.append(row); show("E2b", row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E3
def e3(A, seeds, max_err, thresholds):
    rows = []
    clk_h, fbf, _, _ = configs(A, QID)
    methods = [("plain_record", "plaintext_rec", {}), ("plain_field", "plaintext_fld", {}),
               ("clk", "clk_half", clk_h), ("field_bf", "field_shared_k", fbf)]
    plans = [("uniform", n, ERROR_TYPES, None) for n in range(0, max_err + 1)]
    plans += [("realistic", n, list(REALISTIC_MIX), list(REALISTIC_MIX.values())) for n in range(1, max_err + 1)]
    plans += [(t, 1, [t], None) for t in ERROR_TYPES]
    idx = np.arange(len(A))
    for mix, n, types, w in plans:
        for s in seeds:
            B = corrupt(A, n, types=types, weights=w, seed=s, fields=QID)
            for method, cfg, kw in methods:
                S, extra = run(method, A, B, QID, seed=s, **kw)
                row = dict(exp="E3", fieldset="qid", mix=mix, errors=n, method=method, config=cfg, seed=s,
                           **tag(kw), **extra, **evaluate(S), **at_threshold(S, idx, idx, thresholds[cfg]))
                rows.append(row); show("E3", row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E4
def e4(A, B, seeds, ps):
    rows = []
    clk_h, fbf, _, _ = configs(A, QID)
    specs = [("clk", "clk_half", clk_h),
             ("clk", "clk_2L_unfolded", dict(L=2 * clk_h["L"], k=clk_h["k"])),
             ("clk", "clk_2L_xor_to_L", dict(L=2 * clk_h["L"], k=clk_h["k"], harden="xor"))]
    specs += [("clk", f"clk_blip_{p}", dict(**clk_h, harden="blip", p=p)) for p in ps]
    specs += [("field_bf", f"field_blip_{p}", dict(**fbf, harden="blip", p=p)) for p in ps]
    for method, cfg, kw in specs:
        for s in seeds:
            S, extra = run(method, A, B, QID, seed=s, **kw)
            row = dict(exp="E4", fieldset="qid", method=method, config=cfg, seed=s, **kw, **extra, **evaluate(S))
            rows.append(row); show("E4", row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E5
def _groups(bits, tau):
    """Identical filters (tau=None) or connected components of Dice >= tau, ranked by size;
    ties broken by the smallest record index in the group."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    g = {}
    if tau is None:
        for i, kb in enumerate(np.packbits(bits, axis=1)):
            g.setdefault(kb.tobytes(), []).append(i)
    else:
        _, lab = connected_components(csr_matrix(dice_bits(bits, bits) >= tau), directed=False)
        for i, c in enumerate(lab):
            g.setdefault(c, []).append(i)
    return sorted(g.values(), key=lambda x: (-len(x), min(x)))


def _ranked(counter):
    """(name, count) by descending count, ties broken alphabetically."""
    return sorted(counter.items(), key=lambda x: (-x[1], x[0]))


def frequency_attack(A, B, seeds, ps, top=(10, 20, 50), taus=(None, 0.9, 0.8)):
    """Surname value recovery by frequency alignment (see module docstring and paper)."""
    clk_h, fbf, _, _ = configs(A, QID)
    rows = []
    for s in seeds:
        rng = np.random.default_rng(300 + s)
        perm = rng.permutation(len(A)); T, O = np.sort(perm[:2500]), np.sort(perm[2500:])
        At = A.iloc[T].reset_index(drop=True)
        truth = At["surname"].to_numpy()
        cnt = lambda idx: Counter(v for v in B["surname"].iloc[idx] if v)  # noqa: E731
        indep = cnt(O)
        aux = {"oracle": cnt(T), "independent": indep,
               "indep_500": cnt(rng.choice(O, 500, replace=False)),
               "perturbed_0.25": Counter({n: c * float(rng.lognormal(0, 0.25)) for n, c in indep.items()}),
               "perturbed_0.5": Counter({n: c * float(rng.lognormal(0, 0.5)) for n, c in indep.items()})}
        aux_rank = {k: [n for n, _ in _ranked(v)] for k, v in aux.items()}
        aux_prof = {k: np.array([c for _, c in _ranked(v)][:50], float) for k, v in aux.items()}
        e = Encoder(key(s))
        base = e.field_bf(At, "surname", fbf["L"], fbf["k"])
        variants = [("field_bf", 0.0, base), ("field_bf_xor", 0.0, xor_fold(base)),
                    ("clk_record", 0.0, e.clk(At, QID, **clk_h))]
        variants += [("field_bf_blip", p, blip(base, p, s)) for p in ps if p > 0]
        for enc, p, bits in variants:
            grouped = {tau: _groups(bits, tau) for tau in taus}
            for auxname, names in aux_rank.items():
                prof = aux_prof[auxname] / aux_prof[auxname].sum()
                res = {}
                for tau, groups in grouped.items():
                    sizes = np.array([len(g) for g in groups[:50]], float)
                    m = min(len(prof), len(sizes))
                    dist = float(np.abs(sizes[:m] / sizes[:m].sum() - prof[:m] / prof[:m].sum()).sum())
                    hits = {}
                    for N in top:
                        h = 0
                        for i, g in enumerate(groups[:N]):
                            # credit only if the assigned name is the value of more than half
                            # of the group's records (a merged, mixed group earns nothing)
                            # singletons carry no frequency signal and earn nothing either
                            if i < len(names) and len(g) >= 2:
                                h += (truth[g] == names[i]).sum() * 2 > len(g)
                        hits[N] = h / N
                    res[tau] = (dist, hits)
                pick = min(res, key=lambda t: res[t][0])
                for N in top:
                    b = dict(exp="E5", encoding=enc, p=p, seed=s, aux=auxname, top_n=N)
                    for tau, (dist, hits) in res.items():
                        rows.append(dict(b, grouping="exact" if tau is None else f"dice>={tau}",
                                         recovered=hits[N], profile_dist=dist))
                    rows.append(dict(b, grouping="best_in_hindsight", recovered=max(h[N] for _, h in res.values())))
                    rows.append(dict(b, grouping="label_free", recovered=res[pick][1][N],
                                     chosen="exact" if pick is None else f"dice>={pick}"))
    df = pd.DataFrame(rows)
    print(df[df.grouping.isin(["label_free", "best_in_hindsight"]) & (df.top_n == 10)]
          .pivot_table(index=["encoding", "p"], columns=["aux", "grouping"], values="recovered").round(2).to_string())
    return df


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]
    attack_seeds = [0] if args.quick else [0, 1, 2, 3, 4]
    Ls = [256, 512, 1024, 2048] if args.quick else [256, 512, 1024, 2048, 4096]
    ks = [2, 5, 10, 20, 30] if args.quick else [1, 2, 3, 5, 7, 10, 15, 20, 30, 40]
    fks = [2, 5, 10, 20, 30] if args.quick else [1, 2, 3, 5, 10, 15, 20, 25, 30, 40]
    ps = [0.0, 0.02, 0.05, 0.1] if args.quick else [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
    max_err = 3 if args.quick else 4
    run_set = set(args.only or ["E1", "E2m", "E2b", "E3", "E4", "E5"])

    with open(os.path.join(OUT, "environment.txt"), "w") as f:
        f.write(f"python {sys.version}\nplatform {platform.platform()}\n"
                f"machine {platform.machine()} {platform.processor()}\nnumpy {np.__version__}\n"
                f"seeds {seeds}; attack seeds {attack_seeds}\n")
    A, B = febrl4()
    t0 = time.perf_counter()
    if "E1" in run_set:
        print("E1: main comparison, calibration, 50% overlap")
        e1(A, B, seeds).to_csv(f"{OUT}/e1_main.csv", index=False)
    if "E2" in run_set:
        print("E2: parameter sweeps")
        d, f = e2(A, B, seeds, Ls, ks, fks)
        d.to_csv(f"{OUT}/e2_clk_sweep.csv", index=False); f.to_csv(f"{OUT}/e2_field_sweep.csv", index=False)
    if "E2m" in run_set:
        print("E2m: collision floor")
        e2m(A, B, seeds).to_csv(f"{OUT}/e2_margin.csv", index=False)
    if "E2b" in run_set:
        print("E2b: Febrl-3 deduplication sweep")
        e2b(seeds, [512, 1024, 2048], [1, 2, 5, 10, 20, 30]).to_csv(f"{OUT}/e2b_febrl3.csv", index=False)
    if "E3" in run_set:
        print("E3: controlled errors")
        d1 = pd.read_csv(f"{OUT}/e1_main.csv")
        th = d1[(d1.fieldset == "qid") & (d1.overlap == 1.0)].groupby("config").threshold.mean().to_dict()
        e3(A, seeds, max_err, th).to_csv(f"{OUT}/e3_errors.csv", index=False)
    if "E4" in run_set:
        print("E4: hardening")
        e4(A, B, seeds, ps).to_csv(f"{OUT}/e4_hardening.csv", index=False)
    if "E5" in run_set:
        print("E5: frequency attack")
        frequency_attack(A, B, attack_seeds, ps).to_csv(f"{OUT}/e5_attack.csv", index=False)
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
