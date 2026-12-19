"""Figures (PDF + PNG) and summary tables from results/*.csv.

Colour-blind-safe Okabe-Ito palette, plus distinct markers and line styles so every series
stays distinguishable in grayscale. Figures are drawn at their printed width (7.16 in).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 7, "axes.titlesize": 8.5, "lines.linewidth": 1.3})
W = 7.16
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442"]
METH = {"plaintext_rec": ("Plaintext (record)", OI[0], "o", "-"),
        "plaintext_fld": ("Plaintext (attribute)", OI[2], "s", "--"),
        "clk_half": ("CLK (record BF)", OI[5], "^", "-"),
        "field_shared_k": ("Attribute-level BF", OI[4], "D", ":")}
LSTYLE = {256: ("o", "-"), 512: ("s", "--"), 1024: ("^", "-."), 2048: ("D", ":"), 4096: ("v", "-")}


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(f"{F}/{name}.pdf"); fig.savefig(f"{F}/{name}.png", dpi=220)
    plt.close(fig)


def fig_fill():
    d = pd.read_csv(f"{R}/e2_clk_sweep.csv")
    d = d[d.exp == "E2"].groupby(["L", "k"])[["f1", "fill"]].mean().reset_index()
    b = pd.read_csv(f"{R}/e2b_febrl3.csv")
    plain3 = b[b.method == "plain_record"].f1.iloc[0]
    b = b[b.method == "clk"].groupby(["L", "k"])[["f1", "fill"]].mean().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.35))
    for i, (L, g) in enumerate(d.groupby("L")):
        g = g.sort_values("k"); mk, ls = LSTYLE[L]
        ax[0].plot(g.k, g.f1, marker=mk, ms=3.5, ls=ls, color=OI[i + 1 if i < 4 else 6], label=f"L={L}")
        ax[1].scatter(g.fill, g.f1, s=16, marker=mk, color=OI[i + 1 if i < 4 else 6], label=f"L={L}")
    for i, (L, g) in enumerate(b.groupby("L")):
        mk, _ = LSTYLE[L]
        ax[2].scatter(g.fill, g.f1, s=16, marker=mk, color=OI[[2, 3, 4][i]], label=f"L={int(L)}")
    ax[2].axhline(plain3, c="k", ls="--", lw=0.8, label="plaintext")
    ax[0].set_xscale("log"); ax[0].set_xlabel("hash functions per q-gram, $k$"); ax[0].set_ylabel("best F1")
    for a in ax:
        a.set_ylim(0.5, 1.01)
    for a in ax[1:]:
        a.set_xlabel("mean fill rate"); a.axvline(0.5, ls=":", c="gray", lw=0.8); a.set_xlim(0, 1)
    ax[0].legend(ncol=2, loc="lower left"); ax[2].legend(loc="lower left")
    ax[0].set_title("(a) Febrl-4: F1 vs. $k$"); ax[1].set_title("(b) Febrl-4: F1 vs. fill rate")
    ax[2].set_title("(c) Febrl-3 (dedup): F1 vs. fill rate")
    save(fig, "fig1_fill_rate")


def fig_errors():
    d = pd.read_csv(f"{R}/e3_errors.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for j, mix in enumerate(["uniform", "realistic"]):
        m = d[d.mix == mix] if mix == "uniform" else pd.concat([d[(d.mix == "uniform") & (d.errors == 0)], d[d.mix == mix]])
        m = m.groupby(["config", "errors"]).ap.agg(["mean", "std"]).reset_index()
        for cfg, (lab, c, mk, ls) in METH.items():
            g = m[m.config == cfg]
            ax[j].errorbar(g.errors, g["mean"], yerr=g["std"], marker=mk, ms=3.5, ls=ls, color=c, capsize=2, label=lab)
        ax[j].set_xlabel("errors per record"); ax[j].set_ylim(0.0, 1.03)
    ax[0].set_ylabel("average precision"); ax[0].legend(loc="lower left")
    ax[0].set_title("(a) uniform error mix"); ax[1].set_title("(b) skewed mix (60% typos)")
    t = d[d.mix.isin(["typo", "missing", "swap_names", "date"])].groupby(["mix", "config"]).ap.mean().unstack()
    t = t[list(METH)]
    x = np.arange(len(t)); w = 0.2
    hatch = ["", "///", "", "..."]
    for i, cfg in enumerate(t.columns):
        lab, c, _, _ = METH[cfg]
        ax[2].bar(x + (i - 1.5) * w, t[cfg], w, color=c, hatch=hatch[i], edgecolor="white", lw=0.3, label=lab)
    short = {"date": "date", "missing": "missing", "swap_names": "swap", "typo": "typo"}
    ax[2].set_xticks(x); ax[2].set_xticklabels([short[s] for s in t.index], fontsize=7.5)
    ax[2].set_ylim(max(0, t.values.min() - 0.05), 1.0); ax[2].set_title("(c) one error of a single type")
    save(fig, "fig2_errors")


def fig_tradeoff():
    d4 = pd.read_csv(f"{R}/e4_hardening.csv"); d5 = pd.read_csv(f"{R}/e5_attack.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
    b = d4[d4.harden.fillna("") == "blip"].groupby(["method", "p"]).ap.agg(["mean", "std"]).reset_index()
    for meth, lab, c, mk, ls in [("clk", "CLK + BLIP", OI[5], "^", "-"), ("field_bf", "Attribute-level BF + BLIP", OI[4], "D", ":")]:
        g = b[b.method == meth]
        ax[0].errorbar(g.p, g["mean"], yerr=g["std"], marker=mk, ms=3.5, ls=ls, color=c, capsize=2, label=lab)
    xo = d4[d4.config == "clk_2L_xor_to_L"].ap.mean()
    ax[0].axhline(xo, ls="--", c=OI[1], lw=1, label="CLK, 2048 bits XOR-folded to 1024")
    ax[0].set_xlabel("BLIP flip probability $p$"); ax[0].set_ylabel("average precision")
    ax[0].legend(loc="lower left"); ax[0].set_title("(a) linkage accuracy (QID set)")
    a = d5[(d5.top_n == 10) & d5.encoding.isin(["field_bf", "field_bf_blip"])]
    styles = {"oracle": (OI[0], "o", "-", "same people (oracle list)"),
              "independent": (OI[3], "s", "--", "independent 2,500 people"),
              "indep_500": (OI[1], "^", "-.", "independent 500 records"),
              "perturbed_0.25": (OI[6], "D", ":", "independent, noisy counts")}
    for auxname, (c, mk, ls, lab) in styles.items():
        g = a[(a.aux == auxname) & (a.grouping == "label_free")].groupby("p").recovered.agg(["mean", "std"])
        ax[1].errorbar(g.index, g["mean"], yerr=g["std"], color=c, marker=mk, ls=ls, ms=3.5, capsize=2, label=lab)
    ub = a[(a.aux == "oracle") & (a.grouping == "best_in_hindsight")].groupby("p").recovered.mean()
    ax[1].plot(ub.index, ub.values, c="gray", lw=0.9, ls=(0, (1, 1)), label="oracle list, best rule in hindsight")
    ax[1].set_xlabel("BLIP flip probability $p$"); ax[1].set_ylabel("top-10 surnames recovered")
    ax[1].set_ylim(-0.03, 1.0); ax[1].set_yticks([0, 0.2, 0.4, 0.6]); ax[1].legend(loc="upper center", ncol=2, fontsize=6.2, framealpha=0.95,
                                              columnspacing=0.8, handlelength=2.2); ax[1].set_title("(b) frequency attack, label-free grouping")
    save(fig, "fig3_tradeoff")


if __name__ == "__main__":
    for f in (fig_fill, fig_errors, fig_tradeoff):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
