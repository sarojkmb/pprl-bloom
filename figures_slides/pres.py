import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R, F = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 17, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3,
    "legend.fontsize": 15, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
    "lines.linewidth": 2.4, "lines.markersize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
LST = {256: ("o", "-"), 512: ("s", "--"), 1024: ("^", "-."), 2048: ("D", ":"), 4096: ("v", "-")}
def save(fig, n):
    fig.tight_layout(pad=0.6); fig.savefig(f"{F}/{n}.png", dpi=150); plt.close(fig)

e1 = pd.read_csv(f"{R}/e1_main.csv")
plain4 = e1[(e1.fieldset=="full")&(e1.config=="plaintext_rec")&(e1.overlap==1.0)].f1.mean()

# fig 1: F1 vs k and F1 vs fill (Febrl-4)
d = pd.read_csv(f"{R}/e2_clk_sweep.csv"); d = d[d.exp=="E2"].groupby(["L","k"])[["f1","fill"]].mean().reset_index()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
for i,(L,g) in enumerate(d.groupby("L")):
    g=g.sort_values("k"); mk,ls=LST[L]; c=OI[i+1 if i<4 else 6]
    ax[0].plot(g.k,g.f1,marker=mk,ls=ls,color=c,label=f"L = {L}")
    ax[1].scatter(g.fill,g.f1,s=70,marker=mk,color=c)
for a in ax:
    a.axhline(plain4,c="k",ls="--",lw=1.4); a.set_ylim(0.5,1.02); a.set_ylabel("best F1")
ax[1].text(0.03,0.6,f"dashed line: plaintext F1 {plain4:.3f}",fontsize=15)
ax[0].set_xscale("log"); ax[0].set_xlabel("hash functions per q-gram, k (log scale)")
ax[1].set_xlabel("mean fill rate"); ax[1].axvline(0.5,ls=":",c="gray",lw=1.4); ax[1].set_xlim(0,1)
ax[1].text(0.51,0.53,"half fill",color="gray",fontsize=15)
ax[0].legend(ncol=2,loc="lower left",frameon=False)
ax[0].set_title("(a) against k: five lengths look unrelated"); ax[1].set_title("(b) against fill rate: one curve")
save(fig,"p_fill")

# fig 2: uniform errors + single error types
d = pd.read_csv(f"{R}/e3_errors.csv")
METH = {"plaintext_rec":("Plaintext (record)",OI[0],"o","-"),"clk_half":("CLK (record BF)",OI[5],"^","-"),
        "plaintext_fld":("Plaintext (attribute)",OI[2],"s","--"),"field_shared_k":("Attribute-level BF",OI[4],"D",":")}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7), gridspec_kw=dict(width_ratios=[1,1.1]))
m = d[d.mix=="uniform"].groupby(["config","errors"]).ap.agg(["mean","std"]).reset_index()
for cfg,(lab,c,mk,ls) in METH.items():
    g=m[m.config==cfg]; ax[0].errorbar(g.errors,g["mean"],yerr=g["std"],marker=mk,ls=ls,color=c,capsize=3,label=lab)
ax[0].set_xlabel("errors per record"); ax[0].set_ylabel("average precision"); ax[0].set_ylim(0,1.03); ax[0].set_xticks(range(5))
ax[0].set_title("(a) uniform error mix")
t = d[d.mix.isin(["typo","missing","swap_names","date"])].groupby(["mix","config"]).ap.mean().unstack()[list(METH)]
x=np.arange(len(t)); w=0.2; hatch=["","","///","..."]
for i,cfg in enumerate(t.columns):
    lab,c,_,_=METH[cfg]; ax[1].bar(x+(i-1.5)*w,t[cfg],w,color=c,hatch=hatch[i],edgecolor="white",lw=0.3,label=lab)
ax[1].set_xticks(x); ax[1].set_xticklabels([{"date":"date","missing":"missing","swap_names":"name swap","typo":"typo"}[s] for s in t.index])
ax[1].set_ylim(max(0,t.values.min()-0.05),1.0); ax[1].set_ylabel("average precision"); ax[1].set_title("(b) one error of a single type")
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(pad=0.6,rect=(0,0,1,0.88)); fig.savefig(f"{F}/p_errors.png",dpi=150); plt.close(fig)

# fig 3: F1 under BLIP + attack recovery
d4=pd.read_csv(f"{R}/e4_hardening.csv"); d5=pd.read_csv(f"{R}/e5_attack.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
b=d4[d4.harden.fillna("")=="blip"].groupby(["method","p"]).f1.agg(["mean","std"]).reset_index()
for meth,lab,c,mk,ls in [("clk","CLK + BLIP",OI[5],"^","-"),("field_bf","Attribute-level BF + BLIP",OI[4],"D",":")]:
    g=b[b.method==meth]; ax[0].errorbar(g.p,g["mean"],yerr=g["std"],marker=mk,ls=ls,color=c,capsize=3,label=lab)
ax[0].set_xlabel("BLIP flip probability p"); ax[0].set_ylabel("best F1"); ax[0].legend(loc="lower left",frameon=False)
ax[0].set_title("(a) linkage accuracy (QID set)")
a=d5[(d5.top_n==10)&d5.encoding.isin(["field_bf","field_bf_blip"])]
st={"oracle":(OI[0],"o","-","same people (oracle list)"),"independent":(OI[3],"s","--","independent 2,500 people"),
    "indep_500":(OI[1],"^","-.","independent 500 records"),"perturbed_0.25":(OI[6],"D",":","independent, noisy counts")}
for aux,(c,mk,ls,lab) in st.items():
    g=a[(a.aux==aux)&(a.grouping=="label_free")].groupby("p").recovered.agg(["mean","std"])
    ax[1].errorbar(g.index,g["mean"],yerr=g["std"],color=c,marker=mk,ls=ls,capsize=3,label=lab)
ax[1].set_xlabel("BLIP flip probability p"); ax[1].set_ylabel("share of top-10 recovered"); ax[1].set_ylim(-0.03,1.08); ax[1].set_yticks([0,0.2,0.4,0.6])
ax[1].set_title("(b) surname recovery by attacker's list"); ax[1].legend(loc="upper right",fontsize=13,frameon=True,framealpha=0.95)
save(fig,"p_attack")
print("plain4",plain4)
print(d4[d4.config=="clk_2L_xor_to_L"].f1.mean() if "config" in d4 else "")
