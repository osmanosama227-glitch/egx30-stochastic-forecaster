"""Regenerate README figures from results/ CSVs (dev-only; needs matplotlib).
Usage: python scripts/make_figures.py  (from repo root)"""
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

MODELS = ["GBM","GARCH","Jump-Diffusion","ARIMA","Heston","Regime-Switching"]
LABELS = ["GBM","GJR-GARCH\n(skew-t)","Jump-\nDiffusion","ARIMA","Heston","Regime-\nSwitching"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})

frames=[]
for f in sorted(glob.glob("results/folds_*.csv")):
    d=pd.read_csv(f); d["ticker"]=f.split("folds_")[1][:-4]; frames.append(d)
df=pd.concat(frames)

# Fig 1 pooled coverage
cov=[]; lab=[]
for m in MODELS:
    s=df[df.model==m]; k=int(s.coverage90.sum()); cov.append(100*k/len(s)); lab.append(f"{k}/{len(s)}")
fig,ax=plt.subplots(figsize=(8,4.2))
bars=ax.bar(LABELS,cov,color="#2563eb",width=.62)
ax.axhline(90,color="#dc2626",ls="--",lw=1.4,label="Nominal 90%")
for b,v,l in zip(bars,cov,lab): ax.text(b.get_x()+b.get_width()/2,v+0.7,f"{v:.0f}%\n{l}",ha="center",fontsize=9)
ax.set_ylim(0,105); ax.set_ylabel("Empirical coverage of 90% interval (%)")
ax.set_title("Pooled 90% interval coverage by model\n223 walk-forward folds, COMI/TMGH/FWRY, 10-day horizon, 2019-2026")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("assets/coverage_by_model.svg",dpi=200); plt.close(fig)

# Fig 2 coverage range by ticker-period (6 models)
sm=pd.read_csv("results/summary.csv")
sub=sm[(sm.section=="model")&(sm.period!="overall")&(sm.model.isin(MODELS))]
periods=["2020-2021","2022-2023","2024","2025-2026"]; tickers=["COMI.CA","TMGH.CA","FWRY.CA"]
fig,ax=plt.subplots(figsize=(8.4,4.4)); x=np.arange(len(periods)); w=.24
for i,t in enumerate(tickers):
    mins=[];maxs=[];ns=[]
    for p in periods:
        s=sub[(sub.ticker==t)&(sub.period==p)]
        mins.append(100*s.coverage90.min()); maxs.append(100*s.coverage90.max()); ns.append(int(s.n_folds.iloc[0]))
    mid=[(a+b)/2 for a,b in zip(mins,maxs)]; err=[[m-a for m,a in zip(mid,mins)],[b-m for b,m in zip(maxs,mid)]]
    ax.errorbar(x+(i-1)*w,mid,yerr=err,fmt="o",capsize=4,lw=1.6,label=t.replace(".CA",""))
    for xi,m,n in zip(x+(i-1)*w,maxs,ns): ax.text(xi,m+1.2,f"n={n}",ha="center",fontsize=7.5,color="#444")
ax.axhline(90,color="#dc2626",ls="--",lw=1.4,label="Nominal 90%")
ax.annotate("COMI 2022-23 weak spot:\n74-83% (devaluations)",xy=(1-w,78),xytext=(1.35,58),
            arrowprops=dict(arrowstyle="->",color="#333"),fontsize=9)
ax.set_xticks(x,periods); ax.set_ylim(50,108); ax.set_ylabel("Coverage90 across 6 models (min-max, %)")
ax.set_title("Interval coverage by regime (range across models; FWRY 2020-21 n=4, anecdotal)")
ax.legend(frameon=False,ncol=4,fontsize=9); fig.tight_layout(); fig.savefig("assets/coverage_by_period.svg",dpi=200); plt.close(fig)
print("wrote assets/coverage_by_model.svg assets/coverage_by_period.svg")
