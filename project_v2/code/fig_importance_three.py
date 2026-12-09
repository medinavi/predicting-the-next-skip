import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
res=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
COLOR={"bagging":"#1baf7a","random_forest":"#b07d00","boosting":"#d55181"}
LABEL={"bagging":"Bagging","random_forest":"Random forest","boosting":"Gradient boosting"}
FL={"start_reason":"How the track started","device":"Device","prior_plays_artist":"Earlier plays of the artist",
    "session_position":"Position in session","hour":"Hour of day","shuffle":"Shuffle","prior_plays_track":"Earlier plays of the track",
    "weekday":"Weekday","offline":"Offline","first_play_track":"First play of the track","gap_min":"Gap since previous play",
    "skip_rate_artist":"Earlier skips of the artist","skip_rate_track":"Earlier skips of the track"}
INK,MUTED,GRID="#0b0b0b","#52514e","#e6e5e1"
plt.rcParams.update({"font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":MUTED,
    "xtick.color":MUTED,"ytick.color":INK,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,"font.family":"serif","pdf.fonttype":42})
gini={m:pd.read_csv(res/f"importance_gini_{m}.csv",index_col=0).iloc[:,0]*100 for m in ("bagging","random_forest")}
perm={m:pd.read_csv(res/f"importance_permutation_{m}.csv",index_col=0)["mean"] for m in ("bagging","random_forest","boosting")}
feats=[f for f in FL]  # 13 single features
order=sorted(feats,key=lambda f: np.mean([perm[m][f] for m in perm]))
y=np.arange(len(order))
fig,axes=plt.subplots(1,2,figsize=(7.4,4.6),sharey=True,gridspec_kw={"wspace":0.08})
def panel(ax,data,models,fmt,xmax,title,xlabel):
    h=0.8/len(models)
    for k,m in enumerate(models):
        off=(k-(len(models)-1)/2)*h
        vals=np.array([data[m][f] for f in order])
        ax.barh(y-off,vals,height=h*0.9,color=COLOR[m],label=LABEL[m])
        for yi,v in zip(y-off,vals):
            ax.text(max(v,0)+xmax*0.01,yi,fmt(v),va="center",fontsize=6.3,color=MUTED)
    ax.set_xlim(min(0,min(min(data[m]) for m in models)*1.3),xmax)
    ax.set_title(title,color=INK,fontsize=9); ax.set_xlabel(xlabel); ax.grid(axis="y",visible=False)
gmax=max(max(gini[m][f] for f in order) for m in gini); pmax=max(max(perm[m][f] for f in order) for m in perm)
panel(axes[0],gini,["bagging","random_forest"],lambda v:f"{v:.1f}%",max(108,gmax*1.18),"Mean decrease in Gini (training data)","Share of total impurity decrease (%)")
panel(axes[1],perm,["bagging","random_forest","boosting"],lambda v:f"{(0.0 if abs(v)<0.0005 else v):.3f}",max(0.245,pmax*1.18),"Permutation importance (test period)","Drop in test AUC when the feature is shuffled")
axes[0].set_yticks(y); axes[0].set_yticklabels([FL[f] for f in order])
h,l=axes[1].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.6,1.04))
fig.subplots_adjust(top=0.88)
for ext in ("pdf","png"): fig.savefig(out/f"fig_importance_ensembles.{ext}",dpi=200,bbox_inches="tight")
print("ok")
