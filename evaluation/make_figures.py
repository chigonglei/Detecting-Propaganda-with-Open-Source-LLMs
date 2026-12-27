import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#999999","axes.linewidth":0.6,"xtick.color":"#444444","ytick.color":"#444444","axes.labelcolor":"#191919"})
B,O,A,GR,TX="#257de0","#f47230","#00b894","#8c8c8c","#191919"
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
out = (sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "tables")) + "/"
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "results", "figures")
os.makedirs(FIG, exist_ok=True)
A_=pd.read_csv(out+"A_detection_all.csv")
NAME={"gemma-2-2b-it":"Gemma-2-2B","gemma-2-9b-it":"Gemma-2-9B","Phi-3-mini-4k-instruct":"Phi-3-mini","Phi-3.5-mini-instruct":"Phi-3.5-mini","Phi-4-mini-instruct":"Phi-4-mini","Qwen2.5-1.5B-Instruct":"Qwen2.5-1.5B","Qwen2.5-3B-Instruct":"Qwen2.5-3B","Qwen2.5-7B-Instruct":"Qwen2.5-7B","Llama-3.2-3B-Instruct":"Llama-3.2-3B","Llama-3.1-8B-Instruct":"Llama-3.1-8B"}
short=lambda s:NAME[s]
# ---- Fig 1: detection F1 with CI, one panel per corpus, baselines as lines
order=["gemma-2-2b-it","gemma-2-9b-it","Phi-3-mini-4k-instruct","Phi-3.5-mini-instruct","Phi-4-mini-instruct",
       "Qwen2.5-1.5B-Instruct","Qwen2.5-3B-Instruct","Qwen2.5-7B-Instruct","Llama-3.2-3B-Instruct","Llama-3.1-8B-Instruct"]
fig,axs=plt.subplots(1,4,figsize=(7.2,3.1),sharey=True)
for ax,c in zip(axs,["PTC","ArPro","Memes","Code-mixed"]):
    d=A_[A_.corpus==c].set_index("system")
    y=np.arange(len(order))[::-1]
    for yi,m in zip(y,order):
        r=d.loc[m]; ax.plot([r.F1_lo,r.F1_hi],[yi,yi],color=B,lw=1.2,solid_capstyle="round")
        ax.plot(r.F1,yi,"o",ms=4.2,color=B,mec="white",mew=0.6)
    for name,col,ls in [("Always propaganda",GR,(0,(3,2))),("TF-IDF + LR",O,"-"),("XLM-R base (mean of 3 seeds)",A,"-")]:
        v=d.loc[name,"F1"]; ax.axvline(v,color=col,lw=1.2,ls=ls,zorder=0)
    ax.set_title(f"{c} (n = {int(d.loc[order[0],'n'])})",fontsize=8.5,color=TX,loc="left")
    ax.set_yticks(y); ax.set_yticklabels([short(m) for m in order]); ax.grid(axis="x",color="#e6e6e6",lw=0.5)
    ax.set_xlabel("Propaganda-class F1")
    lo=min(d.F1_lo.min(),d.F1.min()); ax.set_xlim(max(0,lo-0.05),1.0 if c!="PTC" else 0.75)
from matplotlib.lines import Line2D
h=[Line2D([],[],color=B,marker="o",ms=4,lw=1.2,label="LLM zero-shot (95% CI)"),Line2D([],[],color=GR,ls=(0,(3,2)),lw=1.2,label="Always propaganda"),
   Line2D([],[],color=O,lw=1.2,label="TF-IDF + LR"),Line2D([],[],color=A,lw=1.2,label="XLM-R base")]
fig.legend(handles=h,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(0.55,1.03))
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig(FIG+"/fig1_detection.pdf"); fig.savefig(FIG+"/fig1_detection.png",dpi=300)
# ---- Fig 2: context on PTC
Bc=pd.read_csv(out+"B_context_ptc.csv").set_index("system")
fig,ax=plt.subplots(figsize=(5.2,3.2)); y=np.arange(len(order))[::-1]
for yi,m in zip(y,order):
    r=Bc.loc[m]; vals=[r.F1_sentence,r.get("F1_same",np.nan),r.get("F1_old",np.nan)]
    ok=[v for v in vals if pd.notna(v)]; ax.plot([min(ok),max(ok)],[yi,yi],color="#d9d9d9",lw=1,zorder=0)
    ax.plot(r.F1_sentence,yi+0.17,"o",color=B,ms=5,mec="white",mew=0.6)
    if pd.notna(r.get("F1_same")): ax.plot(r.F1_same,yi,"o",color=O,ms=5,mec="white",mew=0.6)
    if pd.notna(r.get("F1_old")): ax.plot(r.F1_old,yi-0.17,"D",color=A,ms=4.2,mec="white",mew=0.6)
ax.set_yticks(y); ax.set_yticklabels([short(m) for m in order]); ax.set_xlabel("Propaganda-class F1 on PTC"); ax.grid(axis="x",color="#e6e6e6",lw=0.5)
ax.set_xlim(0,0.65)
h=[Line2D([],[],color=B,marker="o",ls="",ms=5,label="Sentence only"),Line2D([],[],color=O,marker="o",ls="",ms=5,label="Article, same instructions"),
   Line2D([],[],color=A,marker="D",ls="",ms=4.2,label="Article, conservative prompt")]
fig.legend(handles=h,loc="upper center",ncol=3,frameon=False,fontsize=6.6,handletextpad=0.3,columnspacing=1.2,bbox_to_anchor=(0.55,1.0))
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(FIG+"/fig2_context.pdf"); fig.savefig(FIG+"/fig2_context.png",dpi=300)
# ---- Fig 3: category shares (Fig. 1 of the paper), drawn at its printed size
from matplotlib.patches import Patch
S=pd.read_csv(out+"D_category_shares.csv")
cats=["Attack_on_Reputation","Manipulative_Wording","Justification","Simplification","Call","Distraction"]
GOLD,PRED,INK="#F28E2B","#1B4F9C","#222222"
plt.rcParams.update({"font.size":7.5,"pdf.fonttype":42})
fig,axs=plt.subplots(1,3,figsize=(347/72,1.72),sharey=True); h=0.40
for ax,c in zip(axs,["ArPro","Memes","Code-mixed"]):
    d=S[S.corpus==c].set_index("category")
    for i,k in enumerate(cats):
        for v,y,col in ((100*d.gold_share[k],i-h/2-0.015,GOLD),(100*d.pred_share[k],i+h/2+0.015,PRED)):
            ax.barh(y,v,height=h,color=col,lw=0)
            ax.text(v+1.8,y+0.02,f"{v:.1f}",va="center",ha="left",fontsize=6.2,color=INK)
    ax.set_title(c,fontsize=8,loc="left",color=INK,pad=3); ax.set_xlim(0,108); ax.set_ylim(5.55,-0.55)
    ax.set_xticks([]); ax.tick_params(axis="y",length=0,labelsize=7.5,labelcolor=INK)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_color("#888888")
axs[0].set_yticks(range(6)); axs[0].set_yticklabels([k.replace("_"," ").capitalize() for k in cats])
fig.legend(handles=[Patch(color=GOLD,label="Gold labels (%)"),Patch(color=PRED,label="Predicted, 10 models pooled (%)")],
           loc="upper center",ncol=2,frameon=False,fontsize=7.5,handlelength=1.4,handleheight=0.8,bbox_to_anchor=(0.55,1.02))
fig.subplots_adjust(left=0.252,right=0.998,top=0.80,bottom=0.01,wspace=0.07)
fig.savefig(FIG+"/fig3_categories.pdf"); fig.savefig(FIG+"/fig3_categories.png",dpi=600)
print("ok")
