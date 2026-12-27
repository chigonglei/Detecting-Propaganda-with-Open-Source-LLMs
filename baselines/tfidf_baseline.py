"""TF-IDF + logistic regression baseline for binary propaganda detection.
Train on each corpus's official train split, evaluate on the same dev items as the LLM runs.
No tuning on dev: fixed hyperparameters. PTC: lines with >=5 words, as in the LLM evaluation."""
import os, json, sys, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
D=sys.argv[1]
def load(c,s):
    R=[json.loads(l) for l in open(f"{D}/{c}_{s}.jsonl")]
    if c=="C1": R=[r for r in R if len(r["text"].split())>=5]
    return [r["text"] for r in R], np.array([1 if r["fine"] else 0 for r in R])
rng=np.random.default_rng(0)
def boot(y,p,B=1000):
    idx=rng.integers(0,len(y),(B,len(y)))
    return np.percentile([f1_score(y[i],p[i],zero_division=0) for i in idx],[2.5,97.5])
name={"C1":"PTC","C2":"Memes","C3":"Code-mixed","C4":"ArPro"}
out=[]
for c in ["C1","C2","C3","C4"]:
    Xtr,ytr=load(c,"train"); Xte,yte=load(c,"dev")
    feats=make_union(TfidfVectorizer(analyzer="word",ngram_range=(1,2),min_df=2,sublinear_tf=True),
                     TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),min_df=2,sublinear_tf=True))
    m=make_pipeline(feats,LogisticRegression(C=1.0,class_weight="balanced",max_iter=2000))
    m.fit(Xtr,ytr); p=m.predict(Xte)
    P,R,F,_=precision_recall_fscore_support(yte,p,average="binary",zero_division=0)
    mF=f1_score(yte,p,average="macro",zero_division=0); lo,hi=boot(yte,p)
    tp=int(((p==1)&(yte==1)).sum()); fp=int(((p==1)&(yte==0)).sum()); fn=int(((p==0)&(yte==1)).sum()); tn=int(((p==0)&(yte==0)).sum())
    r=dict(corpus=name[c],n_train=len(ytr),n_eval=len(yte),acc=round(accuracy_score(yte,p),4),P=round(P,4),R=round(R,4),F1=round(F,4),F1_lo=round(lo,3),F1_hi=round(hi,3),macroF1=round(mF,4),TP=tp,FP=fp,FN=fn,TN=tn)
    print(r); out.append(r)
OUT=sys.argv[2] if len(sys.argv)>2 else "out"; os.makedirs(OUT,exist_ok=True)
json.dump(out,open(os.path.join(OUT,"tfidf_results.json"),"w"),indent=1)
