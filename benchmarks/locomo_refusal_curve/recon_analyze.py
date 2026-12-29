import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"

import json, sys, collections
import numpy as np
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
import harness as H
B=str(HERE)+'/'
recon=json.load(open(B+'recon.json')); neuro=json.load(open(B+'neuro.json'))

def auc(pos,neg):
    pos=np.asarray(pos,float); neg=np.asarray(neg,float)
    allv=np.concatenate([pos,neg]); order=allv.argsort()
    ranks=np.empty(len(allv),float); ranks[order]=np.arange(1,len(allv)+1)
    vals=collections.defaultdict(list)
    for i,v in enumerate(allv): vals[v].append(i)
    for v,idxs in vals.items():
        if len(idxs)>1: ranks[idxs]=np.mean(ranks[idxs])
    rp=ranks[:len(pos)].sum()
    return (rp-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))

rows=[]
for sid in recon:
    for r,n in zip(recon[sid], neuro[sid]):
        rows.append(dict(q=r['q'],cat=r['category'],answer=r.get('answer'),adv=r.get('adv'),
                         cos=r['cos'],recon=r['recon_err'],dense_texts=r['texts'],
                         gate_score=n['score'],gate_texts=n['texts']))
an=[r for r in rows if r['cat']!=5]; un=[r for r in rows if r['cat']==5]
print("questions",len(rows),"answerable",len(an),"unanswerable",len(un))
print("\nAUC (answerable vs unanswerable):")
print("  gate score_mv        %.3f" % auc([r['gate_score'] if r['gate_score'] is not None else -1e9 for r in an],
                                           [r['gate_score'] if r['gate_score'] is not None else -1e9 for r in un]))
print("  MiniLM cosine        %.3f" % auc([r['cos'] for r in an],[r['cos'] for r in un]))
print("  reconstruction error %.3f" % auc([-r['recon'] for r in an],[-r['recon'] for r in un]))

vals=sorted(r['recon'] for r in un); need=int(round(0.585*len(un)))
t=(vals[len(vals)-need-1]+vals[len(vals)-need])/2.0
ab=lambda r: r['recon']>t
pct=lambda n,d: 100.0*n/d if d else 0.0
pl=sum(1 for r in un if not ab(r) and (H.answer_hit(r['adv'],r['dense_texts']) or H.question_overlap(r['q'],r['dense_texts'])>=0.5))
con=sum(1 for r in an if not ab(r) and H.answer_hit(r['answer'],r['dense_texts']))
fa=sum(1 for r in an if ab(r))
print("\nreconstruction signal alone, %.1f%% refusal on unanswerable:" % pct(sum(1 for r in un if ab(r)),len(un)))
print("  plausible-wrong %.1f%%  containment %.1f%%  false abstention %.1f%%" % (pct(pl,len(un)),pct(con,len(an)),pct(fa,len(an))))

gate_ab=lambda r: r['gate_score'] is None
A=[r for r in rows if gate_ab(r) and not ab(r)]
B=[r for r in rows if (not gate_ab(r)) and ab(r)]
def brief(rs):
    a=[r for r in rs if r['cat']!=5]; u=[r for r in rs if r['cat']==5]
    return (len(a), sum(1 for r in a if H.answer_hit(r['answer'], r['dense_texts'])),
            len(u), sum(1 for r in u if H.answer_hit(r['adv'], r['dense_texts']) or H.question_overlap(r['q'], r['dense_texts'])>=0.5))
ga=brief(A); gb=brief(B)
print("\nDISAGREEMENTS at the gate's native decision:")
print("  gate refuses / recon answers: %d questions; answerable among them %d, recon got %d right (gate wrong to refuse); unanswerable among them %d, %d plausible-wrong (recon wrong to answer)" % (len(A),ga[0],ga[1],ga[2],ga[3]))
print("  gate answers / recon refuses: %d questions; answerable among them %d, gate got %d right (recon wrong to refuse); unanswerable among them %d, %d plausible-wrong (recon right to refuse)" % (len(B),gb[0],gb[1],gb[2],gb[3]))

print("\nOVERRIDE CURVE (gate refuses -> recon may answer when recon_err is below a quantile of all questions):")
allv=sorted(r['recon'] for r in rows)
for q in (0.10,0.20,0.30,0.40):
    thr=allv[int(q*len(allv))]
    cand=[r for r in rows if gate_ab(r) and r['recon']<=thr]
    a=[r for r in cand if r['cat']!=5]; u=[r for r in cand if r['cat']==5]
    good=sum(1 for r in a if H.answer_hit(r['answer'], r['dense_texts']))
    bad=sum(1 for r in u if H.answer_hit(r['adv'], r['dense_texts']) or H.question_overlap(r['q'], r['dense_texts'])>=0.5)
    print("  recon_err below p%02d (n=%3d): recovers %2d correct (+%.1f pts containment), adds %2d plausible-wrong (+%.1f pts)"
          % (q*100, len(cand), good, 100.0*good/len(an), bad, 100.0*bad/len(un)))
