"""Single source of truth for every number in curve/.

Writes results.csv with an `arm` column:
  curve                   - the four systems compared at matched refusal
  ablation_full           - full system, corpus B
  ablation_rules_off      - hand-written gate bypassed, the store's own score decides
  ablation_model_off      - receptor encoder replaced with bag-of-words, all rules kept
  ablation_retriever_swap - full gate over MiniLM's top-5 candidates

`matching`: native (no added threshold), exact (abstention on unanswerable equals `target`),
grid (5-point sweep, curves only).
"""
import csv, json, sys
import numpy as np
sys.path.insert(0,'/tmp/neuro_main/benchmarks/locomo_fact_recall')
import harness as H

BASE='/workspace/neuro-bench/curve/'
ARMS=[('curve','neuro','neuro.json'),('curve','gate','gate.json'),
      ('curve','dense','dense.json'),('curve','bm25','bm25.json'),
      ('ablation_full','neuro','neuro.json'),
      ('ablation_rules_off','rules_off','rules_off.json'),
      ('ablation_model_off','model_off','model_off.json'),
      ('ablation_retriever_swap','gate','gate.json')]
NEG={'bm25':True}

def load(f):
    d=json.load(open(BASE+f))
    return [it for items in d.values() for it in items]

def abstained(rows,t,neg):
    out=[]
    for r in rows:
        s=r['score']
        out.append(True if s is None else (s>t if neg else s<t))
    return out

def evaluate(rows,t,neg):
    ab=abstained(rows,t,neg)
    un=[i for i,r in enumerate(rows) if r['category']==5]
    an=[i for i,r in enumerate(rows) if r['category']!=5]
    pct=lambda n,d: 100.0*n/d if d else 0.0
    pl=ad=0
    for i in un:
        if ab[i]: continue
        if H.answer_hit(rows[i].get('adv'), rows[i]['texts']): ad+=1; pl+=1
        elif H.question_overlap(rows[i]['q'], rows[i]['texts'])>=0.5: pl+=1
    con=sum(1 for i in an if (not ab[i]) and H.answer_hit(rows[i].get('answer'), rows[i]['texts']))
    top1=sum(1 for i in an if (not ab[i]) and H.answer_hit(rows[i].get('answer'), rows[i]['texts'][:1]))
    lines=sum(len(rows[i]['texts']) for i in an)/len(an) if an else 0.0
    chars=sum(sum(len(t) for t in rows[i]['texts']) for i in an)/len(an) if an else 0.0
    a=pct(sum(ab[i] for i in un),len(un)); c=pct(con,len(an)); p=pct(pl,len(un))
    return dict(abstain=a, plausible=p, adv=pct(ad,len(un)), containment=c,
                false_abstain=pct(sum(ab[i] for i in an),len(an)),
                containment_at_1=pct(top1,len(an)), lines_mean=round(lines,2), chars_mean=round(chars,1),
                tokens=round(sum(H.ntokens("\n".join(r['texts'])) for r in rows)/len(rows),1))

def exact_threshold(rows,target,neg):
    un=[r['score'] for r in rows if r['category']==5]
    none=sum(1 for s in un if s is None)
    vals=sorted(s for s in un if s is not None)
    need=int(round(target/100.0*len(un)))-none
    if need<=0: return None
    if need>=len(vals): return (float('inf') if neg else float('-inf'))
    if neg: return (vals[len(vals)-need-1]+vals[len(vals)-need])/2.0
    return (vals[need-1]+vals[need])/2.0

rows_out=[]
seen=set()
for arm,sysname,fname in ARMS:
    if (arm,sysname) in seen: continue
    seen.add((arm,sysname))
    rows=load(fname); neg=NEG.get(sysname,False)
    m=evaluate(rows, 1e9 if neg else -1e9, neg)
    rows_out.append(dict(arm=arm, system=sysname, matching='native', target='',
                         **{k:round(v,1) for k,v in m.items()}))
    for target in (30.0,50.0,58.5,70.0,80.0):
        t=exact_threshold(rows,target,neg)
        if t is None and abs(target-m['abstain'])<0.3:
            rows_out.append(dict(arm=arm, system=sysname, matching='exact', target=target,
                                 **{k:round(v,1) for k,v in m.items()}))
            continue
        if t is None:
            rows_out.append(dict(arm=arm, system=sysname, matching='exact', target=target))
            continue
        mm=evaluate(rows,t,neg)
        rows_out.append(dict(arm=arm, system=sysname, matching='exact', target=target,
                             **{k:round(v,1) for k,v in mm.items()}))
    if arm=='curve':
        for target in range(20,100,5):
            a=np.array([r['score'] for r in rows if r['category']==5 and r['score'] is not None],dtype=float)
            t=float(np.quantile(a,1-target/100.0) if neg else np.quantile(a,target/100.0))
            mm=evaluate(rows,t,neg)
            rows_out.append(dict(arm=arm, system=sysname, matching='grid', target=target,
                                 **{k:round(v,1) for k,v in mm.items()}))

cols=['arm','system','matching','target','abstain','plausible','adv','containment',
      'containment_at_1','false_abstain','lines_mean','chars_mean','tokens']
with open(BASE+'results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
    for r in rows_out: w.writerow({k:r.get(k,'') for k in cols})
print("wrote results.csv", len(rows_out), "rows\n")
for r in rows_out:
    if r['matching'] in ('native','exact'):
        print(f"{r['arm']:>24} {r['system']:>5} {r['matching']:>6} t={str(r['target']):>5} "
              f"abst={r.get('abstain','')} plaus={r.get('plausible','')} cont={r.get('containment','')} "
              f"fabs={r.get('false_abstain','')} tok={r.get('tokens','')}")
