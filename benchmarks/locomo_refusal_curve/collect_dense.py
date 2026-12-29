import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"

import json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
import harness as H
from sentence_transformers import SentenceTransformer

DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
K=5
d=json.load(open(DATA))
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
OUT=HERE/'dense.json'
store=json.load(open(OUT)) if OUT.exists() else {}

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

ids=sys.argv[1:]
for s in d:
    if s['sample_id'] not in ids: continue
    t0=time.time()
    lines=lines_for(s); qa=H.load_locomo(s['sample_id'])
    F=model.encode(lines, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    Q=model.encode([q['question'] for q in qa], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    sims=Q@F.T
    rows=[]
    for i,q in enumerate(qa):
        idx=np.argsort(-sims[i])[:K]
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                     "adv":q.get('adversarial_answer'),
                     "score":float(sims[i][idx[0]]),
                     "texts":[lines[j] for j in idx]})
    store[s['sample_id']]=rows
    print('dense', s['sample_id'], len(lines), round(time.time()-t0,1), flush=True)
    json.dump(store, open(OUT,'w'))
