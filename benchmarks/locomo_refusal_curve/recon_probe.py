"""Diagnostic probe (read-only): a reconstruction-error signal next to Neuro's gate decision.

Signal definition (proxy v0, written here, NOT the research lead's implementation):
  for each question q, take the top-5 corpus lines by MiniLM cosine, stack their unit vectors as A,
  solve the least-squares reconstruction of q from span(A), and report
      recon_err = ||q - A^T c|| / ||q||
  higher = the retrieved lines cannot reconstruct the question. Similarity saturates and is
  symmetric; a residual is neither.

Nothing here decides anything in the product. It answers one question: where does this signal
disagree with the gate, and on those questions which one is right?
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"

import json, re
from pathlib import Path
import numpy as np
sys.path.insert(0,sys_path)
import harness as H
from sentence_transformers import SentenceTransformer

K=5
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
OUT=HERE/'recon.json'
d=json.load(open(DATA))
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
store=json.load(open(OUT)) if OUT.exists() else {}

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

for s in d:
    sid=s['sample_id']
    if sid in store: continue
    lines=lines_for(s); qa=H.load_locomo(sid)
    F=model.encode(lines, normalize_embeddings=True, batch_size=32)
    Q=model.encode([q['question'] for q in qa], normalize_embeddings=True, batch_size=32)
    rows=[]
    for i,q in enumerate(qa):
        sims=F@Q[i]
        idx=np.argsort(-sims)[:K]
        A=F[idx]
        c,_,_,_=np.linalg.lstsq(A.T, Q[i], rcond=None)
        err=float(np.linalg.norm(Q[i]-A.T@c)/(np.linalg.norm(Q[i]) or 1.0))
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                     "adv":q.get('adversarial_answer'),"cos":float(sims[idx[0]]),
                     "recon_err":err,"texts":[lines[j] for j in idx]})
    store[sid]=rows
    print('recon',sid,len(rows),flush=True)
    json.dump(store,open(OUT,'w'))
