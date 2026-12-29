"""Ablation arms on corpus B, same questions and grading as everything else.

arm=rules_off  : mcp_server's hand-written gate bypassed (no min_mv floor, no entity/semantic/branch
                 filters, no chain or hop expansion); the store's own scored candidates are returned
                 directly, so the refusal decision is the model's score alone.
arm=model_off  : the store's hippocampal receptor encoder replaced by a plain bag-of-words encoder
                 (CRC32-hashed, L2 normalised); every hand-written rule kept.
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"

import json, math, re, sys, tempfile, zlib
from pathlib import Path
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP

K=5
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
d=json.load(open(DATA))

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

class BoW:
    def __init__(self, dim=4096): self.dim=dim
    def encode_sparse(self, text):
        toks=re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        if not toks: return []
        acc={}
        for t in toks:
            i=zlib.crc32(t.encode())%self.dim
            acc[i]=acc.get(i,0.0)+1.0
        n=math.sqrt(sum(v*v for v in acc.values())) or 1.0
        return [(i,v/n) for i,v in sorted(acc.items())]

def recall_rules_off(self, query, top_k=12):
    with self._file_lock():
        self._sync_from_disk_unlocked()
        total,_=self.store.counts()
        if total==0 or not str(query).strip():
            return {"hits":[], "abstained":True, "total_neurons":total}
        raw=self.store.recall_candidates(query, top_k=top_k,
                                         candidate_limit=max(150, top_k*4), superseded_flag=0)
        kept=[{"neuron_id":int(h["ep_idx"]), "score_mv":float(h["score_mv"]),
               "text":str(h["text"]).strip()} for h in raw[:top_k]]
    return {"hits":kept, "abstained":len(kept)==0, "total_neurons":total}

arm=sys.argv[1]; ids=sys.argv[2:]
outp=HERE/f'{arm}.json'
store=json.load(open(outp)) if outp.exists() else {}
for s in d:
    if s['sample_id'] not in ids: continue
    lines=lines_for(s); qa=H.load_locomo(s['sample_id'])
    m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/"m.json")
    if arm=='model_off': m.store.receptor=BoW()
    if arm=='rules_off': m.recall=recall_rules_off.__get__(m)
    for l in lines: m.remember(l)
    rows=[]
    for q in qa:
        r=m.recall(q['question'], top_k=K)
        hits=r.get('hits',[])
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                     "adv":q.get('adversarial_answer'),
                     "score":(hits[0]['score_mv'] if hits else None),
                     "texts":[h['text'] for h in hits]})
    store[s['sample_id']]=rows
    print(arm, s['sample_id'], len(rows), flush=True)
    json.dump(store, open(outp,'w'))
