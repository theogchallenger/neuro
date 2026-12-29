"""MiniLM top-5 candidates + Neuro's recall gate on top. Same questions, corpus B."""
import json, sys, time, tempfile
from pathlib import Path
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP

K=5
dense=json.load(open(HERE/'dense.json'))
ids=sys.argv[1:]
out_path=HERE/'gate.json'
store=json.load(open(out_path)) if out_path.exists() else {}
t0=time.time()
for sid in ids:
    rows=[]
    for it in dense[sid]:
        m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/"m.json")
        for t in it['texts']:
            m.remember(t)
        r=m.recall(it['q'], top_k=K)
        hits=r.get('hits',[])
        rows.append({"q":it['q'],"category":it['category'],"answer":it.get('answer'),
                     "adv":it.get('adv'),"cands":it['texts'],
                     "score":(hits[0]['score_mv'] if hits else None),
                     "abstained":bool(r.get('abstained')),
                     "texts":[h['text'] for h in hits]})
    store[sid]=rows
    print('gate',sid,len(rows),round(time.time()-t0,1),flush=True)
    json.dump(store,open(out_path,'w'))

import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
