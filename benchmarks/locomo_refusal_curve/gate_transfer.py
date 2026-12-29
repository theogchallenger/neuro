"""MiniLM top-5 candidates + Neuro's recall gate on top. Same questions, corpus B."""
import json, sys, time, tempfile
from pathlib import Path
sys.path.insert(0,'/tmp/neuro_main/benchmarks/locomo_fact_recall')
sys.path.insert(0,'/tmp/neuro_main')
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP

K=5
dense=json.load(open('/workspace/neuro-bench/curve/dense.json'))
ids=sys.argv[1:]
out_path=Path('/workspace/neuro-bench/curve/gate.json')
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
