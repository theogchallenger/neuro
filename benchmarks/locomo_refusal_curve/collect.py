"""Collect per-question scores + returned texts for Neuro, BM25, dense on corpus B."""
import json, re, sqlite3, sys, time
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP
from pathlib import Path
import tempfile

DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
d=json.load(open(DATA))
K=5

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

def neuro(sample, lines, qa):
    m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/"m.json")
    for l in lines: m.remember(l)
    out=[]
    for q in qa:
        r=m.recall(q['question'], top_k=K)
        hits=r.get('hits',[])
        out.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                    "adv":q.get('adversarial_answer'),
                    "score": (hits[0]['score_mv'] if hits else None),
                    "texts":[h['text'] for h in hits]})
    return out

def bm25(sample, lines, qa):
    con=sqlite3.connect(':memory:')
    con.execute("CREATE VIRTUAL TABLE m USING fts5(text)")
    con.executemany("INSERT INTO m(text) VALUES (?)",[(l,) for l in lines]); con.commit()
    W=re.compile(r"[A-Za-z0-9]+")
    out=[]
    for q in qa:
        toks=W.findall(q['question'].lower())
        texts=[]; best=None
        if toks:
            expr=" OR ".join(t for t in toks if len(t)>1) or toks[0]
            try:
                rows=con.execute("SELECT text, bm25(m) AS s FROM m WHERE m MATCH ? ORDER BY s LIMIT ?",(expr,K)).fetchall()
            except Exception:
                rows=[]
            texts=[r[0] for r in rows]
            if rows: best=rows[0][1]   # more negative = better
        out.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                    "adv":q.get('adversarial_answer'),"score":best,"texts":texts})
    return out

if __name__=='__main__':
    which=sys.argv[1]
    fn={'neuro':neuro,'bm25':bm25}[which]
    allout={}
    t0=time.time()
    for s in d:
        lines=lines_for(s); qa=H.load_locomo(s['sample_id'])
        allout[s['sample_id']]=fn(s['sample_id'],lines,qa)
        print(which, s['sample_id'], len(lines), round(time.time()-t0,1), flush=True)
    json.dump(allout, open(HERE/f'{which}.json','w'))

import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
