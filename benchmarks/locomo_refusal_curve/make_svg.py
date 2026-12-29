import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
"""Figure 1, drawn from results.csv only. No plotting library."""
import csv
from collections import defaultdict
W,H=900,520; L,R,T,B=70,270,40,60
X=lambda a: L+(W-L-R)*a/100.0
Y=lambda p: T+(H-T-B)*(1-p/100.0)
COL={'neuro':'#1a1a1a','gate':'#0b6e4f','dense':'#b45309','bm25':'#9d174d'}
LAB={'neuro':'Neuro (native, own retriever)','gate':'MiniLM candidates + Neuro gate',
     'dense':'MiniLM + score threshold','bm25':'BM25 + score threshold'}
rows=list(csv.DictReader(open(HERE/'results.csv')))
grid=defaultdict(list); dot={}
for r in rows:
    if r['abstain']=='': continue
    a=float(r['abstain']); p=float(r['plausible'])
    if r['matching']=='grid': grid[r['system']].append((a,p))
    if r['matching']=='native': dot.setdefault(r['system'],(a,p))
    if r['matching']=='exact' and r['target']=='58.5': dot[r['system']]=(a,p)
o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
   f'<rect width="{W}" height="{H}" fill="white"/>']
for p in range(0,101,20):
    o.append(f'<line x1="{L}" y1="{Y(p):.1f}" x2="{W-R}" y2="{Y(p):.1f}" stroke="#e5e5e5"/>')
    o.append(f'<text x="{L-8}" y="{Y(p)+4:.1f}" font-size="11" text-anchor="end" fill="#555">{p}%</text>')
for a in range(0,101,20):
    o.append(f'<line x1="{X(a):.1f}" y1="{T}" x2="{X(a):.1f}" y2="{H-B}" stroke="#e5e5e5"/>')
    o.append(f'<text x="{X(a):.1f}" y="{H-B+18}" font-size="11" text-anchor="middle" fill="#555">{a}%</text>')
o.append(f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>')
o.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>')
o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-14}" font-size="13" text-anchor="middle">abstention on unanswerable questions (%)</text>')
o.append(f'<text x="18" y="{(T+H-B)/2:.0f}" font-size="13" text-anchor="middle" transform="rotate(-90 18 {(T+H-B)/2:.0f})">plausible-but-wrong on unanswerable (%)</text>')
o.append(f'<text x="{L}" y="24" font-size="14" font-weight="bold">Refusal quality at matched refusal rates: LoCoMo corpus B, 446 unanswerable / 1,540 answerable</text>')
for name in ('neuro','gate','dense','bm25'):
    pts=sorted(grid[name])
    o.append('<path d="'+" ".join(f"{'M' if i==0 else 'L'}{X(a):.1f},{Y(p):.1f}" for i,(a,p) in enumerate(pts))+f'" fill="none" stroke="{COL[name]}" stroke-width="2.2"/>')
    a,p=dot[name]
    o.append(f'<circle cx="{X(a):.1f}" cy="{Y(p):.1f}" r="4.5" fill="{COL[name]}"/>')
for i,name in enumerate(('neuro','gate','dense','bm25')):
    y=T+20+i*22
    o.append(f'<line x1="{W-R+18}" y1="{y-4}" x2="{W-R+44}" y2="{y-4}" stroke="{COL[name]}" stroke-width="2.6"/>')
    o.append(f'<text x="{W-R+50}" y="{y}" font-size="11">{LAB[name]}</text>')
o.append(f'<text x="{W-R+18}" y="{T+20+4*22+14}" font-size="10" fill="#555">dot = exact 58.5% refusal where</text>')
o.append(f'<text x="{W-R+18}" y="{T+20+4*22+28}" font-size="10" fill="#555">reachable, otherwise native floor</text>')
o.append(f'<text x="{W-R+18}" y="{T+20+4*22+42}" font-size="10" fill="#555">curves: 5-point threshold sweep</text>')
o.append('</svg>')
open(HERE/'figure1.svg','w').write("\n".join(o))
print("ok", dot)
