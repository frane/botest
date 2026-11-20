# Builds fixtures/mirror_passages/en.jsonl from held-out pairs. Run from training/'s parent:
#   python3 eval/chunk/build_mirror.py fixtures/mirror_passages/en.jsonl
import json,re,random,collections,sys
SENT=re.compile(r"(?<=[.!?])\s+")
def sents(t): return [s for s in SENT.split(t.strip()) if s.strip()]
W=re.compile(r"[a-z]{4,}")
rs=[json.loads(l) for l in open('training/runs/v1/heldout/test.jsonl')]
rs=[r for r in rs if r.get('lang','en')=='en']
hum={r['group']:r for r in rs if r['label']=='human'}
ai=collections.defaultdict(list)
for r in rs:
    if r['label']=='ai': ai[r['group']].append(r)
rng=random.Random(31); out=[]; ov=[]
for g in sorted(ai):
    if g not in hum: continue
    hs=sents(hum[g]['text']); gs=sents(rng.choice(ai[g])['text'])
    if len(hs)<5 or len(gs)<3: continue
    take=rng.randint(2,min(4,len(gs)))
    o=rng.randrange(0,len(gs)-take+1); ins=gs[o:o+take]
    at=rng.randrange(1,len(hs))           # never at position 0
    merged=hs[:at]+ins+hs[at:]
    pos=len(' '.join(hs[:at]))+1; a=pos; b=pos+len(' '.join(ins))
    text=' '.join(merged); assert text[a:b]==' '.join(ins)
    hw=set(W.findall(' '.join(hs).lower())); iw=set(W.findall(' '.join(ins).lower()))
    ov.append(len(hw&iw)/max(1,len(iw)))
    out.append(dict(id=f'mir-{g}',group=g,lang='en',label='mixed',domain=hum[g].get('domain'),text=text,ai_spans=[[a,b]]))
open(sys.argv[1],'w').write(''.join(json.dumps(r)+'\n' for r in out))
ov.sort(); print(len(out),'docs; inserted content words also in host: median',round(ov[len(ov)//2],2))
