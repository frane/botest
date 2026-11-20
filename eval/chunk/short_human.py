import json,sys,hashlib,os,re,random,math
sys.path.insert(0,os.path.dirname(__file__))
from common import *
cal=json.load(open(os.environ['CAL']))['languages']
rng=random.Random(15)
rows=[json.loads(l) for l in open(os.path.join(os.path.dirname(__file__),'../../fixtures/mirror_passages/'+'short_human_source.jsonl'))]
fx=[]
for r in rows:
    ss=[s for s in SENT.split(r['text']) if s.strip()]
    if len(ss)<2: continue
    for _ in range(3):
        st=rng.randrange(len(ss)); out=[]
        for s in ss[st:]:
            out.append(s)
            if len(' '.join(out).split())>=rng.randint(30,80): break
        t=' '.join(out); n=len(t.split())
        if 30<=n<=80: fx.append((r['lang'],t))
flag={};tot={}
for L,t in fx:
    T=cal[L]['temperature']; thr=cal[L]['thresholds']['moderate']
    lg=tok_logits(t); v=[1/(1+math.exp(-x/T)) for a,b,x in lg]; s=sum(v)/len(v)
    tot[L]=tot.get(L,0)+1; flag[L]=flag.get(L,0)+(s>=thr)
print('crops',len(fx))
for L in sorted(tot): print(L,f'{flag[L]/tot[L]:.1%}',tot[L])
print('all',f'{sum(flag.values())/len(fx):.1%}')
