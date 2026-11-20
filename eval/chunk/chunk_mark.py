import json,sys,hashlib,os,re,random,math
sys.path.insert(0,os.path.dirname(__file__))
from common import *
from sklearn.metrics import roc_auc_score
rows=[json.loads(l) for l in open(os.path.join(os.path.dirname(__file__),'../../fixtures/mirror_passages/'+'en.jsonl'))]
LIM=int(os.environ.get('LIM','500')); rows=rows[:LIM]
res=[]
for i,r in enumerate(rows):
    t=r['text']; ss=split(t); (x0,y0)=r['ai_spans'][0]; N=len(ss)
    half=int(hashlib.sha1(r['id'].encode()).hexdigest(),16)%2
    lab=[int((min(b,y0)-max(a,x0))*2>(b-a)) for a,b in ss]
    row=dict(half=half,lab=lab,words=[len(t[a:b].split()) for a,b in ss])
    for k in (3,5):
        if N<k: continue
        w=[]
        for j in range(N-k+1):
            A,B=ss[j][0],ss[j+k-1][1]; w.append(sscore(tok_logits(t[A:B]),0,B-A))
        cov=[[w[j] for j in range(max(0,q-k+1),min(q,N-k)+1)] for q in range(N)]
        row[f'mean{k}']=[sum(c)/len(c) for c in cov]; row[f'min{k}']=[min(c) for c in cov]
    res.append(row)
    if i%50==0: print(i,flush=True)
json.dump(res,open(sys.argv[1],'w'))
for key in ('mean3','min3','mean5','min5'):
    for h in (0,1):
        L=[];S=[]
        for r in res:
            if r['half']==h and key in r: L+=r['lab']; S+=r[key]
        print(key,'dev' if h==0 else 'test',f'{roc_auc_score(L,S):.3f}',len(L),flush=True)
