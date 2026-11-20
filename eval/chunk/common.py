"""Shared scoring for the chunk-marking measurements: token logits from a model directory
(MD env var), sentence split, mean sigmoid(logit/T) over a character range."""
import os
import json,re,os,sys,hashlib,math,difflib
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from sklearn.metrics import roc_auc_score
MD=os.environ.get('MD',os.path.expanduser('~/.cache/botest/models/botest-v1-r12'))
dev=torch.device('mps')
tok=AutoTokenizer.from_pretrained(MD)
model=AutoModelForTokenClassification.from_pretrained(MD,torch_dtype=torch.float32).to(dev).eval()
T=float(os.environ.get('TEMP','0.8584'))
SENT=re.compile(r"(?<=[.!?])\s+")
def split(text):
    out=[];pos=0
    for m in SENT.finditer(text):
        out.append((pos,m.start()));pos=m.end()
    out.append((pos,len(text)));return [(a,b) for a,b in out if b>a]
@torch.no_grad()
def tok_logits(text):
    enc=tok(text,return_offsets_mapping=True,return_tensors='pt',truncation=True,max_length=2048)
    off=enc.pop('offset_mapping')[0].tolist()
    lg=model(**{k:v.to(dev) for k,v in enc.items()}).logits[0].float().cpu()
    p=lg.softmax(-1); s=(p*torch.arange(4)).sum(-1)/3; s=s.clamp(1e-6,1-1e-6)
    l=(s/(1-s)).log().tolist()
    return [(a,b,x) for (a,b),x in zip(off,l) if b>a]
def sscore(toks,a,b,lo=0):
    v=[1/(1+math.exp(-x/T)) for (ta,tb,x) in toks if a<= (ta+tb)/2+lo < b]
    return sum(v)/len(v) if v else None
