"""Replay only complete top-six passes. These policy results are counterfactual."""
import collections, math, statistics, sys
from pathlib import Path
def load(path):
    seq=[]
    for line in Path(path).read_text().splitlines():
        if not line.startswith('route '): continue
        _,pos,layer,*pairs=line.split()
        pos,layer=int(pos),int(layer)
        if pos==len(seq): seq.append([])
        if (pos,layer)!=(len(seq)-1,len(seq[-1])): raise ValueError('nonsequential trace')
        ids=[int(p.split('@')[0]) for p in pairs]
        weights=[float(p.split('@')[1]) for p in pairs]
        if len(ids)!=6 or len(set(ids))!=6 or not all(0<=i<384 for i in ids) or not all(0<=w<=1.50001 for w in weights) or abs(sum(weights)-1.5)>2e-5: raise ValueError(line)
        seq[-1].append([(layer,i) for i in ids])
    if not seq or any(len(s)!=40 for s in seq): raise ValueError('incomplete trace')
    return [[p for layer in s for p in layer] for s in seq]

def replay(trace,slots,policy):
    cache={}
    freq=collections.Counter()
    t=hits=0
    for token in trace:
        for k in token:
            t+=1
            if policy=='aged' and t%(slots*4)==0:
                for key in freq: freq[key]//=2
            freq[k]+=1
            if k in cache: hits+=1
            elif len(cache)==slots:
                del cache[min(cache,key=lambda key:(0 if policy=='lru' else freq[key],cache[key]))]
            cache[k]=t
    return hits/t

def summary(path):
    tr=load(path)
    f=collections.Counter(k for s in tr for k in s)
    repeat=[len(set(a)&set(b))/240 for a,b in zip(tr,tr[1:])]
    print(path,'positions',len(tr),'unique',len(f),'requests',240*len(tr),'mean previous-token overlap',statistics.mean(repeat) if repeat else None)
    print('top counts',f.most_common(5))
    for w in (2,3,5):
        u=[len(set(k for s in tr[i:i+w] for k in s)) for i in range(len(tr)-w+1)]
        if u: print('oracle window',w,'mean distinct',statistics.mean(u),'fraction',statistics.mean(u)/(240*w))
    for cap in [64,128,240,384,512,768,1024]:
        print('simulated',cap,'slots',cap*18800640,'bytes',*[f'{p}={replay(tr,cap,p):.5f}' for p in ['lru','lfu','aged']])
if __name__=='__main__':
    for path in sys.argv[1:]: summary(path)
