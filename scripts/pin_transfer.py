"""Chronological popularity study. Training takes only earlier prompts' exact routes.

Usage: pin_transfer.py freeze <out.json> <name>...
       pin_transfer.py trial <frozen.json> <holdout>...
  freeze records the training set; trial replays holdout runs
  (data/logs/<holdout>-m6-r1.log) and models pinned-profile savings
  at 4..32 GiB. Holdouts must postdate all training runs."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
from trace_admit import EXPERT,GIB,parse,plan,replay,paris_inventory,load
import sys,json

def inventory():
    return paris_inventory(load(DATA/'logs'/'paris-cache.log')).payload

def sample(name):
    path=DATA/'logs'/(name+'-m6-r1.log')
    n,seq,outs,cache,scratch,config=parse(path)
    raw=path.read_bytes()
    start=datetime.strptime(raw.splitlines()[0].decode(),'%a %b %d %H:%M:%S UTC %Y')
    last=len(outs)-1-int(outs[-1]['id']=='1')
    return start,sha256(raw).hexdigest(),n,plan(n,seq),last,config,cache,scratch

def freeze(train):
    base=inventory()
    rank=Counter()
    archive={}
    for name in train:
        if name in archive:raise ValueError('duplicate')
        start,d,n,passes,*_=sample(name)
        archive[name]=[start.isoformat(),d]
        for groups in passes:
            rank.update(k for group in groups for k,mult in group if k not in base)
    return dict(training=archive,rank=[[l*384+i,count] for (l,i),count in sorted(rank.items(),key=lambda x:(-x[1],x[0]))])

def trial(profile,holdouts):
    if freeze(profile['training'])!=profile: raise ValueError('training fingerprint changed')
    base=inventory()
    for name in holdouts:
        start,d,n,passes,last,config,cache,scratch=sample(name)
        if name in profile['training'] or any(start<=datetime.fromisoformat(t) or d==h for t,h in profile['training'].values()): raise ValueError('invalid holdout')
        actual=replay(passes,n,base,*config)
        if not last:raise ValueError('no visible intervals')
        for i,c in enumerate(actual):
            for k in ['source','local_expert_hit_bytes','hits','misses','writes','evictions']:
                if c[k]!=int((cache if k in cache[i] else scratch)[i][k]):raise ValueError('counter mismatch')
        print('HOLDOUT',name,'visible',last,'log',d,'training',list(profile['training']))
        for cap in (4,8,16,24,32):
            pins=frozenset(divmod(key,384) for key,w in profile['rank'][:cap*GIB//EXPERT])
            sim=replay(passes,n,base,*config,pins=pins)
            def change(key,end):return actual[end][key]-sim[end][key]
            decode=(change('source',last)-change('source',0))/last
            saved=change('source',-1)/1e9
            peer=sim[-1]['pinned']/1e9
            # Conservative serial reads + writes + bulk peer bytes. Does
            # not credit overlapping compute or near-peer execution.
            setup=len(pins)*EXPERT/1e9*(1/.350+1/1.5+1/3)
            net=saved/.350+EXPERT/1e9*(change('writes',-1)/1.5+change('hits',-1)/3.34)-peer*(1/3.34+1/3)
            print(f'profile_GiB {cap} distinct {len(pins)} source_GB_avoided_per_visible {decode/1e9:.4f} total_source_GB_saved {saved:.3f} peer_GB {peer:.3f} modeled_net_s {net:.3f} setup_s {setup:.3f} requests_to_payback {setup/net if net>0 else float("inf"):.2f}')
if __name__=='__main__':
    action,path,*names=sys.argv[1:]
    if action=='freeze':
        data=freeze(names)
        with open(path,'x') as f:json.dump(data,f,separators=(',',':'))
    elif action=='trial':
        trial(json.loads(Path(path).read_text()),names)
    else:raise ValueError('action')
