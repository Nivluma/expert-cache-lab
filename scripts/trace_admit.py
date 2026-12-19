"""Replay exact accesses in official-layout prefill and subsequent decode.
Admission sees the current layer's actual routes only. Counterfactual runs are
compared against each logged observation for the measured configuration.
"""
from collections import Counter
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
import re,sys
import routing
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/admission'))
from replay import EXPERT,ROW_BYTES,GIB,paris_inventory,load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/profile'))
from experiment import Scratch

def parse(path):
    raw=Path(path).read_text()
    prompt=re.search(r'prompt=([0-9,]+) greedy n=(\d+)',raw)
    if (raw.count('guard exit=0')!=2 or 'failed:' in raw or not prompt or
        'prefill_mode=official' not in raw): raise ValueError('incomplete pilot')
    def rows(tag):
        return [dict(re.findall(r'(\w+)=([^ ]+)',row)) for row in raw.splitlines() if row.startswith(tag+' ')]
    outs,cache,scratch=map(rows,['output','cache','scratch'])
    mode=re.search(r'^scratch_slots=(\d+) threshold=(\d+)',raw,re.M)
    if not mode or not len(outs)==len(cache)==len(scratch): raise ValueError('wrong configuration')
    n=prompt[1].count(',')
    seq=routing.load(path)
    if (len(seq)!=n+len(outs)-1 or (len(outs)!=int(prompt[2]) and outs[-1]['id']!='1')
        or any(o['id']=='1' for o in outs[:-1])):raise ValueError('premature exit')
    return n,seq,outs,cache,scratch,tuple(map(int,mode.groups()))

def plan(n,seq):
    # Exactly one call at each expert in layer-major prefill. Its entire
    # prompt multiplicity is available once that layer's gate has run.
    prompt=Counter(k for row in seq[:n] for k in row)
    passes=[[[(k,count)] for k,count in sorted(prompt.items())]]
    for row in seq[n:]:
        passes.append([[(k,1) for k in row[i:i+6]] for i in range(0,240,6)])
    return passes

def replay(passes,n,inventory,slots,threshold,pins=frozenset()):
    live=Scratch(slots,threshold)
    c=Counter()
    absent=set()
    out=[]
    for step,groups in enumerate(passes):
        c['source']+=ROW_BYTES*(1 if step else n)
        for group in groups:
            # Stage all hits before any replacements in this call.
            admit=[]
            for k,weight in group:
                base=inventory.get(k,0)
                c['local_expert_hit_bytes']+=base
                if base:
                    c['source']+=EXPERT-base
                    c['partial']+=EXPERT-base
                    continue
                if k in pins:
                    c['pinned']+=EXPERT
                    continue
                hit,eligible=live.touch(k,weight)
                if hit:
                    c['hits']+=1
                    continue
                c['misses']+=1
                c['source']+=EXPERT
                if k not in absent:
                    absent.add(k)
                    c['compulsory']+=EXPERT
                if eligible:admit.append(k)
            for k in admit:
                if live.store(k) is not None:c['evictions']+=1
                c['writes']+=1
        out.append(c.copy())
    return out

def check(path,inventory,pins=frozenset()):
    n,seq,outs,cache,scratch,(slots,threshold)=parse(path)
    passes=plan(n,seq)
    actual=replay(passes,n,inventory,slots,threshold,pins)
    remote=re.findall(r'^peer_experts requests=(\d+) rows=(\d+) bytes=(\d+)$',Path(path).read_text(),re.M)
    if len(remote)!=(len(outs) if pins else 0):raise ValueError('wrong remote coverage')
    requests=rows=0
    for i,c in enumerate(actual):
        if pins:
            for group in passes[i]:
                for k,weight in group:
                    if k in pins:
                        requests+=1
                        rows+=weight
            if tuple(map(int,remote[i]))!=(requests,rows,c['pinned']) or requests*EXPERT!=c['pinned']:
                raise ValueError('peer routing or byte count')
        for field in ('misses','hits','writes','evictions','local_expert_hit_bytes','source'):
            row=cache[i] if field in cache[i] else scratch[i]
            if int(row[field])!=c[field]:
                raise ValueError((path,i,field,c[field],row[field]))
        if int(cache[i]['written'])!=0 or int(scratch[i]['hit_bytes'])!=c['hits']*EXPERT or int(scratch[i]['written_bytes'])!=c['writes']*EXPERT:raise ValueError('bad bytes')
    last=len(outs)-1-int(outs[-1]['id']=='1')
    print('PASS',path,'verified outputs',len(outs),'prompt',n,'slots',slots,'touch',threshold,'visible intervals',last)
    if last<=0:return
    print('observed first-time checkpoint MB/visible interval (absent at prompt, full experts only)',(actual[last]['compulsory']-actual[0]['compulsory'])/(last*1e6))
    print('counterfactual GiB threshold decode_source_GB decode_write_GB prefill_write_GB decode_scratch_read_GB replacements')
    for size in (8,16,24,32):
        for count in (1,2,3):
            sim=replay(passes,n,inventory,size*GIB//EXPERT,count,pins)
            d=sim[last]-sim[0]
            print(size,count,*('%.3f'%v for v in (d['source']/1e9,d['writes']*EXPERT/1e9,
                sim[0]['writes']*EXPERT/1e9,d['hits']*EXPERT/1e9)),d['evictions'])
if __name__=='__main__':
    inventory=paris_inventory(load(DATA/'logs'/'paris-cache.log')).payload
    for path in sys.argv[1:]:check(path,inventory)
