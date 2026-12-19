"""Require bit-identical whole-vocabulary logits and real use of the new pool on both nodes."""
import re,sys
from pathlib import Path
from route_metrics import get

def verify(path,mode):
    raw=Path(path).read_text()
    if raw.count('guard exit=0')!=2 or 'failed:' in raw or 'backend=metal_large_gemv' not in raw:
        raise ValueError('incomplete or incorrect backend')
    stats=re.findall(r'^\[ds1214_metal_stats\] (.*)$',raw,re.M)
    if len(stats)!=2: raise ValueError('expected both GPU reports')
    for row in stats:
        d=dict(re.findall(r'(\w+)=([0-9.]+)',row))
        if (int(d['reuse'])!=mode or int(d['dispatches'])<=0 or
            bool(int(d['hits']))!=bool(mode) or float(d['gpu_s'])<=0 or
            float(d['pool_peak_mib'])>64):
            raise ValueError('invalid pool telemetry '+row)
        print(path,row)
    outs=re.findall(r'^output (\d+) id=(\d+) seconds=([0-9.]+)',raw,re.M)
    digest=re.findall(r'^logits_sha256 (\d+) ([0-9a-f]{64})$',raw,re.M)
    pr=re.search(r'prompt=([0-9,]+) greedy n=(\d+)',raw)
    if not pr or len(outs)<2 or (len(outs)!=int(pr[2]) and outs[-1][1]!='1'): raise ValueError('output count')
    if len(digest)!=len(outs) or any(i!=int(digest[i][0]) or i!=int(o[0]) for i,o in enumerate(outs)): raise ValueError('logit digest count')
    routes=get(path)
    if len(routes)!=40*(pr[1].count(',')+len(outs)-1): raise ValueError('route coverage')
    print(path,'outputs',len(outs),'checked_logits',129280*len(outs),'layers',len(routes),'TTFT_s',outs[0][2])
    return pr.groups(),digest,routes,[o[1] for o in outs]
if __name__=='__main__':
    if verify(sys.argv[1],0)!=verify(sys.argv[2],1): raise SystemExit('whole-model parity FAILED')
    print('PASS full logits, printed route sets and weights, output IDs')
