"""Reconcile all counters, output tokens, routes, hashes and experimental cost."""
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
import math,statistics,sys,hashlib,re
import trace_admit as a
from verify_reuse import verify

def read(path,inventory):
    baseline=verify(path,1)
    raw=Path(path).read_text()
    placements=re.findall(r'^expert_profile=([a-f0-9]{64}) slots=(\d+)$',raw,re.M)
    remote=[]
    pins=set()
    if placements:
        if len(placements)!=2 or placements[0]!=placements[1]:raise ValueError('unpaired profile')
        fingerprint,slots=placements[0]
        profiles=[f for f in (DATA/'logs').glob('profile-*.txt') if hashlib.sha256(f.read_bytes()).hexdigest()==fingerprint]
        if not profiles:raise ValueError('missing frozen artifact')
        pins={divmod(int(k),384) for k in profiles[0].read_text().splitlines()}
        if len(pins)!=int(slots) or pins&inventory.keys():raise ValueError('bad bank')
        remote=[dict(re.findall(r'(\w+)=(\d+)',row)) for row in raw.splitlines() if row.startswith('peer_experts ')]
        end=re.findall(r'^bank installed_bytes=0 requests=(\d+) rows=(\d+) logical_bytes=(\d+)',raw,re.M)
        if len(end)!=2 or any(t!=tuple(remote[-1][k] for k in ('requests','rows','bytes')) for t in end):raise ValueError('peer receipt')
    a.check(path,inventory,pins)
    n,seq,outputs,cache,scratch,(slots,threshold)=a.parse(path)
    last=len(outputs)-1-int(outputs[-1]['id']=='1')
    if last<=0:raise ValueError('need a visible interval')
    if remote and len(remote)!=len(outputs):raise ValueError('missing peer data')
    durations=[float(s['seconds']) for s in outputs[1:last+1]]
    if not all(0<t<1800 for t in durations):raise ValueError('bad time')
    def diff(rows,key,scale=1):
        delta=(float(rows[last][key])-float(rows[0][key]))/scale
        if not math.isfinite(delta) or delta<0:raise ValueError(key)
        return delta
    for i in range(1,len(outputs)):
        if (int(cache[i]['source'])-int(cache[i-1]['source'])!=int(outputs[i]['bytes']) or
            sum(int(rows[i][k])-int(rows[i-1][k]) for rows,k in (
             (cache,'source'),(cache,'local_expert_hit_bytes'),(scratch,'hit_bytes')))
             +(int(remote[i]['bytes'])-int(remote[i-1]['bytes']) if remote else 0)!=240*a.EXPERT+a.ROW_BYTES):
            raise ValueError(f'byte discrepancy at {i}')
    report=dict(visible_intervals=last,ttft_s=float(outputs[0]['seconds']),elapsed_s=sum(durations),
        visible_tps=last/sum(durations),median_s=statistics.median(durations),
        p95_s=sorted(durations)[math.ceil(.95*last)-1],
        checkpoint_GB=diff(cache,'source',1e9),base_GB=diff(cache,'local_expert_hit_bytes',1e9),
        scratch_GB=diff(scratch,'hit_bytes',1e9),writes_GB=diff(scratch,'written_bytes',1e9),
        prompt_writes_GB=int(scratch[0]['written_bytes'])/1e9,cold_wait_s=diff(cache,'cold_wait_s'),
        gemv_s=diff(cache,'gemv_s'),io_s=diff(cache,'io_s'))
    if remote:
        report['bank_GB']=diff(remote,'bytes',1e9)
        report['prompt_bank_GB']=int(remote[0]['bytes'])/1e9
    for k in ['read_s','write_s','write_wait_s']:
        if k in scratch[0]: report['scratch_'+k]=diff(scratch,k)
    print('OBSERVED',path,'slots',slots,'threshold',threshold,' '.join(f'{k}={v:.6g}' for k,v in report.items()))
    return baseline,report

def main(paths):
    inventory=a.paris_inventory(a.load(DATA/'logs'/'paris-cache.log')).payload
    baseline,r0=read(paths[0],inventory)
    for path in paths[1:]:
        actual,r=read(path,inventory)
        if baseline!=actual:raise ValueError('mismatch in prompt, route, logits or token')
        print('MATCH',path,'all logit hashes, prompts, IDs, route sets and printed weights equal to',paths[0],
              'interval throughput change %',100*(r['visible_tps']/r0['visible_tps']-1),
              'TTFT change s',r['ttft_s']-r0['ttft_s'],'source GB avoided',r0['checkpoint_GB']-r['checkpoint_GB'])
if __name__=='__main__':main(sys.argv[1:])
