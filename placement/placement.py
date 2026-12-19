"""Freeze from past prompts only. The evaluation path cannot select a profile."""
import os
import sys,json,hashlib,math
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
import pin_transfer as train
from trace_admit import parse, plan, replay,EXPERT,ROW_BYTES,GIB
OLD=[int(k) for k in (DATA/'logs'/'profile-v4.txt').read_text().split()]
N=16*GIB//(EXPERT+72)
F=DATA/'phase2'/'offline'
def freeze():
    # Preserve first 24 GiB. Added banks trained independently from all long cases.
    history=('math','json','copy','code')
    p=train.freeze(history)
    assert len(set(OLD))==len(OLD)==1370
    rank=[k for k,count in p['rank'] if k not in set(OLD)]
    assert len(rank)>=2*N
    ids=OLD+rank[:2*N]
    assert not train.inventory().keys()&{divmod(k,384) for k in ids}
    profile=''.join(f'{k}\n' for k in ids)
    return profile,dict(training=p['training'],sha256=hashlib.sha256(profile.encode()).hexdigest(),
        format='native MXFP4 plus per-32 E8M0',prior=len(OLD),new=[N,N],new_bytes=N*2*(EXPERT+72),
        provision='Preserve original 1370. Rank other experts by calls after grouping prefill, ties by layer then id. No later inputs.')
def study(profile):
    for file in ('extended-v6-2560','prose-v6-confirm'):
        path=DATA/'logs'/(file+'.log')
        n,seq,outs,cache,scratch,cfg=parse(path)
        assert n in (14,31) and outs[-1]['id']=='1'
        for count in [len(OLD),len(OLD)+N,len(OLD)+2*N]:
            pins=set(divmod(int(i),384) for i in profile.splitlines()[:count])
            out=replay(plan(n,seq),n,train.inventory(),*cfg,pins)
            last=len(outs)-2
            delta=out[last]-out[0]
            if count==len(OLD):
                assert delta['source']==int(cache[last]['source'])-int(cache[0]['source'])
            local=delta['hits']*EXPERT+delta['local_expert_hit_bytes']
            assert delta['source']+delta['pinned']+local==last*(240*EXPERT+ROW_BYTES)
            # Controller submits one activation per peer-owned layer; individual vectors return in route order.
            groups=[sum(k in pins for k in row[j:j+6]) for row in seq[n:n+last] for j in range(0,240,6)]
            assert sum(groups)*EXPERT==delta['pinned']
            print(json.dumps(dict(estimate='archived route replay, no TPS measurement',file=file,slots=count,gaps=last,
                source_MB_gap=delta['source']/last/1e6,local_expert_MB_gap=local/last/1e6,
                remote_MB_gap=delta['pinned']/last/1e6,first_time_MB_gap=delta['compulsory']/last/1e6,
                peer_requests=sum(groups),group_histogram=Counter(groups),new_peer_requests=sum(x>0 for x in groups),
                old_expert_frames=2*sum(groups),new_expert_frames=sum(1+math.ceil(x/2) for x in groups if x))))
if __name__=='__main__':
    profile,record=freeze()
    for name,content in [('bank56.txt',profile),('bank56.json',json.dumps(record,indent=2)+'\n')]:
        file=F/name
        if file.exists():
            if name.endswith('.json'):assert json.loads(file.read_text())==record
            else:assert file.read_text()==content
        else:file.write_text(content)
    study(profile)
