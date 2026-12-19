"""Compare frozen bank placements on chronological, disjoint route traces.

All policies replay all six choices. The first source of each prompt is the
original trial, even when later logs exist. Access order follows trace_admit.
No measurements from a holdout enter its proposed profile.
"""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
from contextlib import redirect_stdout
import io

from check_storage import read
from pin_transfer import inventory
from trace_admit import EXPERT, GIB, ROW_BYTES, Scratch, parse, plan, replay

BASE = inventory()
HISTORY = ('math', 'json', 'copy', 'code', 'prose')
INSTALLED = frozenset(divmod(int(s),384) for s in (DATA/'logs'/'profile-v4.txt').read_text().splitlines())
SLOTS = 24*GIB//(EXPERT+72)


def open_trial(name):
    path=DATA/'logs'/(name+'.log')
    n,seq,out,cache,scratch,config=parse(path)
    raw=path.read_bytes()
    stamp=datetime.strptime(raw.splitlines()[0].decode(),'%a %b %d %H:%M:%S UTC %Y')
    prompt=next(line.split(b' prompt=')[1].split(b' greedy')[0] for line in raw.splitlines() if line.startswith(b'load_s='))
    return stamp,prompt,sha256(raw).hexdigest(),plan(n,seq),n,len(out)-1-int(out[-1]['id']=='1'),config


def rank(train, original, config, mode):
    if not train or mode not in ('loads','requests','misses','decode_misses'):
        raise ValueError('training data or policy')
    count=Counter()
    freq=Counter()
    used=set()
    for key in train:
        stamp,prompt,_,stream,_,_,_=open_trial(key+'-m6-r1')
        if prompt in used or stamp>=original[0] or prompt==original[1]:
            raise ValueError('chronology or repeated input')
        used.add(prompt)
        local=Scratch(*config)
        present=set()
        for i,step in enumerate(stream):
            for group in step:
                todo=[]
                for k,m in group:
                    if k in BASE: continue
                    present.add(k)
                    freq[k]+=1
                    hit,admit=local.touch(k,m)
                    if not hit and admit:todo.append(k)
                    if mode=='loads' or (mode=='misses' and not hit) or (mode=='decode_misses' and i>0 and not hit):
                        count[k]+=1
                for k in todo:local.store(k)
        if mode=='requests':count.update(present)
    # Where too few distinct misses exist, fill remaining slots by prior load count.
    return sorted(freq,key=lambda k:(-count[k],-freq[k],k))


def assess(data,bank):
    _,_,_,stream,n,last,config=data
    if set(bank).intersection(BASE) or len(set(bank))!=len(bank):raise ValueError('bank overlap')
    rows=replay(stream,n,BASE,*config,pins=set(bank))
    for i in range(1,len(rows)):
        delta=rows[i]-rows[i-1]
        if delta['source']+delta['pinned']+delta['local_expert_hit_bytes']+delta['hits']*EXPERT!=240*EXPERT+ROW_BYTES:
            raise ValueError('missing demand')
    vis=rows[last]-rows[0]
    return [rows[0]['source'],vis['source'],vis['compulsory'],vis['pinned'],vis['hits']*EXPERT,
            vis['writes']*EXPERT,rows[-1]['source'],rows[-1]['pinned']]


def run(name,training):
    data=open_trial(name)
    original=open_trial('prose-m6-r1' if name.startswith('prose-') else 'extended-v4-peer')
    if data[1]!=original[1] or data[3]!=original[3]:raise ValueError('original trace')
    with redirect_stdout(io.StringIO()):
        _,measured=read(DATA/'logs'/(name+'.log'),BASE)
    initial=assess(data,INSTALLED)
    for i,label in [(1,'checkpoint_GB'),(3,'bank_GB'),(4,'scratch_GB'),(5,'writes_GB')]:
        if abs(initial[i]-measured[label]*1e9)>.01:raise ValueError('logged baseline')
    print('holdout',name,data[2],'training',','.join(training),'visible_gaps',data[5],'scratch_slots_threshold',data[6])
    print('policy slots new_vs_installed prompt_source_GB visible_source_GB visible_compulsory_GB visible_peer_GB visible_scratch_GB visible_writes_GB total_source_GB total_peer_GB avoided_source_MB_per_gap new_prime_GB')
    def show(policy,bank):
        row=assess(data,bank)
        added=len(set(bank)-INSTALLED)
        print(policy,len(bank),added,*[f'{v/1e9:.4f}' for v in row],f'{(initial[1]-row[1])/data[5]/1e6:.3f}',f'{added*EXPERT/1e9:.4f}')
    show('none',())
    show('installed',INSTALLED)
    for mode in ('loads','requests','misses','decode_misses'):
        ranking=rank(training,original,data[6],mode)
        if len(ranking)<SLOTS:raise ValueError('too few keys')
        # Replace within current space or model additional Node 02 SSD capacity.
        show(mode,ranking[:SLOTS])
        extra=[k for k in ranking if k not in INSTALLED]
        for gib in (8,16,24):
            if len(extra)<gib*GIB//(EXPERT+72):raise ValueError('underfilled extension')
            show(mode+'+'+str(gib),list(INSTALLED)+extra[:gib*GIB//(EXPERT+72)])


if __name__=='__main__':
    if len(INSTALLED)!=SLOTS:raise ValueError('installed bank')
    print('OFFLINE only. Decimal logical GB. Total includes prompt, visible gaps and EOS.')
    print('Training and held-out tasks are disjoint. Each training prompt is counted once.')
    print('The + rows are hypothetical capacity increases in GiB over the 24 GiB implementation.')
    print('New prime is additional expert payload if the old bank can be reused. No latency credited.')
    for key in HISTORY:print(key,open_trial(key+'-m6-r1')[2])
    run('prose-v5-peer-r2',HISTORY[:-1])
    run('extended-v6-2560',HISTORY)
