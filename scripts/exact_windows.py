"""Reference replay, then counterfactual teacher-route unions under perfect acceptance."""
from collections import Counter
from pathlib import Path
import hashlib,os,sys
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
from trace_admit import parse,plan,replay,GIB,EXPERT,ROW_BYTES
from prepare_bank import prepare
from pin_transfer import inventory

def windows(n,seq,last,width):
    if width<=0 or last<=0 or n+last>len(seq):raise ValueError('window bounds')
    result=plan(n,seq[:n])
    for i in range(n,n+last,width):
        end=min(i+width,n+last)
        groups=[]
        for layer in range(40):
            rows=Counter(k for token in seq[i:end] for k in token[layer*6:layer*6+6])
            if sum(rows.values())!=(end-i)*6 or any(l!=layer for l,e in rows):
                raise ValueError('invalid layer')
            groups.append(sorted(rows.items()))
        result.append(groups)
    return result

def study(path):
    raw=Path(path).read_bytes()
    if b'peer_experts ' in raw: raise ValueError('expected a no-bank trace')
    n,seq,out,cache,scratch,cfg=parse(path)
    last=len(out)-1-int(out[-1]['id']=='1')
    base=inventory()
    observed=replay(plan(n,seq),n,base,*cfg)
    for i,items in enumerate(observed):
        for key in ('hits','writes','misses','evictions','source','local_expert_hit_bytes'):
            if int((cache[i] if key in cache[i] else scratch[i])[key])!=items[key]:
                raise ValueError((i,key))
    by_width={w:windows(n,seq,last,w) for w in sorted({1,2,4,6,8,16,last}) if w<=last}
    if by_width[1]!=plan(n,seq[:n+last]):raise ValueError('width-one layer order')
    charged=sum(int(x['bytes']) for x in out[1:last+1])
    if charged!=observed[last]['source']-observed[0]['source']:raise ValueError('bytes')
    print('RECONCILED',path,hashlib.sha256(raw).hexdigest(),'outputs',len(out),'visible gaps',last,'source bytes',charged)
    print('COUNTERFACTUAL native bytes. Teacher-route unions, no rejected positions, no draft costs.')
    print('bank_GiB temp_GiB touch width USB_GB first_GB temp_read_GB temp_write_GB peer_GB USB_only_at_359.115_MBps')
    for gib in (0,8,24):
        profile=prepare(str(DATA/'logs'/'frozen-chat.json'),gib) if gib else b''
        pins={divmod(int(key),384) for key in profile.splitlines()}
        print('profile',gib,len(pins),hashlib.sha256(profile).hexdigest())
        for size,threshold in ((8,2),(16,2),(24,1),(32,1),(32,2)):
            for width,passes in by_width.items():
                if width>1 and (threshold!=1 or width not in (2,6,16,last)):continue
                rows=replay(passes,n,base,size*GIB//EXPERT,threshold,pins)
                delta=rows[-1]-rows[0]
                # replay charges one set of Engram + embedding rows per pass.
                # All target positions, including those covered by the same pass, need their own.
                source=delta['source']+ROW_BYTES*(last+1-len(rows))
                distinct=sum(len(group) for window in passes[1:] for group in window)
                if source+delta['pinned']+delta['local_expert_hit_bytes']+EXPERT*delta['hits']!=distinct*EXPERT+last*ROW_BYTES:
                    raise ValueError('unpriced traffic')
                if not gib and (size*GIB//EXPERT,threshold)==cfg and width==1 and source!=charged:
                    raise ValueError('baseline mismatch')
                print(gib,size,threshold,width,*[round(v/1e9,6) for v in
                    (source,delta['compulsory'],delta['hits']*EXPERT,delta['writes']*EXPERT,delta['pinned'])],
                    round(359115000*last/source,5))
if __name__=='__main__':
    for name in sys.argv[1:]:study(name)
