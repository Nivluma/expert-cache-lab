"""Include one-time expert setup, measured model load, all outputs and EOS.

Usage: bank_cost.py <control> <candidate> [prime-tag ...]
  <control>/<candidate> are log basenames under data/logs for a matched
  pair (same prompt/logits, candidate uses the peer profile); prime tags
  chain nested prime-<tag>.log/profile-<tag>.txt setups, e.g.
  `bank_cost.py prose-v4 prose-v4-peer v3 v4`."""
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
import hashlib,math,re,sys
from verify_reuse import verify
from trace_admit import EXPERT

def setup_cost(primes):
    """Bill all stages that built this particular nested set of experts."""
    prior=[]
    total=0.0
    if not primes: raise ValueError('missing placement')
    for tag in primes:
        if not re.fullmatch(r'[a-z0-9-]+',tag): raise ValueError('placement name')
        raw=(DATA/'logs'/('prime-'+tag+'.log')).read_text()
        data=(DATA/'logs'/('profile-'+tag+'.txt')).read_bytes()
        fingerprint=hashlib.sha256(data).hexdigest()
        keys=list(map(int,data.splitlines()))
        diff=len(keys)-len(prior)
        if (len(set(keys))!=len(keys) or keys[:len(prior)]!=prior or diff<=0 or
            raw.count('guard exit=0')!=4 or 'failed:' in raw or
            raw.count('expert_profile='+fingerprint+' slots='+str(len(keys))+'\n')!=2):
            raise ValueError('invalid placement history '+tag)
        timing=re.findall(r'^primed_seconds=([0-9.]+) source_bytes=(\d+)$',raw,re.M)
        installed=re.findall(r'^bank installed_bytes=(\d+) ',raw,re.M)
        if (len(timing)!=1 or int(timing[0][1])!=diff*EXPERT or
            list(map(int,installed))!=[diff*(EXPERT+8)]*2):
            raise ValueError('incomplete setup billing '+tag)
        seconds=float(timing[0][0])
        if not 0<seconds<=450: raise ValueError('invalid setup time')
        total+=seconds
        prior=keys
    return fingerprint,total

def parse(path):
    raw=path.read_text()
    load=float(re.search(r'^load_s=([.0-9]+)',raw,re.M)[1])
    steps=[float(v) for v in re.findall(r'^output \d+ id=\d+ seconds=([0-9.]+)',raw,re.M)]
    source=[int(v) for v in re.findall(r'^cache .*? source=(\d+)',raw,re.M)]
    assert len(source)==len(steps)>1 and raw.count('guard exit=0')==2
    return dict(seconds=load+sum(steps),ttft=steps[0],end=source[-1],load=load,
        rank_swap=[float(e)-float(s) for s,e in re.findall(r'swap_start_MiB=([0-9.]+) end_MiB=([0-9.]+)',raw)],
        build=raw.splitlines()[1],resident=int(re.findall(r'^cache .*? resident=(\d+)',raw,re.M)[-1]),
        logical=int(re.findall(r'^peer_experts .*? bytes=(\d+)',raw,re.M)[-1]) if 'peer_experts ' in raw else 0,
        act=int(re.search(r'^peer activation_bytes=(\d+)',raw,re.M)[1]))

def trial(control,candidate,*primes):
    provenance,setup=setup_cost(primes or ['v3'])
    if ('expert_profile=' in control.read_text() or candidate.read_text().count('expert_profile='+provenance)!=2
            or verify(control,1)!=verify(candidate,1)):
        raise ValueError('unmatched placement, logits, routes or prompt')
    u,v=parse(control),parse(candidate)
    gain=u['seconds']-v['seconds']
    print('pair',control.name,candidate.name,'matched_build_and_pin_cap',
        u['build']==v['build'] and u['resident']==v['resident'])
    print('base',u)
    print('peer',v)
    print('setup_s',setup,'saving_after_setup_s',gain,'first_request_delta_s',setup-gain,
        'requests_to_amortize_if_repeated',math.ceil(setup/gain) if gain>0 else 'none',
        'extra_activation_MB',(v['act']-u['act'])/1e6,'logical_peer_GB',v['logical']/1e9,
        'checkpoint_GB_avoided',(u['end']-v['end'])/1e9)

if __name__=='__main__':
    trial(*(DATA/'logs'/(s+'.log') for s in sys.argv[1:3]), *sys.argv[3:])
