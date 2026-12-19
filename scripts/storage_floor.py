"""Necessary conditions using observed software reads and scan rate, not hardware ceilings."""
import json,re,sys
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
manifest={f['rfilename']:f['size'] for f in json.load(open(DATA/'logs'/'authoritative.json'))['siblings']}
scans={}
for path in (DATA/'logs').glob('hash-*.log'):
    for line in path.read_text().splitlines():
        if line.startswith('model-'):
            name,sha,sec=line.split()
            scans[name]=float(sec)
bw=sum(manifest[k] for k in scans)/sum(scans.values())
print('scan hash+read MB/s',bw/1e6,'payloads',len(scans))
for target in [1,3,10,20,30,40,50,70]:
    budget=bw/target
    print('target',target,'cold_MB_per_accepted_token',round(budget/1e6,4),
          'max_cold_native_experts',round(budget/18800640,5),'min_hot_fraction_if_plain',round(1-budget/4512153600,7))
for path in sys.argv[1:]:
    raw=Path(path).read_text()
    assert raw.count('guard exit=0')>=1
    rows=re.findall('^cache .*?source=(\\d+) ',raw,re.M)
    intervals=[(int(i),int(t),float(s)) for i,t,s in re.findall('^output (\\d+) id=(\\d+) seconds=([0-9.]+)',raw,re.M)]
    assert len(rows)==len(intervals)>1
    last=len(rows)-1-(intervals[-1][1]==1)
    if not last: continue
    cold=(int(rows[last])-int(rows[0]))/last
    print(path,'visible intervals',last,'source_MB_per_decode',cold/1e6,
          'min_GBps_at_50',cold*50/1e9,'min_GBps_at_70',cold*70/1e9,
          'actual_TPS',last/sum(t[2] for t in intervals[1:last+1]))
