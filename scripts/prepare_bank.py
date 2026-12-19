"""Only an explicit, frozen training split is eligible for peer placement.

Usage: prepare_bank.py <4|8|16|24>
  Verifies data/logs/frozen-chat.json against the frozen {math,json}
  training split, then writes experiments/profile-1214.txt (cwd)
  listing the top-ranked experts for that many GiB."""
from pathlib import Path
import os
DATA = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
import sys,json,hashlib
from pin_transfer import freeze,inventory
from trace_admit import EXPERT,GIB
def prepare(path,gib):
    if gib not in (4,8,16,24): raise ValueError('unexpected bank size')
    trained=json.loads(Path(path).read_text())
    if trained!=freeze(['math','json']): raise ValueError('unexpected training data')
    keys=[key for key,n in trained['rank'][:gib*GIB//(EXPERT+8+64)]]
    base=inventory()
    if len(keys)!=len(set(keys)) or not all(0<=k<40*384 and divmod(k,384) not in base for k in keys):
        raise ValueError('invalid or overlapping placement')
    return ''.join(f'{k}\n' for k in keys).encode('ascii')
if __name__=='__main__':
    data=prepare(str(DATA/'logs'/'frozen-chat.json'),int(sys.argv[1]))
    digest=hashlib.sha256(data).hexdigest()
    out=Path('experiments/profile-1214.txt')
    if not out.exists() or out.read_bytes()!=data:
        temp=out.with_suffix('.new')
        with temp.open('xb') as f:f.write(data)
        temp.replace(out)
    print(digest)
