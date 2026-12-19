"""Compare complete layer-indexed route logs independent of position order."""
from pathlib import Path
import sys
def get(p):
    rows={}
    for line in Path(p).read_text().splitlines():
        if not line.startswith('route '): continue
        _,pos,layer,*weights=line.split()
        k=int(pos),int(layer)
        assert k not in rows
        rows[k]={int(s.split('@')[0]):float(s.split('@')[1]) for s in weights}
        assert len(weights)==6 and all(0<=i<384 and 0<=w<=1.50001 for i,w in rows[k].items())
        assert len(rows[k])==6 and abs(sum(rows[k].values())-1.5)<2e-5
    assert rows and set(rows)=={(i,j) for i in range(len(rows)//40) for j in range(40)}
    return rows
def compare(x,y):
    a,b=get(x),get(y)
    assert a.keys()==b.keys()
    diff=[k for k in sorted(a) if a[k].keys()!=b[k].keys()]
    print('routes',x,y,'matched sets',len(a)-len(diff),'of',len(a),'first mismatch',diff[:1],
          'common selections',sum(len(a[k].keys()&b[k].keys()) for k in a),'of',6*len(a),
          'mean L1 weight delta',sum(abs(a[k].get(i,0)-b[k].get(i,0)) for k in a for i in a[k].keys()|b[k].keys())/len(a))
if __name__=='__main__':
    for other in sys.argv[2:]: compare(sys.argv[1],other)
