"""Count FP8 Engram rows actually loaded by per-layer prompt reuse.

Embedding vectors are loaded before reuse starts. The two independent
tables are read *inside* it. Each distinct row uses 256 payload bytes and
eight scale bytes. No prompt row remains pinned during subsequent decode.
"""
from pathlib import Path
from functools import lru_cache
import re,hashlib,json
@lru_cache(maxsize=1)
def metadata():
    folder=Path(__file__).resolve().parents[1]/'experiments/meta'
    def load(name,digest):
        raw=(folder/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError(name)
        return json.loads(raw)
    return (load('engram.json','6f74a54074b37d7d99ef737ba8ace4e2cf1e6a03c0a3a826b7e987c74f0fe315'),
            load('dsv41_token_map.json','261d60496f8546ea0f7712ccd2965dc7f3222d1ef05269cb5a8390b3028ba3e9'))

def rows(tokens):
    meta,token_map=metadata()
    if not tokens or any(t<0 or t>=len(token_map) or t==129264 for t in tokens):
        raise ValueError('invalid token')
    pad=token_map[meta['pad']]
    for i in range(len(tokens)):
        ids=[]
        for t in tokens[max(0,i-3):i+1][::-1]:
            if token_map[t]<0:break
            ids.append(token_map[t])
        ids+= [pad]*(4-len(ids))
        for index,multipliers in enumerate(meta['multipliers']):
            h=0
            for order,(x,m) in enumerate(zip(ids,multipliers)):
                h^=(x*m)&((1<<64)-1)
                if order==0:continue
                for head in range(8):
                    c=(order-1)*8+head
                    yield index,meta['offsets'][index][c]+h%meta['primes'][index][c]

def credit(raw,n):
    ids=list(map(int,re.search(r'prompt=([0-9,]+) greedy n=',raw)[1].rstrip(',').split(',')))
    if n!=len(ids) or n>1024 or 'prefill_mode=official' not in raw:raise ValueError('layout')
    return 264*(n*48-len(set(rows(ids))))
