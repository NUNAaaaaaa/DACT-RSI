"""Development data only. No DACT inference or official maps."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import hashlib, csv, gzip, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rsi.train import Dataset, schedule, step
from rsi.editor import Engine
from rsi.evaluate import subset, measure
from rsi.memory import initial
ROOT=Path(__file__).resolve().parent
SEED=271226
CHECK=(16,24,32,48,64)
STEPS=(100,500,1000)
def plan(i):
    s=i%8
    base=schedule(SEED,s,'standard')
    ids=base['groups']+[8*t+(s+4)%8 for t in range(32)]
    roles=[np.random.default_rng([SEED,s,t,111]).permutation(4).tolist() for t in range(1,65)]
    valid=np.random.default_rng([SEED,s,808]).permutation([g for g in range(256) if g%4!=s%4]).tolist()
    assert base['valid']==valid[:64] and base['roles']==roles[:32] and len(set(ids+valid))==256
    if i>=8:
        rng=np.random.default_rng([SEED,s,1701])
        order=rng.permutation(32).tolist()+(32+rng.permutation(32)).tolist()
        ids,roles=[ids[j] for j in order],[roles[j] for j in order]
    return dict(train=ids,roles=roles,validation=valid[:128],auxiliary=valid[128:])
def job(args):
    n,s,dest=args
    ref=json.loads((ROOT/'reference.json').read_bytes())
    ds=Dataset(ROOT/'input',n)
    eng=Engine(ds.load(plan(s)['train']))
    mon=subset(ds.db, range(256,272))
    other=subset(ds.db,plan(s)['auxiliary'])
    out=[]
    for i in (s,s+8):
        p=plan(i)
        for arm in ('R','F'):
            st=initial()
            log=[]
            mask=''
            orig=ref[f'{n}_{s}_{arm}']
            for t in range(0,64,4):
                old=st
                events=[]
                for k in range(t,t+4):
                    st,event,detail=step(eng,st,p['train'][k],p['roles'][k],arm=='F')
                    events.append(event)
                panel=subset(ds.db,p['validation'][2*t:2*t+8])
                change=measure(panel,st)-measure(panel,old)
                take=bool(change.mean()>1e-12)
                if not take: st=old
                mask+=str(int(take))
                r=t+4
                if i<8 and r<=32:
                    assert mask==orig['mask'][:r//4]
                    assert hashlib.sha256(st.save().encode()).hexdigest()==orig['states'][t//4]
                record=dict(round=r,events=events,delta=change.tolist(),take=take,mask=mask,state=st.save())
                if r in CHECK:
                    m,a=measure(mon,st),measure(other,st)
                    if i<8 and r==32:
                        assert abs(m.mean()-orig['monitor'])<1e-12 and abs(a.mean()-orig['auxiliary'])<1e-12
                    record.update(monitor=m.tolist(),auxiliary=a.tolist())
                    out.append(dict(steps=n,run=i,arm=arm,rounds=r,monitor=m.mean(),auxiliary=a.mean(),accepted_blocks=mask.count('1'),records=len(st.records)))
                log.append(record)
            with gzip.open(dest/f'{n}_{i}_{arm}.json.gz','wt',encoding='utf8') as f:
                json.dump(dict(steps=n,run=i,arm=arm,plan=p,log=log),f,separators=(',',':'),allow_nan=False)
    print(n,s,'OK',flush=True)
    return out
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--output',type=Path,default=ROOT/'replay')
    args=parser.parse_args()
    path=args.output
    dest=path/'logs'
    dest.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=[row for chunk in pool.map(job,[(n,s,dest) for n in STEPS for s in range(8)]) for row in chunk]
    assert len(rows)==480
    write(path/'runs.csv',rows)
    print('All 384 baseline states and 48 endpoint score pairs matched.')
