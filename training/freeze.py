"""Freeze the 32-round gate and matched controls for each order."""
from review import *
from functools import lru_cache
from itertools import combinations
import sys,math,time
def freeze(task):
    n,s,path,out=task
    ds=Dataset(ROOT/'input',n)
    eng=Engine(ds.load(plan(s)['train']))
    mon=subset(ds.db,range(256,272))
    aux=subset(ds.db,plan(s)['auxiliary'])
    for i in (s,s+8):
        p=plan(i)
        states,rows,events=[],[],[]
        for arm in 'RF':
            log=json.loads(gzip.decompress((path/'logs'/f'{n}_{i}_{arm}.json.gz').read_bytes()))['log'][7]
            gate=log['mask']
            @lru_cache(None)
            def advance(prefix):
                old=initial() if not prefix else advance(prefix[:-1])[int(prefix[-1])]
                st=old
                count=0
                for t in range(len(prefix)*4,len(prefix)*4+4):
                    st,ev,_=step(eng,st,p['train'][t],p['roles'][t],arm=='F')
                    events.append(dict(arm=arm,prior='p'+prefix,round=t+1,**ev))
                    count+=len(json.loads(ev['updates']))
                return old,st,count
            def evaluate(mask,policy):
                nc=0
                for j,k in enumerate(mask):
                    z=advance(mask[:j])
                    st=z[int(k)]
                    nc+=z[2]
                m=measure(mon,st).mean()
                a=measure(aux,st).mean()
                if policy=='gate':
                    assert log['state']==st.save()
                    assert m==np.mean(log['monitor']) and a==np.mean(log['auxiliary'])
                rows.append(dict(steps=n,seed=i,arm=arm,policy=policy,mask='m'+mask,kept=4*mask.count('1'),candidates=nc,retained_records=len(st.records),monitor=m,auxiliary=a))
                states.append(dict(arm=arm,policy=policy,mask='m'+mask,state=st.save()))
            evaluate(gate,'gate')
            evaluate('1'*8,'all')
            for choice in combinations(range(8),gate.count('1')):
                evaluate(''.join(str(int(t in choice)) for t in range(8)),'random')
            advance.cache_clear()
        write(out/f'paths_{n}_{i}.csv',rows)
        (out/f'trace_{n}_{i}.json.gz').write_bytes(gzip.compress(json.dumps(dict(events=events,states=states),separators=(',',':')).encode(),mtime=0))
        print(n,i,len(states),flush=True)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    path=Path(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        list(pool.map(freeze,[(n,s,path,out) for n in STEPS for s in range(8)]))
