import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from scoring import *
from storage import read_inputs,read,ROOT,validate,file_id
from concurrent.futures import ProcessPoolExecutor
from rsi.editor import asw
from rsi.insertion import ranked_directions
import sys,gc
def init():
    global xy,groups,cfg
    xy,groups=read_inputs()
    cfg=json.loads((ROOT/'formal/manifest.json').read_bytes())
    assert cfg['mode']=='formal' and np.array_equal(cfg['ids'],groups) and cfg['training_runs']==16
def job(i):
    dest=ROOT/f"cache/b{i:04}.npz"
    p=ROOT/f"formal/b{i:04}"
    key=cfg['id']+'-'+str(i)
    lo,hi=cfg['batches'][i]
    data=read(p/'routes.npz',key)
    validate(data,groups[lo:hi],xy)
    old=read(p/'scores.npz',key)
    assert str(old['routes'])==file_id(p/'routes.npz')
    if dest.exists():
        with np.load(dest) as z:assert z['key']==key
        return
    d={'key':key,'old':old['values']}
    for n in STEPS:
        eng=engine_for(data,xy,n)
        mon=Monitor(eng,hi-lo)
        for k in ['a','ids','x','b','outcomes']:d[f'{n}_{k}']=getattr(mon,k)
        # base and H0 lengths per route, then post-edit lengths by diagnostic and measurement route
        base=np.zeros((hi-lo,4,4))
        h0=base.copy()
        lengths=np.zeros((hi-lo,4,4,5,4))
        for g in range(hi-lo):
            for s in range(4):
                base[g,s]=[c.base for c in eng.cases(g,s)]
                h0[g,s]=base[g,s]*(1-eng.out(g,s,H)[0]/100)
            for a in range(4):
                lengths[g,a]=h0[g,:,None,:]
                for e in ranked_directions(np.asarray(H),np.zeros((4,2)),eng.diag(g,a,H)):
                    for s in range(4):
                        if s!=a:lengths[g,a,s,e.feature]=base[g,s]*(1-eng.out(g,s,asw(e))[0]/100)
        d[f'{n}_base']=base
        d[f'{n}_lengths']=lengths
        del mon,eng
        gc.collect()
    np.savez(dest,**d)
    print(i,flush=True)
if __name__=='__main__':
    (ROOT/'cache').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1]),initializer=init) as pool:
        list(pool.map(job,range(len(json.loads((ROOT/'formal/manifest.json').read_bytes())['batches']))))
