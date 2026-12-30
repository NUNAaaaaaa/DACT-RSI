from features import *
from rsi.evaluate import assess
import itertools
def check(i):
    p=ROOT/f'formal/b{i:04}'
    key=cfg['id']+'-'+str(i)
    lo,hi=cfg['batches'][i]
    raw=read(p/'routes.npz',key)
    rows=read(p/'scores.npz',key)
    assert file_id(p/'decisions.csv.gz')==str(rows['log'])
    with gzip.open(p/'decisions.csv.gz','rt') as f:
        next(f)
        L=np.array([[float(x) for x in row.rstrip().rsplit(',',8)[1:5]] for row in f]).reshape(3,hi-lo,33,24,4)
    # All rotations of each ordering form one four-way selection.
    cycles=[[ROLES.index(r[t:]+r[:t]) for t in range(4)] for r in ROLES if r[-1]==0]
    M=L[:,:,:,cycles,:].min(4).mean(3).swapaxes(1,2)
    for j,n in enumerate(STEPS):
        b=BL[n][:,:,lo:hi]
        np.testing.assert_allclose(M[j,:16],b[3],atol=1e-11,rtol=0)
        np.testing.assert_allclose(M[j,16],b[2,0],atol=1e-11,rtol=0)
        np.testing.assert_allclose(M[j,17:],b[4],atol=1e-11,rtol=0)
    return hi-lo
if __name__=='__main__':
    init()
    import features
    cfg=features.cfg
    BL={};orig={}
    for n in STEPS:
        with np.load(ROOT/f'results/paired_{n}.npz') as f:
            BL[n]=f['lengths'];orig[n]=f['original_delta']
            assert str(f['manifest'])==cfg['id']
    import multiprocessing as mp
    with mp.get_context('fork').Pool(5) as pool:
        assert sum(pool.map(check,range(len(cfg['batches']))))==2500
    print('PASS: 5940000 logged decisions across all batches',flush=True)
    # Direct Python replay of control policies for one group and one training order.
    for j,n in enumerate(STEPS):
        data=read(ROOT/'formal/b0000/routes.npz',cfg['id']+'-0')
        eng=engine_for(data,features.xy,n)
        cycles=[[ROLES.index(r[t:]+r[:t]) for t in range(4)] for r in ROLES if r[-1]==0]
        for idx,(policy,arm) in enumerate(itertools.product(['all','random'],'RF')):
            yy=[];zz=[]
            for st in states(n)[arm,policy,0]:
                vals=[];loss=[]
                for m,detail in assess(eng,0,st,'recursive'):
                    s=detail[3]
                    base=np.array([c.base for c in eng.cases(0,s)])
                    vals.append(base*(1-eng.out(0,s,tuple(detail[-4:]))[0]/100))
                    loss.append(m[1])
                yy.append(np.array(vals)[cycles].min(1).mean(0));zz.append(np.mean(loss))
            np.testing.assert_allclose(np.mean(yy,0),BL[n][5+idx,0,0],atol=1e-11,rtol=0)
            np.testing.assert_allclose(np.mean(zz),orig[n][2+idx,0,0],atol=1e-11,rtol=0)
        print(n,'all and random reference PASS',flush=True)
