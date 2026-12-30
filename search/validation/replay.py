from scoring import *
from storage import ROOT
from rsi.insertion import NAMES
from rsi.evaluate import vec
from rsi.memory import CAP
import ctypes as ct
from pathlib import Path
cycles=[[ROLES.index(r[t:]+r[:t]) for t in range(4)] for r in ROLES if r[0]==0]
assert sorted(sum(cycles,[]))==list(range(24))
calc=ct.CDLL(str(ROOT/'libreplay.so')).calc
calc.argtypes=[ct.c_int]*2+[ct.c_void_p]*13
calc.restype=None
def run(n,z):
    st=states(n)
    labels=['DACT_best4','H0','no_history','R_gate','F_gate','R_all','F_all','R_random','F_random']
    order=[initial()]
    groups={}
    for p in ['gate','all','random']:
        for arm in 'RF':
            groups[arm+'_'+p]=[]
            for i in range(16):
                q=st[arm,p,i]
                groups[arm+'_'+p].append(slice(len(order),len(order)+len(q)))
                order.extend(q)
    names=[a+d for a in NAMES for d in '-+']
    off=[0];hist=[]
    for state in order:
        for name in names:
            hist.extend([*vec(r.situation),np.clip(r.outcome,-CAP,CAP)] for r in state.records if r.situation.direction==name)
            off.append(len(hist))
    get=lambda k:z[f'{n}_{k}']
    base=get('base')
    L=get('lengths')
    G=len(base)
    best=base.min(axis=1)
    h0=L[:,0,:,4,:].min(1)
    y=np.zeros((len(order),G,9))
    args=[get('a'),get('ids'),get('x'),get('b'),get('outcomes'),base,L,np.exp(np.array([s.memory for s in order])),off,hist,ROLES,cycles,y]
    buf=[np.ascontiguousarray(v,dtype=np.int32 if j in (1,8,10,11) else np.float64) for j,v in enumerate(args)]
    assert buf[-1] is y and buf[8][-1]==len(hist) and buf[8].size==len(order)*8+1
    assert get('ids').min()>=0 and get('ids').max()<8
    calc(G,len(order),*[a.ctypes.data for a in buf])
    old=z['old'][STEPS.index(n)]
    assert np.isfinite(y).all()
    res={k:np.array([y[sl].mean(0) for sl in indices]) for k,indices in groups.items()}
    for j,a in [(4,res['R_gate']),(6,res['F_gate']),(5,y[0:1])]:
        orig=old[:,j].transpose(1,0,2,3)[:len(a)]
        np.testing.assert_allclose(a[:,:,5:],orig[:,:,:,0],atol=1e-10,rtol=0)
        np.testing.assert_allclose(a[:,:,0],(orig[:,:,:,1]-old[:,3,0,:,1]).mean(-1),atol=1e-10,rtol=0)
    np.testing.assert_allclose(best,old[:,2,0,:,0],atol=1e-11)
    lengths=np.array([np.broadcast_to(t,(16,G,4)) for t in [best,h0,y[0,:,1:5]]]+[res[k][:,:,1:5] for k in labels[3:]])
    assert (lengths<=best+1e-10).all()
    return dict(names=np.asarray(labels),lengths=lengths,original_delta=np.stack([res[k][:,:,0] for k in labels[3:]]))
