import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np, json, csv,sys
ROOT=Path(__file__).resolve().parent
p=ROOT/'results'
use_gpu='--cuda' in sys.argv
if use_gpu:
    import torch
    assert torch.cuda.is_available()
def intervals(d):
    d=(d[:,:8]+d[:,8:])/2
    k,h,w=d.shape
    rng=np.random.default_rng(271243)
    if use_gpu:
        x=torch.as_tensor(d,device="cuda",dtype=torch.float64)
    draws=[]
    for start in range(0,10000,128):
        n=min(128,10000-start)
        a=rng.multinomial(h,np.full(h,1/h),size=n)/h
        b=rng.multinomial(w,np.full(w,1/w),size=n)/w
        if use_gpu:
            a,b=[torch.as_tensor(t,device="cuda",dtype=torch.float64) for t in (a,b)]
            val=((a@x)*b).sum(-1).cpu().numpy()
        else:val=((a@d)*b).sum(-1)
        draws.append(val)
    return np.quantile(np.concatenate(draws,axis=1),[.025,.975],axis=1).T
def save(name,rows):
    with (p/(name+('_cuda' if use_gpu else '')+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        t=csv.writer(f);t.writerows(rows)
effects=[['sample','steps','protocol','contrast','pp','low95','high95','positive_runs','tie_runs','negative_runs','original8_pp','permuted8_pp']]
methods=[['sample','steps','method','length','pct_vs_best4']]
for n in (1000,100,500):
    if "--wait" in sys.argv:
        import time,zipfile
        while not (p/f"paired_{n}.npz").is_file() or not zipfile.is_zipfile(p/f"paired_{n}.npz"): time.sleep(1)
    with np.load(p/f'paired_{n}.npz') as f:
        names=list(f['names']);L=f['lengths'];D=f['original_delta']
    for tag,skip in [('all',0),('no_known_use',108)]:
        lengths=L[:,:,skip:]
        gain=100*(1-lengths/lengths[0])
        for k,l,g in zip(names,lengths,gain):methods.append([tag,n,k,l.mean(),g.mean()])
        m=dict(zip(names,gain.mean(-1)))
        original=dict(zip(names[3:],D[:,:,skip:]))
        contrasts={}
        for protocol,table in [('B',m),('original',original)]:
            for first,second in [('R_gate','F_gate'),('R_gate','R_all'),('R_gate','R_random'),('F_gate','F_all'),('F_gate','F_random'),('R_all','F_all'),('R_random','F_random'),('R_gate','DACT_best4'),('H0','DACT_best4'),('R_gate','H0'),('R_gate','no_history'),('no_history','H0')]:
                if second in table:contrasts[protocol,first+' - '+second]=table[first]-table[second]
        arr=np.stack(list(contrasts.values()))
        for (protocol,k),v,(lo,hi) in zip(contrasts,arr,intervals(arr)):
            r=v.mean(-1)
            effects.append([tag,n,protocol,k,v.mean(),lo,hi,int(sum(r>1e-12)),int(sum(abs(r)<=1e-12)),int(sum(r< -1e-12)),r[:8].mean(),r[8:].mean()])
        print(tag,n,flush=True)
        save('effects',effects);save('methods',methods)
