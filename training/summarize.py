from review import *
import sys
path=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
data={}
for f in sorted((path/'logs').glob('*.json.gz')):
    d=json.loads(gzip.decompress(f.read_bytes()))
    n,i,arm=d['steps'],d['run'],d['arm']
    assert d['plan']==plan(i)
    for x in d['log']:
        if x['round'] in CHECK:
            data[n,i,arm,x['round']]=x
assert len(data)==480
def matrix(n,r,arm,metric):
    return np.array([data[n,i,arm,r][metric] for i in range(16)])
def stats(x):
    # The two orders of a schedule travel together. Groups are shared on monitor only.
    p=(x[:8]+x[8:])/2
    rng=np.random.default_rng(271243)
    u=rng.multinomial(8,[1/8]*8,size=10000)/8
    v=rng.multinomial(16,[1/16]*16,size=10000)/16
    return np.quantile(((u@p)*v).sum(axis=1),[.025,.975])
rows=[]
for n in STEPS:
    for r in CHECK:
        R,F=[matrix(n,r,a,'monitor') for a in 'RF']
        x=R-F
        aux=matrix(n,r,'R','auxiliary')-matrix(n,r,'F','auxiliary')
        y=x.mean(1)
        y0=matrix(n,32,'R','monitor')-matrix(n,32,'F','monitor')
        lo,hi=stats(x)
        dl,dh=stats(x-y0)
        rows.append(dict(steps=n,rounds=r,original8=y[:8].mean(),permuted8=y[8:].mean(),mean16=y.mean(),lo95=lo,hi95=hi,positive8=int((y[:8]>1e-12).sum()),positive16=int((y>1e-12).sum()),tied16=int((abs(y)<=1e-12).sum()),sd8=y[:8].std(ddof=1),sd16=y.std(ddof=1),median16=np.median(y),order_sign_flips=int((y[:8]*y[8:]<0).sum()),mean_abs_order_change=abs(y[:8]-y[8:]).mean(),aux16=aux.mean(),R=R.mean(),F=F.mean(),R_aux=matrix(n,r,'R','auxiliary').mean(),F_aux=matrix(n,r,'F','auxiliary').mean(),vs32=(x-y0).mean(),vs32_lo=dl,vs32_hi=dh))
        print(n,r,' '.join(f'{v*1e3:+.4f}' for v in [*list(rows[-1].values())[2:7],aux.mean(),R.mean(),F.mean(),matrix(n,r,'R','auxiliary').mean()]),'wins',sum(y>1e-12),'ties',sum(abs(y)<=1e-12),'flips',sum(y[:8]*y[8:]<0))
write(path/'summary.csv',rows)
