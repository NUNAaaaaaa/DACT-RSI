"""分别统计两个测试集。重采样时保留训练顺序的配对关系。"""
import numpy as np
from pathlib import Path
import csv, json, hashlib
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'output'
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,items):
    dest=OUT/'tables'
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)
def require(x,label):
    if not x:raise ValueError(label)
def check_files():
    lines=(ROOT/'data.sha256').read_text().splitlines()
    for ln in lines:
        digest,p=ln.split('  ',1)
        require(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==digest,p)
    return len(lines)
def paired(v):
    require(v.shape[-2]==16,'16 orders required')
    return (v[...,:8,:]+v[...,8:,:])/2
def ci(d,reps=10000):
    # 同一组训练材料的两种顺序作为一对，地图按组抽样。
    d=paired(d)
    k,h,w=d.shape
    rng=np.random.default_rng(271243)
    draws=[]
    for start in range(0,reps,128):
        n=min(128,reps-start)
        a=rng.multinomial(h,np.full(h,1/h),size=n)/h
        b=rng.multinomial(w,np.full(w,1/w),size=n)/w
        draws.append(((a@d)*b).sum(-1))
    return np.quantile(np.concatenate(draws,1),[.025,.975],axis=1).T
def gains(L):
    require(np.isfinite(L).all() and (L>0).all(),'invalid length')
    return 100*(1-L/L[0])
def summarize(full=False, dev_dir=None, fresh=False, save_audit=True):
    dev_dir = dev_dir or DATA/'dev'
    if fresh and (not full or DATA == ROOT/'data'):
        raise ValueError('New evaluation requires separate live inputs and interval recomputation')
    audit={'source':'search_outputs' if fresh else 'archive',
           'checked_files':sum(p.is_file() for p in DATA.rglob('*')) if fresh else check_files(),'intervals':'recomputed' if full else 'archived'}
    methods=[];effects=[];order=[];development=[]
    for cohort in ('E','F'):
        root=DATA/cohort
        ref=rows(root/'effects.csv')
        meta=json.loads(((DATA/'D' if cohort=='E' else root)/'manifest.json').read_text())
        require(sorted(np.ravel(meta['ids']))==list(range(10000)),'map IDs')
        for step in (100,500,1000):
            with np.load(root/f'paired_{step}.npz',allow_pickle=False) as f:
                L,D=f['lengths'],f['original_delta']
                names=list(map(str,f['names']))
                require(f['manifest'].item()==meta['id'],'wrong source')
                require(names==['DACT_best4','H0','no_history','R_gate','F_gate','R_all','F_all','R_random','F_random'],'method order')
                require(L.shape==(9,16,2500,4) and D.shape==(6,16,2500),'array dimensions')
                require((L<=L[0]+1e-10).all(),'non-improvement violation')
                G=gains(L)
                for r in rows(root/'methods.csv'):
                    if r.get('sample','all')!='all' or int(r['steps'])!=step:continue
                    k=r['method']
                    if k=='DACT_first':
                        l=f['first'];g=100*(1-l/L[0,0])
                    else:l=L[names.index(k)];g=G[names.index(k)]
                    np.testing.assert_allclose([l.mean(),g.mean()],[float(r['length']),float(r['pct_vs_best4'])],rtol=0,atol=1e-12)
                    methods.append(dict(cohort=cohort,steps=step,method=k,length=l.mean(),pct_vs_best4=g.mean()))
            for sample,skip in ([('all',0),('no_known_use',108)] if cohort=='E' else [('all',0)]):
                sub=[r for r in ref if r.get('sample','all')==sample and int(r['steps'])==step]
                M={'B':dict(zip(names,G.mean(-1))),'original':dict(zip(names[3:],D))}
                diffs=[]
                for r in sub:
                    a,b=r['contrast'].split(' - ')
                    mat=M[r['protocol']]
                    diffs.append((mat[a]-mat[b])[:,skip:])
                bounds=ci(np.stack(diffs)) if full else [(float(r['low95']),float(r['high95'])) for r in sub]
                for r,v,(lo,hi) in zip(sub,diffs,bounds):
                    a,b=r['contrast'].split(' - ')
                    run=v.mean(1)
                    np.testing.assert_allclose([v.mean(),lo,hi,run[:8].mean(),run[8:].mean()],[float(r[k]) for k in ['pp','low95','high95','original8_pp','permuted8_pp']],rtol=0,atol=1e-12)
                    counts=['']*3
                    if r['protocol']=='B':
                        d=(L[names.index(b),:,skip:]-L[names.index(a),:,skip:]).mean(0)
                        counts=[int((d>1e-10).sum()),int((abs(d)<=1e-10).sum()),int((d< -1e-10).sum())]
                        if cohort=='F':require(counts==[int(r[t]) for t in ('map_wins','map_ties','map_losses')],'map counts')
                        if a=='R_gate' and b=='F_gate' and skip==0:
                            pairs=paired(v).mean(-1)
                            for i,m in enumerate(pairs):
                                order.append(dict(cohort=cohort,steps=step,pair=i+1,original=run[i],permuted=run[8+i],mean=m,leave_out=(pairs.sum()-m)/7))
                    primary=cohort=='F' and step==1000 and r['protocol']=='B' and r['contrast']=='R_gate - F_gate'
                    effects.append(dict(cohort=cohort,sample=sample,steps=step,protocol=r['protocol'],contrast=r['contrast'],primary=int(primary),pp=v.mean(),low95=lo,high95=hi,win=counts[0],tie=counts[1],loss=counts[2],run_wins=int((run>1e-12).sum())))
            print(cohort,step,'OK',flush=True)
    source=rows(dev_dir/'runs.csv')
    for r in rows(dev_dir/'summary.csv'):
        n,t=int(r['steps']),int(r['rounds'])
        part=[q for q in source if int(q['steps'])==n and int(q['rounds'])==t]
        require(len(part)==32,'missing development data')
        R,F=[np.mean([float(q['monitor']) for q in part if q['arm']==arm]) for arm in 'RF']
        np.testing.assert_allclose(R-F,float(r['mean16']),atol=1e-12,rtol=0)
        development.append(dict(steps=n,rounds=t,RSI=R,fixed=F,pp=R-F,low95=float(r['lo95']),high95=float(r['hi95'])))
    require((len(methods),len(effects),len(order),len(development),sum(e['primary'] for e in effects))==(57,174,48,15,1),'coverage')
    for name,items in zip(['methods','effects','orders','development'],[methods,effects,order,development]):write(name+'.csv',items)
    audit.update(methods=len(methods),comparisons=len(effects),primary=next(r for r in effects if r['primary']),status='PASS')
    if save_audit:
        (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    return methods,effects,order,development
