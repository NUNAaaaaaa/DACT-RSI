"""P17-E paired bootstrap on P17-F only; no old-subset special handling."""
import csv, json, time
import numpy as np
from pathlib import Path
from storage import atomic, write, must
from p17f_utils import log

NAMES=["DACT_best4","H0","no_history","R_gate","F_gate","R_all","F_all","R_random","F_random"]
B_CONTRASTS=[("R_gate","F_gate"),("R_gate","DACT_best4"),("H0","DACT_best4"),
             ("R_gate","H0"),("R_gate","no_history"),("F_gate","no_history"),("no_history","H0"),
             ("R_gate","R_all"),("R_gate","R_random"),("F_gate","F_all"),("F_gate","F_random"),
             ("R_all","F_all"),("R_random","F_random")]
O_CONTRASTS=[("R_gate","F_gate"),("R_gate","R_all"),("R_gate","R_random"),("F_gate","F_all"),
             ("F_gate","F_random"),("R_all","F_all"),("R_random","F_random")]

def intervals(d,draws=10000):
    # Direct P17-E formulation. Re-initialization supplies identical indices for each contrast.
    must(d.ndim==3 and d.shape[1]==16,"Expected 16 matched orders")
    d=(d[:,:8]+d[:,8:])/2
    k,h,w=d.shape
    rng=np.random.default_rng(271243); result=[]
    for start in range(0,draws,128):
        n=min(128,draws-start)
        a=rng.multinomial(h,np.full(h,1/h),size=n)/h
        b=rng.multinomial(w,np.full(w,1/w),size=n)/w
        result.append(((a@d)*b).sum(-1))
    return np.quantile(np.concatenate(result,axis=1),[.025,.975],axis=1).T

def table(path,rows):
    with atomic(path) as tmp,tmp.open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows(rows)

def summarize(dest,parts,cfg,selftest=False):
    dest.mkdir(parents=True,exist_ok=True)
    methods=[["dataset","steps","method","length","pct_vs_best4"]]
    effects=[["dataset","steps","protocol","contrast","role","pp","low95","high95",
              "positive_runs","tie_runs","negative_runs","original8_pp","permuted8_pp","map_wins","map_ties","map_losses"]]
    orders=[["steps","mean_pair","group","delta_pp"]]
    tag="CHECK_ONLY" if selftest else "P17F_new_uniform_10000"
    primary=None
    for n in (1000,100,500):
        L=np.concatenate([z[f"lengths{n}"] for z in parts],axis=2)
        D=np.concatenate([z[f"original_delta{n}"] for z in parts],axis=2)
        F=np.concatenate([z[f"first{n}"] for z in parts],axis=0)
        G=L.shape[2]; must(selftest or G==2500,"Need all 2500 groups")
        must(L.shape==(9,16,G,4) and D.shape==(6,16,G),"Concatenation invalid")
        with atomic(dest/f"paired_{n}.npz") as tmp,tmp.open("wb") as f:
            np.savez_compressed(f,names=np.asarray(NAMES),lengths=L,original_delta=D,first=F,manifest=cfg["id"])
        gain=100*(1-L/L[0])
        for name,l,g in zip(NAMES,L,gain): methods.append([tag,n,name,l.mean(),g.mean()])
        methods.append([tag,n,"DACT_first",F.mean(),(100*(1-F/L[0,0])).mean()])
        m=dict(zip(NAMES,gain.mean(-1)))
        orig=dict(zip(NAMES[3:],D))
        desc=[]; diffs=[]; counts=[]
        for protocol,t,contrasts in (("B",m,B_CONTRASTS),("original",orig,O_CONTRASTS)):
            for a,b in contrasts:
                v=t[a]-t[b]; desc.append((protocol,a,b)); diffs.append(v)
                if protocol=="B":
                    delta=(L[NAMES.index(b)]-L[NAMES.index(a)]).mean(0)
                    counts.append((int((delta>1e-10).sum()),int((abs(delta)<=1e-10).sum()),int((delta< -1e-10).sum())))
                else: counts.append(("","",""))
        Diffs=np.stack(diffs)
        ci=intervals(Diffs,draws=10000)
        for (protocol,a,b),v,(lo,hi),count in zip(desc,Diffs,ci,counts):
            r=v.mean(-1); is_primary=(protocol=="B" and n==1000 and a=="R_gate" and b=="F_gate")
            role="primary" if is_primary else "descriptive"
            effects.append([tag,n,protocol,a+" - "+b,role,v.mean(),lo,hi,int(sum(r>1e-12)),int(sum(abs(r)<=1e-12)),int(sum(r< -1e-12)),r[:8].mean(),r[8:].mean(),*count])
            if protocol=="B" and a=="R_gate" and b=="F_gate":
                pairs=((v[:8]+v[8:])/2).mean(-1)
                for i,delta in enumerate(pairs): orders.append([n,"paired",i,float(delta)])
                orders.append([n,"original8","all",float(r[:8].mean())]); orders.append([n,"permuted8","all",float(r[8:].mean())])
            if is_primary:
                primary=dict(steps=n,contrast="R_gate - F_gate",pp=float(v.mean()),low95=float(lo),high95=float(hi),
                             positive_runs=int(sum(r>1e-12)),negative_runs=int(sum(r< -1e-12)),map_wins=count[0],map_ties=count[1],map_losses=count[2])
        log(f"统计 {n} 步，{G} 组")
    must(primary is not None,"Missing primary")
    table(dest/"methods.csv",methods);table(dest/"effects.csv",effects);table(dest/"order_effects.csv",orders)
    primary["status"]="CHECK_ONLY" if selftest else "positive_evidence" if primary["low95"]>0 else "negative_evidence" if primary["high95"]<0 else "inconclusive"
    write(dest/"primary.json",primary)
    lang={"positive_evidence":"独立同分布新集提供额外正向证据","negative_evidence":"独立新集支持完整 RSI 相对固定采集表现降低","inconclusive":"区间包含零，额外收益的独立证据不足","CHECK_ONLY":"仅旧图自检；不用于科研结论"}[primary["status"]]
    with atomic(dest/"P17F_analysis.md") as tmp:
        tmp.write_text(f"""# P17-F {'自检（非正式）' if selftest else '独立同分布验证'}
 
主对照：1,000 步，B 方案 R_gate − F_gate。逐图缩短率差（百分点） {primary['pp']:+.9f}，95% CI [{primary['low95']:+.9f}, {primary['high95']:+.9f}]。

判定：{lang}。不推断两方法等效，不声称未检验的分布泛化。其他搜索预算和消融均为描述性（未校正区间）。

P17F 是新随机均匀地图，不是 DACT 官方数据；原 P17-D/E 结果独立保留。参照 methods.csv、effects.csv、order_effects.csv，采用相同四路缓存。插入不劣保证不能替代递归采集贡献检验；时间成本另见 timing.csv。
""",encoding="utf8")
    return primary
