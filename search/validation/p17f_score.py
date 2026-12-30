"""B protocol: original Python evaluator and independent frozen C++ replay."""
import csv, gzip, gc, time, json, os, subprocess, shutil
from pathlib import Path
from scoring import *
from storage import ROOT, read, save, write, validate, atomic, file_id, must, exclusive, PIN, STEPS, RUNS
from p17f_utils import log, load_manifest, verified_route, batch_path
from rsi.editor import asw
from rsi.insertion import ranked_directions

def compile_replay():
    exe=shutil.which("g++")
    must(exe is not None,"CPU evaluation requires g++ with OpenMP (no GPU needed)")
    with atomic(ROOT/"libreplay.so") as tmp:
        subprocess.run([exe,"-std=c++17","-O3","-ffp-contract=off","-fopenmp","-shared","-fPIC",
                        str(ROOT/"replay.cpp"),"-o",str(tmp)],check=True)

def build_features(eng,G,n):
    mon=Monitor(eng,G)
    d={f"{n}_{k}":getattr(mon,k) for k in ("a","ids","x","b","outcomes")}
    base=np.zeros((G,4,4))
    h0=base.copy()
    lengths=np.zeros((G,4,4,5,4))
    # Identical computation to P17-E features.py.
    for g in range(G):
        for s in range(4):
            base[g,s]=[c.base for c in eng.cases(g,s)]
            h0[g,s]=base[g,s]*(1-eng.out(g,s,H)[0]/100)
        for a in range(4):
            lengths[g,a]=h0[g,:,None,:]
            for e in ranked_directions(np.asarray(H),np.zeros((4,2)),eng.diag(g,a,H)):
                for s in range(4):
                    if s!=a:
                        lengths[g,a,s,e.feature]=base[g,s]*(1-eng.out(g,s,asw(e))[0]/100)
    d[f"{n}_base"]=base; d[f"{n}_lengths"]=lengths
    return d

def direct_controls(eng,n,out):
    from replay import cycles
    # Direct Python cross-check on first group/first training index, all four controls.
    for ix,(policy,arm) in enumerate((("all","R"),("all","F"),("random","R"),("random","F"))):
        yy=[]; zz=[]
        for st in states(n)[arm,policy,0]:
            vals=[]; loss=[]
            for metrics,detail in assess(eng,0,st,"recursive"):
                s=detail[3]; base=np.array([c.base for c in eng.cases(0,s)])
                vals.append(base*(1-eng.out(0,s,tuple(detail[-4:]))[0]/100))
                loss.append(metrics[1])
            yy.append(np.array(vals)[cycles].min(1).mean(0)); zz.append(np.mean(loss))
        np.testing.assert_allclose(np.mean(yy,0),out["lengths"][5+ix,0,0],atol=1e-11,rtol=0)
        np.testing.assert_allclose(np.mean(zz),out["original_delta"][2+ix,0,0],atol=1e-11,rtol=0)

def log_check(path, n, out, lo, G):
    from replay import cycles
    rows=[]
    with gzip.open(path,"rt",encoding="utf8",newline="") as f:
        reader=csv.DictReader(f)
        for row in reader:
            if int(row["step"])==n:
                q=len(rows); g,j,r=q//(33*24),(q//24)%33,q%24
                method="RSI" if j<16 else "no_history" if j==16 else "fixed"
                run=j if j<16 else -1 if j==16 else j-17
                must(int(row["group"])==lo+g and row["method"]==method and int(row["run"])==run and
                     tuple(int(row[k]) for k in ("a","b","c","d"))==ROLES[r],"Decision log order or role mismatch")
                rows.append([float(row[f"length{i}"]) for i in range(4)])
    must(len(rows)==G*33*24,"Incomplete decisions")
    a=np.asarray(rows).reshape(G,33,24,4)[:,:,cycles,:].min(3).mean(2).swapaxes(0,1)
    for s,r in [(slice(0,16),3),(slice(16,17),2),(slice(17,33),4)]:
        np.testing.assert_allclose(a[s],out["lengths"][r][:len(a[s])],atol=1e-11,rtol=0)

def score_one(data,xy,npy_path,log_path,key,lo,route_sha,code_sha,reference=False):
    from replay import run
    t=time.perf_counter()
    G=len(data["ids"])
    result={}; rawtiming={}
    with atomic(log_path) as tmp,gzip.open(tmp,"wt",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["step","group","method","run",*DETAIL,*METRIC,*[f"length{i}" for i in range(4)],*[f"G{i}" for i in range(4)]])
        for n in STEPS:
            then=time.perf_counter(); eng=engine_for(data,xy,n)
            old=[]
            for g in range(G):
                row,_=evaluate(eng,g,n,w,lo+g)
                old.append(row)
            old=np.asarray(old)
            z=build_features(eng,G,n)
            # Original P17-E run expects entries in old[STEPS.index(n)].
            z["old"]=np.broadcast_to(old,(3,*old.shape))
            out=run(n,z)
            if reference: direct_controls(eng,n,out)
            result[f"lengths{n}"]=out["lengths"]; result[f"original_delta{n}"]=out["original_delta"]
            result[f"first{n}"]=old[:,0,0,:,0].copy()
            rawtiming[str(n)]=time.perf_counter()-then
            del eng,z,old,out
            gc.collect()
    for n in STEPS:
        log_check(log_path,n,{"lengths":result[f"lengths{n}"]},lo,G)
    result.update(names=np.asarray(["DACT_best4","H0","no_history","R_gate","F_gate","R_all","F_all","R_random","F_random"]),
                  route_sha=np.array(route_sha),code_sha=np.array(code_sha),log_sha=np.array(file_id(log_path)),
                  seconds=np.array(time.perf_counter()-t),decision_rows=np.array(3*G*33*24),
                  timing=np.array([rawtiming[str(n)] for n in STEPS]))
    save(npy_path,key,**result)
    return result

def validate_scored(path,key,G,route_sha,code_sha,log_path):
    z=read(path,key)
    must(str(z["route_sha"])==route_sha and str(z["code_sha"])==code_sha and str(z["log_sha"])==file_id(log_path),
         "Mismatched scored batch")
    must(int(z["decision_rows"])==3*G*33*24,"Decision count invalid")
    for n in STEPS:
        L=z[f"lengths{n}"]; D=z[f"original_delta{n}"]; F=z[f"first{n}"]
        must(L.shape==(9,16,G,4) and D.shape==(6,16,G) and F.shape==(G,4),"Incorrect scored shape")
        must(np.isfinite(L).all() and np.isfinite(D).all() and np.isfinite(F).all() and (L>0).all() and
             (L<=L[0:1]+1e-10).all() and (F>=L[0,0]-1e-10).all(),"Scored validity failed")
    return z

def score_code():
    from storage import fingerprint
    paths=[ROOT/x for x in ("p17f_score.py","scoring.py","replay.py","replay.cpp","p17f_stats.py","protocol.json")]
    paths.extend(sorted((ROOT/"rsi").rglob("*.py")))
    return fingerprint(paths)
