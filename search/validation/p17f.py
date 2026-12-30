#!/usr/bin/env python3
"""P17-F independent validation. GPU part and complete CPU analysis are separable."""
import os,sys
# Keep per-process BLAS deterministic and avoid GPU/CPU oversubscription.
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
import argparse, json, csv, time, concurrent.futures, multiprocessing as mp
from pathlib import Path
import numpy as np
from storage import *
from p17f_utils import *
from p17f_search import FORMAL, DOWNLOAD, export_raw, code_hash

def validate_input():
    xy,groups=read_inputs()
    from scoring import states
    for n in STEPS:
        st=states(n)
        must(len(st)==2*3*16,"Missing frozen RSI states")
    log("PASS 10000 independent maps, 2500 groups; frozen coordinates, checkpoint and training states checked")

def score_worker(i):
    from p17f_score import score_one,validate_scored,score_code
    xy,_=read_inputs(); cfg=load_manifest(FORMAL)
    lo,hi=cfg["batches"][i]; data,route_sha=verified_route(FORMAL,cfg,i,xy)
    p=ROOT/"analysis"/cfg["id"]/f"b{i:04d}"
    p.mkdir(parents=True,exist_ok=True)
    out=p/"paired.npz"; gz=p/"decisions.csv.gz"
    key=cfg["id"]+"-"+str(i); code_sha=score_code()
    if out.exists():
        z=validate_scored(out,key,hi-lo,route_sha,code_sha,gz)
        return i,float(z["seconds"])
    score_one(data,xy,out,gz,key,lo,route_sha,code_sha,reference=(i==0))
    z=validate_scored(out,key,hi-lo,route_sha,code_sha,gz)
    return i,float(z["seconds"])

def check_formal():
    cfg=load_manifest(FORMAL)
    must(cfg["search_code"]==code_hash(),"Search code differs from frozen manifest")
    xy,g=read_inputs()
    must(np.array_equal(np.load(FORMAL/"p17f_coords.npy",allow_pickle=False),xy),"Saved coords differ")
    must(np.array_equal(np.load(FORMAL/"groups.npy",allow_pickle=False),g),"Saved groups differ")
    return cfg

def analyze(jobs):
    from p17f_score import compile_replay,score_code,validate_scored
    from p17f_stats import summarize,table
    cfg=check_formal(); xy,_=read_inputs()
    root=ROOT/"analysis"/cfg["id"]
    # Formal caches are immutable here. Analysis outputs have separate lock and signature.
    with exclusive(root):
        started=time.monotonic(); compile_replay()
        code=score_code(); ident=root/"analysis_manifest.json"
        spec={"run_id":cfg["id"],"score_code":code,"numpy":np.__version__,"python":sys.version.split()[0],
              "compiler":__import__("subprocess").check_output(["g++","--version"],text=True).splitlines()[0]}
        if ident.exists():
            must(json.loads(ident.read_text())==spec,"Analysis environment or code changed: preserve original analysis folder")
        else: write(ident,spec)
        n=len(cfg["batches"])
        log(f"CPU independently evaluating {n} batches, {jobs} workers")
        # Each process independently checks raw cache and scores. No GPU import.
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs,mp_context=mp.get_context("spawn")) as pool:
            futures={pool.submit(score_worker,i):i for i in range(n)}
            for j,f in enumerate(concurrent.futures.as_completed(futures),1):
                i,seconds=f.result(); log(f"CPU {j}/{n}: batch {i+1}, {seconds:.2f}s")
        parts=[]; timing=[["batch","groups","gpu_search_seconds","cpu_scoring_seconds","decision_rows"]]
        rows=0; evidence=[]
        for i,(lo,hi) in enumerate(cfg["batches"]):
            data,route_sha=verified_route(FORMAL,cfg,i,xy)
            p=root/f"b{i:04d}"; out=p/"paired.npz"; gz=p/"decisions.csv.gz"; key=cfg["id"]+"-"+str(i)
            z=validate_scored(out,key,hi-lo,route_sha,code,gz)
            rows+=int(z["decision_rows"])
            timing.append([i,hi-lo,float(data["seconds"]),float(z["seconds"]),int(z["decision_rows"])])
            parts.append({k:v for k,v in z.items() if k.startswith(("lengths","original_delta","first"))})
            evidence.extend([(out,f"analysis/b{i:04d}/paired.npz"),(gz,f"analysis/b{i:04d}/decisions.csv.gz")])
        must(rows==5940000,"Incomplete original decision logs")
        dest=root/"results"; primary=summarize(dest,parts,cfg)
        table(dest/"timing.csv",timing)
        write(dest/"runtime.json",{"gpu_search_seconds":sum(float(x[2]) for x in timing[1:]),
                                   "cpu_batch_seconds_sum":sum(float(x[3]) for x in timing[1:]),
                                   "last_analysis_wall_seconds":time.monotonic()-started,"cpu_workers":jobs,
                                   "decision_rows":rows,"formal_run_id":cfg["id"]})
        results=[(p,"results/"+p.name) for p in sorted(dest.iterdir()) if p.is_file()]
        results.extend([(FORMAL/"manifest.json","manifest.json"),(ROOT/"protocol.json","protocol.json"),(ident,"analysis_manifest.json")])
        archive(DOWNLOAD/"P17F_results.zip",results)
        archive(DOWNLOAD/"P17F_evidence.zip",evidence+results)
        log("DONE ANALYSIS "+json.dumps(primary,ensure_ascii=False))

def selftest():
    # Already-used development fixture. Absolutely no P17-F outcome computed.
    from p17f_score import compile_replay,score_one,validate_scored,score_code
    from p17f_stats import summarize
    validate_input();compile_replay()
    with np.load(ROOT/"tests/monitor_0.npz",allow_pickle=False) as f: z=dict(f)
    xy=z["coords"]; ids=np.arange(4).reshape(1,4)
    data=dict(ids=ids,seconds=1.,peak_bytes=0,seed=171203)
    for j,n in enumerate(STEPS):
        data[f"best{n}"]=z["tour"][j].transpose(1,0,2).reshape(16,100)
        data[f"history{n}"]=z["history"][j].transpose(1,2,0,3).reshape(40,16,100)
        data[f"length{n}"]=z["length"][j].T.reshape(-1)
    validate(data,ids,xy)
    # Keep repeated checks isolated and clearly labeled.
    import tempfile
    dest=Path(tempfile.mkdtemp(prefix="CHECK_ONLY_",dir=ROOT))
    p=dest/"routes.npz"; save(p,"fixture",**data)
    recovered=read(p,"fixture"); validate(recovered,ids,xy)
    route_sha=file_id(p)
    result=score_one(recovered,xy,dest/"paired.npz",dest/"decisions.csv.gz","fixture",0,route_sha,score_code(),True)
    validate_scored(dest/"paired.npz","fixture",1,route_sha,score_code(),dest/"decisions.csv.gz")
    primary=summarize(dest,[result],{"id":"CHECK_ONLY"},True)
    archive(dest/"CHECK_ONLY.zip",[(x,x.name) for x in dest.iterdir() if x.is_file()])
    log("PASS CHECK_ONLY: original Python + C++ + 2376 logged decisions + all/random reference + bootstrap + ZIP; old fixture only")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["check","gpu-check","bench","search","analyze","all","repack","selftest"])
    p.add_argument("--jobs",type=int,default=min(3,max(1,os.cpu_count() or 1)))
    a=p.parse_args(); must(__debug__,"Do not use python -O")
    must(1<=a.jobs<=8,"jobs 1..8")
    if a.task=="check":validate_input()
    elif a.task=="selftest": selftest()
    elif a.task=="gpu-check":
        validate_input();from p17f_search import gpu_check; gpu_check()
    elif a.task in ("bench","search","all"):
        validate_input()
        from p17f_search import run_search
        run_search(bench=a.task=="bench")
        if a.task=="all": analyze(a.jobs)
    elif a.task=="repack":
        check_formal();export_raw()
    elif a.task=="analyze":
        validate_input();analyze(a.jobs)
if __name__=="__main__":main()
