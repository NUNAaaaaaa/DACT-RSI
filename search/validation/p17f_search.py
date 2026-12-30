"""Exact inherited DACT rollout. Only this module requires torch/CUDA."""
import time, sys, shutil, platform, json
from pathlib import Path
import numpy as np
from storage import *
from p17f_utils import *

FORMAL=ROOT/"formal"
DOWNLOAD=ROOT/"download"

def code_hash():
    paths=[ROOT/x for x in ("p17f_search.py","p17f_utils.py","storage.py","search.py","calibrate.py","fast_dact.py","protocol.json")]
    paths.extend(sorted((ROOT/"rsi").rglob("*.py")))
    return fingerprint(paths)

def export_raw(folder=FORMAL, output=DOWNLOAD, formal=True):
    cfg=load_manifest(folder,formal=formal)
    xy,_=read_inputs() if formal else read_calibration()
    # Selftest fixture uses a different source and has its own output path.
    files=[]
    for i in range(len(cfg["batches"])):
        data,checksum=verified_route(folder,cfg,i,xy)
        p=batch_path(folder,i)
        for name in ("routes.npz","routes.sha256"):
            files.append((p/name,"formal/"+p.name+"/"+name))
    for name in ("manifest.json","timing_plan.json","runtime.json","p17f_coords.npy","groups.npy"):
        p=folder/name
        must(p.is_file(),"Missing metadata "+name)
        files.append((p,"formal/"+name))
    files.append((ROOT/"protocol.json","formal/protocol.json"))
    output.mkdir(parents=True,exist_ok=True)
    return archive(output/"P17F_raw.zip",files)

def gpu_plan():
    import calibrate
    verify_inputs()
    xy,groups=read_calibration()
    info=calibrate.hardware("cuda")
    old=FORMAL/"timing_plan.json"
    if old.is_file():
        plan=json.loads(old.read_text())
        must(plan["hardware"]==info,"GPU/software differs from existing plan")
        must(plan["code_hash"]==code_hash(),"Search code changed")
        return plan
    must(not (FORMAL/"manifest.json").exists(),"Missing timing plan on resume")
    plan=calibrate.tune()
    plan["code_hash"]=code_hash()
    write(old,plan)
    return plan

def gpu_check():
    import calibrate
    xy,groups=read_calibration()
    calibrate.hardware("cuda")
    calibrate.trial("cuda",xy,groups[:1],steps=6,loops=1,verify_steps=4)
    log("PASS GPU check (prior maps only); formal search not started")

def run_search(bench=False):
    import torch, search, fast_dact
    if not torch.cuda.is_available(): raise RuntimeError("Formal P17-F requires CUDA; no CPU fallback")
    started=time.monotonic()
    with exclusive(FORMAL):
        plan=gpu_plan()
        if bench: return
        xy,groups=read_inputs()
        b=int(plan["chosen"]["batch"])
        cached=bool(plan["chosen"]["cached"])
        if not (FORMAL/"manifest.json").exists():
            must(shutil.disk_usage(ROOT).free>3*2**30,"Need >=3 GiB free for raw search")
        cfg=dict(stage="P17-F",mode="formal",device="cuda",inputs=PIN,coord_sha=COORD_SHA,
                 seed=SEARCH_SEED,steps=list(STEPS),training_runs=RUNS,training_rounds=ROUNDS,paired_orders=PAIRS,
                 ids=groups.tolist(),batches=[list(t) for t in chunks(2500,b)],batch_size=b,
                 hardware=plan["hardware"],search_code=code_hash(),first_layer_cache=cached,
                 sampling_order="group/map/route",sampler="torch.multinomial",threads=1)
        cfg["id"]=sha(serial(cfg).encode())
        if (FORMAL/"manifest.json").exists():
            must(load_manifest(FORMAL)==cfg,"Existing P17-F manifest differs; preserve it and use original environment")
        else:
            write(FORMAL/"manifest.json",cfg)
        for name,value in (("p17f_coords.npy",xy),("groups.npy",groups)):
            ps=FORMAL/name
            if ps.exists(): must(np.array_equal(np.load(ps,allow_pickle=False),value),"Changed saved "+name)
            else:
                with atomic(ps) as tmp,tmp.open("wb") as f: np.save(f,value,allow_pickle=False)
        if cached:
            search.solver=fast_dact.make; search.advance=fast_dact.move
        search.setup("cuda",1)
        model=None
        completed=0; seconds_sum=0.; new_seconds=0.; new_groups=0
        for i,(lo,hi) in enumerate(cfg["batches"]):
            p=batch_path(FORMAL,i); key=cfg["id"]+"-"+str(i)
            existed=(p/"routes.npz").exists()
            if not existed:
                if model is None: model=search.solver("cuda")
                log(f"搜索 {i+1}/{len(cfg['batches'])} 批 | {hi-lo} 组")
                must(search.rollout(model,xy,groups[lo:hi],cfg["seed"]+lo,p,key),"Unexpected partial result")
            data,_=verified_route(FORMAL,cfg,i,xy,require_digest=False)
            (p/"progress.npz").unlink(missing_ok=True)
            completed+=hi-lo; seconds_sum+=float(data["seconds"])
            if not existed: new_groups+=hi-lo; new_seconds+=float(data["seconds"])
            eta=(2500-completed)*new_seconds/max(new_groups,1)/60 if new_groups else 0
            log(f"进度 {4*completed}/10000 张; 新运行估计余下搜索 {eta:.1f} 分钟" if new_groups else f"复用 {4*completed}/10000 张")
            write(FORMAL/"runtime.json",dict(completed_groups=completed,search_seconds=seconds_sum,
                last_session_seconds=time.monotonic()-started,batches=i+1,search_calls=completed*4*4*1000))
        must(completed==2500,"Incomplete formal search")
        export_raw()
        log("DONE SEARCH: download/P17F_raw.zip and .sha256 ready; GPU no longer needed")
