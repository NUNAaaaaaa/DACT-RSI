from pathlib import Path
import time, hashlib, zipfile
from storage import ROOT, atomic, file_id, write, must, read, validate, sha, serial, COORD_SHA, PIN, STEPS, SEARCH_SEED, chunks
import numpy as np, json

def log(msg):
    print(time.strftime("%H:%M:%S"),msg,flush=True)

def load_manifest(folder, formal=True):
    cfg=json.loads((folder/"manifest.json").read_text())
    ident=cfg.pop("id")
    must(ident==sha(serial(cfg).encode()),"Manifest SHA mismatch")
    cfg["id"]=ident
    must(cfg["stage"]=="P17-F" and cfg["inputs"]==PIN and cfg["steps"]==list(STEPS),"Wrong experiment manifest")
    if formal:
        must(cfg["mode"]=="formal" and cfg["seed"]==SEARCH_SEED and cfg["coord_sha"]==COORD_SHA and cfg["device"]=="cuda"
             and cfg["training_runs"]==16 and cfg["training_rounds"]==32 and cfg["paired_orders"]==8
             and cfg["ids"]==np.arange(10000).reshape(2500,4).tolist()
             and cfg["batches"]==[list(t) for t in chunks(2500,cfg["batch_size"])],"Not the frozen P17-F formal manifest")
    return cfg

def batch_path(folder,i): return folder/f"b{i:04d}"

def verified_route(folder,cfg,i,xy,require_digest=True):
    lo,hi=cfg["batches"][i]; ids=np.asarray(cfg["ids"][lo:hi])
    p=batch_path(folder,i); path=p/"routes.npz"; key=cfg["id"]+"-"+str(i)
    must(path.is_file(),"Missing route batch: "+str(i))
    checksum=file_id(path)
    d=p/"routes.sha256"
    if d.is_file():
        must(d.read_text().strip()==checksum,"Changed route file: "+str(i))
    else:
        must(not require_digest,"Missing route SHA: "+str(i))
        with atomic(d) as tmp: tmp.write_text(checksum+"\n")
    data=read(path,key); validate(data,ids,xy)
    must(int(data["seed"])==cfg["seed"]+lo,"Wrong search RNG batch seed")
    must(np.isfinite(data["seconds"]) and float(data["seconds"])>=0,"Invalid timing")
    return data, checksum

def archive(path, files):
    with atomic(path) as tmp:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as out:
            for src,rel in files: out.write(src,rel)
        with zipfile.ZipFile(tmp) as z:
            must(z.testzip() is None,"ZIP CRC mismatch")
    d=path.with_suffix(path.suffix+".sha256")
    with atomic(d) as tmp: tmp.write_text(file_id(path)+"  "+path.name+"\n")
    log(f"{path.name}: {path.stat().st_size:,} bytes; SHA-256 {file_id(path)}")
    return path
