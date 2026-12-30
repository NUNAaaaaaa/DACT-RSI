"""准备搜索所需的地图、权重和训练记录。"""
from pathlib import Path
from urllib.request import urlopen
import json, shutil, hashlib, tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'search'
ASSETS=ROOT/'assets'
WORK=ROOT/'work'
INDEX=json.loads((SOURCE/'shared/official_sources.json').read_text())
ITEMS=('datasets/tsp_100_10000.pkl','pretrained/tsp100-epoch-195.pt')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify(p,digest):
    if not p.is_file() or sha(p)!=digest:
        raise ValueError(f'文件缺失或 SHA-256 不匹配，已停止：{p.name}')

def fetch(source=None):
    ASSETS.mkdir(exist_ok=True)
    for key in ITEMS:
        dest=ASSETS/Path(key).name
        want=INDEX['files'][key]
        if dest.exists():
            verify(dest,want)
            continue
        with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
            tmpfile=Path(tmp)/dest.name
            if source is not None:
                loc=source/key
                if not loc.is_file():loc=source/dest.name
                shutil.copyfile(loc,tmpfile)
            else:
                print('Downloading',key,flush=True)
                with urlopen(INDEX['source']+key,timeout=90) as r,tmpfile.open('wb') as f:
                    if not r.url.startswith('https://'):raise ValueError('HTTPS required')
                    shutil.copyfileobj(r,f)
            verify(tmpfile,want)
            tmpfile.replace(dest)
        print('Verified',dest.name)

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

def stage(name):
    if name not in ('official','validation','exploration'):raise ValueError(name)
    for k in ITEMS:verify(ASSETS/Path(k).name,INDEX['files'][k])
    WORK.mkdir(exist_ok=True)
    dest=WORK/name
    if dest.exists():
        for line in (dest/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,p=line.split('  ',1)
            verify(dest/p,h)
        print('Reusing',dest)
        return dest
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        w=Path(td)/name
        shared=SOURCE/'shared'
        shutil.copytree(SOURCE/name,w,ignore=shutil.ignore_patterns('__pycache__'))
        for p in (ROOT/'training/rsi').glob('*.py'):
            if p.name not in ('train.py','dataset.py','stopping.py'):copy(p,w/'rsi'/p.name)
        shutil.copytree(shared/'network',w/'rsi/network',ignore=shutil.ignore_patterns('__pycache__'))
        copy(shared/'solver.py',w/'rsi/solver.py')
        for f in ['scoring.py','search.py','fast_dact.py','official_sources.json','start.sh','replay.cpp']:
            copy(shared/f,w/f)
        copy(shared/'monitor_0.npz',w/'tests/monitor_0.npz')
        copy(ROOT/'training/P17D1_protocol.json',w/'P17D1_protocol.json')
        copy(ROOT/'LICENSE-DACT.txt',w/'LICENSE-DACT.txt')
        copy(ROOT/'docs/search.md',w/'README.md')
        shutil.copytree(ROOT/'training/frozen',w/'inputs/traces')
        copy(ASSETS/Path(ITEMS[1]).name,w/'inputs'/Path(ITEMS[1]).name)
        if name=='validation':
            copy(ROOT/'data/F/protocol.json',w/'protocol.json')
            ids=w/'calibration_official_ids.npy'
            ids.rename(w/'inputs'/ids.name)
            calibration(w)
        else:
            if name=='exploration':
                for f in ('storage.py','inputs.json'):copy(SOURCE/'official'/f,w/f)
            copy(ROOT/'data/E/groups.csv',w/'inputs/groups.csv')
            copy(SOURCE/'official/map_ids.csv',w/'inputs/map_ids.csv')
            copy(ASSETS/Path(ITEMS[0]).name,w/'inputs'/Path(ITEMS[0]).name)
        for rel,digest in json.loads((w/'inputs.json').read_bytes()).items():verify(w/rel,digest)
        checks=''.join(f'{sha(p)}  {p.relative_to(w).as_posix()}\n' for p in sorted(w.rglob('*')) if p.is_file())
        (w/'SHA256SUMS.txt').write_text(checks,encoding='utf8',newline='\n')
        w.rename(dest)
    print('Ready',dest)
    return dest

def calibration(w):
    import pickle,io
    class ListsOnly(pickle.Unpickler):
        def find_class(self,*args):raise ValueError('only plain coordinates accepted')
    raw=(ASSETS/Path(ITEMS[0]).name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=INDEX['files'][ITEMS[0]]:raise ValueError('map digest')
    x=np.asarray(ListsOnly(io.BytesIO(raw)).load(),dtype='<f8')
    ids=np.load(w/'inputs/calibration_official_ids.npy',allow_pickle=False).ravel()
    np.save(w/'inputs/calibration.npy',x[ids],allow_pickle=False)
