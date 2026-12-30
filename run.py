"""运行 DACT-RSI 实验。默认使用 CPU 和已保存的测试数据。"""
import os,sys,subprocess,argparse,tempfile,zipfile,shutil
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent
def call(folder,*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=folder,check=True)

def main():
    if not __debug__:raise SystemExit('Enable Python assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',nargs='?',default='reproduce',choices=['gpu','reproduce','build','demo','audit','full','train','test','fetch','prepare','attach'])
    cli.add_argument('--jobs',type=int,choices=range(1,9),default=3)
    cli.add_argument('--source',type=Path,help='Local directory containing the two upstream files')
    cli.add_argument('--raw',type=Path,help='Original route archive')
    cli.add_argument('--target',choices=['official','validation','exploration','both'],default='both')
    a=cli.parse_args()
    if a.mode=='gpu':
        from src.end_to_end import run
        return run(a.jobs)
    if a.mode=='reproduce':
        from src.reproduce import run
        return run(a.jobs)
    if a.mode=='demo':return call(root,'demo.py')
    if a.mode=='test':return call(root,'-m','unittest','discover','-s','tests','-v')
    if a.mode=='train':
        w=root/'training'
        with tempfile.TemporaryDirectory() as t:
            output=Path(t)/'replay'
            call(w,'review.py','--output',output,'--jobs',a.jobs)
            call(w,'summarize.py',output)
            call(w,'verify.py',output)
        return
    if a.mode=='fetch':
        from src.prepare import fetch
        return fetch(a.source)
    if a.mode=='prepare':
        from src.prepare import stage
        for name in (['official','validation'] if a.target=='both' else [a.target]):stage(name)
        return
    if a.mode=='attach':
        from src.prepare import stage,verify
        if not a.raw or a.target not in ['exploration','validation']:cli.error('attach requires --target exploration|validation --raw FILE')
        official=a.target=='exploration'
        verify(a.raw,'37e184b97e0248a761af08929bca8945503a06ed68dabbdf811d3a7a602406eb' if official else 'ba331c7399dd28412167610bb5b9b4d9e2077c55abe6c635e48156f68ef17f0f')
        dest=stage(a.target)
        if (dest/'formal').exists():raise FileExistsError('Preserve existing formal/ before retrying')
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            with zipfile.ZipFile(a.raw) as z:z.extractall(tmp)
            (Path(tmp)/('runs/formal' if official else 'formal')).rename(dest/'formal')
        print('Attached. See docs/search.md for scoring.')
        return
    from src.stats import summarize
    data=summarize(a.mode=='full')
    if a.mode!='audit':
        from src.figures import draw
        draw(data)
    print('PASS',root/'output')
if __name__=='__main__':main()
