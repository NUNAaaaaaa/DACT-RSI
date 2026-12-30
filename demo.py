"""Actual CPU training with eight validation decisions. Checks every block."""
import sys, json, gzip, csv
from pathlib import Path
root=Path(__file__).resolve().parent
train=root/'training'
sys.path.insert(0,str(train))
from review import Dataset,Engine,plan,step,initial,subset,measure
def demo():
    if not __debug__:raise RuntimeError('enable assertions')
    p=plan(0)
    ds=Dataset(train/'input',1000)
    engine=Engine(ds.load(p['train'][:32]))
    ref=json.loads(gzip.decompress((train/'results/logs/1000_0_R.json.gz').read_bytes()))
    z=initial()
    rows=[]
    for t in range(0,32,4):
        old=z
        for k in range(t,t+4):
            z,event,detail=step(engine,z,p['train'][k],p['roles'][k],False)
            assert event==ref['log'][t//4]['events'][k%4]
            rows.append(dict(round=k+1,**event,**detail))
        panel=subset(ds.db,p['validation'][2*t:2*t+8])
        delta=float((measure(panel,z)-measure(panel,old)).mean())
        take=delta>1e-12
        if not take:z=old
        assert z.save()==ref['log'][t//4]['state']
        rows[-1].update(delta_pp=delta,take=take,retained=len(z.records),state=json.loads(z.save()))
        print(f'{t+1:02d}-{t+4:02d}   {delta:+.7f} pp   {"保留新版" if take else "回退到段首"}   历史记录 {len(z.records)}')
    out=root/'output'
    out.mkdir(exist_ok=True)
    (out/'demo.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS 32 轮训练与 8 次选版均与归档一致。')
if __name__=='__main__':demo()
