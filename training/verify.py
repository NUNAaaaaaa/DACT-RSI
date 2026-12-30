"""Verify the development package, a fresh replay, or extracted GPU inputs."""
from review import *
import sys
if not __debug__: raise RuntimeError('Enable assertions')
for line in (ROOT/'checksums.txt').read_text(encoding='utf-8').splitlines():
    h,p=line.split('  ',1)
    assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
traces=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'frozen'
def read(p): return json.loads(gzip.decompress(p.read_bytes()))
for name in ['summary.csv','runs.csv']:
    assert (path/name).read_bytes()==(ROOT/'results'/name).read_bytes(),name
count=0
for n in STEPS:
    for i in range(16):
        fn=f'trace_{n}_{i}.json.gz'
        trace=read(traces/fn)
        assert trace==read(ROOT/'frozen'/fn)
        csvname=f'paths_{n}_{i}.csv'
        assert (traces/csvname).read_bytes()==(ROOT/'frozen'/csvname).read_bytes()
        count+=len(trace['states'])
        for arm in 'RF':
            f=f'{n}_{i}_{arm}.json.gz'
            log=read(path/'logs'/f)
            assert log==read(ROOT/'results'/'logs'/f)
            assert log['plan']==plan(i)
            state=next(t for t in trace['states'] if t['arm']==arm and t['policy']=='gate')
            assert log['log'][7]['round']==32 and state['state']==log['log'][7]['state']
assert count==5520
print('PASS. 96 gated states at round 32, 5520 total records including controls.')
