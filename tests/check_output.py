"""供持续集成检查发布版输出，运行时不生成额外文件。"""
from pathlib import Path
import csv

root = Path(Path('last-result.txt').read_text(encoding='ascii').strip())
assert len(list((root/'training/logs').glob('*.json.gz'))) == 96
for folder, count in [('figures', 7), ('panels', 11)]:
    for ext in ('png', 'pdf', 'svg'):
        files = list((root/folder).glob('*.'+ext))
        assert len(files) == count and all(f.stat().st_size for f in files)
for name in ['results.txt', 'figures.pdf', 'captions.md']:
    assert (root/name).stat().st_size
with (root/'tables/effects.csv').open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 174
primary, = [r for r in rows if r['primary'] == '1']
assert abs(float(primary['pp']) - 0.0002502674647489147) < 1e-12
assert [int(primary[k]) for k in ('win','tie','loss')] == [1582,7390,1028]
