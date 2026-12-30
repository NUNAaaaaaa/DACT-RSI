"""从开发集路线重新训练选点规则，用已保存的测试结果计算统计量。"""
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

from . import figures, stats
from .result_text import summary

ROOT = Path(__file__).resolve().parents[1]


def train(folder, jobs, log):
    for script in ('review.py', 'summarize.py', 'verify.py'):
        args = ['--output', folder, '--jobs', str(jobs)] if script == 'review.py' else [folder]
        subprocess.run([sys.executable, '-B', '-u', script, *args],
                       cwd=ROOT / 'training', stdout=log, stderr=subprocess.STDOUT, check=True)


def calculate(stage, jobs, log):
    print('[1/3] 训练选点规则', flush=True)
    train(stage/'training', jobs, log)
    print('[2/3] 计算缩短率和置信区间', flush=True)
    stats.OUT = figures.OUT = stage
    with redirect_stdout(log):
        data = stats.summarize(True, stage/'training', save_audit=False)
    print('[3/3] 绘制实验图表', flush=True)
    figures.draw(data)
    if len(list((stage/'figures').glob('*.png'))) != 7:
        raise ValueError('部分图表未生成')
    primary, = [row for row in data[1] if row['primary']]
    report = summary(primary, cached=True)
    (stage/'results.txt').write_text(report, encoding='utf-8-sig')
    return report


def run(jobs):
    destination = ROOT/'output'
    with (ROOT/'run.log').open('w', encoding='utf8') as log:
        try:
            with tempfile.TemporaryDirectory(dir=ROOT, prefix='.run-') as tmp:
                stage = Path(tmp)
                report = calculate(stage, jobs, log)
                # 保留已有结果，避免覆盖正在阅读的图表。
                if destination.exists() and any(destination.iterdir()):
                    destination /= time.strftime('run-%Y%m%d-%H%M%S')
                destination.mkdir(exist_ok=True)
                for item in stage.iterdir():
                    shutil.move(str(item), str(destination / item.name))
                (ROOT/'last-result.txt').write_text(str(destination.relative_to(ROOT)), encoding='ascii')
        except Exception:
            traceback.print_exc(file=log)
            print('运行中断，请查看 run.log。', file=sys.stderr)
            raise SystemExit(1)
    print('\n' + report)
    print('结果已保存到', destination)
