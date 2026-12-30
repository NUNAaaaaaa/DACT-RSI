"""在 Linux 上运行 DACT 搜索，按新路线评分并绘图。"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import json
import time
import gzip
from . import prepare, stats, figures

ROOT = prepare.ROOT


def execute(folder, script, *args):
    subprocess.run([sys.executable, '-B', '-u', script, *map(str, args)],
                   cwd=folder, check=True)


def plot_results(public, independent, public_manifest, independent_manifest, replay, out):
    """合并两个测试集的评分和开发集的训练记录。"""
    out.mkdir(parents=True, exist_ok=False)
    origin = {}
    with tempfile.TemporaryDirectory(dir=out) as td:
        inputs = Path(td)
        for cohort, directory, manifest in [
                ('E', public, public_manifest), ('F', independent, independent_manifest)]:
            meta = json.loads(manifest.read_bytes())
            if meta['mode'] != 'formal' or len(meta['ids']) != 2500:
                raise ValueError(f'Incomplete search: {manifest}')
            origin[cohort] = {'run_id': meta['id'], 'files': {}}
            for filename in ('effects.csv', 'methods.csv', 'paired_100.npz',
                             'paired_500.npz', 'paired_1000.npz'):
                file = directory / filename
                prepare.copy(file, inputs/cohort/filename)
                origin[cohort]['files'][filename] = prepare.sha(file)
            prepare.copy(manifest, inputs/('D' if cohort == 'E' else 'F')/'manifest.json')
            prepare.copy(manifest, out/f'{cohort}_manifest.json')
        old = stats.DATA, stats.OUT, figures.OUT
        try:
            stats.DATA, stats.OUT, figures.OUT = inputs, out, out
            data = stats.summarize(True, replay, fresh=True, save_audit=False)
            figures.draw(data)
        finally:
            stats.DATA, stats.OUT, figures.OUT = old
    (out/'sources.json').write_text(json.dumps(origin, indent=2), encoding='utf8')
    row = next(x for x in data[1] if x['primary'])
    from .result_text import summary
    text = summary(row, cached=False)
    (out/'results.txt').write_text(text, encoding='utf-8-sig')
    print(text, flush=True)


def train(work, jobs):
    folder = ROOT/'training'
    destination = work/'development'
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=work) as td:
            stage = Path(td)/'development'
            replay = stage/'training'
            execute(folder, 'review.py', '--output', replay, '--jobs', jobs)
            execute(folder, 'summarize.py', replay)
            execute(folder, 'freeze.py', replay, stage/'traces', jobs)
            execute(folder, 'verify.py', replay, stage/'traces')
            stage.rename(destination)
    else:
        execute(folder, 'verify.py', destination/'training', destination/'traces')
    return destination


def bind_states(dev, destinations):
    # 输入清单也记录了 gzip 文件头。
    for path in sorted((ROOT/'training/frozen').iterdir()):
        fresh = dev/'traces'/path.name
        if path.suffix == '.gz':
            if gzip.decompress(path.read_bytes()) != gzip.decompress(fresh.read_bytes()):
                raise ValueError(f'Changed policy: {path.name}')
        elif fresh.read_bytes() != path.read_bytes():
            raise ValueError(f'Changed controls: {path.name}')
        for dest in destinations:
            target = dest/'inputs/traces'/path.name
            prepare.verify(target, prepare.sha(path))
            # 若解压内容相同但文件头不同，保留原压缩文件。
            if prepare.sha(fresh) == prepare.sha(path):
                prepare.copy(fresh, target)


def run(jobs):
    if sys.platform != 'linux' or not shutil.which('g++'):
        raise RuntimeError('完整搜索需要 Linux、g++、OpenMP 和 CUDA PyTorch。')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('未检测到 CUDA，请检查显卡驱动和 PyTorch。')
    figures.fonts()
    prepare.fetch()
    independent = prepare.ASSETS/'independent_tsp100.npy'
    if independent.exists():
        import numpy as np
        import hashlib
        coords = np.load(independent, allow_pickle=False)
        if (coords.shape != (10000, 100, 2) or coords.dtype != np.dtype('<f8') or
                hashlib.sha256(coords.tobytes()).hexdigest() !=
                'e239fc4a4afa59413566270cda64d139086bddc40339e97639a37e01ec8a2996'):
            raise ValueError('独立测试集与固定生成协议不一致')

    prepare.WORK = ROOT/'work-gpu'
    work = prepare.WORK
    work.mkdir(exist_ok=True)
    import fcntl
    with (work/'pipeline.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('[1/6] 准备官方地图、权重、独立地图和评分程序', flush=True)
        official, exploration, validation = [prepare.stage(n) for n in
                                             ('official', 'exploration', 'validation')]
        execute(official, 'runner.py', 'check')
        execute(validation, 'p17f.py', 'selftest')
        execute(official, 'linux_job.py', 'check')
        execute(validation, 'p17f.py', 'gpu-check')
        print('[2/6] 训练选点规则和对照组', flush=True)
        dev = train(work, jobs)
        bind_states(dev, [official, exploration, validation])
        print('[3/6] 官方测试集 DACT 搜索和评分', flush=True)
        execute(official, 'linux_job.py', 'run')
        formal = official/'runs/formal'
        alias = exploration/'formal'
        if not alias.exists():
            alias.symlink_to(formal, target_is_directory=True)
        if not alias.samefile(formal):
            raise RuntimeError('公开测试结果目录不对应，已停止。')
        print('[4/6] 官方测试集四路取优和对照分析', flush=True)
        subprocess.run(['bash', 'run.sh'], cwd=exploration, check=True,
                       env=dict(os.environ, JOBS=str(jobs), RSI_PYTHON=sys.executable))
        print('[5/6] 独立测试集 DACT 搜索和评分', flush=True)
        execute(validation, 'p17f.py', 'all', '--jobs', jobs)
        manifest = validation/'formal/manifest.json'
        run_id = json.loads(manifest.read_bytes())['id']
        print('[6/6] 汇总两个测试集的结果并绘图', flush=True)
        target = ROOT/'output-gpu'
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as td:
            out = Path(td)/'results'
            plot_results(exploration/'results', validation/'analysis'/run_id/'results',
                         formal/'manifest.json', manifest, dev/'training', out)
            shutil.copytree(dev/'training', out/'training')
            dest = target/time.strftime('run-%Y%m%d-%H%M%S')
            out.rename(dest)
        print('完成', dest, flush=True)
