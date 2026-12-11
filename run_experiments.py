"""串行执行正式实验；每个阶段日志与完成状态单独保存。"""
import argparse
import subprocess
import sys
import time
from common import ROOT, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip-classifier', action='store_true')
    p.add_argument('--with-style', action='store_true')
    args = p.parse_args()
    stages = [] if args.skip_classifier else [('classifier', ['models/mnist_classifier.py','--train','--epochs','5'])]
    stages += [(name, ['train_gan.py','--model',name]) for name in ['vanilla','dcgan','cgan']]
    stages += [('evaluation',['eval_gan.py']), ('visualization',['visualize.py']), ('report',['make_report.py'])]
    if args.with_style:
        stages.insert(-1, ('style',['style_transfer/run_ablation.py']))
    logdir = ROOT/'outputs/logs'; logdir.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, command in stages:
        status[name] = dict(state='running', command=[sys.executable]+command, start=time.time())
        write_json(ROOT/'outputs/status.json', status)
        with (logdir/f'{name}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable,'-u']+command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        status[name].update(state='complete' if result.returncode==0 else 'failed', end=time.time(), returncode=result.returncode)
        write_json(ROOT/'outputs/status.json', status)
        if result.returncode:
            raise SystemExit(f'{name} failed: outputs/logs/{name}.log')


if __name__=='__main__':
    main()
