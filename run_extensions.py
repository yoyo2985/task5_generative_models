"""可恢复的补充实验队列，所有输出保存在 extensions_v1，原基准只读。"""
import hashlib
import json
import subprocess
import sys
import time
import yaml
from common import ROOT, load_config, write_json

EXT=ROOT/'outputs/extensions_v1'


def main():
    EXT.mkdir(parents=True,exist_ok=True)
    (EXT/'logs').mkdir(exist_ok=True)
    config_dir=ROOT/'configs/extensions_v1'; config_dir.mkdir(exist_ok=True)
    base=load_config(ROOT/'configs/gan_base.yaml')
    jobs=[]
    for seed in [2026,3407]:
        for model in ['vanilla','dcgan','cgan']:
            jobs.append((f'baseline_{model}_{seed}',model,seed,1.0,f'outputs/extensions_v1/baseline/seed_{seed}'))
    for seed in [42,2026,3407]:
        jobs.append((f'smooth_dcgan_{seed}','dcgan',seed,.9,f'outputs/extensions_v1/smoothing/seed_{seed}'))
    status_path=EXT/'training_status.json'
    status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
    manifest=[]
    for name,model,seed,label,out in jobs:
        cfg=dict(base,seed=seed,real_label=label,output_root=out)
        path=config_dir/f'{name}.yaml'
        path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        manifest.append(dict(id=name,model=model,seed=seed,real_label=label,config=str(path.relative_to(ROOT)),
                             checkpoint=f'{out}/{model}/checkpoints/last.pth'))
    write_json(EXT/'training_manifest.json',manifest)
    originals={}
    for p in [ROOT/'outputs/REPORT.md',ROOT/'outputs/metrics.json',ROOT/'outputs/classifier/mnist_eval_cnn.pth']:
        originals[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for model in ['vanilla','dcgan','cgan']:
        for epoch in [1,10,30,50]:
            p=ROOT/f'outputs/{model}/checkpoints/epoch_{epoch:03d}.pth'
            originals[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not (EXT/'original_hashes.json').exists(): write_json(EXT/'original_hashes.json',originals)
    for job in manifest:
        name=job['id']; ck=ROOT/job['checkpoint']
        history_path=ck.parents[1]/'history.json'
        if ck.exists() and history_path.exists():
            history=json.loads(history_path.read_text(encoding='utf-8'))
            if len(history)==50 and history[-1]['samples']==60000:
                status[name]=dict(state='complete',reused_completed=True)
                write_json(status_path,status); continue
        command=[sys.executable,'-u','train_gan.py','--model',job['model'],'--config',job['config']]
        if ck.exists(): command+=['--resume',str(ck)]
        status[name]=dict(state='running',start=time.time(),command=command)
        write_json(status_path,status)
        with (EXT/f'logs/{name}.log').open('a',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status[name].update(state='complete' if result.returncode==0 else 'failed',end=time.time(),returncode=result.returncode)
        write_json(status_path,status)
        if result.returncode: raise SystemExit(f'Failed {name}; see extensions_v1/logs')
    for name,script in [('evaluation','extension_eval.py'),('report','extension_report.py')]:
        status[name]=dict(state='running',start=time.time()); write_json(status_path,status)
        with (EXT/f'logs/{name}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u',script],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status[name].update(state='complete' if result.returncode==0 else 'failed',returncode=result.returncode,end=time.time())
        write_json(status_path,status)
        if result.returncode: raise SystemExit(f'Failed {name}')


if __name__=='__main__': main()
