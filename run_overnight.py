"""夜间固定矩阵：15次完整训练，双评测器、EMA/BN、学习率和风格对照。"""
import subprocess
import sys
import time
import torch
import yaml
from common import ROOT,write_json
from overnight_common import OUT,read,jobs,baseline_checkpoint
from extension_common import sha256


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    config_dir=ROOT/'configs/extensions_v2';config_dir.mkdir(exist_ok=True)
    manifest=[]
    for job in jobs():
        path=config_dir/f"{job['id']}.yaml";path.write_text(yaml.safe_dump(job['config'],sort_keys=False),encoding='utf-8')
        manifest.append(dict(id=job['id'],kind=job['kind'],model=job['model'],seed=job['seed'],
            config=path.relative_to(ROOT).as_posix(),checkpoint=f"{job['config']['output_root']}/{job['model']}/checkpoints/last.pth"))
    protocol=dict(gan_trainings=15,seeds=[42,2026,3407],epochs=50,train_samples=60000,
        ema=dict(decay=.999,start_epoch=10,feedback_into_training=False),
        lr_g=.0002,dcgan_lr_d=[.0001,.0002,.0004],real_label=1.0,
        evaluation=dict(samples=5000,noise_seed=10042,reference='first5000 MNIST test; two separate 128-D feature spaces'),
        bn_calibration=dict(noise_seed=20042,samples=10000,batch_size=100,labels='balanced 0..9',
            variants=['raw stored BN','raw recalibrated BN','EMA recalibrated BN'],no_bn='Vanilla: raw vs EMA only'),
        style=dict(pairs=['dancer__picasso','astronaut__mosaic','coffee__candy'],
            tv='mean absolute horizontal + vertical differences',tv_weights=[0,.1,1.0],
            full_resolution_steps=300,multiscale=[dict(size=256,steps=150),dict(size=512,steps=150)]),
        inference='exploratory follow-up after prior test inspection; fixed matrix, no test-based checkpoint selection',
        scope='15 new trainings; TV6 new +3 reused; multiscale3 new; no automatic hyperparameter expansion')
    if not (OUT/'protocol.json').exists():write_json(OUT/'protocol.json',protocol)
    else:assert read(OUT/'protocol.json')==protocol
    write_json(OUT/'manifest.json',manifest)
    if not (OUT/'protected_hashes.json').exists():
        protected={}
        paths=[ROOT/'outputs/REPORT.md',ROOT/'outputs/metrics.json',ROOT/'outputs/extensions_v1/REPORT.md',
            ROOT/'outputs/extensions_v1/summary.json',ROOT/'outputs/classifier/mnist_eval_cnn.pth',
            ROOT/'outputs/extensions_v1/diagnostics/secondary_classifier/model.pth']
        paths += [baseline_checkpoint(model,seed) for model in ['vanilla','dcgan','cgan'] for seed in [42,2026,3407]]
        paths += list((ROOT/'outputs/extensions_v1/smoothing').glob('*/dcgan/checkpoints/last.pth'))
        for path in paths:protected[path.relative_to(ROOT).as_posix()]=sha256(path)
        write_json(OUT/'protected_hashes.json',protected)
    status_path=OUT/'status.json';status=read(status_path) if status_path.exists() else {}
    def stage(name,command):
        status[name]=dict(state='running',start=time.time(),command=command);write_json(status_path,status)
        with (OUT/f'logs/{name}.log').open('a',encoding='utf-8') as log:
            process=subprocess.run([sys.executable,'-u']+command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status[name].update(state='complete' if process.returncode==0 else 'failed',end=time.time(),returncode=process.returncode)
        write_json(status_path,status)
        if process.returncode:raise SystemExit(f'{name} failed; see {OUT}/logs')
    assert read(OUT/'logic_check.json')['state']=='passed'
    for run in manifest:
        ck=ROOT/run['checkpoint']
        if ck.exists():
            saved=torch.load(ck,map_location='cpu',weights_only=False)
            complete=saved['epoch']==50 and len(saved['history'])==50 and saved.get('ema_updates',0)>0
            del saved
            if complete:
                status[run['id']]=dict(state='complete',reused_completed=True);write_json(status_path,status);continue
        command=['train_gan.py','--model',run['model'],'--config',run['config']]
        if ck.exists():command+=['--resume',str(ck)]
        stage(run['id'],command)
    for name,script in [('dual_evaluation','overnight_evaluate.py'),('styles','overnight_styles.py'),
                        ('report','overnight_report.py'),('verification','verify_overnight.py')]:
        stage(name,[script])


if __name__=='__main__':main()
