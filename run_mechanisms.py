"""SN×学习率2×2三种子，后续执行外部评测与机制/风格分析。"""
import subprocess
import sys
import time
import torch
import yaml
from common import ROOT,write_json
from extension_common import sha256
from mechanisms_common import OUT,read,training_jobs


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    configs=ROOT/'configs/extensions_v3';configs.mkdir(exist_ok=True)
    manifest=[]
    for job in training_jobs():
        path=configs/f"{job['id']}.yaml";path.write_text(yaml.safe_dump(job['config'],sort_keys=False),encoding='utf-8')
        manifest.append(dict(id=job['id'],seed=job['seed'],sn=job['sn'],ttur=job['ttur'],config=path.relative_to(ROOT).as_posix(),
            checkpoint=f"{job['config']['output_root']}/dcgan/checkpoints/last.pth"))
    protocol=dict(seeds=[42,2026,3407],epochs=50,batch_size=128,train_samples=60000,
        factors=dict(SN=[False,True],learning_rates=dict(equal=[.0002,.0002],ttur=[.0001,.0004])),
        normalization='D BatchNorm retained in all4 cells; SN on Conv/Linear only, not a whole-network Lipschitz guarantee',
        new_trainings=9,reused_baseline=3,primary_epoch=50,
        external=dict(extractor='pytorch-fid 0.3.0 FID-compatible Inception pool3 2048D',
            samples=10000,reference='all MNIST test 10000',gray='repeat to3 channels',resize='internal bilinear299 align_corners=False',
            quantization='round((x+1)/2*255) uint8 then /255',eval_seed=10042,
            precision_recall='kNN manifold k=3 in same Inception2048 space; not original VGG P/R protocol'),
        mechanisms=dict(noise_seed=30042,style_groups=2000,interpolation_pairs=128,interpolation_steps=16,
            metrics='ink occupancy and second-moment shear; label-centered residuals and permutation null',
            lerp_slerp='endpoints same, cGAN label fixed; radius/norm and feature-path diagnostics, no guaranteed Slerp advantage'),
        style=dict(pairs=['dancer__picasso','astronaut__mosaic','coffee__candy'],
            iso_time='synchronized actual wall-clock stopping; step and closure counts recorded; 3 repeats',
            adain='matching pretrained normalized encoder+decoder; common VGG eval separate',
            pareto_beta=[1000,10000,100000,1000000,10000000],initializations=['content','uniform_white_noise'],
            relative_tv_fractions=[0,.01,.1]),
        inference='exploratory after earlier test inspection; no citation-number matching or selected-seed reporting')
    if not (OUT/'protocol.json').exists():write_json(OUT/'protocol.json',protocol)
    else:assert read(OUT/'protocol.json')==protocol
    write_json(OUT/'manifest.json',manifest)
    if not (OUT/'protected_hashes.json').exists():
        old=[ROOT/'outputs/REPORT.md',ROOT/'outputs/metrics.json',ROOT/'outputs/extensions_v1/REPORT.md',ROOT/'outputs/extensions_v1/summary.json',
            ROOT/'outputs/extensions_v2/REPORT.md',ROOT/'outputs/extensions_v2/summary.json',ROOT/'outputs/classifier/mnist_eval_cnn.pth',
            ROOT/'outputs/extensions_v1/diagnostics/secondary_classifier/model.pth']
        for folder in ['outputs/vanilla','outputs/dcgan','outputs/cgan','outputs/extensions_v1/baseline','outputs/extensions_v1/smoothing','outputs/extensions_v2/runs']:
            old+=list((ROOT/folder).rglob('last.pth'))
        write_json(OUT/'protected_hashes.json',{p.relative_to(ROOT).as_posix():sha256(p) for p in old})
    status_path=OUT/'status.json';status=read(status_path) if status_path.exists() else {}
    def stage(name,command):
        status[name]=dict(state='running',command=command,start=time.time());write_json(status_path,status)
        with (OUT/f'logs/{name}.log').open('a',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u']+command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status[name].update(state='complete' if result.returncode==0 else 'failed',end=time.time(),returncode=result.returncode)
        write_json(status_path,status)
        if result.returncode:raise SystemExit(f'{name} failed')
    assert read(OUT/'sn_logic_check.json')['state']=='passed'
    stage('fid_dependency_preflight',['check_fid_dependency.py'])
    for job in manifest:
        path=ROOT/job['checkpoint']
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=False)
            if ck['epoch']==50 and len(ck['history'])==50:
                status[job['id']]=dict(state='complete',reused_completed=True);write_json(status_path,status);continue
        command=['train_gan.py','--model','dcgan','--config',job['config']]
        if path.exists():command+=['--resume',str(path)]
        stage(job['id'],command)
    for name,script in [('sn_constraint_audit','audit_sn_constraints.py'),('assets','prepare_mechanism_assets.py'),('external','external_gan_metrics.py'),
        ('latent','latent_mechanisms.py'),('styles','style_paradigms.py'),('style_timing_audit','audit_style_timing.py'),('report','mechanisms_report.py'),('verify','verify_mechanisms.py')]:
        stage(name,[script])


if __name__=='__main__':main()
