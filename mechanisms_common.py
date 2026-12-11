"""第三批：逻辑闭环及机制对照，所有旧产物只读。"""
from common import ROOT,load_config
from overnight_common import read,baseline_checkpoint

OUT=ROOT/'outputs/extensions_v3'
SEEDS=[42,2026,3407]


def training_jobs():
    base=load_config(ROOT/'configs/gan_base.yaml');jobs=[]
    for sn,ttur in [(False,True),(True,False),(True,True)]:
        for seed in SEEDS:
            name=f'dcgan_sn{int(sn)}_ttur{int(ttur)}_{seed}'
            cfg=dict(base,seed=seed,lr_g=.0001 if ttur else .0002,lr_d=.0004 if ttur else .0002,
                spectral_norm_d=sn,output_root=f'outputs/extensions_v3/runs/{name}')
            jobs.append(dict(id=name,model='dcgan',seed=seed,sn=sn,ttur=ttur,config=cfg))
    return jobs
