"""第二批夜间探索的固定协议与只读旧结果入口。"""
import json
from common import ROOT, load_config

OUT=ROOT/'outputs/extensions_v2'
SEEDS=[42,2026,3407]


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def baseline_checkpoint(model,seed):
    if seed==42:return ROOT/f'outputs/{model}/checkpoints/last.pth'
    return ROOT/f'outputs/extensions_v1/baseline/seed_{seed}/{model}/checkpoints/last.pth'


def jobs():
    # 9次基准重放记录EMA，6次改变D学习率；每项均保留普通G作配对对照。
    base=load_config(ROOT/'configs/gan_base.yaml'); result=[]
    for seed in SEEDS:
        for model in ['vanilla','dcgan','cgan']:
            name=f'ema_{model}_{seed}'
            cfg=dict(base,seed=seed,output_root=f'outputs/extensions_v2/runs/{name}',
                     lr_g=.0002,lr_d=.0002,ema_decay=.999,ema_start_epoch=10)
            result.append(dict(id=name,model=model,seed=seed,kind='ema_baseline',config=cfg))
    for lr in [.0001,.0004]:
        for seed in SEEDS:
            name=f'lrD_{lr:g}_dcgan_{seed}'
            cfg=dict(base,seed=seed,output_root=f'outputs/extensions_v2/runs/{name}',
                     lr_g=.0002,lr_d=lr,ema_decay=.999,ema_start_epoch=10)
            result.append(dict(id=name,model='dcgan',seed=seed,kind='lrD',config=cfg))
    return result
