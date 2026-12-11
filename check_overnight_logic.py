"""EMA旁路不影响普通权重；检查EMA断点恢复以及独立优化器学习率。"""
import argparse
import json
import torch
import yaml
from common import ROOT,load_config,write_json
from train_gan import train
from overnight_common import OUT


def run(name,model,ema,epochs=2,resume=None):
    config=dict(load_config(ROOT/'configs/gan_base.yaml'),output_root=f'outputs/extensions_v2/smoke/{name}',
                epochs=epochs,track_epochs=[1,2],lr_g=.0002,lr_d=.0001)
    if ema:config.update(ema_decay=.999,ema_start_epoch=1)
    path=OUT/f'smoke/{name}.yaml';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(yaml.safe_dump(config),encoding='utf-8')
    train(argparse.Namespace(config=path,model=model,epochs=None,limit=256,resume=resume))
    result=ROOT/config['output_root']/model/'smoke/checkpoints/last.pth'
    return result,torch.load(result,map_location='cpu',weights_only=False)


def same(a,b,key):return all(torch.equal(a[key][k],b[key][k]) for k in a[key])


def main():
    if (OUT/'logic_check.json').exists():
        assert json.loads((OUT/'logic_check.json').read_text())['state']=='passed';return
    report={}
    for model in ['vanilla','dcgan','cgan']:
        _,raw=run(f'{model}_control',model,False)
        _,ema=run(f'{model}_ema',model,True)
        assert same(raw,ema,'g') and same(raw,ema,'d')
        assert ema['ema_updates']==4
        assert ema['opt_g']['param_groups'][0]['lr']==.0002 and ema['opt_d']['param_groups'][0]['lr']==.0001
        path,_=run(f'{model}_resume',model,True,epochs=1)
        _,resumed=run(f'{model}_resume',model,True,resume=path)
        assert same(ema,resumed,'g') and same(ema,resumed,'d') and same(ema,resumed,'ema_g')
        report[model]=dict(raw_weights_bitwise_equal=True,resumed_ema_bitwise_equal=True,ema_updates=4)
    write_json(OUT/'logic_check.json',dict(state='passed',checks=report))


if __name__=='__main__':main()
