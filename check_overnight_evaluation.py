"""检查BN校准只改变统计量、TV定义及零TV的兼容性。"""
import torch
from common import ROOT,seed_all,device_auto,load_config,write_json
from models import build_model
from overnight_common import OUT
from overnight_evaluate import recalibrate_bn
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer,total_variation


def main():
    seed_all(42);checks={}
    for name in ['dcgan','cgan']:
        net,_=build_model(name);net.to(device_auto()).eval()
        before={key:value.detach().clone() for key,value in net.named_parameters()}
        _,count=recalibrate_bn(net)
        assert count==2 and not net.training
        assert all(torch.equal(before[key],value) for key,value in net.named_parameters())
        assert all(module.num_batches_tracked.item()==100 for module in net.modules() if isinstance(module,torch.nn.BatchNorm2d))
        checks[name]=dict(parameters_unchanged=True,bn_calibration_batches=100)
    flat=torch.ones(1,3,8,8,requires_grad=True);assert total_variation(flat).item()==0
    edge=torch.zeros(1,1,2,2,requires_grad=True)
    with torch.no_grad():edge[:,:,:,1]=1
    assert total_variation(edge).item()==1
    total_variation(edge).backward();assert torch.isfinite(edge.grad).all()
    cfg=load_config(ROOT/'configs/style_transfer.yaml');cfg['steps']=1
    extractor=VGGFeatures(ROOT/'data/weights').to(device_auto()).eval()
    content=load_image(ROOT/cfg['content'],64,device_auto());style=load_image(ROOT/cfg['style'],64,device_auto())
    a,_=transfer(extractor,content,style,cfg,cfg['style_weight'],cfg['style_layers'])
    b,_=transfer(extractor,content,style,dict(cfg,tv_weight=0),cfg['style_weight'],cfg['style_layers'],initial=content)
    assert torch.equal(a,b)
    c,_=transfer(extractor,content,style,dict(cfg,tv_weight=.1),cfg['style_weight'],cfg['style_layers'])
    assert c.shape==content.shape and torch.isfinite(c).all() and c.min()>=0 and c.max()<=1
    write_json(OUT/'evaluation_logic_check.json',dict(state='passed',bn_checks=checks,
        tv_flat_zero=True,tv_single_edge_exact=True,zero_tv_image_bitwise_equal=True,nonzero_tv_finite=True))
    print('BN/TV evaluation logic checks passed')


if __name__=='__main__':main()
