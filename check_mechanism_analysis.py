"""分析实现的行为检查：Slerp、kNN P/R、FID、AdaIN和时间预算。"""
import sys
import torch
import numpy as np
from common import ROOT,seed_all,device_auto,load_config,write_json
from mechanisms_common import OUT
from latent_mechanisms import slerp
from external_gan_metrics import moments,symmetric_fid,knn_radii,precision_recall,pixel_neighbors
from style_transfer.adain_inference import load_adain,stylize
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer


def main():
    seed_all(42);device=device_auto()
    a=torch.zeros(2,100,device=device);b=a.clone();a[:,0]=10;b[0,1]=10;b[1,0]=-10
    alpha=torch.tensor([0,.5,1],device=device);path=slerp(a,b,alpha)
    assert torch.equal(path[:,0],a) and torch.equal(path[:,-1],b)
    assert torch.allclose(path.norm(dim=2),torch.full((2,3),10.,device=device),atol=1e-4)
    features=torch.randn(128,8);mean,cov=moments(features);eig,vec=torch.linalg.eigh(cov);root=(vec*eig.clamp_min(0).sqrt())@vec.T
    assert symmetric_fid((mean,cov),features,root)<1e-6
    assert abs(symmetric_fid((mean,cov),features+2,root)-32)<1e-4
    radii=knn_radii(features);p,r=precision_recall(features,features,radii)
    assert p==r==1
    p,r=precision_recall(features,features+100,radii);assert p==r==0
    pixels=torch.randint(0,256,(40,1,28,28),dtype=torch.uint8)
    _,dist,exact=pixel_neighbors(pixels,pixels,np.arange(8));assert exact.all() and (dist==0).all()
    models=load_adain()
    image=torch.rand(1,3,63,65,device=device);style=torch.rand(1,3,72,64,device=device)
    output=stylize(models,image,style);assert output.shape==image.shape and torch.isfinite(output).all() and output.min()>=0 and output.max()<=1
    cfg=load_config(ROOT/'configs/style_transfer.yaml');extractor=VGGFeatures(ROOT/'data/weights').to(device).eval()
    c=load_image(ROOT/cfg['content'],64,device);s=load_image(ROOT/cfg['style'],64,device)
    _,history=transfer(extractor,c,s,dict(cfg,steps=2,relative_tv_fraction=.01),cfg['style_weight'],cfg['style_layers'])
    fraction=history['effective_tv_weight']*history['initial_tv']/history['initial_primary'];assert abs(fraction-.01)<1e-6
    _,history=transfer(extractor,c,s,dict(cfg,steps=10000),cfg['style_weight'],cfg['style_layers'],max_wall_seconds=.1)
    assert 0<history['steps']<10000 and history['history'][-1]['step']==history['steps']
    write_json(OUT/'analysis_logic_check.json',dict(state='passed',slerp_endpoints_and_radii=True,
        fid_identity_and_translation=True,precision_recall_identity_and_disjoint=True,pixel_nn_exact=True,
        adain_matching_weights_and_shape=True,relative_tv_ratio=True,wall_budget_stopping=True))


if __name__=='__main__':main()
