"""检查日志同步优化不改变相同随机流下的G/D训练权重。"""
import time
import numpy as np
import torch
from common import seed_all,device_auto,write_json,ROOT
from models import build_model


def run(name,fast):
    seed_all(123);device=device_auto();g,d=[m.to(device) for m in build_model(name)]
    og=torch.optim.Adam(g.parameters(),lr=.0002,betas=(.5,.999));od=torch.optim.Adam(d.parameters(),lr=.0002,betas=(.5,.999))
    sums=torch.zeros(4,dtype=torch.float64,device=device) if fast else np.zeros(4)
    criterion=torch.nn.BCEWithLogitsLoss()
    start=time.perf_counter()
    for _ in range(20):
        real=torch.randn(128,1,28,28,device=device).tanh();labels=torch.arange(128,device=device)%10
        od.zero_grad(set_to_none=True);fake=g(torch.randn(128,100,device=device),labels)
        lr,lf=d(real,labels),d(fake.detach(),labels)
        ld=criterion(lr,torch.ones_like(lr))+criterion(lf,torch.zeros_like(lf));ld.backward();od.step()
        d.requires_grad_(False);og.zero_grad(set_to_none=True)
        lg=criterion(d(fake,labels),torch.ones(128,device=device));lg.backward();og.step();d.requires_grad_(True)
        if fast:
            with torch.no_grad():sums+=torch.stack([lg.detach(),ld.detach(),lr.sigmoid().mean(),lf.sigmoid().mean()]).double()*128
        else:sums+=np.array([lg.item(),ld.item(),lr.sigmoid().mean().item(),lf.sigmoid().mean().item()])*128
    result=sums.cpu().numpy() if fast else sums
    return {f'{part}.{key}':value.detach().cpu().clone() for part,net in [('g',g),('d',d)] for key,value in net.state_dict().items()},result,time.perf_counter()-start


def main():
    report={}
    for name in ['vanilla','dcgan','cgan']:
        a,ma,ta=run(name,False);b,mb,tb=run(name,True)
        assert all(torch.equal(a[key],b[key]) for key in a),name
        assert np.array_equal(ma,mb),name
        report[name]=dict(weights_bitwise_equal=True,metric_sums_equal=True,legacy_seconds=ta,batched_logging_seconds=tb,
                          timing_note='small behavior check under concurrent load; not an architecture speed benchmark')
        print(name,report[name],flush=True)
    write_json(ROOT/'outputs/extensions_v1/logging_equivalence.json',report)


if __name__=='__main__':main()
