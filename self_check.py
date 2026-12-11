"""小规模行为检查：模型梯度、条件路径、Fréchet 距离及 Gram 归一化。"""
import torch
import numpy as np
from torch import nn
from models import build_model
from common import seed_all
from eval_gan import frechet
from style_transfer.gatys_vgg19 import gram


def main():
    seed_all(42)
    for name in ['vanilla','dcgan','cgan']:
        g,d=build_model(name)
        z=torch.randn(4,100); y=torch.arange(4)
        fake=g(z,y)
        assert fake.shape==(4,1,28,28) and fake.min()>=-1 and fake.max()<=1
        logits=d(fake,y)
        assert logits.shape==(4,)
        nn.functional.binary_cross_entropy_with_logits(logits,torch.ones(4)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
        if name=='cgan':
            g.eval(); d.eval()
            with torch.no_grad():
                assert not torch.equal(g(z,y),g(z,(y+1)%10))
                assert not torch.equal(d(fake,y),d(fake,(y+1)%10))
        print(name,'shape, range, finite gradients, condition paths: OK')
    rng=np.random.default_rng(42); a=rng.normal(size=(300,8))
    assert abs(frechet(a,a))<1e-8
    assert abs(frechet(a,a+2)-32)<1e-7
    x=torch.randn(2,3,4,5)
    assert torch.allclose(gram(x),gram(x.repeat(1,1,2,2)),atol=1e-6)
    print('Fréchet identity/translation; Gram spatial-repeat invariance: OK')


if __name__=='__main__':
    main()
