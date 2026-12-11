"""三个 GAN 使用一致的初始化和训练接口。"""
from torch import nn
from . import vanilla_gan, dcgan, cgan


def initialize(module):
    """按指定基准初始化；BN 的缩放参数以 1 为中心。"""
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d, nn.Embedding)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if getattr(module, 'bias', None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def build_model(name, z_dim=100):
    module = {'vanilla': vanilla_gan, 'dcgan': dcgan, 'cgan': cgan}[name]
    generator, discriminator = module.Generator(z_dim), module.Discriminator()
    generator.apply(initialize)
    discriminator.apply(initialize)
    return generator, discriminator
