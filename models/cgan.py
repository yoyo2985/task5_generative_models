"""G 拼接类别嵌入；D 拼接空间展开的 10 类 one-hot 条件。"""
import torch
from torch import nn
from torch.nn import functional as F
from .dcgan import Generator as BaseGenerator, Discriminator as BaseDiscriminator


class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.embedding = nn.Embedding(10, 50)
        self.generator = BaseGenerator(z_dim + 50)

    def forward(self, z, labels):
        return self.generator(torch.cat([z, self.embedding(labels)], dim=1))


class Discriminator(BaseDiscriminator):
    def __init__(self):
        super().__init__(input_channels=11)

    def forward(self, images, labels):
        condition = F.one_hot(labels, 10).to(images.dtype)[:, :, None, None]
        condition = condition.expand(-1, -1, 28, 28)
        return super().forward(torch.cat([images, condition], dim=1))
