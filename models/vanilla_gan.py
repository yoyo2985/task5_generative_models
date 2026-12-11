"""原始 GAN 的全连接实现；采用非饱和生成器损失。"""
from torch import nn


class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, 256), nn.LeakyReLU(.2),
                                 nn.Linear(256, 512), nn.LeakyReLU(.2),
                                 nn.Linear(512, 1024), nn.LeakyReLU(.2),
                                 nn.Linear(1024, 784), nn.Tanh())

    def forward(self, z, labels=None):
        return self.net(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.LeakyReLU(.2),
                                 nn.Dropout(.3), nn.Linear(512, 256), nn.LeakyReLU(.2),
                                 nn.Dropout(.3), nn.Linear(256, 1))

    def forward(self, images, labels=None):
        return self.net(images).flatten()
