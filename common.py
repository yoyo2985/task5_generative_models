"""共享随机数、数据、保存与绘图工具。"""
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import yaml
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'outputs/.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parent


def load_config(path):
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 固定算法与 RNG；跨设备/版本不承诺逐位一致。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def device_auto():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def mnist_loader(cfg, train=True, limit=None, shuffle=None):
    raw = datasets.MNIST(ROOT / cfg['data_root'], train=train, download=True)
    # 一次性张量化，与 ToTensor + Normalize(.5,.5) 相同，避免每轮重复 PIL 转换。
    images = raw.data[:, None].float().div_(255).sub_(.5).div_(.5)
    ds = TensorDataset(images, raw.targets)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    return DataLoader(ds, batch_size=cfg['batch_size'], shuffle=train if shuffle is None else shuffle,
                      num_workers=cfg.get('num_workers', 0), pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(cfg['seed']))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def save_grid(images, path, nrow=10):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(images.detach().cpu(), path, nrow=nrow, normalize=True, value_range=(-1, 1))


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for key in ('g_loss', 'd_loss'):
        axes[0].plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
    for key in ('d_real', 'd_fake'):
        axes[1].plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(alpha=.2)
    axes[0].set_ylabel('BCE loss')
    axes[1].set_ylabel('Sigmoid probability (training mode)')
    fig.savefig(path, dpi=180)
    plt.close(fig)
