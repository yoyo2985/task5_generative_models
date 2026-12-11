"""独立 MNIST 评测器：仅训练集训练，测试集报告准确率和提取参考特征。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import time
import torch
from torch import nn
from common import ROOT, seed_all, device_auto, load_config, mnist_loader, write_json


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x, return_features=False):
        x = self.pool(self.conv1(x).relu())
        x = self.pool(self.conv2(x).relu())
        features = self.fc1(x.flatten(1)).relu()
        logits = self.fc2(features)
        return (logits, features) if return_features else logits


def train(args):
    cfg = load_config(args.config)
    seed_all(cfg['seed'])
    device = device_auto()
    net = MNISTClassifier().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    train_dl = mnist_loader(cfg, limit=args.limit)
    test_dl = mnist_loader(cfg, train=False)
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        net.train()
        total_loss = count = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            count += len(x)
        net.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_dl:
                correct += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
                total += len(y)
        row = dict(epoch=epoch, train_loss=total_loss/count, test_accuracy=correct/total)
        history.append(row)
        print(row, flush=True)
    output = ROOT / cfg['output_root'] / 'classifier'
    output.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': net.cpu().state_dict(), 'config': cfg, 'epochs': args.epochs,
                'train_samples': count}, output / 'mnist_eval_cnn.pth')
    write_json(output / 'metrics.json', dict(history=history, train_samples=count,
               test_samples=total, seconds=time.perf_counter()-start, device=str(device)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--config', default=str(ROOT/'configs/gan_base.yaml'))
    parser.add_argument('--limit', type=int, help='仅供冒烟测试；正式训练不传入')
    train(parser.parse_args())
