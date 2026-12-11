"""统一 GAN 训练入口；固定配置、固定追踪噪声，保存可恢复的 RNG 状态。"""
import argparse
import copy
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import ROOT, load_config, seed_all, device_auto, mnist_loader, write_json, save_grid, plot_history
from models import build_model


def spectral_normalize_discriminator(discriminator):
    """仅约束D的卷积/线性权重；保留BN。初始化u/v不消耗训练随机流。"""
    devices=[torch.cuda.current_device()] if next(discriminator.parameters()).is_cuda else []
    with torch.random.fork_rng(devices=devices):
        for module in discriminator.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.utils.spectral_norm(module, n_power_iterations=1)


def train(args):
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg['epochs'] = args.epochs
    seed_all(cfg['seed'])
    device = device_auto()
    output = ROOT / cfg['output_root'] / args.model
    if args.limit:
        output = output / 'smoke'
    (output / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (output / 'grids').mkdir(exist_ok=True)
    if (output / 'checkpoints/last.pth').exists() and not args.resume:
        raise FileExistsError(f'{output}: 已有训练，请使用 --resume 或更换 output_root')
    g, d = [m.to(device) for m in build_model(args.model, cfg['z_dim'])]
    if cfg.get('spectral_norm_d', False):
        spectral_normalize_discriminator(d)
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.get('lr_g', cfg['lr']), betas=tuple(cfg['betas']))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg.get('lr_d', cfg['lr']), betas=tuple(cfg['betas']))
    # EMA只记录G的滑动平均，不反馈训练，不消耗随机数。BN另在评测时校准。
    ema = copy.deepcopy(g).eval().requires_grad_(False) if cfg.get('ema_decay') else None
    ema_updates = 0
    loader = mnist_loader(cfg, limit=args.limit)
    # 独立 RNG 保证三种模型初始固定噪声完全相同。
    fixed_rng = torch.Generator().manual_seed(cfg['seed'])
    z_fixed = torch.randn(100, cfg['z_dim'], generator=fixed_rng).to(device)
    y_fixed = torch.arange(10, device=device).repeat(10)
    torch.save({'z': z_fixed.cpu(), 'labels': y_fixed.cpu()}, output/'fixed_samples.pth')
    history, start_epoch = [], 1
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        if ck['model'] != args.model or any(ck['config'][k] != cfg[k] for k in cfg if k != 'epochs'):
            raise ValueError('恢复配置与检查点不一致')
        g.load_state_dict(ck['g']); d.load_state_dict(ck['d'])
        opt_g.load_state_dict(ck['opt_g']); opt_d.load_state_dict(ck['opt_d'])
        if ema is not None:
            ema.load_state_dict(ck['ema_g']); ema_updates = ck['ema_updates']
        history, start_epoch = ck['history'], ck['epoch'] + 1
        torch.set_rng_state(ck['rng_cpu'])
        random.setstate(ck['rng_python']); np.random.set_state(ck['rng_numpy'])
        loader.generator.set_state(ck['rng_loader'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(ck['rng_cuda'])
    criterion = nn.BCEWithLogitsLoss()
    write_json(output/'config.json', cfg)
    write_json(output/'architecture.json', {name: {'parameters': sum(p.numel() for p in net.parameters()),
               'structure': str(net)} for name, net in [('G', g), ('D', d)]})
    for epoch in range(start_epoch, cfg['epochs'] + 1):
        start = time.perf_counter()
        g.train(); d.train()
        # GPU上累积日志，避免每批4次 .item() 强制等待CUDA；不改变损失或更新。
        sums = torch.zeros(4, dtype=torch.float64, device=device)
        count = 0
        for real, labels in loader:
            real, labels = real.to(device), labels.to(device)
            n = len(real)
            opt_d.zero_grad(set_to_none=True)
            fake = g(torch.randn(n, cfg['z_dim'], device=device), labels)
            logits_real, logits_fake = d(real, labels), d(fake.detach(), labels)
            loss_d = criterion(logits_real, torch.full_like(logits_real, cfg['real_label']))
            loss_d += criterion(logits_fake, torch.zeros_like(logits_fake))
            loss_d.backward(); opt_d.step()
            # 冻结 D 参数，仍保留 D 对生成图像的输入梯度。
            d.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            loss_g = criterion(d(fake, labels), torch.ones(n, device=device))
            loss_g.backward(); opt_g.step()
            d.requires_grad_(True)
            if ema is not None and epoch >= cfg.get('ema_start_epoch', 10):
                with torch.no_grad():
                    if ema_updates == 0:
                        ema.load_state_dict(g.state_dict())
                    else:
                        for averaged, current in zip(ema.parameters(), g.parameters()):
                            averaged.lerp_(current.detach(), 1 - cfg['ema_decay'])
                        for averaged, current in zip(ema.buffers(), g.buffers()):
                            averaged.copy_(current)
                    ema_updates += 1
            with torch.no_grad():
                values = torch.stack([loss_g.detach(), loss_d.detach(), logits_real.sigmoid().mean(),
                                      logits_fake.sigmoid().mean()])
                sums += values.to(torch.float64) * n
            count += n
        row = dict(zip(('g_loss', 'd_loss', 'd_real', 'd_fake'), (sums/count).cpu().tolist()))
        row.update(epoch=epoch, seconds=time.perf_counter()-start, samples=count)
        history.append(row)
        print(args.model, row, flush=True)
        write_json(output/'history.json', history)
        if epoch in cfg['track_epochs'] or epoch == cfg['epochs']:
            g.eval()
            with torch.no_grad():
                save_grid(g(z_fixed, y_fixed), output/f'grids/epoch_{epoch:03d}.png')
            plot_history(history, output/'training_curves.png')
        checkpoint = dict(model=args.model, config=cfg, epoch=epoch, g=g.state_dict(), d=d.state_dict(),
                          opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(), history=history,
                          rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                          rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_loader=loader.generator.get_state())
        if ema is not None:
            checkpoint.update(ema_g=ema.state_dict(), ema_updates=ema_updates,
                              ema_buffer_policy='copied from raw G; recalculate BN independently for evaluation')
        torch.save(checkpoint, output/'checkpoints/last.tmp')
        (output/'checkpoints/last.tmp').replace(output/'checkpoints/last.pth')
        if epoch in cfg['track_epochs']:
            torch.save(checkpoint, output/f'checkpoints/epoch_{epoch:03d}.pth')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['vanilla', 'dcgan', 'cgan'], required=True)
    p.add_argument('--config', default=str(ROOT/'configs/gan_base.yaml'))
    p.add_argument('--epochs', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', type=Path)
    train(p.parse_args())
