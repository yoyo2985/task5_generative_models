"""统一生成样本、128 维 MNIST 特征 Fréchet 距离、类别熵及条件准确率。"""
import argparse
import hashlib
import csv
import numpy as np
import torch
from PIL import Image
from common import ROOT, load_config, seed_all, device_auto, mnist_loader, write_json, save_grid, plt
from models import build_model
from models.mnist_classifier import MNISTClassifier


def frechet(real, fake):
    """使用对称半正定特征分解，避免非对称矩阵平方根的虚部误差。"""
    real, fake = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    m1, m2 = real.mean(0), fake.mean(0)
    c1, c2 = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
    eig, vec = np.linalg.eigh(c1)
    root = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
    mid = root @ c2 @ root
    trace_root = np.sqrt(np.maximum(np.linalg.eigvalsh((mid+mid.T)/2), 0)).sum()
    return float(max(0, np.sum((m1-m2)**2) + np.trace(c1+c2) - 2*trace_root))


def evaluate(args):
    cfg = load_config(args.config)
    seed_all(cfg['seed'])
    device = device_auto()
    root = ROOT / cfg['output_root']
    classifier_path = root/'classifier/mnist_eval_cnn.pth'
    classifier = MNISTClassifier().to(device).eval()
    classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=False)['state_dict'])
    n = args.samples or cfg['eval_samples']
    if not 100 <= n <= 10000:
        raise ValueError('样本量须为 100..10000（网格至少需要100张，真实参考取 MNIST 测试集）')
    real_features, real_preds, real_labels = [], [], []
    with torch.no_grad():
        for x, y in mnist_loader(cfg, train=False, limit=n):
            logits, features = classifier(x.to(device), return_features=True)
            real_features.append(features.cpu().numpy())
            real_preds.append(logits.argmax(1).cpu().numpy()); real_labels.extend(y.tolist())
    real_features = np.concatenate(real_features)
    metrics = {}
    for name in args.models:
        ck_path = root/name/'checkpoints/last.pth'
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        g, _ = build_model(name, ck['config']['z_dim'])
        g = g.to(device).eval(); g.load_state_dict(ck['g'])
        # 评测噪声与训练追踪噪声独立；模型间共享完全相同的评测噪声。
        rng = torch.Generator(device=device).manual_seed(cfg['seed']+10000)
        z_all = torch.randn(n, ck['config']['z_dim'], generator=rng, device=device)
        labels = torch.arange(n, device=device) % 10
        features_all, predictions, confidence = [], [], []
        with torch.no_grad():
            for start in range(0, n, cfg['batch_size']):
                fake = g(z_all[start:start+cfg['batch_size']], labels[start:start+cfg['batch_size']])
                logits, feats = classifier(fake, return_features=True)
                features_all.append(feats.cpu().numpy())
                predictions.extend(logits.argmax(1).cpu().tolist())
                confidence.extend(logits.softmax(1).max(1).values.cpu().tolist())
        counts = np.bincount(predictions, minlength=10)
        p = counts / n
        row = dict(mnist_feature_frechet=frechet(real_features, np.concatenate(features_all)),
                   class_entropy=float(-(p[p>0]*np.log(p[p>0])).sum()), predicted_counts=counts.tolist(),
                   mean_classifier_confidence=float(np.mean(confidence)), n_real=n, n_fake=n,
                   epoch=ck['epoch'], training_samples=ck['history'][-1]['samples'], seed=cfg['seed']+10000,
                   checkpoint_sha256=hashlib.sha256(ck_path.read_bytes()).hexdigest(),
                   classifier_sha256=hashlib.sha256(classifier_path.read_bytes()).hexdigest())
        if name == 'cgan':
            pred = np.asarray(predictions); target = labels.cpu().numpy()
            row['conditional_accuracy'] = float((pred == target).mean())
            row['per_class_accuracy'] = [float((pred[target==i]==i).mean()) for i in range(10)]
            matrix = np.zeros((10,10), dtype=int)
            np.add.at(matrix, (target, pred), 1)
            row['condition_confusion_matrix'] = matrix.tolist()
            normalized=matrix/matrix.sum(1,keepdims=True)
            fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
            im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
            for i in range(10):
                for j in range(10):
                    if normalized[i,j] >= .01:
                        ax.text(j,i,f'{normalized[i,j]:.2f}',ha='center',va='center',fontsize=7,
                                color='white' if normalized[i,j]>.5 else 'black')
            ax.set(xticks=range(10),yticks=range(10),xlabel='Classifier prediction',
                   ylabel='Requested condition',title='cGAN conditional confusion (row normalized)')
            fig.colorbar(im,ax=ax,label='Fraction')
            fig.savefig(root/name/'conditional_confusion.png',dpi=180); plt.close(fig)
        metrics[name] = row
        write_json(root/name/'metrics.json', row)
        with torch.no_grad():
            save_grid(g(z_all[:100], labels[:100]), root/name/'grids/evaluation.png')
            # 行固定 z、列固定 y；10 行噪声各不相同。
            if name == 'cgan':
                z = z_all[:10].repeat_interleave(10, dim=0)
                save_grid(g(z, torch.arange(10,device=device).repeat(10)), root/name/'grids/condition_control.png')
            if name == 'dcgan':
                alpha = torch.linspace(0,1,8,device=device)[None,:,None]
                z = z_all[:8,None,:]*(1-alpha)+z_all[8:16,None,:]*alpha
                save_grid(g(z.reshape(-1,ck['config']['z_dim'])), root/name/'grids/interpolation.png', nrow=8)
        fig, ax = plt.subplots(figsize=(6,3), layout='constrained')
        ax.bar(range(10), p); ax.axhline(.1, color='gray', ls='--')
        ax.set(xticks=range(10), xlabel='Predicted digit', ylabel='Fraction', title=name)
        fig.savefig(root/name/'class_distribution.png', dpi=180); plt.close(fig)
        print(name, row, flush=True)
    write_json(root/'metrics.json', dict(models=metrics, real_classifier_accuracy=float(
        (np.concatenate(real_preds)==np.asarray(real_labels)).mean()),
        definition='Fréchet distance on frozen MNIST CNN 128-D ReLU features; NOT Inception FID',
        real_reference='first N samples of untouched MNIST test split'))
    with (root/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','epoch','n_real','n_fake','MNIST_FD','class_entropy','conditional_accuracy'])
        for name,row in metrics.items():
            writer.writerow([name,row['epoch'],row['n_real'],row['n_fake'],row['mnist_feature_frechet'],
                             row['class_entropy'],row.get('conditional_accuracy','')])
    # 同样的追踪噪声，按模型和 epoch 展示完整 100 张网格。
    fig, axes = plt.subplots(len(args.models), 4, figsize=(12,3.2*len(args.models)), squeeze=False, layout='constrained')
    for i, name in enumerate(args.models):
        for j, epoch in enumerate([1,10,30,50]):
            ax = axes[i,j]; path=root/name/f'grids/epoch_{epoch:03d}.png'
            if path.exists():
                ax.imshow(Image.open(path), cmap='gray')
            ax.set_title(f'{name}, epoch {epoch}'); ax.axis('off')
    fig.savefig(root/'evolution_comparison.png',dpi=180); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['vanilla','dcgan','cgan'], default=['vanilla','dcgan','cgan'])
    p.add_argument('--config', default=str(ROOT/'configs/gan_base.yaml'))
    p.add_argument('--samples', type=int)
    evaluate(p.parse_args())
