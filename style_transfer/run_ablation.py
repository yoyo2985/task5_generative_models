"""权重比与特征层消融；默认 6 个不同设置（复用 full, beta=1e6）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import torch
from torchvision.utils import save_image
from common import ROOT, load_config, seed_all, device_auto, write_json, plt
from style_transfer.gatys_vgg19 import VGGFeatures, load_image, transfer
from summarize_style import export


def plate(paths, titles, output):
    from PIL import Image
    fig, axes = plt.subplots(1,len(paths),figsize=(3.3*len(paths),3.8),layout='constrained',squeeze=False)
    for ax, path, title in zip(axes[0],paths,titles):
        ax.imshow(Image.open(path)); ax.set_title(title); ax.axis('off')
    fig.savefig(output,dpi=180); plt.close(fig)


def main(args):
    cfg = load_config(args.config)
    if args.steps: cfg['steps']=args.steps
    if args.size: cfg['image_size']=args.size
    seed_all(cfg['seed'])
    device = device_auto()
    output = ROOT/cfg['output_root']
    if args.steps or args.size: output = output/'smoke'
    output.mkdir(parents=True,exist_ok=True)
    for name in ['content','style']:
        if not (ROOT/cfg[name]).is_file():
            raise FileNotFoundError(f'请在 {cfg[name]} 放入图像，或运行 python prepare_assets.py')
    extractor = VGGFeatures(ROOT/'data/weights').to(device).eval()
    content = load_image(ROOT/cfg['content'], cfg['image_size'], device)
    style = load_image(ROOT/cfg['style'], cfg['image_size'], device)
    save_image(content.cpu(),output/'content.png'); save_image(style.cpu(),output/'style.png')
    runs = {}
    jobs = [(f'beta_{beta:g}', beta, cfg['style_layers']) for beta in cfg['style_weights']]
    jobs += [(name, cfg['style_weight'], layers) for name,layers in cfg['layer_sets'].items() if name!='full']
    for name,beta,layers in jobs:
        image, result = transfer(extractor,content,style,cfg,beta,layers)
        save_image(image.cpu(),output/f'{name}.png')
        runs[name]=result
        write_json(output/'metrics.json',runs)
    default = f"beta_{cfg['style_weight']:g}"
    plate([output/'content.png',output/'style.png',output/f'{default}.png'],
          ['Content','Style','Transfer'],output/'triptych.png')
    plate([output/f'beta_{b:g}.png' for b in cfg['style_weights']],
          [f'Beta = {b:g}' for b in cfg['style_weights']],output/'weight_scan.png')
    plate([output/'shallow.png',output/f'{default}.png',output/'deep.png'],
          ['Shallow: conv1_1, conv2_1','Full: conv1_1 ... conv5_1','Deep: conv4_1, conv5_1'],output/'layer_ablation.png')
    export(output)
    provenance = dict(config=cfg, device=str(device), torch=torch.__version__,
                      weights='torchvision VGG19_Weights.DEFAULT (IMAGENET1K_V1)',
                      feature_definition='pre-ReLU convolution output; MaxPool replaced by AvgPool')
    for name in ['content','style']:
        provenance[f'{name}_sha256']=hashlib.sha256((ROOT/cfg[name]).read_bytes()).hexdigest()
    write_json(output/'provenance.json',provenance)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/style_transfer.yaml'))
    p.add_argument('--steps',type=int,help='冒烟测试覆盖，输出至 smoke/')
    p.add_argument('--size',type=int,help='冒烟测试覆盖，输出至 smoke/')
    main(p.parse_args())
