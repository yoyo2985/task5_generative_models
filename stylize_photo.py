"""为一张图片批量生成风格小样：支持已有参考图或自己的参考图。"""
import argparse
import hashlib
import html
import json
import time
from pathlib import Path
import torch
from PIL import Image
from torchvision.utils import save_image
from common import ROOT,device_auto,seed_all,load_config,write_json,plt
from style_transfer.adain_inference import load_adain,stylize
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer

PRESETS={
    'candy':('彩色笔触（Candy参考）','data/extensions_v1/candy.jpg'),
    'mosaic':('马赛克纹理（Mosaic参考）','data/extensions_v1/mosaic.jpg'),
    'picasso':('抽象油画（Picasso参考）','data/style/style.jpg'),
}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync():
    if device_auto().type=='cuda':torch.cuda.synchronize()


def main(args):
    if args.size<64 or args.steps<1:raise ValueError('size至少64，steps至少1')
    if any(not 0<=a<=1 for a in args.strengths):raise ValueError('AdaIN强度必须在0到1之间')
    if any(b<=0 for b in args.betas):raise ValueError('Gatys的beta必须为正数')
    seed_all(args.seed);content_path=Path(args.content).resolve();out=Path(args.output).resolve()
    references=[(key,*PRESETS[key]) for key in args.presets] if not args.reference else []
    references += [(f'custom_{i+1:02d}',Path(p).stem,p) for i,p in enumerate(args.reference or [])]
    references=[(key,title,(ROOT/path).resolve()) for key,title,path in references]
    config=dict(content=str(content_path),content_sha256=digest(content_path),method=args.method,size=args.size,seed=args.seed,
        strengths=args.strengths if args.method=='adain' else None,betas=args.betas if args.method=='gatys' else None,
        steps=args.steps if args.method=='gatys' else None,
        references=[dict(key=k,title=t,path=str(p),sha256=digest(p)) for k,t,p in references])
    out.mkdir(parents=True,exist_ok=True);manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=config:
        raise ValueError('该输出目录已有不同配置，请用--output指定新目录，例如outputs/portrait_watercolor')
    write_json(manifest,config)
    content=load_image(content_path,args.size,device_auto());save_image(content.cpu(),out/'original.png')
    model=load_adain() if args.method=='adain' else VGGFeatures(ROOT/'data/weights').to(device_auto()).eval()
    cfg=load_config(ROOT/'configs/style_transfer.yaml');cfg['steps']=args.steps
    rows=[];parameters=args.strengths if args.method=='adain' else args.betas
    for key,title,path in references:
        style=load_image(path,args.size,device_auto());save_image(style.cpu(),out/f'{key}_reference.png')
        for parameter in parameters:
            identifier=f'{key}_{args.method}_{parameter:g}';destination=out/f'{identifier}.png'
            sync();start=time.perf_counter()
            if args.method=='adain':image=stylize(model,content,style,parameter);history=None
            else:image,history=transfer(model,content,style,cfg,parameter,cfg['style_layers'])
            sync();seconds=time.perf_counter()-start
            assert image.shape==content.shape and torch.isfinite(image).all()
            save_image(image.cpu(),destination)
            rows.append(dict(id=identifier,preset=key,title=title,parameter=parameter,path=destination.name,seconds=seconds,history=history))
            write_json(out/'results.json',rows);print(identifier,'saved',round(seconds,3),'s',flush=True)
    # 原图/参考图/三个强度并排展示；绘图标签用英文，避免本机中文字体缺失。
    fig,axes=plt.subplots(len(references),2+len(parameters),figsize=(3*(2+len(parameters)),4.3*len(references)),squeeze=False,layout='constrained')
    for i,(key,title,path) in enumerate(references):
        selected=[r for r in rows if r['preset']==key]
        paths=[out/'original.png',out/f'{key}_reference.png']+[out/r['path'] for r in selected]
        titles=['Original',key+' reference']+[('Strength ' if args.method=='adain' else 'Beta ')+f'{p:g}' for p in parameters]
        for ax,picture,label in zip(axes[i],paths,titles):
            ax.imshow(Image.open(picture));ax.axis('off');ax.set_title(label)
    fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    blocks=[]
    for key,title,path in references:
        blocks.append(f'<h2>{html.escape(title)}</h2><div class="grid">')
        blocks.append(f'<figure><img src="{key}_reference.png"><figcaption>风格参考图</figcaption></figure>')
        for row in [r for r in rows if r['preset']==key]:
            label=('风格强度 ' if args.method=='adain' else '风格权重 β=')+str(row['parameter'])
            blocks.append(f'<figure><a href="{row["path"]}"><img src="{row["path"]}"></a><figcaption>{label}</figcaption></figure>')
        blocks.append('</div>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>人物风格小样</title>
<style>body{font:16px "Microsoft YaHei",sans-serif;background:#f5f3ef;color:#252525;margin:30px auto;max-width:1250px;padding:0 20px}h1{font-size:28px}.grid{display:flex;gap:12px;overflow:auto}figure{margin:0;min-width:180px;flex:1}img{width:100%;height:350px;object-fit:contain;background:white;border-radius:8px}figcaption{text-align:center;padding:10px}.original{width:220px;height:auto}p{line-height:1.7}</style>
<h1>同一原图，多种参考风格</h1><p>点击结果可打开单张图。强度越低，通常越保留输入内容；具体效果取决于参考图。AdaIN即使强度为0也会经过解码器，不能保证原图完全重建。</p><img class="original" src="original.png">'''
    (out/'gallery.html').write_text(page+''.join(blocks)+'</html>',encoding='utf-8')
    for row in rows:Image.open(out/row['path']).verify()
    write_json(out/'verification.json',dict(state='passed',outputs=len(rows),shape=list(content.shape),content_source_unchanged=digest(content_path)==config['content_sha256'],
        method=args.method,note='file/shape/finite checks; generation seconds are single runs, not latency benchmarks'))
    print('Gallery:',out/'gallery.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--content',required=True,help='原图路径，支持带空格或中文的路径（需引号）')
    p.add_argument('--presets',nargs='+',choices=list(PRESETS),default=list(PRESETS))
    p.add_argument('--reference',action='append',help='自定义参考图，可重复传入；指定后替代预置参考图')
    p.add_argument('--method',choices=['adain','gatys'],default='adain')
    p.add_argument('--strengths',nargs='+',type=float,default=[.25,.5,.75],help='仅AdaIN：低、中、高强度')
    p.add_argument('--betas',nargs='+',type=float,default=[1e4,1e5,1e6],help='仅Gatys：风格权重，内容权重固定1')
    p.add_argument('--steps',type=int,default=300,help='仅Gatys：L-BFGS外层更新数')
    p.add_argument('--size',type=int,default=512,help='长边分辨率，先512挑风格再提高到768/1024')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',default='outputs/portrait_styles_v1')
    main(p.parse_args())
