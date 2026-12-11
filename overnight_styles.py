"""固定三对素材的TV与多尺度实验，另做匹配计时的512像素重复控制。"""
import csv
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.utils import save_image
from PIL import Image
from common import ROOT,seed_all,load_config,device_auto,write_json,plt
from extension_common import sha256
from overnight_common import OUT,read
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer,gram,total_variation


@torch.no_grad()
def common_metrics(extractor,image,content,style,cfg):
    layers=cfg['style_layers'];cl=cfg['content_layer'];got=extractor(image,list(set(layers+[cl])))
    ct=extractor(content,[cl])[cl];st=extractor(style,layers)
    c=F.mse_loss(got[cl],ct).item();s=sum(F.mse_loss(gram(got[key]),gram(st[key])) for key in layers)/len(layers)
    return dict(content_loss=c,style_loss=s.item(),content_plus_style=c+cfg['style_weight']*s.item(),
        tv=total_variation(image).item(),pixel_mse_to_content=F.mse_loss(image,content).item(),
        definition='common evaluation on saved 8-bit RGB PNG; TV excluded from content_plus_style')


def main():
    seed_all(42);cfg=load_config(ROOT/'configs/style_transfer.yaml');output=OUT/'styles';output.mkdir(parents=True,exist_ok=True)
    plan=dict(reason='matched serial timing control; registered before v2 style optimization',
        new_completed_settings=12,primary_reference_pairs_reused=3,fresh_timing_controls=3,
        tv_alternatives=6,multiscale=3,pairs=['dancer__picasso','astronaut__mosaic','coffee__candy'],
        gamma=[0,.1,1.0],tv_definition='mean(abs(horizontal difference))+mean(abs(vertical difference))')
    if not (OUT/'style_timing_addendum.json').exists():write_json(OUT/'style_timing_addendum.json',plan)
    else:assert read(OUT/'style_timing_addendum.json')==plan
    pairs={
        'dancer__picasso':(ROOT/'data/content/content.jpg',ROOT/'data/style/style.jpg'),
        'astronaut__mosaic':(ROOT/'data/extensions_v1/astronaut.png',ROOT/'data/extensions_v1/mosaic.jpg'),
        'coffee__candy':(ROOT/'data/extensions_v1/coffee.png',ROOT/'data/extensions_v1/candy.jpg')}
    extractor=VGGFeatures(ROOT/'data/weights').to(device_auto()).eval()
    rows=read(output/'metrics.json') if (output/'metrics.json').exists() else {}
    sources={}
    for pair,(cp,sp) in pairs.items():
        content=load_image(cp,512,device_auto());style=load_image(sp,512,device_auto())
        original=ROOT/f'outputs/extensions_v1/style_matrix/{pair}.png'
        sources[pair]=dict(content_sha256=sha256(cp),style_sha256=sha256(sp),v1_reference_sha256=sha256(original))
        reference=output/f'{pair}__v1_reference.png'
        if not reference.exists():shutil.copy2(original,reference)
        variants=[('full512',0),('tv_0.1',.1),('tv_1',1.0),('multiscale',0)]
        for variant,gamma in variants:
            key=pair+'__'+variant;destination=output/f'{key}.png'
            if key in rows and destination.exists():continue
            torch.cuda.synchronize() if device_auto().type=='cuda' else None
            start=time.perf_counter()
            if variant=='multiscale':
                small_content=load_image(cp,256,device_auto());small_style=load_image(sp,256,device_auto())
                first,h1=transfer(extractor,small_content,small_style,dict(cfg,steps=150,tv_weight=0),cfg['style_weight'],cfg['style_layers'])
                initial=F.interpolate(first,size=content.shape[-2:],mode='bilinear',align_corners=False).clamp(0,1)
                image,h2=transfer(extractor,content,style,dict(cfg,steps=150,tv_weight=0),cfg['style_weight'],cfg['style_layers'],initial=initial)
                histories=[h1,h2];updates=300;closure_calls=h1['closure_calls']+h2['closure_calls']
            else:
                image,h=transfer(extractor,content,style,dict(cfg,tv_weight=gamma),cfg['style_weight'],cfg['style_layers'])
                histories=[h];updates=cfg['steps'];closure_calls=h['closure_calls']
            torch.cuda.synchronize() if device_auto().type=='cuda' else None
            wall=time.perf_counter()-start
            save_image(image.cpu(),destination)
            # 对控制、TV、多尺度和旧图统一以实际交付PNG重算损失，避免量化口径混用。
            reloaded=load_image(destination,512,device_auto())
            metrics=common_metrics(extractor,reloaded,content,style,cfg)
            row=dict(pair=pair,variant=variant,tv_weight=gamma,outer_updates=updates,closure_calls=closure_calls,
                wall_seconds=wall,histories=histories,common_metrics=metrics,sha256=sha256(destination),
                reference_common_metrics=common_metrics(extractor,load_image(reference,512,device_auto()),content,style,cfg))
            if variant=='full512':
                a=np.asarray(Image.open(destination)).astype(np.int16);b=np.asarray(Image.open(reference)).astype(np.int16)
                row['v1_replay_max_pixel_difference']=int(np.abs(a-b).max())
                row['v1_replay_pixel_identical']=bool(np.array_equal(a,b))
            rows[key]=row;write_json(output/'metrics.json',rows);print('complete',key,metrics,flush=True)
    write_json(output/'sources.json',sources)
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['pair','variant','TV_weight','updates','closure_calls','wall_seconds','content_loss','style_loss','TV','content_plus_style'])
        for row in rows.values():
            m=row['common_metrics'];writer.writerow([row['pair'],row['variant'],row['tv_weight'],row['outer_updates'],row['closure_calls'],row['wall_seconds'],m['content_loss'],m['style_loss'],m['tv'],m['content_plus_style']])
    fig,axes=plt.subplots(3,5,figsize=(15,9),layout='constrained')
    for i,(pair,(cp,sp)) in enumerate(pairs.items()):
        paths=[cp]+[output/f'{pair}__{variant}.png' for variant in ['full512','tv_0.1','tv_1','multiscale']]
        for ax,path,title in zip(axes[i],paths,['Content','512 / no TV','TV=0.1','TV=1.0','256 -> 512']):
            ax.imshow(Image.open(path));ax.axis('off');ax.set_title(title)
    fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    write_json(output/'status.json',dict(state='complete',new_settings=12,reference_pairs_reused=3))


if __name__=='__main__':main()
