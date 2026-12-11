"""等时间、AdaIN、Pareto、初始化与相对TV的统一风格实验。"""
import csv
import time
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.utils import save_image
from PIL import Image
from common import ROOT,load_config,device_auto,seed_all,write_json,plt
from mechanisms_common import OUT,read
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer
from style_transfer.adain_inference import load_adain,stylize
from overnight_styles import common_metrics


def sync():
    if device_auto().type=='cuda':torch.cuda.synchronize()


def nondominated(points,keys):
    result=[]
    for i,row in enumerate(points):
        x=np.asarray([row[key] for key in keys])
        dominated=False
        for j,other in enumerate(points):
            if i==j:continue
            y=np.asarray([other[key] for key in keys])
            if np.all(y<=x) and np.any(y<x):dominated=True;break
        if not dominated:result.append(row['id'])
    return result


def main():
    seed_all(42);cfg=load_config(ROOT/'configs/style_transfer.yaml');output=OUT/'styles';output.mkdir(parents=True,exist_ok=True)
    pairs={
        'dancer__picasso':(ROOT/'data/content/content.jpg',ROOT/'data/style/style.jpg'),
        'astronaut__mosaic':(ROOT/'data/extensions_v1/astronaut.png',ROOT/'data/extensions_v1/mosaic.jpg'),
        'coffee__candy':(ROOT/'data/extensions_v1/coffee.png',ROOT/'data/extensions_v1/candy.jpg')}
    extractor=VGGFeatures(ROOT/'data/weights').to(device_auto()).eval();adain=load_adain()
    rows=read(output/'metrics.json') if (output/'metrics.json').exists() else {}
    def deliver(key,pair,method,image,wall,histories=None,**metadata):
        destination=output/f'{key}.png';save_image(image.detach().cpu(),destination)
        cp,sp=pairs[pair];content=load_image(cp,512,device_auto());style=load_image(sp,512,device_auto())
        metrics=common_metrics(extractor,load_image(destination,512,device_auto()),content,style,cfg)
        row=dict(id=key,pair=pair,method=method,wall_seconds=wall,metrics=metrics,histories=histories or [],**metadata)
        rows[key]=row;write_json(output/'metrics.json',rows);print('delivered',key,wall,metrics,flush=True)
        return row
    for pair,(cp,sp) in pairs.items():
        content=load_image(cp,512,device_auto());style=load_image(sp,512,device_auto())
        csmall=load_image(cp,256,device_auto());ssmall=load_image(sp,256,device_auto())
        # 预热共同评估器及AdaIN，不将权重读取/图像I/O计入推理墙钟。
        with torch.no_grad():extractor(content,cfg['style_layers']);stylize(adain,content,style)
        # 两种分辨率各一次完整前后向预热，不保留输出，不计入正式时间。
        for warm_content,warm_style in [(csmall,ssmall),(content,style)]:
            warm_image,warm_history=transfer(extractor,warm_content,warm_style,dict(cfg,steps=1),cfg['style_weight'],cfg['style_layers'])
        del warm_image,warm_history
        for rep in range(3):
            multi_key=f'{pair}__multi_r{rep}'
            if multi_key not in rows:
                sync();start=time.perf_counter()
                small,h1=transfer(extractor,csmall,ssmall,dict(cfg,steps=150),cfg['style_weight'],cfg['style_layers'])
                initial=F.interpolate(small,size=content.shape[-2:],mode='bilinear',align_corners=False).clamp(0,1)
                image,h2=transfer(extractor,content,style,dict(cfg,steps=150),cfg['style_weight'],cfg['style_layers'],initial=initial)
                sync();wall=time.perf_counter()-start
                deliver(multi_key,pair,'multiscale',image,wall,[h1,h2],repeat=rep,outer_updates=300)
            budget=rows[multi_key]['wall_seconds'];iso_key=f'{pair}__iso_r{rep}'
            if iso_key not in rows:
                sync();start=time.perf_counter()
                image,h=transfer(extractor,content,style,dict(cfg,steps=10000),cfg['style_weight'],cfg['style_layers'],max_wall_seconds=budget)
                sync();wall=time.perf_counter()-start
                deliver(iso_key,pair,'isotime_512',image,wall,[h],repeat=rep,outer_updates=h['steps'],wall_budget=budget,
                    relative_time_error=(wall-budget)/budget)
        # 三组固定权重原始全分辨率控制；舞者的1e6点与Pareto扫描共用。
        key=pair+'__full512'
        if key not in rows:
            sync();start=time.perf_counter();image,h=transfer(extractor,content,style,cfg,cfg['style_weight'],cfg['style_layers']);sync()
            deliver(key,pair,'full512',image,time.perf_counter()-start,[h],outer_updates=300)
        # 30次同步纯推理计时，另存alpha=0..1的质量点；预训练成本不计入单张延迟。
        for strength in [0,.25,.5,.75,1]:
            key=f'{pair}__adain_{strength:g}'
            if key in rows:continue
            repeats=30;timings=[]
            for _ in range(3):stylize(adain,content,style,strength)
            for _ in range(repeats):
                sync();start=time.perf_counter();image=stylize(adain,content,style,strength);sync();timings.append(time.perf_counter()-start)
            deliver(key,pair,'adain',image,float(np.median(timings)),strength=strength,timing_repeats=repeats,
                latency_p10=float(np.percentile(timings,10)),latency_p90=float(np.percentile(timings,90)),
                preprocessing='RGB0..1, no ImageNet normalization; reflect-pad content to multiple8 then crop output',
                encoder='pretrained vgg_normalised relu4_1; differs from common evaluation VGG19 AvgPool')
        for fraction in [.01,.1]:
            key=f'{pair}__relative_tv_{fraction:g}'
            if key in rows:continue
            sync();start=time.perf_counter()
            image,h=transfer(extractor,content,style,dict(cfg,relative_tv_fraction=fraction),cfg['style_weight'],cfg['style_layers'])
            sync();wall=time.perf_counter()-start
            ratio=h['effective_tv_weight']*h['initial_tv']/(h['initial_primary']+1e-8)
            deliver(key,pair,'relative_tv',image,wall,[h],fraction=fraction,effective_gamma=h['effective_tv_weight'],
                achieved_initial_fraction=ratio,outer_updates=300)
    # 所有Pareto点在本批串行测量；1e6点复用本批full512，其他4点新运行。
    pair='dancer__picasso';cp,sp=pairs[pair]
    content=load_image(cp,512,device_auto());style=load_image(sp,512,device_auto())
    for beta in [1e3,1e4,1e5,1e7]:
        key=f'{pair}__beta_{beta:g}'
        if key in rows:continue
        sync();start=time.perf_counter();image,h=transfer(extractor,content,style,cfg,beta,cfg['style_layers']);sync()
        deliver(key,pair,'beta_scan',image,time.perf_counter()-start,[h],beta=beta,outer_updates=300)
    for noise_seed in [32042,32043,32044]:
        key=f'{pair}__noise_{noise_seed}'
        if key in rows:continue
        initial=torch.rand(content.shape,generator=torch.Generator(device=device_auto()).manual_seed(noise_seed),device=device_auto())
        sync();start=time.perf_counter();image,h=transfer(extractor,content,style,cfg,cfg['style_weight'],cfg['style_layers'],initial=initial);sync()
        deliver(key,pair,'uniform_noise_initialization',image,time.perf_counter()-start,[h],noise_seed=noise_seed,outer_updates=300)
    points=[]
    for key,row in rows.items():
        if row['pair']!=pair or row['method'] in ['relative_tv','uniform_noise_initialization']:continue
        if row['method'] in ['multiscale','isotime_512']:continue
        points.append(dict(id=key,method=row['method'],content=row['metrics']['content_loss'],style=row['metrics']['style_loss'],time=row['wall_seconds']))
    for method in ['multiscale','isotime_512']:
        group=[r for r in rows.values() if r['pair']==pair and r['method']==method]
        points.append(dict(id=pair+'__'+method+'_mean3',method=method,
            content=float(np.mean([r['metrics']['content_loss'] for r in group])),
            style=float(np.mean([r['metrics']['style_loss'] for r in group])),
            time=float(np.mean([r['wall_seconds'] for r in group])),repeats=3,
            time_sample_std=float(np.std([r['wall_seconds'] for r in group],ddof=1))))
    iso_pairs=[]
    for pair in pairs:
        for rep in range(3):
            multi=rows[f'{pair}__multi_r{rep}'];iso=rows[f'{pair}__iso_r{rep}']
            iso_pairs.append(dict(pair=pair,repeat=rep,multi_seconds=multi['wall_seconds'],iso_seconds=iso['wall_seconds'],iso_updates=iso['outer_updates'],
                time_error=iso['relative_time_error'],multi_objective=multi['metrics']['content_plus_style'],iso_objective=iso['metrics']['content_plus_style'],
                objective_delta_multi_minus_iso=multi['metrics']['content_plus_style']-iso['metrics']['content_plus_style']))
    write_json(output/'summary.json',dict(rows=rows,isotime_pairs=iso_pairs,pareto_points=points,
        nondominated_quality2d=nondominated(points,['content','style']),nondominated_quality_time3d=nondominated(points,['content','style','time']),
        caveats='common loss is Gatys objective and can favor Gatys over AdaIN; timing excludes I/O/model loading; matched decoder uses its own encoder; empirical nondominated points are not a global Pareto frontier'))
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['id','pair','method','seconds','content_loss','style_loss','TV','objective'])
        for key,row in rows.items():m=row['metrics'];writer.writerow([key,row['pair'],row['method'],row['wall_seconds'],m['content_loss'],m['style_loss'],m['tv'],m['content_plus_style']])
    fig,axes=plt.subplots(3,5,figsize=(15,9),layout='constrained')
    for i,pair in enumerate(pairs):
        keys=[pair+'__full512',pair+'__multi_r0',pair+'__iso_r0',pair+'__adain_1',pair+'__relative_tv_0.1']
        for ax,key,title in zip(axes[i],keys,['512 / 300','Multiscale','512 / iso-time','AdaIN strength1','Relative TV10%']):
            ax.imshow(Image.open(output/f'{key}.png'));ax.axis('off');ax.set_title(title)
    fig.savefig(output/'paradigm_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method in sorted(set(p['method'] for p in points)):
        group=[p for p in points if p['method']==method]
        axes[0].scatter([p['content'] for p in group],[p['style'] for p in group],label=method)
        axes[1].scatter([p['time'] for p in group],[p['content']+1e6*p['style'] for p in group],label=method)
    # 按风格权重顺序连接扫描点，并标出有限候选集中的非支配点。
    beta_keys=[f'dancer__picasso__beta_{beta:g}' for beta in [1e3,1e4,1e5]]+['dancer__picasso__full512','dancer__picasso__beta_1e+07']
    beta_points=[next(p for p in points if p['id']==key) for key in beta_keys]
    axes[0].plot([p['content'] for p in beta_points],[p['style'] for p in beta_points],color='gray',lw=.8)
    for p,beta in zip(beta_points,[1e3,1e4,1e5,1e6,1e7]):
        axes[0].annotate(f'beta={beta:.0e}',(p['content'],p['style']),fontsize=7,xytext=(3,4),textcoords='offset points')
    for p in points:
        if p['method']=='adain':axes[0].annotate('a='+p['id'].rsplit('_',1)[-1],(p['content'],p['style']),fontsize=7,xytext=(3,-9),textcoords='offset points')
    frontier=nondominated(points,['content','style'])
    selected=[p for p in points if p['id'] in frontier]
    axes[0].scatter([p['content'] for p in selected],[p['style'] for p in selected],s=130,facecolors='none',edgecolors='black',label='Nondominated candidates')
    axes[0].set(xlabel='Common content loss',ylabel='Common style loss',xscale='log',yscale='log')
    axes[1].set(xlabel='Wall seconds',ylabel='Common C + 1e6 S',xscale='log',yscale='log')
    for ax in axes:ax.legend(fontsize=7)
    fig.savefig(output/'empirical_pareto.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    initial_keys=['dancer__picasso__full512']+[f'dancer__picasso__noise_{seed}' for seed in [32042,32043,32044]]
    for key in initial_keys:
        row=rows[key];trace=row['histories'][0]['history']
        for ax,metric in zip(axes,['content_loss','style_loss']):
            ax.plot([r['step'] for r in trace],[r[metric] for r in trace],label='content' if row['method']=='full512' else str(row['noise_seed']))
            ax.set(xlabel='L-BFGS update',ylabel=metric,yscale='log');ax.legend(fontsize=8)
    fig.savefig(output/'initialization_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(12,3.5),layout='constrained')
    for ax,key in zip(axes,initial_keys):
        ax.imshow(Image.open(output/f'{key}.png'));ax.axis('off');ax.set_title('Content init' if key.endswith('full512') else key.rsplit('_',1)[-1])
    fig.savefig(output/'initialization_comparison.png',dpi=160);plt.close(fig)
    write_json(output/'status.json',dict(state='complete',outputs=len(rows),isotime_pairs=9))


if __name__=='__main__':main()
