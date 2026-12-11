"""对异常慢点进行事后同设置复测；保留原始记录，不挑最快一次。"""
import time
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from common import ROOT,load_config,seed_all,device_auto,write_json,plt
from extension_common import sha256
from mechanisms_common import OUT,read
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer


def main():
    target=OUT/'styles/dancer__picasso__beta_100000.png';destination=OUT/'style_timing_audit';destination.mkdir(exist_ok=True)
    record=destination/'summary.json'
    if record.exists() and read(record).get('state')=='complete':
        assert read(record)['original_png_sha256']==sha256(target);return
    seed_all(42);cfg=load_config(ROOT/'configs/style_transfer.yaml');extractor=VGGFeatures(ROOT/'data/weights').to(device_auto()).eval()
    content=load_image(ROOT/'data/content/content.jpg',512,device_auto());style=load_image(ROOT/'data/style/style.jpg',512,device_auto())
    original=read(OUT/'styles/metrics.json')['dancer__picasso__beta_100000']
    protected={name:sha256(OUT/'styles'/name) for name in ['metrics.json','summary.json']}
    transfer(extractor,content,style,dict(cfg,steps=1),1e5,cfg['style_layers'])
    rows=[]
    for repeat in range(3):
        if device_auto().type=='cuda':torch.cuda.synchronize()
        wall=time.perf_counter();cpu=time.process_time()
        image,history=transfer(extractor,content,style,cfg,1e5,cfg['style_layers'])
        if device_auto().type=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-wall;cpu_seconds=time.process_time()-cpu
        output=destination/f'beta100000_repeat{repeat}.png';save_image(image.cpu(),output)
        pixels=np.asarray(Image.open(output));reference=np.asarray(Image.open(target))
        row=dict(repeat=repeat,wall_seconds=seconds,cpu_process_seconds=cpu_seconds,
            closure_calls=history['closure_calls'],updates=history['steps'],
            png_pixel_identical=bool(np.array_equal(pixels,reference)),
            maximum_uint8_pixel_difference=int(np.abs(pixels.astype(int)-reference.astype(int)).max()))
        rows.append(row);print(row,flush=True)
    for name,digest in protected.items():assert sha256(OUT/'styles'/name)==digest
    values=[r['wall_seconds'] for r in rows]
    write_json(record,dict(state='complete',reason='post-hoc retiming of349-second beta1e5 observation; no new hyperparameters',
        original_seconds=original['wall_seconds'],original_closure_calls=original['histories'][0]['closure_calls'],
        original_png_sha256=sha256(target),rows=rows,mean_seconds=float(np.mean(values)),sample_std_seconds=float(np.std(values,ddof=1)),
        caveat='original timing retained in primary Pareto points; source of historical wall-time spike not established; do not select fastest repeat'))
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    ax.bar(['Original']+[f'Repeat{i+1}' for i in range(3)],[original['wall_seconds']]+values)
    ax.set(ylabel='Synchronized wall seconds',title='Same image, beta1e5,300 updates: post-hoc timing audit')
    fig.savefig(destination/'timing_audit.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
