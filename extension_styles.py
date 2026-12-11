"""三内容×三风格的固定设置迁移；原dancer/Picasso结果按哈希核对后复用。"""
import json
import shutil
import time
import argparse
import torch
from PIL import Image
from torchvision.utils import save_image
from common import ROOT,load_config,seed_all,device_auto,write_json,plt
from style_transfer.gatys_vgg19 import VGGFeatures,load_image,transfer
from extension_common import EXT,sha256


def main(wait_for_training=False):
    if wait_for_training:
        while True:
            path=EXT/'training_status.json'
            status=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            done=[key for key,row in status.items() if key.startswith(('baseline_','smooth_')) and row['state']=='complete']
            if len(done)==9:break
            print('Waiting for GAN queue; completed',len(done),'/9',flush=True)
            time.sleep(15)
    seed_all(42); cfg=load_config(ROOT/'configs/style_transfer.yaml')
    output=EXT/'style_matrix';output.mkdir(parents=True,exist_ok=True)
    contents={'dancer':ROOT/'data/content/content.jpg','astronaut':ROOT/'data/extensions_v1/astronaut.png','coffee':ROOT/'data/extensions_v1/coffee.png'}
    styles={'picasso':ROOT/'data/style/style.jpg','mosaic':ROOT/'data/extensions_v1/mosaic.jpg','candy':ROOT/'data/extensions_v1/candy.jpg'}
    device=device_auto();extractor=VGGFeatures(ROOT/'data/weights').to(device).eval()
    runs={}
    if (output/'metrics.json').exists():runs=json.loads((output/'metrics.json').read_text(encoding='utf-8'))
    write_json(output/'protocol.json',dict(config=cfg,contents={k:dict(path=str(v.relative_to(ROOT)),sha256=sha256(v)) for k,v in contents.items()},
        styles={k:dict(path=str(v.relative_to(ROOT)),sha256=sha256(v)) for k,v in styles.items()},
        note='fixed beta=1e6, 300 updates, long side512; no per-image tuning; 1 matching original pair reused'))
    for cname,cpath in contents.items():
        content=load_image(cpath,512,device);save_image(content.cpu(),output/f'content_{cname}.png')
        for sname,spath in styles.items():
            key=f'{cname}__{sname}'
            if key in runs and (output/f'{key}.png').exists():continue
            if key=='dancer__picasso':
                provenance=json.loads((ROOT/'outputs/style_transfer/provenance.json').read_text(encoding='utf-8'))
                assert provenance['content_sha256']==sha256(cpath) and provenance['style_sha256']==sha256(spath)
                assert provenance['config']==cfg
                result=json.loads((ROOT/'outputs/style_transfer/metrics.json').read_text(encoding='utf-8'))['beta_1e+06']
                shutil.copy2(ROOT/'outputs/style_transfer/beta_1e+06.png',output/f'{key}.png')
                result=dict(result,reused_original=True)
            else:
                style=load_image(spath,512,device)
                image,result=transfer(extractor,content,style,cfg,cfg['style_weight'],cfg['style_layers'])
                save_image(image.cpu(),output/f'{key}.png')
                result['reused_original']=False
            result.update(content=cname,style=sname,content_sha256=sha256(cpath),style_sha256=sha256(spath))
            runs[key]=result;write_json(output/'metrics.json',runs)
            print('complete',key,flush=True)
    fig,axes=plt.subplots(4,4,figsize=(13,12),layout='constrained')
    axes[0,0].axis('off')
    for j,(sname,spath) in enumerate(styles.items(),1):
        axes[0,j].imshow(Image.open(spath));axes[0,j].set_title(sname);axes[0,j].axis('off')
    for i,cname in enumerate(contents,1):
        axes[i,0].imshow(Image.open(contents[cname]));axes[i,0].set_title(cname);axes[i,0].axis('off')
        for j,sname in enumerate(styles,1):
            axes[i,j].imshow(Image.open(output/f'{cname}__{sname}.png'));axes[i,j].axis('off')
    fig.savefig(output/'matrix.png',dpi=160);plt.close(fig)
    write_json(output/'status.json',dict(state='complete',pairs=9,new_runs=8,reused_original=1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-training',action='store_true')
    main(parser.parse_args().wait_for_training)
