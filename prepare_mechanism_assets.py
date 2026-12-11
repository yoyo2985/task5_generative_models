"""下载官方FID权重和AdaIN仓库发布权重，记录版本、许可证与SHA256。"""
import hashlib
import urllib.request
import torch
from common import ROOT,write_json
from mechanisms_common import OUT,read


def download(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temporary=path.with_suffix(path.suffix+'.download')
        print('Downloading',url,flush=True)
        request=urllib.request.Request(url,headers={'User-Agent':'task5-generative-models'})
        with urllib.request.urlopen(request,timeout=60) as source,temporary.open('wb') as destination:
            while True:
                chunk=source.read(1024*1024)
                if not chunk:break
                destination.write(chunk)
        temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={
        'fid_inception':('https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth',ROOT/'data/weights/checkpoints/pt_inception-2015-12-05-6726825d.pth'),
        'adain_vgg':('https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth',ROOT/'data/adain/vgg_normalised.pth'),
        'adain_decoder':('https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth',ROOT/'data/adain/decoder.pth')}
    manifest=read(OUT/'asset_sources.json') if (OUT/'asset_sources.json').exists() else {}
    for key,(url,path) in sources.items():
        digest=download(url,path)
        if key in manifest:assert manifest[key]['sha256']==digest,key
        if key=='fid_inception':assert digest.startswith('6726825d')
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert isinstance(state,dict) and any(torch.is_tensor(v) for v in state.values())
        manifest[key]=dict(url=url,path=path.relative_to(ROOT).as_posix(),sha256=digest,bytes=path.stat().st_size)
        write_json(OUT/'asset_sources.json',manifest)
        print('Validated',key,digest,flush=True)
    upstream=ROOT/'third_party/adain';upstream.mkdir(parents=True,exist_ok=True)
    for name in ['net.py','function.py','LICENSE']:
        url=f'https://raw.githubusercontent.com/naoto0804/pytorch-AdaIN/v0.0.0/{name}'
        path=upstream/name;digest=download(url,path)
        manifest['source_'+name]=dict(url=url,sha256=digest,path=path.relative_to(ROOT).as_posix())
    write_json(OUT/'asset_sources.json',manifest)
    (upstream/'PROVENANCE.md').write_text('Source: naoto0804/pytorch-AdaIN, tag v0.0.0. MIT license in LICENSE.\nWeights fetched from the same release; SHA256 recorded in outputs/extensions_v3/asset_sources.json.\nNo decoder training or fine-tuning performed in this coursework.\n',encoding='utf-8')


if __name__=='__main__':main()
