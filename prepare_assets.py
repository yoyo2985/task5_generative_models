"""下载 PyTorch 官方教程素材和 VGG19 权重；保留来源和 SHA256。"""
import hashlib
import urllib.request
from common import ROOT, write_json


def main():
    sources = {
        'content': ('data/content/content.jpg','https://raw.githubusercontent.com/pytorch/tutorials/main/_static/img/neural-style/dancing.jpg'),
        'style': ('data/style/style.jpg','https://raw.githubusercontent.com/pytorch/tutorials/main/_static/img/neural-style/picasso.jpg')}
    import json
    from PIL import Image
    manifest={}
    manifest_path=ROOT/'data/asset_sources.json'
    previous=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    for name,(relative,url) in sources.items():
        path=ROOT/relative; path.parent.mkdir(parents=True,exist_ok=True)
        downloaded=not path.exists()
        if downloaded:
            print('Downloading',url,flush=True)
            temporary=path.with_suffix('.download')
            urllib.request.urlretrieve(url,temporary)
            Image.open(temporary).verify()
            temporary.replace(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if not downloaded and previous.get(name,{}).get('sha256')==digest:
            manifest[name]=previous[name]
        else:
            manifest[name]=dict(path=relative,url=url if downloaded else None,sha256=digest,
                note='PyTorch tutorial example; educational use, not a claim of public-domain status' if downloaded
                     else 'Existing local image; source and usage rights supplied by the user')
    write_json(ROOT/'data/asset_sources.json',manifest)
    import torch
    from torchvision.models import VGG19_Weights
    torch.hub.set_dir(str(ROOT/'data/weights'))
    VGG19_Weights.DEFAULT.get_state_dict(progress=True,check_hash=True)


if __name__=='__main__':
    main()
