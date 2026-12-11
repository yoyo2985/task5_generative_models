"""下载固定版本的教学示例图，记录来源和校验值，不覆盖已有素材。"""
import io
import json
import urllib.request
from PIL import Image
from common import ROOT,write_json
from extension_common import sha256


def main():
    output=ROOT/'data/extensions_v1';output.mkdir(exist_ok=True)
    sources=[
        'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png',
        'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/coffee.png',
        'https://raw.githubusercontent.com/pytorch/examples/main/fast_neural_style/images/style-images/mosaic.jpg',
        'https://raw.githubusercontent.com/pytorch/examples/main/fast_neural_style/images/style-images/candy.jpg']
    previous=json.loads((output/'sources.json').read_text(encoding='utf-8')) if (output/'sources.json').exists() else []
    old={row['path']:row for row in previous}; manifest=[]
    for url in sources:
        path=output/url.rsplit('/',1)[-1];relative=str(path.relative_to(ROOT))
        if path.exists():
            row=old.get(relative)
            if row is None or row['sha256']!=sha256(path):
                raise ValueError(f'已有素材来源未核对：{path}; 请使用单独文件名')
        else:
            body=urllib.request.urlopen(url,timeout=60).read();Image.open(io.BytesIO(body)).verify()
            path.write_bytes(body)
            row=dict(path=relative,url=url,sha256=sha256(path))
        manifest.append(row)
    write_json(output/'sources.json',manifest)


if __name__=='__main__':main()
