"""正式交付完整性检查，不将 smoke 结果计入完成状态。"""
import hashlib
import json
import re
import torch
from PIL import Image
from common import ROOT, write_json


def main():
    output=ROOT/'outputs'
    def read(path):
        return json.loads((output/path).read_text(encoding='utf-8'))
    metrics=read('metrics.json')
    fixed=[]
    for name in ['vanilla','dcgan','cgan']:
        history=read(f'{name}/history.json')
        assert [row['epoch'] for row in history]==list(range(1,51)),name
        assert all(row['samples']==60000 for row in history),name
        row=metrics['models'][name]
        assert row['epoch']==50 and row['n_real']==row['n_fake']==5000
        assert sum(row['predicted_counts'])==5000
        assert 0<=row['class_entropy']<=2.302586 and row['mnist_feature_frechet']>=0
        ck=output/name/'checkpoints/last.pth'
        assert hashlib.sha256(ck.read_bytes()).hexdigest()==row['checkpoint_sha256']
        fixed.append(torch.load(output/name/'fixed_samples.pth',weights_only=True)['z'])
        for epoch in [1,10,30,50]:
            Image.open(output/name/f'grids/epoch_{epoch:03d}.png').verify()
    assert torch.equal(fixed[0],fixed[1]) and torch.equal(fixed[1],fixed[2])
    classifier=read('classifier/metrics.json')
    assert len(classifier['history'])==5 and classifier['train_samples']==60000 and classifier['test_samples']==10000
    assert 0<=metrics['models']['cgan']['conditional_accuracy']<=1
    style=read('style_transfer/metrics.json')
    assert len(style)==6
    assert all(row['steps']==300 and row['history'][-1]['step']==300 for row in style.values())
    assert read('style_transfer/provenance.json')['config']['image_size']==512
    report=(output/'REPORT.md').read_text(encoding='utf-8')
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    for path in images:
        Image.open(output/path).verify()
    write_json(output/'verification.json',dict(state='passed',gan_models=3,epochs_per_model=50,
        training_samples_per_epoch=60000,eval_samples_per_model=5000,style_runs=6,
        style_updates_per_run=300,report_images_checked=len(images),fixed_noise_identical=True))
    print('Formal output verification passed')


if __name__=='__main__':
    main()
