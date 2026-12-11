"""核验15次完整训练、102项评测、原文件保护及12项风格优化。"""
import math
import re
import numpy as np
import torch
from PIL import Image
from common import ROOT,write_json
from overnight_common import OUT,read
from extension_common import sha256


def main():
    protected=read(OUT/'protected_hashes.json')
    for path,digest in protected.items():assert sha256(ROOT/path)==digest,path
    assert read(OUT/'logic_check.json')['state']=='passed'
    assert read(OUT/'evaluation_logic_check.json')['state']=='passed'
    manifest=read(OUT/'manifest.json');assert len(manifest)==15
    for run in manifest:
        ck=torch.load(ROOT/run['checkpoint'],map_location='cpu',weights_only=False)
        assert ck['epoch']==50 and len(ck['history'])==50 and all(r['samples']==60000 for r in ck['history'])
        assert ck['ema_updates']==41*math.ceil(60000/128)
        assert ck['opt_g']['param_groups'][0]['lr']==.0002
        assert ck['opt_d']['param_groups'][0]['lr'] in [.0001,.0002,.0004]
        assert ck['config']['seed']==run['seed'] and ck['config']['real_label']==1
    summary=read(OUT/'summary.json');rows=summary['rows'];assert len(rows)==102
    assert len(set(row['id'] for row in rows))==102
    assert len(summary['ema_pairs'])==30
    for row in rows:
        assert row['n_real']==row['n_fake']==5000 and row['eval_seed']==10042
        for encoder,path in [('A',ROOT/'outputs/classifier/mnist_eval_cnn.pth'),('B',ROOT/'outputs/extensions_v1/diagnostics/secondary_classifier/model.pth')]:
            metric=row['evaluators'][encoder]
            assert metric['classifier_sha256']==sha256(path) and np.isfinite(metric['fd']) and metric['fd']>=0
            assert sum(metric['predicted_counts'])==5000
            assert len(metric['per_class'])==10
        if row['variant'].endswith('calibrated'):
            assert row['calibrated_bn_layers']==2 and row['calibration_seed']==20042
        source=ROOT/row['checkpoint'];assert sha256(source)==row['checkpoint_sha256']
        Image.open(OUT/f"evaluation/{row['id']}/grid.png").verify()
    for encoder in ['A','B']:
        for model,entry in summary['ema_summary'][encoder].items():
            values=entry['delta']['values'];assert len(values)==3
            assert abs(np.std(values,ddof=1)-entry['delta']['sample_std'])<1e-8
    replay=read(OUT/'raw_replay.json');assert len(replay)==9
    style=read(OUT/'styles/metrics.json');assert len(style)==12
    assert read(OUT/'styles/status.json')['state']=='complete'
    for key,row in style.items():
        assert row['outer_updates']==300 and row['closure_calls']>=300
        assert row['sha256']==sha256(OUT/f'styles/{key}.png')
        Image.open(OUT/f'styles/{key}.png').verify()
        assert all(np.isfinite(row['common_metrics'][key]) for key in ['content_loss','style_loss','tv','content_plus_style'])
    report=(OUT/'REPORT.md').read_text(encoding='utf-8')
    links=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    for path in links:Image.open(OUT/path).verify()
    write_json(OUT/'verification.json',dict(state='passed',new_gan_trainings=15,epochs_per_training=50,
        dual_evaluations=102,evaluation_samples=5000,style_optimizations=12,old_files_unchanged=len(protected),
        raw_replays_g_equal=sum(r['g_bitwise_equal'] for r in replay),raw_replays_d_equal=sum(r['d_bitwise_equal'] for r in replay),
        report_images_checked=len(links),evaluated_grids_checked=102))
    print('Overnight verification passed')


if __name__=='__main__':main()
