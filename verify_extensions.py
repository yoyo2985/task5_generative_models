"""核验补充实验样本数、三种子配对、复用记录和原基准未变。"""
import json
import re
import numpy as np
from PIL import Image
from common import ROOT,write_json
from extension_common import EXT,SEEDS,sha256


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    originals=read(EXT/'original_hashes.json')
    for path,digest in originals.items():assert sha256(ROOT/path.replace('\\','/'))==digest,path
    old=read(ROOT/'outputs/metrics.json')
    for model in ['vanilla','dcgan','cgan']:
        assert sha256(ROOT/f'outputs/{model}/checkpoints/last.pth')==old['models'][model]['checkpoint_sha256']
    manifest=read(EXT/'training_manifest.json');assert len(manifest)==9
    for run in manifest:
        path=ROOT/run['checkpoint'];history=read(path.parents[1]/'history.json')
        assert [r['epoch'] for r in history]==list(range(1,51))
        assert all(r['samples']==60000 for r in history)
    summary=read(EXT/'summary.json');assert len(summary['rows'])==12
    for row in summary['rows']:
        assert row['epoch']==50 and row['n_fake']==row['n_real']==5000 and row['eval_seed']==10042
        assert sum(row['predicted_counts'])==5000
        assert row['classifier_sha256']==sha256(ROOT/'outputs/classifier/mnist_eval_cnn.pth')
        assert row['checkpoint_sha256']==sha256(ROOT/row['checkpoint'].replace('\\','/'))
        if row['id'].endswith('_42') and row['variant']=='baseline':
            assert abs(row['mnist_feature_frechet']-old['models'][row['model']]['mnist_feature_frechet'])<1e-5
    for model in ['vanilla','dcgan','cgan']:
        group=[r for r in summary['rows'] if r['model']==model and r['variant']=='baseline']
        assert sorted(r['training_seed'] for r in group)==SEEDS
        values=[r['mnist_feature_frechet'] for r in group]
        assert abs(np.std(values,ddof=1)-summary['baseline_summary'][model]['mnist_feature_frechet']['sample_std'])<1e-10
    assert len(summary['smoothing_pairs'])==3
    trajectory=read(EXT/'trajectories.json');assert len(trajectory)==12
    audit=read(EXT/'diagnostics/failure_audit.json')
    assert len(audit['failure_indices'])==47 and sum(audit['secondary_failure_counts'])==47
    assert read(EXT/'diagnostics_status.json')['state']=='complete'
    style=read(EXT/'style_matrix/metrics.json');assert len(style)==9
    assert sum(bool(r['reused_original']) for r in style.values())==1
    assert all(r['steps']==300 and r['history'][-1]['step']==300 for r in style.values())
    assert read(EXT/'style_matrix/status.json')['state']=='complete'
    report=(EXT/'REPORT.md').read_text(encoding='utf-8')
    assert '尚未' not in report
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    for path in images:Image.open(EXT/path).verify()
    write_json(EXT/'verification.json',dict(state='passed',original_files_unchanged=len(originals),
        new_gan_trainings=9,baseline_results_including_reused=9,smoothing_runs=3,
        checkpoint_evaluations=12,failure_images=47,style_pairs=9,reused_style_pairs=1,
        report_images_checked=len(images),primary_evaluator_unchanged=True,eval_seed=10042))
    print('Extension output verification passed')


if __name__=='__main__':main()
