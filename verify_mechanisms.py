"""核验新训练、FID来源、全部机制指标、等时间误差及旧文件保护。"""
import re
import numpy as np
import torch
from PIL import Image
from common import ROOT,write_json
from extension_common import sha256
from mechanisms_common import OUT,read


def main():
    protected=read(OUT/'protected_hashes.json')
    for path,digest in protected.items():assert sha256(ROOT/path)==digest,path
    assert read(OUT/'sn_logic_check.json')['state']=='passed'
    assert read(OUT/'analysis_logic_check.json')['state']=='passed'
    assert read(OUT/'fid_dependency_check.json')['state']=='passed'
    audit=read(OUT/'sn_constraint_audit.json')['rows'];assert len(audit)==36
    assert sum(r['sn'] for r in audit)==18 and all(np.isfinite(r['effective_matrix_spectral_norm']) for r in audit)
    manifest=read(OUT/'manifest.json');assert len(manifest)==9
    for run in manifest:
        ck=torch.load(ROOT/run['checkpoint'],map_location='cpu',weights_only=False)
        assert ck['epoch']==50 and len(ck['history'])==50 and all(row['samples']==60000 for row in ck['history'])
        assert ck['config']['spectral_norm_d']==run['sn']
        assert sum(key.endswith('weight_orig') for key in ck['d'])==(3 if run['sn'] else 0)
        assert ck['config']['lr_g']==(.0001 if run['ttur'] else .0002)
        assert ck['config']['lr_d']==(.0004 if run['ttur'] else .0002)
    external=read(OUT/'external_summary.json');assert len(external['rows'])==36
    assets=read(OUT/'asset_sources.json')
    for asset in assets.values():assert sha256(ROOT/asset['path'])==asset['sha256'],asset['path']
    assert external['weight_sha256']==assets['fid_inception']['sha256']
    assert len(set(r['id'] for r in external['rows']))==36
    assert external['full_2048_formula_check']['absolute_difference']<.001
    for row in external['rows']:
        assert row['n_real']==row['n_fake']==10000 and row['eval_seed']==10042
        assert np.isfinite(row['inception_fid']) and row['inception_fid']>=0 and 0<=row['precision']<=1 and 0<=row['recall']<=1
        assert row['checkpoint_sha256']==sha256(ROOT/row['checkpoint'])
        nearest=np.load(OUT/f"external/{row['id']}/nearest_neighbors.npz")
        assert len(nearest['generated_indices'])==32 and len(np.unique(nearest['generated_indices']))==32
        assert nearest['training_indices'].min()>=0 and nearest['training_indices'].max()<60000
        features=np.load(OUT/f"inception_features/{row['id']}.npy",mmap_mode='r');assert features.shape==(10000,2048)
        Image.open(OUT/f"external/{row['id']}/random32_pixel_neighbors.png").verify()
    assert len(external['factorial'])==3
    latent=read(OUT/'latent/summary.json');assert len(latent['morphology'])==3 and len(latent['interpolation'])==12
    for row in latent['morphology']:
        assert row['groups']==2000 and row['labels_per_group']==10 and len(row['metrics'])==3
    styles=read(OUT/'styles/summary.json');assert len(styles['rows'])==49 and len(styles['isotime_pairs'])==9
    for row in styles['isotime_pairs']:assert abs(row['time_error'])<.05,row
    for row in styles['rows'].values():
        if row['method']=='relative_tv':assert abs(row['fraction']-row['achieved_initial_fraction'])<1e-5
        if row['method']=='adain':assert row['timing_repeats']==30
        Image.open(OUT/f"styles/{row['id']}.png").verify()
    assert len(styles['pareto_points'])==12
    timing=read(OUT/'style_timing_audit/summary.json');assert timing['state']=='complete' and len(timing['rows'])==3
    assert all(r['updates']==300 and np.isfinite(r['wall_seconds']) for r in timing['rows'])
    timing_target=OUT/'styles/dancer__picasso__beta_100000.png'
    assert sha256(timing_target)==timing['original_png_sha256']
    for row in timing['rows']:
        pixels=np.asarray(Image.open(OUT/f"style_timing_audit/beta100000_repeat{row['repeat']}.png"))
        assert bool(np.array_equal(pixels,np.asarray(Image.open(timing_target))))==row['png_pixel_identical']
    assert read(OUT/'style_timing_sensitivity.json')['post_hoc'] is True
    report=(OUT/'REPORT.md').read_text(encoding='utf-8');links=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    for path in links:Image.open(OUT/path).verify()
    # 将产生本批证据的实现固定下来，便于区分后续代码修改与当前结果。
    sources=['train_gan.py','mechanisms_common.py','run_mechanisms.py','external_gan_metrics.py',
        'latent_mechanisms.py','style_paradigms.py','mechanisms_report.py','verify_mechanisms.py',
        'prepare_mechanism_assets.py','style_transfer/gatys_vgg19.py','style_transfer/adain_inference.py',
        'check_sn_logic.py','check_mechanism_analysis.py','check_fid_dependency.py','audit_sn_constraints.py','audit_style_timing.py','requirements-mechanisms.txt',
        'common.py','models/__init__.py','models/vanilla_gan.py','models/dcgan.py','models/cgan.py',
        'models/mnist_classifier.py','overnight_evaluate.py','overnight_styles.py','overnight_common.py',
        'extension_common.py','configs/gan_base.yaml','configs/style_transfer.yaml','README.md']
    write_json(OUT/'source_hashes.json',{path:sha256(ROOT/path) for path in sources})
    write_json(OUT/'verification.json',dict(state='passed',protected_old_files=len(protected),new_gan_trainings=9,
        external_models=36,external_samples_per_distribution=10000,latent_model_seeds=6,morphology_z_groups_per_seed=2000,
        interpolation_pairs_per_model_seed=128,style_outputs=49,isotime_pairs=9,adain_outputs=15,
        sn_kernel_layers_checked=36,posthoc_timing_repeats=3,timing_replay_pixel_identical=sum(r['png_pixel_identical'] for r in timing['rows']),
        max_isotime_error=max(abs(r['time_error']) for r in styles['isotime_pairs']),report_images_checked=len(links)))
    print('Mechanism experiments verified')


if __name__=='__main__':main()
