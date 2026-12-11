"""FID-compatible Inception2048 FID、kNN Precision/Recall与随机像素最近邻审计。"""
import csv
import sys
import time
import numpy as np
import torch
from common import ROOT,seed_all,load_config,mnist_loader,device_auto,write_json,save_grid,plt
from models import build_model
from extension_common import sha256
from overnight_common import baseline_checkpoint
from mechanisms_common import OUT,SEEDS,read
from overnight_evaluate import recalibrate_bn

sys.path.insert(0,str(OUT/'deps'))
from pytorch_fid.inception import InceptionV3


def candidates():
    result=[]
    for model in ['vanilla','dcgan','cgan']:
        for seed in SEEDS:
            result.append(dict(id=f'baseline_{model}_{seed}',model=model,seed=seed,group='baseline',
                source=baseline_checkpoint(model,seed),derived=False,sn=False,ttur=False))
            result.append(dict(id=f'ema_{model}_{seed}',model=model,seed=seed,group='ema',
                source=ROOT/f"outputs/extensions_v2/evaluation/ema_{model}_{seed}_e50_{'ema' if model=='vanilla' else 'ema_calibrated'}/generator.pth",
                derived=True,sn=False,ttur=False))
    for run in read(OUT/'manifest.json'):
        result.append(dict(id=run['id'],model='dcgan',seed=run['seed'],group='sn_factorial',source=ROOT/run['checkpoint'],
                           derived=False,sn=run['sn'],ttur=run['ttur']))
    for seed in SEEDS:
        result.append(dict(id=f'prior_lrD4e4_dcgan_{seed}',model='dcgan',seed=seed,group='prior_lrD4e4',
            source=ROOT/f'outputs/extensions_v2/runs/lrD_0.0004_dcgan_{seed}/dcgan/checkpoints/last.pth',
            derived=False,sn=False,ttur=False))
    for model in ['dcgan','cgan']:
        for seed in SEEDS:
            result.append(dict(id=f'raw_bncal_{model}_{seed}',model=model,seed=seed,group='raw_bncal',
                source=baseline_checkpoint(model,seed),derived=False,sn=False,ttur=False,calibrate_bn=True))
    return result


@torch.no_grad()
def generate_images(candidate,n=10000):
    ck=torch.load(candidate['source'],map_location='cpu',weights_only=False)
    g,_=build_model(candidate['model']);g.to(device_auto()).eval();g.load_state_dict(ck['g'])
    if candidate.get('calibrate_bn'):g,_=recalibrate_bn(g)
    rng=torch.Generator(device=device_auto()).manual_seed(10042)
    z=torch.randn(n,100,generator=rng,device=device_auto());labels=torch.arange(n,device=device_auto())%10
    images=torch.cat([g(z[i:i+128],labels[i:i+128]).cpu() for i in range(0,n,128)])
    return ((images+1)/2*255).round().clamp(0,255).to(torch.uint8)


@torch.no_grad()
def inception_features(net,images):
    values=[]
    for batch in images.split(64):
        x=batch.to(device_auto()).float().div_(255).repeat(1,3,1,1)
        values.append(net(x)[0].flatten(1).cpu())
    return torch.cat(values)


def moments(features):
    values=features.to(device_auto(),dtype=torch.float64);mean=values.mean(0);centered=values-mean
    return mean,centered.T@centered/(len(values)-1)


def symmetric_fid(real_moments,fake_features,root):
    mr,cr=real_moments;mf,cf=moments(fake_features)
    mid=root@cf@root;mid=(mid+mid.T)/2
    eigen=torch.linalg.eigvalsh(mid).clamp_min(0)
    return float(((mr-mf).square().sum()+torch.trace(cr)+torch.trace(cf)-2*eigen.sqrt().sum()).clamp_min(0).cpu())


@torch.no_grad()
def knn_radii(features,k=3):
    values=features.to(device_auto());radii=[]
    for start in range(0,len(values),256):
        distance=torch.cdist(values[start:start+256],values)
        ids=torch.arange(distance.shape[0],device=device_auto());distance[ids,ids+start]=float('inf')
        radii.append(distance.topk(k,largest=False).values[:,-1])
    return torch.cat(radii)


@torch.no_grad()
def precision_recall(real,fake,real_radii):
    r=real.to(device_auto());f=fake.to(device_auto());fake_radii=knn_radii(fake)
    covered_fake=torch.zeros(len(f),dtype=torch.bool,device=device_auto());covered_real=[]
    for start in range(0,len(r),256):
        distance=torch.cdist(r[start:start+256],f)
        covered_fake|=(distance<=real_radii[start:start+256,None]).any(0)
        covered_real.append((distance<=fake_radii[None,:]).any(1))
    return float(covered_fake.float().mean().cpu()),float(torch.cat(covered_real).float().mean().cpu())


@torch.no_grad()
def pixel_neighbors(images,train_images,indices):
    source=images[indices].to(device_auto(),dtype=torch.float64).flatten(1)/255
    train=train_images.to(device_auto(),dtype=torch.float64).flatten(1)/255
    distance=torch.cdist(source,train);nearest=distance.argmin(1)
    rms=(source-train[nearest]).square().mean(1).sqrt().cpu().numpy()
    exact=(source==train[nearest]).all(1).cpu().numpy()
    return nearest.cpu().numpy(),rms,exact


def main():
    seed_all(42);torch.hub.set_dir(str(ROOT/'data/weights'));OUT.mkdir(parents=True,exist_ok=True)
    net=InceptionV3([3],resize_input=True,normalize_input=True,use_fid_inception=True).to(device_auto()).eval()
    cfg=load_config(ROOT/'configs/gan_base.yaml')
    real_ds=mnist_loader(cfg,train=False,shuffle=False).dataset
    real=((real_ds.tensors[0]+1)/2*255).round().to(torch.uint8)
    train_ds=mnist_loader(cfg,shuffle=False).dataset
    train=((train_ds.tensors[0]+1)/2*255).round().to(torch.uint8)
    features_dir=OUT/'inception_features';features_dir.mkdir(exist_ok=True)
    cache=features_dir/'real.npy'
    if cache.exists():real_features=torch.from_numpy(np.load(cache))
    else:real_features=inception_features(net,real);np.save(cache,real_features.numpy())
    real_moments=moments(real_features);eigen,vectors=torch.linalg.eigh(real_moments[1]);root=(vectors*eigen.clamp_min(0).sqrt())@vectors.T
    real_radii=knn_radii(real_features)
    sample_indices=np.random.default_rng(31042).choice(10000,32,replace=False)
    real_nn,real_rmse,_=pixel_neighbors(real,train,sample_indices)
    # 用低维切片交叉核验对称PSD公式与pytorch-fid的SciPy实现一致。
    from pytorch_fid.fid_score import calculate_frechet_distance
    a=real_features[:500,:32].numpy();b=real_features[500:1000,:32].numpy()
    expected=calculate_frechet_distance(a.mean(0),np.cov(a,rowvar=False),b.mean(0),np.cov(b,rowvar=False))
    ma,ca=moments(torch.from_numpy(a));eig,vec=torch.linalg.eigh(ca);ra=(vec*eig.clamp_min(0).sqrt())@vec.T
    got=symmetric_fid((ma,ca),torch.from_numpy(b),ra);assert abs(expected-got)<1e-5
    rows=[];full_formula_check=None
    for candidate in candidates():
        output=OUT/'external'/candidate['id'];output.mkdir(parents=True,exist_ok=True)
        record=output/'metrics.json'
        if record.exists():
            row=read(record);assert row['checkpoint_sha256']==sha256(candidate['source']);rows.append(row);continue
        start=time.perf_counter();images=generate_images(candidate)
        fpath=features_dir/f"{candidate['id']}.npy"
        if fpath.exists():features=torch.from_numpy(np.load(fpath))
        else:features=inception_features(net,images);np.save(fpath,features.numpy())
        fid=symmetric_fid(real_moments,features,root);precision,recall=precision_recall(real_features,features,real_radii)
        if full_formula_check is None:
            real_np=real_features.numpy().astype(np.float64);fake_np=features.numpy().astype(np.float64)
            official=calculate_frechet_distance(real_np.mean(0),np.cov(real_np,rowvar=False),fake_np.mean(0),np.cov(fake_np,rowvar=False))
            full_formula_check=dict(id=candidate['id'],symmetric_psd_fid=fid,pytorch_fid_scipy_fid=float(official),absolute_difference=abs(fid-official))
            assert abs(fid-official)<.001
            write_json(OUT/'fid_formula_validation.json',full_formula_check)
        nn_indices,rmse,exact=pixel_neighbors(images,train,sample_indices)
        pairs=torch.stack([images[sample_indices],train[nn_indices]],dim=1).reshape(-1,1,28,28).float()/127.5-1
        save_grid(pairs,output/'random32_pixel_neighbors.png',nrow=8)
        np.savez(output/'nearest_neighbors.npz',generated_indices=sample_indices,training_indices=nn_indices,rmse=rmse,exact_matches=exact)
        row={key:value for key,value in candidate.items() if key not in ['source','derived']}
        row.update(inception_fid=fid,precision=precision,recall=recall,n_real=10000,n_fake=10000,eval_seed=10042,
            checkpoint=candidate['source'].relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(candidate['source']),
            pixel_nn_mean_rmse=float(rmse.mean()),pixel_exact_matches=int(exact.sum()),nn_sample_count=32,
            real_test_nn_mean_rmse=float(real_rmse.mean()),seconds=time.perf_counter()-start)
        write_json(record,row);rows.append(row);print(row,flush=True)
    summary={}
    for group in ['baseline','raw_bncal','ema']:
        summary[group]={}
        for model in ['vanilla','dcgan','cgan']:
            group_rows=[r for r in rows if r['group']==group and r['model']==model]
            if not group_rows:continue
            summary[group][model]={metric:dict(mean=float(np.mean([r[metric] for r in group_rows])),sample_std=float(np.std([r[metric] for r in group_rows],ddof=1)))
                for metric in ['inception_fid','precision','recall']}
    factorial=[]
    for seed in SEEDS:
        cells={}
        for sn,ttur in [(False,False),(False,True),(True,False),(True,True)]:
            row=next(r for r in rows if r['seed']==seed and r['model']=='dcgan' and r['sn']==sn and r['ttur']==ttur and (r['group']=='baseline' if not sn and not ttur else r['group']=='sn_factorial'))
            cells[f'sn{int(sn)}_ttur{int(ttur)}']=row['inception_fid']
        interaction=cells['sn1_ttur1']-cells['sn1_ttur0']-cells['sn0_ttur1']+cells['sn0_ttur0']
        factorial.append(dict(seed=seed,cells=cells,interaction_fd=interaction))
    write_json(OUT/'external_summary.json',dict(rows=rows,summary=summary,factorial=factorial,
        fid_validation_error=abs(expected-got),full_2048_formula_check=read(OUT/'fid_formula_validation.json'),weight_sha256=sha256(ROOT/'data/weights/checkpoints/pt_inception-2015-12-05-6726825d.pth'),
        protocol=read(OUT/'protocol.json')['external'],limitations='ImageNet features are out-of-domain for MNIST; 10k finite-sample protocol is not directly interchangeable with all published FID numbers; nearest-neighbor similarity does not prove memorization or its absence'))
    with (OUT/'external_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for model in ['vanilla','dcgan','cgan']:
        for group,marker in [('baseline','o'),('raw_bncal','x'),('ema','^')]:
            if model not in summary[group]:continue
            entry=summary[group][model]
            axes[0].scatter([entry['precision']['mean']],[entry['recall']['mean']],marker=marker,label=model+' '+group)
    axes[0].set(xlabel='Precision (Inception kNN k=3)',ylabel='Recall',xlim=(0,1),ylim=(0,1));axes[0].legend(fontsize=7)
    for row in factorial:
        axes[1].plot(range(4),list(row['cells'].values()),'-o',label=str(row['seed']))
    axes[1].set(xticks=range(4),xticklabels=['Base','TTUR','SN','SN+TTUR'],ylabel='Inception FID');axes[1].legend()
    fig.savefig(OUT/'external_comparison.png',dpi=180);plt.close(fig)
    # 相同BCE协议下的训练动态；阴影为训练种子间SD，不是置信区间。
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for sn,ttur in [(False,False),(False,True),(True,False),(True,True)]:
        group=[c for c in candidates() if c['model']=='dcgan' and c['sn']==sn and c['ttur']==ttur and c['group']==('baseline' if not sn and not ttur else 'sn_factorial')]
        histories=[torch.load(c['source'],map_location='cpu',weights_only=False)['history'] for c in group]
        for ax,key in zip(axes.flat,['g_loss','d_loss','d_real','d_fake']):
            values=np.asarray([[row[key] for row in history] for history in histories]);mean=values.mean(0);sd=values.std(0,ddof=1)
            epochs=np.arange(1,51);line=ax.plot(epochs,mean,label=f'SN={int(sn)}, TTUR={int(ttur)}')[0]
            ax.fill_between(epochs,mean-sd,mean+sd,color=line.get_color(),alpha=.12)
            ax.set(xlabel='Epoch',ylabel=key);ax.legend(fontsize=7)
    fig.savefig(OUT/'sn_training_dynamics.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
