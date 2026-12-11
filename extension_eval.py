"""三个训练种子的固定末轮评测和配对标签平滑比较。"""
import json
import csv
import numpy as np
from common import ROOT, seed_all, write_json, save_grid, plt
from extension_common import EXT, SEEDS, classifier, real_reference, checkpoint_metrics


def main():
    seed_all(42); net=classifier(); reference=real_reference(net)
    manifest=json.loads((EXT/'training_manifest.json').read_text(encoding='utf-8'))
    jobs=[dict(id=f'baseline_{model}_42',checkpoint=f'outputs/{model}/checkpoints/last.pth') for model in ['vanilla','dcgan','cgan']]+manifest
    rows=[]
    for job in jobs:
        destination=EXT/'evaluation'/job['id']
        row,images,*_=checkpoint_metrics(ROOT/job['checkpoint'],net,reference,destination)
        row['id']=job['id']; row['variant']='smoothing' if job['id'].startswith('smooth') else 'baseline'
        write_json(destination/'metrics.json',row); save_grid(images[:100],destination/'grid.png')
        rows.append(row); print(row,flush=True)
    summary={}
    for model in ['vanilla','dcgan','cgan']:
        group=[r for r in rows if r['model']==model and r['variant']=='baseline']
        assert sorted(r['training_seed'] for r in group)==SEEDS
        summary[model]={}
        for metric in ['mnist_feature_frechet','class_entropy']+(['conditional_accuracy'] if model=='cgan' else []):
            values=[r[metric] for r in group]
            summary[model][metric]=dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)),values=values)
    paired=[]
    for seed in SEEDS:
        base=next(r for r in rows if r['model']=='dcgan' and r['variant']=='baseline' and r['training_seed']==seed)
        smooth=next(r for r in rows if r['variant']=='smoothing' and r['training_seed']==seed)
        paired.append(dict(seed=seed,baseline=base['mnist_feature_frechet'],smoothed=smooth['mnist_feature_frechet'],
                           fd_delta=smooth['mnist_feature_frechet']-base['mnist_feature_frechet'],
                           entropy_delta=smooth['class_entropy']-base['class_entropy']))
    write_json(EXT/'summary.json',dict(rows=rows,baseline_summary=summary,smoothing_pairs=paired,
        smoothing_fd_delta_mean=float(np.mean([p['fd_delta'] for p in paired])),
        smoothing_fd_delta_sample_std=float(np.std([p['fd_delta'] for p in paired],ddof=1)),
        uncertainty='sample standard deviation across 3 training seeds, not standard error or confidence interval'))
    with (EXT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','variant','model','training_seed','real_label','epoch','n_fake',
            'mnist_feature_frechet','class_entropy','conditional_accuracy'],extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for i,model in enumerate(['vanilla','dcgan','cgan']):
        values=summary[model]['mnist_feature_frechet']['values']
        ax.scatter([i-.08,i,i+.08],values,s=40)
        ax.errorbar(i,np.mean(values),yerr=np.std(values,ddof=1),fmt='k_',capsize=5)
    ax.set(xticks=range(3),xticklabels=['Vanilla','DCGAN','cGAN'],ylabel='MNIST feature FD (lower is better)',title='3 training seeds: dots + mean / sample SD')
    fig.savefig(EXT/'multiseed_fd.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for pair in paired:
        ax.plot([0,1],[pair['baseline'],pair['smoothed']],'-o',label=f"seed {pair['seed']}")
    ax.set(xticks=[0,1],xticklabels=['Real label 1.0','Real label 0.9'],ylabel='MNIST feature FD',title='DCGAN one-sided label smoothing (paired seeds)'); ax.legend()
    fig.savefig(EXT/'smoothing_paired.png',dpi=180); plt.close(fig)


if __name__=='__main__': main()
