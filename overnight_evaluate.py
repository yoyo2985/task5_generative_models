"""双评测器敏感性分析、EMA/BN配对与D学习率对照；各特征空间分别汇总。"""
import copy
import csv
import math
import numpy as np
import torch
from torch import nn
from common import ROOT,load_config,mnist_loader,device_auto,seed_all,write_json,save_grid,plt
from models import build_model
from models.mnist_classifier import MNISTClassifier
from eval_gan import frechet
from extension_common import sha256,extract
from overnight_common import OUT,SEEDS,read,baseline_checkpoint


def evaluators():
    paths={'A':ROOT/'outputs/classifier/mnist_eval_cnn.pth',
           'B':ROOT/'outputs/extensions_v1/diagnostics/secondary_classifier/model.pth'}
    nets={}
    for name,path in paths.items():
        net=MNISTClassifier().to(device_auto()).eval()
        net.load_state_dict(torch.load(path,map_location=device_auto(),weights_only=False)['state_dict'])
        nets[name]=net
    return nets,{name:sha256(path) for name,path in paths.items()}


@torch.no_grad()
def generate(net,n=5000,seed=10042):
    rng=torch.Generator(device=device_auto()).manual_seed(seed)
    # 固定协议三模型z均为100；cGAN另外注入50维嵌入。
    z_dim=100
    noise=torch.randn(n,z_dim,generator=rng,device=device_auto())
    targets=torch.arange(n,device=device_auto())%10
    images=torch.cat([net(noise[i:i+128],targets[i:i+128]).cpu() for i in range(0,n,128)])
    return images,targets.cpu().numpy()


@torch.no_grad()
def recalibrate_bn(net):
    bns=[m for m in net.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    if not bns:return net.eval(),0
    momenta=[m.momentum for m in bns]
    net.train()
    for bn in bns:bn.reset_running_stats();bn.momentum=None
    rng=torch.Generator(device=device_auto()).manual_seed(20042)
    noise=torch.randn(10000,100,generator=rng,device=device_auto())
    labels=torch.arange(10000,device=device_auto())%10
    for i in range(0,10000,100):net(noise[i:i+100],labels[i:i+100])
    for bn,momentum in zip(bns,momenta):bn.momentum=momentum
    return net.eval(),len(bns)


def rms(values):
    values=np.asarray(values,dtype=np.float64);n=len(values)
    return float(np.sqrt(2*n/(n-1)*np.square(values-values.mean(0)).sum(1).mean())) if n>1 else None


@torch.no_grad()
def score(images,targets,model,nets,references,hashes):
    result={};arrays={};predictions={}
    for name,net in nets.items():
        features=[];pred=[];confidence=[]
        for batch in images.split(128):
            logits,values=net(batch.to(device_auto()),return_features=True)
            features.append(values.cpu().numpy());pred.extend(logits.argmax(1).cpu().tolist())
            confidence.extend(logits.softmax(1).max(1).values.cpu().tolist())
        values=np.concatenate(features);pred=np.asarray(pred);predictions[name]=pred
        real,real_labels=references[name];counts=np.bincount(pred,minlength=10);p=counts/len(pred)
        row=dict(fd=frechet(real,values),entropy=float(-(p[p>0]*np.log(p[p>0])).sum()),predicted_counts=counts.tolist(),
                 confidence=float(np.mean(confidence)),classifier_sha256=hashes[name])
        classes=[]
        for digit in range(10):
            group=values[pred==digit];real_group=real[real_labels==digit];spread=rms(group);real_spread=rms(real_group)
            entry=dict(digit=digit,predicted_count=len(group),predicted_class_rms=spread,real_rms=real_spread,
                       predicted_rms_ratio=spread/real_spread if spread is not None else None)
            if model=='cgan':
                requested=values[targets==digit]
                entry.update(requested_count=len(requested),requested_class_rms=rms(requested),
                    requested_rms_ratio=rms(requested)/real_spread,requested_class_fd=frechet(real_group,requested))
            classes.append(entry)
        row['per_class']=classes
        if model=='cgan':
            matrix=np.zeros((10,10),dtype=int);np.add.at(matrix,(targets,pred),1)
            row.update(conditional_accuracy=float((pred==targets).mean()),
                per_class_accuracy=[float((pred[targets==i]==i).mean()) for i in range(10)],confusion=matrix.tolist())
        result[name]=row
        arrays[f'features_{name}']=values;arrays[f'predictions_{name}']=pred
    result['agreement']=float((predictions['A']==predictions['B']).mean())
    arrays['targets']=targets
    return result,arrays


def evaluate_generator(identifier,net,metadata,nets,references,hashes):
    output=OUT/'evaluation'/identifier;output.mkdir(parents=True,exist_ok=True)
    images,targets=generate(net)
    result,arrays=score(images,targets,metadata['model'],nets,references,hashes)
    row=dict(metadata,id=identifier,evaluators={key:result[key] for key in ['A','B']},
             evaluator_agreement=result['agreement'],n_real=5000,n_fake=5000,eval_seed=10042)
    write_json(output/'metrics.json',row)
    np.savez_compressed(output/'features.npz',**arrays)
    save_grid(images[:100],output/'grid.png')
    if metadata.get('variant') in ['ema_calibrated','ema']:
        torch.save(dict(model=metadata['model'],g={k:v.cpu() for k,v in net.state_dict().items()},metadata=row),output/'generator.pth')
    print(identifier,{name:round(result[name]['fd'],3) for name in ['A','B']},flush=True)
    return row


def stats(values):return dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)),values=values)


def summarize(rows):
    old=[row for row in rows if row['kind']=='old_baseline']
    sensitivity={}
    for encoder in ['A','B']:
        sensitivity[encoder]={}
        for model in ['vanilla','dcgan','cgan']:
            group=[row for row in old if row['model']==model]
            sensitivity[encoder][model]=dict(fd=stats([r['evaluators'][encoder]['fd'] for r in group]))
            if model=='cgan':sensitivity[encoder][model]['conditional_accuracy']=stats([r['evaluators'][encoder]['conditional_accuracy'] for r in group])
    pairs=[]
    for run in read(OUT/'manifest.json'):
        model=run['model'];seed=run['seed']
        raw_variant='raw' if model=='vanilla' else 'raw_calibrated'
        ema_variant='ema' if model=='vanilla' else 'ema_calibrated'
        raw=next(r for r in rows if r.get('run_id')==run['id'] and r['epoch']==50 and r['variant']==raw_variant)
        ema=next(r for r in rows if r.get('run_id')==run['id'] and r['epoch']==50 and r['variant']==ema_variant)
        for encoder in ['A','B']:
            pair=dict(run_id=run['id'],kind=run['kind'],model=model,seed=seed,encoder=encoder,lr_d=raw['lr_d'],
                raw_fd=raw['evaluators'][encoder]['fd'],ema_fd=ema['evaluators'][encoder]['fd'],
                delta=ema['evaluators'][encoder]['fd']-raw['evaluators'][encoder]['fd'])
            pairs.append(pair)
    ema_summary={}
    for encoder in ['A','B']:
        ema_summary[encoder]={}
        for model in ['vanilla','dcgan','cgan']:
            group=[p for p in pairs if p['encoder']==encoder and p['model']==model and p['kind']=='ema_baseline']
            ema_summary[encoder][model]=dict(delta=stats([p['delta'] for p in group]),
                wins=sum(p['delta']<0 for p in group),raw_fd=stats([p['raw_fd'] for p in group]),ema_fd=stats([p['ema_fd'] for p in group]))
    lr_summary={}
    for encoder in ['A','B']:
        lr_summary[encoder]={}
        for lr in [.0001,.0002,.0004]:
            group=[r for r in rows if r.get('run_id') and r['model']=='dcgan' and r['epoch']==50 and r['lr_d']==lr]
            lr_summary[encoder][str(lr)]={variant:stats([r['evaluators'][encoder]['fd'] for r in group if r['variant']==variant])
                for variant in ['raw','raw_calibrated','ema_calibrated']}
    write_json(OUT/'summary.json',dict(rows=rows,sensitivity=sensitivity,ema_pairs=pairs,ema_summary=ema_summary,lr_summary=lr_summary,
        primary_metric='encoder A FD; B sensitivity only, do not compare absolute FD between encoders',
        selection='all predefined settings at epoch50; no test-based winner confirmation'))
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['id','kind','model','seed','epoch','variant','lr_d','FD_A','FD_B','accuracy_A','accuracy_B','A_B_agreement'])
        for row in rows:
            writer.writerow([row['id'],row['kind'],row['model'],row['seed'],row['epoch'],row['variant'],row.get('lr_d',''),
                row['evaluators']['A']['fd'],row['evaluators']['B']['fd'],row['evaluators']['A'].get('conditional_accuracy',''),
                row['evaluators']['B'].get('conditional_accuracy',''),row['evaluator_agreement']])
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,encoder in zip(axes,['A','B']):
        for i,model in enumerate(['vanilla','dcgan','cgan']):
            values=sensitivity[encoder][model]['fd']['values'];ax.scatter([i-.08,i,i+.08],values)
            ax.errorbar(i,np.mean(values),yerr=np.std(values,ddof=1),fmt='k_',capsize=4)
        ax.set(xticks=range(3),xticklabels=['Vanilla','DCGAN','cGAN'],ylabel=f'Encoder {encoder} FD',title=f'Frozen evaluator {encoder}: its own feature scale')
    fig.savefig(OUT/'evaluator_sensitivity.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,encoder in zip(axes,['A','B']):
        for i,model in enumerate(['vanilla','dcgan','cgan']):
            group=[p for p in pairs if p['encoder']==encoder and p['model']==model and p['kind']=='ema_baseline']
            for offset,pair in zip([-.08,0,.08],group):
                ax.plot([i-.22+offset/3,i+.22+offset/3],[pair['raw_fd'],pair['ema_fd']],'-o',alpha=.7)
        ax.set(xticks=range(3),xticklabels=['Vanilla','DCGAN','cGAN'],ylabel=f'Encoder {encoder} FD',title='Raw (left) vs EMA (right), same BN policy')
    fig.savefig(OUT/'ema_pairs.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,encoder in zip(axes,['A','B']):
        for variant in ['raw','raw_calibrated','ema_calibrated']:
            means=[lr_summary[encoder][str(lr)][variant]['mean'] for lr in [.0001,.0002,.0004]]
            deviations=[lr_summary[encoder][str(lr)][variant]['sample_std'] for lr in [.0001,.0002,.0004]]
            ax.errorbar([1,2,4],means,yerr=deviations,marker='o',capsize=3,label=variant)
        ax.set(xlabel='D learning rate (x 1e-4)',ylabel=f'Encoder {encoder} FD',title='DCGAN: mean +/- sample SD, 3 seeds');ax.legend(fontsize=8)
    fig.savefig(OUT/'learning_rates.png',dpi=180);plt.close(fig)


def main():
    seed_all(42);OUT.mkdir(parents=True,exist_ok=True)
    nets,hashes=evaluators();cfg=load_config(ROOT/'configs/gan_base.yaml');references={}
    for name,net in nets.items():
        features,labels,_=extract(net,mnist_loader(cfg,train=False,limit=5000,shuffle=False));references[name]=(features,labels)
    rows=[];replay=[]
    old=read(ROOT/'outputs/extensions_v1/summary.json')['rows']
    for row in old:
        path=ROOT/row['checkpoint'].replace('\\','/');ck=torch.load(path,map_location='cpu',weights_only=False)
        g,_=build_model(ck['model']);g.to(device_auto()).eval();g.load_state_dict(ck['g'])
        metadata=dict(kind='old_baseline' if row['variant']=='baseline' else 'old_smoothing',model=ck['model'],seed=ck['config']['seed'],
            epoch=50,variant='raw',checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(path),lr_d=.0002)
        result=evaluate_generator('old_'+row['id'],g,metadata,nets,references,hashes)
        assert abs(result['evaluators']['A']['fd']-row['mnist_feature_frechet'])<1e-5
        rows.append(result)
    for run in read(OUT/'manifest.json'):
        path=ROOT/run['checkpoint'];last=torch.load(path,map_location='cpu',weights_only=False)
        if run['kind']=='ema_baseline':
            original=torch.load(baseline_checkpoint(run['model'],run['seed']),map_location='cpu',weights_only=False)
            maximum=max(float((last['g'][key].float()-original['g'][key].float()).abs().max()) for key in last['g'])
            replay.append(dict(id=run['id'],g_bitwise_equal=all(torch.equal(last['g'][key],original['g'][key]) for key in last['g']),
                d_bitwise_equal=all(torch.equal(last['d'][key],original['d'][key]) for key in last['d']),max_g_abs_difference=maximum))
            del original
        epochs=[10,30,50] if run['kind']=='ema_baseline' else [50]
        for epoch in epochs:
            source=path if epoch==50 else path.parent/f'epoch_{epoch:03d}.pth'
            ck=last if epoch==50 else torch.load(source,map_location='cpu',weights_only=False)
            variants=['raw','ema'] if run['model']=='vanilla' else ['raw','raw_calibrated','ema_calibrated']
            for variant in variants:
                g,_=build_model(run['model']);g.to(device_auto()).eval()
                g.load_state_dict(ck['ema_g'] if variant.startswith('ema') else ck['g'])
                bn_count=0
                if variant.endswith('calibrated'):g,bn_count=recalibrate_bn(g)
                metadata=dict(kind=run['kind'],run_id=run['id'],model=run['model'],seed=run['seed'],epoch=epoch,variant=variant,
                    lr_d=ck['config']['lr_d'],lr_g=ck['config']['lr_g'],ema_decay=.999,ema_start_epoch=10,ema_updates=ck['ema_updates'],
                    calibrated_bn_layers=bn_count,calibration_seed=20042 if bn_count else None,
                    checkpoint=source.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(source))
                rows.append(evaluate_generator(f"{run['id']}_e{epoch}_{variant}",g,metadata,nets,references,hashes))
        del last
    write_json(OUT/'raw_replay.json',replay);summarize(rows)


if __name__=='__main__':main()
