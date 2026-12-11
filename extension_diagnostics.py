"""已有检查点轨迹、独立分类器复核、数字5失败与最近邻/多样性诊断。"""
import json
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from common import ROOT,seed_all,load_config,mnist_loader,device_auto,write_json,save_grid,plt
from models.mnist_classifier import MNISTClassifier
from extension_common import EXT,classifier,real_reference,checkpoint_metrics,extract,generate_checkpoint,sha256


class DiagnosticCNN(MNISTClassifier):
    """相同容量、独立初始化；训练时在128维特征后增加Dropout。"""
    def forward(self,x,return_features=False):
        x=self.pool(self.conv1(x).relu()); x=self.pool(self.conv2(x).relu())
        features=self.fc1(x.flatten(1)).relu()
        logits=self.fc2(nn.functional.dropout(features,p=.3,training=self.training))
        return (logits,features) if return_features else logits


def secondary_classifier():
    out=EXT/'diagnostics/secondary_classifier'; out.mkdir(parents=True,exist_ok=True)
    seed_all(2027); device=device_auto(); model=DiagnosticCNN().to(device)
    if (out/'model.pth').exists():
        model.load_state_dict(torch.load(out/'model.pth',map_location=device,weights_only=False)['state_dict'])
        return model.eval()
    cfg=load_config(ROOT/'configs/gan_base.yaml'); ds=mnist_loader(cfg,shuffle=False).dataset
    labels=ds.tensors[1]; rng=torch.Generator().manual_seed(31415)
    validation=[]
    for digit in range(10):
        ix=(labels==digit).nonzero().flatten()
        validation.extend(ix[torch.randperm(len(ix),generator=rng)[:500]].tolist())
    validation=sorted(validation); mask=torch.ones(60000,dtype=torch.bool); mask[validation]=False
    training=mask.nonzero().flatten().tolist()
    train=DataLoader(Subset(ds,training),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(2027))
    val=DataLoader(Subset(ds,validation),batch_size=256,shuffle=False)
    np.savez(out/'split_indices.npz',training=training,validation=validation)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    history=[]; best_loss=float('inf')
    for epoch in range(1,11):
        if epoch==6:
            for group in optimizer.param_groups: group['lr']=.0003
        model.train(); train_loss=0
        for x,y in train:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x),y); loss.backward(); optimizer.step(); train_loss+=loss.item()*len(x)
        model.eval(); loss_sum=correct=0
        with torch.no_grad():
            for x,y in val:
                logits=model(x.to(device)); loss_sum+=nn.functional.cross_entropy(logits,y.to(device),reduction='sum').item()
                correct+=(logits.argmax(1).cpu()==y).sum().item()
        row=dict(epoch=epoch,train_loss=train_loss/55000,validation_loss=loss_sum/5000,validation_accuracy=correct/5000)
        history.append(row); print('secondary',row,flush=True)
        if row['validation_loss']<best_loss:
            best_loss=row['validation_loss']; best_epoch=epoch
            torch.save(dict(state_dict=model.state_dict(),selected_epoch=epoch,selection='minimum validation CE'),out/'model.pth')
        write_json(out/'history.json',history)
    model.load_state_dict(torch.load(out/'model.pth',map_location=device,weights_only=False)['state_dict']); model.eval()
    correct=total=0
    with torch.no_grad():
        for x,y in mnist_loader(cfg,train=False,shuffle=False):
            correct+=(model(x.to(device)).argmax(1).cpu()==y).sum().item(); total+=len(y)
    write_json(out/'metrics.json',dict(selected_epoch=best_epoch,selection='minimum validation CE; test evaluated once',
        test_accuracy=correct/total,test_samples=total,training_samples=55000,validation_samples=5000,
        initialization_seed=2027,split_seed=31415,history=history,sha256=sha256(out/'model.pth')))
    return model


@torch.no_grad()
def nearest(features,reference,k=1):
    reference=torch.as_tensor(reference,device=device_auto())
    distances=[]; indices=[]
    for batch in np.array_split(features,max(1,math.ceil(len(features)/128))):
        distance=torch.cdist(torch.as_tensor(batch,device=device_auto()),reference)
        d,ix=distance.topk(k,largest=False)
        distances.append(d.cpu().numpy()); indices.append(ix.cpu().numpy())
    return np.concatenate(distances),np.concatenate(indices)


def main():
    seed_all(42); EXT.mkdir(parents=True,exist_ok=True)
    net=classifier(); reference=real_reference(net); trajectories=[]
    generated={}
    for name in ['vanilla','dcgan','cgan']:
        for epoch in [1,10,30,50]:
            ck=ROOT/f'outputs/{name}/checkpoints/epoch_{epoch:03d}.pth'
            out=EXT/f'trajectories/{name}/epoch_{epoch:03d}'
            row,images,features,pred,targets=checkpoint_metrics(ck,net,reference,out)
            trajectories.append(row); print('trajectory',name,epoch,row['mnist_feature_frechet'],flush=True)
            if epoch==50: generated[name]=(images,features,pred,targets)
    write_json(EXT/'trajectories.json',trajectories)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name in ['vanilla','dcgan','cgan']:
        group=[r for r in trajectories if r['model']==name]
        for ax,key in zip(axes,['mnist_feature_frechet','class_entropy']):
            ax.plot([r['epoch'] for r in group],[r[key] for r in group],'-o',label=name)
            ax.set(xlabel='Epoch',ylabel=key); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(EXT/'checkpoint_trajectories.png',dpi=180); plt.close(fig)
    secondary=secondary_classifier()
    images,features,pred,targets=generated['cgan']
    with torch.no_grad():
        second=np.concatenate([secondary(x.to(device_auto())).argmax(1).cpu().numpy() for x in images.split(128)])
    failures=np.flatnonzero((targets==5)&(pred==3)); all_failures=np.flatnonzero(pred!=targets)
    out=EXT/'diagnostics'; out.mkdir(exist_ok=True)
    save_grid(images[all_failures],out/'all_condition_failures.png')
    save_grid(images[np.flatnonzero((targets==5)&(pred==5))[:100]],out/'correct_fives_first100.png')
    fig,axes=plt.subplots(math.ceil(len(failures)/8),8,figsize=(12,1.5*math.ceil(len(failures)/8)),squeeze=False,layout='constrained')
    for ax in axes.flat: ax.axis('off')
    for ax,idx in zip(axes.flat,failures):
        ax.imshow(images[idx,0],cmap='gray',vmin=-1,vmax=1); ax.set_title(f'#{idx}, B={second[idx]}',fontsize=9)
    fig.suptitle('All cGAN requested-5 / evaluator-A-predicted-3; B = independent CNN')
    fig.savefig(out/'five_to_three_all.png',dpi=180); plt.close(fig)
    audit=dict(n_generated=5000,total_condition_errors=int(len(all_failures)),requested5_to_primary3=int(len(failures)),
        failure_indices=failures.tolist(),secondary_predictions_on_failures=second[failures].tolist(),
        secondary_failure_counts=np.bincount(second[failures],minlength=10).tolist(),
        secondary_conditional_accuracy=float((second==targets).mean()),secondary_digit5_accuracy=float((second[targets==5]==5).mean()),
        diagnostic='CNN agreement is not a ground-truth human annotation; no causal attribution',
        checkpoint_sha256=sha256(ROOT/'outputs/cgan/checkpoints/last.pth'))
    write_json(out/'failure_audit.json',audit)
    cfg=load_config(ROOT/'configs/gan_base.yaml'); loader=mnist_loader(cfg,shuffle=False)
    train_features,train_labels,_=extract(net,loader)
    train_images=loader.dataset.tensors[0]
    test_loader=mnist_loader(cfg,train=False,limit=5000,shuffle=False)
    test_features,test_labels,_=extract(net,test_loader)
    real_d,_=nearest(test_features,train_features)
    diversity={}
    for name,(images,features,pred,targets) in generated.items():
        distances,indices=nearest(features,train_features)
        classes=[]
        for digit in range(10):
            f=features[pred==digit].astype(np.float64); n=len(f)
            rms=float(np.sqrt(2*n/(n-1)*np.square(f-f.mean(0)).sum(1).mean())) if n>1 else None
            real=test_features[test_labels==digit].astype(np.float64); nr=len(real)
            real_rms=float(np.sqrt(2*nr/(nr-1)*np.square(real-real.mean(0)).sum(1).mean()))
            classes.append(dict(digit=digit,n=n,feature_pairwise_rms_distance=rms,real_test_pairwise_rms_distance=real_rms))
        diversity[name]=dict(per_predicted_class=classes,nearest_training_feature_distance_mean=float(distances.mean()),
            nearest_training_feature_distance_median=float(np.median(distances)),
            real_test_nearest_training_distance_mean=float(real_d.mean()),
            unique_nearest_training_indices=int(len(np.unique(indices))),
            exact_generated_pixel_duplicates=int(len(images)-len(np.unique(images.numpy().reshape(len(images),-1),axis=0))),
            limitation='feature distances depend on evaluator; nearest neighbors alone do not prove memorization')
        np.savez_compressed(out/f'{name}_nearest_neighbors.npz',distances=distances,training_indices=indices)
        # 固定展示前20个样本，完整5000个最近邻索引另存。
        pairs=torch.stack([images[:20],train_images[indices[:20,0]]],dim=1).reshape(-1,1,28,28)
        save_grid(pairs,out/f'{name}_nearest_neighbor_pairs_first20.png',nrow=10)
    _,nn_indices=nearest(features=generated['cgan'][1][failures],reference=train_features,k=3)
    failure_images=generated['cgan'][0][failures]
    for start in range(0,len(failures),16):
        group=[]
        for i in range(start,min(start+16,len(failures))):
            group.extend([failure_images[i]]+list(train_images[nn_indices[i]]))
        save_grid(torch.stack(group),out/f'failure_nearest3_page_{start//16+1}.png',nrow=8)
    np.savez_compressed(out/'failure_nearest3.npz',failure_indices=failures,training_indices=nn_indices)
    write_json(out/'diversity.json',diversity)
    write_json(EXT/'diagnostics_status.json',dict(state='complete',trajectories=len(trajectories),failure_images=len(failures)))


if __name__=='__main__': main()
