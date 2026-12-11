"""扩展实验共享评测；主特征空间、噪声及样本数始终固定。"""
import hashlib
import numpy as np
import torch
from common import ROOT, load_config, mnist_loader, device_auto, seed_all, write_json
from models import build_model
from models.mnist_classifier import MNISTClassifier
from eval_gan import frechet

EXT=ROOT/'outputs/extensions_v1'
SEEDS=[42,2026,3407]


def sha256(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def classifier():
    net=MNISTClassifier().to(device_auto()).eval()
    net.load_state_dict(torch.load(ROOT/'outputs/classifier/mnist_eval_cnn.pth',map_location=device_auto(),weights_only=False)['state_dict'])
    return net


@torch.no_grad()
def extract(net, loader):
    features=[]; labels=[]; predictions=[]
    for images,y in loader:
        logits,f=net(images.to(device_auto()),return_features=True)
        features.append(f.cpu().numpy()); labels.extend(y.tolist()); predictions.extend(logits.argmax(1).cpu().tolist())
    return np.concatenate(features),np.asarray(labels),np.asarray(predictions)


@torch.no_grad()
def generate_checkpoint(path,net,n=5000):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    g,_=build_model(ck['model'],ck['config']['z_dim']); g.to(device_auto()).eval(); g.load_state_dict(ck['g'])
    rng=torch.Generator(device=device_auto()).manual_seed(10042)
    noise=torch.randn(n,ck['config']['z_dim'],generator=rng,device=device_auto())
    targets=torch.arange(n,device=device_auto())%10
    images=[]; features=[]; predictions=[]; confidences=[]
    for i in range(0,n,128):
        x=g(noise[i:i+128],targets[i:i+128]); logits,f=net(x,return_features=True)
        images.append(x.cpu()); features.append(f.cpu().numpy())
        predictions.extend(logits.argmax(1).cpu().tolist()); confidences.extend(logits.softmax(1).max(1).values.cpu().tolist())
    return ck,torch.cat(images),np.concatenate(features),np.asarray(predictions),targets.cpu().numpy(),np.asarray(confidences)


def checkpoint_metrics(path,net,reference,destination,save_features=True):
    ck,images,features,pred,targets,conf=generate_checkpoint(path,net)
    counts=np.bincount(pred,minlength=10); p=counts/len(pred)
    row=dict(model=ck['model'],training_seed=ck['config']['seed'],real_label=ck['config']['real_label'],
        epoch=ck['epoch'],training_samples=ck['history'][-1]['samples'],n_real=len(reference),n_fake=len(pred),eval_seed=10042,
        mnist_feature_frechet=frechet(reference,features),class_entropy=float(-(p[p>0]*np.log(p[p>0])).sum()),
        predicted_counts=counts.tolist(),mean_classifier_confidence=float(conf.mean()),
        checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(path),
        classifier_sha256=sha256(ROOT/'outputs/classifier/mnist_eval_cnn.pth'))
    if ck['model']=='cgan':
        matrix=np.zeros((10,10),dtype=int); np.add.at(matrix,(targets,pred),1)
        row.update(conditional_accuracy=float((targets==pred).mean()),
                   per_class_accuracy=[float((pred[targets==i]==i).mean()) for i in range(10)],
                   condition_confusion_matrix=matrix.tolist())
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/'metrics.json',row)
    if save_features:
        np.savez_compressed(destination/'samples.npz',features=features,predictions=pred,targets=targets,confidence=conf)
    return row,images,features,pred,targets


def real_reference(net):
    cfg=load_config(ROOT/'configs/gan_base.yaml')
    return extract(net,mnist_loader(cfg,train=False,limit=5000,shuffle=False))[0]
