"""提高部分：分类器卷积核、特征图、Grad-CAM、遮挡重要性及网络文本。"""
import torch
import numpy as np
from torch.nn import functional as F
from common import ROOT, load_config, device_auto, seed_all, mnist_loader, save_grid, write_json, plt
from models.mnist_classifier import MNISTClassifier
from models import build_model


def main():
    cfg=load_config(ROOT/'configs/gan_base.yaml'); seed_all(cfg['seed'])
    device=device_auto(); output=ROOT/cfg['output_root']/'visualizations'; output.mkdir(parents=True,exist_ok=True)
    net=MNISTClassifier().to(device).eval()
    net.load_state_dict(torch.load(ROOT/cfg['output_root']/'classifier/mnist_eval_cnn.pth',map_location=device,weights_only=False)['state_dict'])
    kernels=net.conv1.weight.detach().cpu()
    # 每个核分别缩放以显示形状；不能用于比较绝对幅度。
    from torchvision.utils import save_image
    save_image(F.interpolate(kernels,size=(48,48),mode='nearest'),output/'conv1_kernels.png',
               nrow=8,normalize=True,scale_each=True)
    x,y=next(iter(mnist_loader(cfg,train=False,shuffle=False)))
    indices=[int((y==label).nonzero()[0]) for label in range(10)]
    x,y=x[indices].to(device),y[indices].to(device)
    activations=[]
    def hook(module,inputs,output_tensor):
        activations.append(output_tensor)
        if output_tensor.requires_grad: output_tensor.retain_grad()
    handle=net.conv2.register_forward_hook(hook)
    logits=net(x); pred=logits.argmax(1)
    logits.gather(1,pred[:,None]).sum().backward()
    feature=activations[0]; grad=feature.grad
    cam=(feature*grad.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
    cam=F.interpolate(cam,size=(28,28),mode='bilinear',align_corners=False).detach()
    cam=cam/(cam.amax((2,3),keepdim=True)+1e-8)
    handle.remove()
    maps=feature[0,:32].detach().cpu()[:,None]
    save_image(F.interpolate(maps,size=(56,56),mode='nearest'),output/'conv2_feature_maps.png',
               nrow=8,normalize=True,scale_each=True)
    # 遮挡用归一化背景 -1；重要性是目标类概率下降，保留负值。
    with torch.no_grad():
        base=net(x).softmax(1).gather(1,pred[:,None]).flatten()
        importance=torch.zeros(10,7,7,device=device)
        for row in range(7):
            for col in range(7):
                masked=x.clone(); masked[:,:,row*4:row*4+4,col*4:col*4+4]=-1
                score=net(masked).softmax(1).gather(1,pred[:,None]).flatten()
                importance[:,row,col]=base-score
    fig,axes=plt.subplots(3,10,figsize=(15,5),layout='constrained')
    for i in range(10):
        image=x[i,0].detach().cpu().numpy()
        axes[0,i].imshow(image,cmap='gray',vmin=-1,vmax=1)
        axes[0,i].set_title(f'y={y[i].item()}, p={pred[i].item()}')
        axes[1,i].imshow(image,cmap='gray',vmin=-1,vmax=1)
        axes[1,i].imshow(cam[i,0].cpu(),cmap='jet',alpha=.55,vmin=0,vmax=1)
        axes[2,i].imshow(importance[i].cpu(),cmap='coolwarm',vmin=-1,vmax=1)
        for row in range(3): axes[row,i].axis('off')
    fig.suptitle('Real MNIST / Grad-CAM (per image [0,1]) / Occlusion probability drop [-1,1]')
    fig.savefig(output/'cam_and_importance.png',dpi=180); plt.close(fig)
    # 使用确定性 SVD/PCA 展示真实测试集特征空间。
    features=[]; labels=[]
    with torch.no_grad():
        for batch,targets in mnist_loader(cfg,train=False,limit=1000):
            features.append(net(batch.to(device),return_features=True)[1].cpu())
            labels.extend(targets.tolist())
    values=torch.cat(features).numpy(); centered=values-values.mean(0)
    _,_,vt=np.linalg.svd(centered,full_matrices=False); projected=centered@vt[:2].T
    fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
    for digit in range(10):
        mask=np.asarray(labels)==digit
        ax.scatter(projected[mask,0],projected[mask,1],s=10,alpha=.6,label=str(digit))
    ax.set(xlabel='PC1',ylabel='PC2',title='Real MNIST: classifier 128-D features (PCA)'); ax.legend(ncol=2)
    fig.savefig(output/'feature_pca.png',dpi=180); plt.close(fig)
    (output/'classifier_architecture.txt').write_text(str(net),encoding='utf-8')
    write_json(output/'metadata.json',dict(target='frozen evaluation CNN; explanations do not explain GAN discriminator',
        cam_layer='conv2 pre-ReLU',occlusion='4x4 blocks, background=-1; predicted class softmax drop',
        feature_image='first real test sample of each class; maps from digit 0',kernel_scaling='per kernel min-max'))
    # 同时解释生成任务本身：G 的第一层空间特征及 D 的第一层核/响应。
    for name in ['dcgan','cgan']:
        checkpoint=ROOT/cfg['output_root']/name/'checkpoints/last.pth'
        if not checkpoint.exists(): continue
        ck=torch.load(checkpoint,map_location=device,weights_only=False)
        g,d=[m.to(device).eval() for m in build_model(name,ck['config']['z_dim'])]
        g.load_state_dict(ck['g']); d.load_state_dict(ck['d'])
        captured={}
        def capture(key):
            def forward_hook(module,inputs,result): captured[key]=result.detach().cpu()
            return forward_hook
        first_g=next(m for m in g.modules() if isinstance(m,torch.nn.ConvTranspose2d))
        first_d=next(m for m in d.modules() if isinstance(m,torch.nn.Conv2d))
        hooks=[first_g.register_forward_hook(capture('g')),first_d.register_forward_hook(capture('d'))]
        fixed=torch.load(ROOT/cfg['output_root']/name/'fixed_samples.pth',weights_only=True)
        with torch.no_grad():
            generated=g(fixed['z'][:1].to(device),fixed['labels'][:1].to(device))
            d(generated,fixed['labels'][:1].to(device))
        for h in hooks: h.remove()
        for key in ['g','d']:
            maps=F.interpolate(captured[key][0,:32,None],size=(56,56),mode='nearest')
            save_image(maps,output/f'{name}_{key}_feature_maps.png',
                       nrow=8,normalize=True,scale_each=True)
        kernels=F.interpolate(first_d.weight.detach().cpu()[:32,:1],size=(48,48),mode='nearest')
        save_image(kernels,output/f'{name}_d_image_kernels.png',
                   nrow=8,normalize=True,scale_each=True)
        save_grid(generated,output/f'{name}_feature_input.png',nrow=1)
        write_json(output/f'{name}_metadata.json',dict(input='first fixed generated sample; cGAN y=0',
            g_features='first ConvTranspose2d pre-BN/pre-ReLU, first 32 channels',
            d_features='first Conv2d pre-LeakyReLU, first 32 channels',
            d_kernels='first 32 filters, image input channel only; condition channels excluded',
            scaling='per channel min-max; not comparable absolute magnitude',epoch=ck['epoch']))


if __name__=='__main__':
    main()
