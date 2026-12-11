"""在真实测试集上对照两个冻结评测器，诊断类别5的误判与域偏移。"""
import numpy as np
import torch
from common import ROOT,load_config,mnist_loader,device_auto,seed_all,write_json,plt
from extension_common import EXT,classifier
from extension_diagnostics import DiagnosticCNN


def main():
    seed_all(42);a=classifier();b=DiagnosticCNN().to(device_auto()).eval()
    b.load_state_dict(torch.load(EXT/'diagnostics/secondary_classifier/model.pth',map_location=device_auto(),weights_only=False)['state_dict'])
    cfg=load_config(ROOT/'configs/gan_base.yaml');matrices={name:np.zeros((10,10),dtype=int) for name in ['A','B']}
    with torch.no_grad():
        for images,labels in mnist_loader(cfg,train=False,shuffle=False):
            images=images.to(device_auto())
            for name,model in [('A',a),('B',b)]:
                pred=model(images).argmax(1).cpu().numpy();np.add.at(matrices[name],(labels.numpy(),pred),1)
    rows={}
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,(name,matrix) in zip(axes,matrices.items()):
        normalized=matrix/matrix.sum(1,keepdims=True)
        rows[name]=dict(confusion_matrix=matrix.tolist(),accuracy=float(np.trace(matrix)/matrix.sum()),
            per_class_accuracy=normalized.diagonal().tolist(),digit5_to3_count=int(matrix[5,3]),
            digit5_count=int(matrix[5].sum()),digit5_to3_rate=float(normalized[5,3]))
        im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted',ylabel='True label',title=f'Frozen evaluator {name}: real MNIST')
        for i in range(10):
            for j in range(10):
                if normalized[i,j]>=.01:ax.text(j,i,f'{normalized[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if normalized[i,j]>.5 else 'black')
    fig.colorbar(im,ax=axes,label='Row fraction')
    fig.savefig(EXT/'diagnostics/real_evaluator_confusion.png',dpi=180);plt.close(fig)
    write_json(EXT/'diagnostics/real_evaluator_confusion.json',rows)
    print(rows,flush=True)


if __name__=='__main__':main()
