"""训练完成后的CPU实现核验：SN实际使用的核矩阵，而非整个卷积算子。"""
import numpy as np
import torch
from common import ROOT,write_json,plt
from overnight_common import baseline_checkpoint
from mechanisms_common import OUT,SEEDS,read


def main():
    torch.set_num_threads(4)
    runs=[dict(id=f'baseline_dcgan_{seed}',checkpoint=baseline_checkpoint('dcgan',seed),sn=False,ttur=False,seed=seed) for seed in SEEDS]
    runs += [dict(run,checkpoint=ROOT/run['checkpoint']) for run in read(OUT/'manifest.json')]
    rows=[]
    for run in runs:
        state=torch.load(run['checkpoint'],map_location='cpu',weights_only=False)['d']
        for key,value in state.items():
            if value.ndim!=4 or not (key.endswith('weight_orig') or key.endswith('weight')):continue
            matrix=value.double().flatten(1)
            original=float(torch.linalg.matrix_norm(matrix,ord=2))
            estimate=1.
            if run['sn']:
                prefix=key[:-len('weight_orig')]
                estimate=float(state[prefix+'weight_u'].double()@matrix@state[prefix+'weight_v'].double())
                assert estimate>0
            rows.append(dict(id=run['id'],seed=run['seed'],sn=run['sn'],ttur=run['ttur'],layer=key.rsplit('.',1)[0],
                original_matrix_spectral_norm=original,power_iteration_estimate=estimate,
                effective_matrix_spectral_norm=original/estimate,shape=list(value.shape)))
    write_json(OUT/'sn_constraint_audit.json',dict(rows=rows,stage='post-hoc implementation diagnostic; no additional training',
        definition='SN uses W/sigma_hat where sigma_hat=u.T W v; exact SVD of flattened kernel matrix on CPU float64',
        caveats='flattened kernel matrix norm is not the full spatial convolution operator norm; BatchNorm prevents a whole-network1-Lipschitz claim'))
    layers=sorted(set(r['layer'] for r in rows));fig,axes=plt.subplots(1,len(layers),figsize=(12,3.5),layout='constrained')
    for ax,layer in zip(axes,layers):
        for i,(sn,ttur) in enumerate([(False,False),(False,True),(True,False),(True,True)]):
            group=[r for r in rows if r['layer']==layer and r['sn']==sn and r['ttur']==ttur]
            ax.scatter(np.full(len(group),i),[r['effective_matrix_spectral_norm'] for r in group])
        ax.axhline(1,color='gray',ls='--');ax.set(title=layer,xticks=range(4),xticklabels=['Base','TTUR','SN','SN+TTUR'],ylabel='Flattened kernel spectral norm')
    fig.savefig(OUT/'sn_constraint_audit.png',dpi=180);plt.close(fig)
    print('SN kernel-matrix audit complete:',len(rows),'layers')


if __name__=='__main__':main()
