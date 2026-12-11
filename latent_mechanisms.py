"""标签中心化形态一致性、Lerp/Slerp半径和过渡诊断。"""
import math
import numpy as np
import torch
from common import ROOT,device_auto,seed_all,write_json,save_grid,plt
from models import build_model
from overnight_evaluate import evaluators
from overnight_common import baseline_checkpoint
from mechanisms_common import OUT,SEEDS,read


def load_generator(model,seed):
    ck=torch.load(baseline_checkpoint(model,seed),map_location='cpu',weights_only=False)
    g,_=build_model(model);g.to(device_auto()).eval();g.load_state_dict(ck['g']);return g


@torch.no_grad()
def render(g,z,y):return torch.cat([g(z[i:i+128],y[i:i+128]).cpu() for i in range(0,len(z),128)])


def morphology(images):
    """面积占比不是纯笔宽；倾斜为atan(mu_xy/mu_yy)，避免主轴角的周期跳变。"""
    x=(images[:,0]+1)/2;grid=torch.arange(28,dtype=x.dtype)
    mass=x.sum((1,2)).clamp_min(1e-8)
    mx=(x*grid[None,None,:]).sum((1,2))/mass;my=(x*grid[None,:,None]).sum((1,2))/mass
    dx=grid[None,None,:]-mx[:,None,None];dy=grid[None,:,None]-my[:,None,None]
    mxy=(x*dx*dy).sum((1,2))/mass;myy=(x*dy.square()).sum((1,2))/mass
    angle=torch.atan(mxy/(myy+1e-8))*180/math.pi
    return torch.stack([(x>.5).float().mean((1,2)),x.mean((1,2)),angle],dim=1).numpy()


def slerp(z0,z1,alpha):
    """单位方向沿大圆插值，端点半径线性插值，保持准确端点。"""
    r0=z0.norm(dim=1,keepdim=True);r1=z1.norm(dim=1,keepdim=True)
    u=z0/r0;v=z1/r1;dot=(u*v).sum(1,keepdim=True).clamp(-1,1)
    theta=torch.acos(dot);sine=torch.sin(theta)
    a=alpha[None,:,None]
    direction=(torch.sin((1-a)*theta[:,None,:])*u[:,None,:]+torch.sin(a*theta[:,None,:])*v[:,None,:])/sine[:,None,:].clamp_min(1e-7)
    parallel=(dot[:,0]>.99999).nonzero().flatten()
    if len(parallel):direction[parallel]=((1-a)*u[parallel,None,:]+a*v[parallel,None,:]);direction[parallel]/=direction[parallel].norm(dim=2,keepdim=True)
    opposite=(dot[:,0]<-.99999).nonzero().flatten()
    for i in opposite.tolist():
        axis=torch.zeros_like(u[i]);axis[torch.argmin(u[i].abs())]=1
        orthogonal=axis-(axis*u[i]).sum()*u[i];orthogonal/=orthogonal.norm()
        direction[i]=torch.cos(alpha[:,None]*math.pi)*u[i]+torch.sin(alpha[:,None]*math.pi)*orthogonal
    result=direction*((1-a)*r0[:,None,:]+a*r1[:,None,:])
    result[:,0]=z0;result[:,-1]=z1
    return result


@torch.no_grad()
def evaluate_paths(images,labels,nets):
    rows={}
    for name,net in nets.items():
        confidence=[];features=[];conditional=[];pred=[]
        flat_labels=labels.repeat_interleave(16)
        for start,batch in enumerate(images.split(128)):
            logits,f=net(batch.to(device_auto()),return_features=True);prob=logits.softmax(1)
            confidence.append(prob.max(1).values.cpu());features.append(f.cpu())
            conditional.append(prob.gather(1,flat_labels[start*128:start*128+len(batch)].to(device_auto())[:,None])[:,0].cpu())
            pred.append(logits.argmax(1).cpu())
        conf=torch.cat(confidence).reshape(128,16);feat=torch.cat(features).reshape(128,16,128)
        steps=(feat[:,1:]-feat[:,:-1]).norm(dim=2)
        coefficient=(steps.std(1)/(steps.mean(1)+1e-8)).numpy()
        rows[name]=dict(confidence_by_alpha=conf.mean(0).tolist(),
            target_probability_by_alpha=torch.cat(conditional).reshape(128,16).mean(0).tolist(),
            step_feature_distance_mean=float(steps.mean()),step_feature_speed_cv=float(np.mean(coefficient)),
            predicted_class_switches_mean=float((torch.cat(pred).reshape(128,16)[:,1:]!=torch.cat(pred).reshape(128,16)[:,:-1]).sum(1).float().mean()))
    return rows


def main():
    seed_all(42);output=OUT/'latent';output.mkdir(parents=True,exist_ok=True);nets,_=evaluators()
    morphology_rows=[];path_rows=[]
    names=['ink_occupancy','soft_ink_mean','moment_shear_angle_deg']
    for seed in SEEDS:
        g=load_generator('cgan',seed);groups=2000
        rng=torch.Generator(device=device_auto()).manual_seed(30042)
        fixed=torch.randn(groups,100,generator=rng,device=device_auto()).repeat_interleave(10,dim=0)
        labels=torch.arange(10,device=device_auto()).repeat(groups)
        fixed_images=render(g,fixed,labels);fixed_traits=morphology(fixed_images).reshape(groups,10,3)
        independent=torch.randn(groups*10,100,generator=torch.Generator(device=device_auto()).manual_seed(30043),device=device_auto())
        random_traits=morphology(render(g,independent,labels)).reshape(groups,10,3)
        centers=np.concatenate([fixed_traits,random_traits],axis=0).mean(0,keepdims=True)
        fixed_residual=fixed_traits-centers;random_residual=random_traits-centers
        observed=fixed_residual.var(axis=1,ddof=1).mean(0);random_variance=random_residual.var(axis=1,ddof=1).mean(0)
        permutation_rng=np.random.default_rng(34042+seed);null=[]
        for trial in range(200):
            shuffled=np.stack([fixed_residual[permutation_rng.permutation(groups),digit] for digit in range(10)],axis=1)
            null.append(shuffled.var(axis=1,ddof=1).mean(0))
        null=np.asarray(null)
        row=dict(seed=seed,groups=groups,labels_per_group=10,metrics={})
        for i,name in enumerate(names):
            row['metrics'][name]=dict(fixed_centered_variance=float(observed[i]),independent_z_centered_variance=float(random_variance[i]),
                shuffled_z_null_mean=float(null[:,i].mean()),fixed_over_shuffled=float(observed[i]/null[:,i].mean()),
                fixed_over_independent=float(observed[i]/random_variance[i]),permutation_p_lower=float((1+(null[:,i]<=observed[i]).sum())/201))
        morphology_rows.append(row);save_grid(fixed_images[:100],output/f'condition_grid_{seed}.png')
        np.savez_compressed(output/f'morphology_{seed}.npz',fixed_traits=fixed_traits,independent_traits=random_traits,permutation_variances=null)
    alpha=torch.linspace(0,1,16,device=device_auto())
    for model in ['dcgan','cgan']:
        for seed in SEEDS:
            g=load_generator(model,seed);rng=torch.Generator(device=device_auto()).manual_seed(30042)
            endpoints=torch.randn(256,100,generator=rng,device=device_auto());z0,z1=endpoints[:128],endpoints[128:]
            labels=torch.arange(128,device=device_auto())%10
            for method in ['lerp','slerp']:
                z=(1-alpha[None,:,None])*z0[:,None,:]+alpha[None,:,None]*z1[:,None,:] if method=='lerp' else slerp(z0,z1,alpha)
                images=render(g,z.reshape(-1,100),labels.repeat_interleave(16))
                diagnostics=evaluate_paths(images,labels,nets)
                if model!='cgan':
                    for metric in diagnostics.values():metric.pop('target_probability_by_alpha',None)
                reshaped=images.reshape(128,16,1,28,28);pixel_steps=(reshaped[:,1:]-reshaped[:,:-1]).square().mean((2,3,4)).sqrt()
                row=dict(model=model,seed=seed,method=method,pairs=128,steps=16,
                    norm_by_alpha=z.norm(dim=2).mean(0).cpu().tolist(),pixel_step_rmse_mean=float(pixel_steps.mean()),evaluators=diagnostics)
                path_rows.append(row);save_grid(images[:8*16],output/f'{model}_{seed}_{method}.png',nrow=16)
    write_json(output/'summary.json',dict(morphology=morphology_rows,interpolation=path_rows,
        alpha=alpha.cpu().tolist(),grouping='remove per-digit mean; 200 within-column permutation nulls preserve class marginals',
        caveats='ink occupancy is not pure stroke thickness; second-moment shear is not a unique style factor; only morphological consistency, not proof of complete disentanglement',
        geometry='Gaussian point density is highest at origin; Lerp lowers radial probability mass, not pointwise density; Slerp interpolates directions and endpoint radii'))
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,name in zip(axes,names):
        values=[row['metrics'][name]['fixed_over_shuffled'] for row in morphology_rows]
        ax.scatter(range(3),values);ax.axhline(1,color='gray',ls='--')
        ax.set(xticks=range(3),xticklabels=SEEDS,ylabel='Fixed-z variance / shuffled-z variance',title=name)
    fig.savefig(output/'morphology_consistency.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,model in enumerate(['dcgan','cgan']):
        for method in ['lerp','slerp']:
            group=[r for r in path_rows if r['model']==model and r['method']==method]
            axes[i,0].plot(alpha.cpu(),np.mean([r['norm_by_alpha'] for r in group],axis=0),label=method)
            for j,encoder in enumerate(['A','B'],1):
                axes[i,j].plot(alpha.cpu(),np.mean([r['evaluators'][encoder]['confidence_by_alpha'] for r in group],axis=0),label=method)
                axes[i,j].set_title(model+' classifier '+encoder+' max probability')
        axes[i,0].set_title(model+' latent radius')
        for ax in axes[i]:ax.set_xlabel('Interpolation alpha');ax.legend()
    fig.savefig(output/'interpolation_diagnostics.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
