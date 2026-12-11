"""可在已有风格迁移结果上重新导出表格和曲线，无需重新优化图像。"""
import csv
import json
from common import ROOT, plt


def export(output=None):
    output=output or ROOT/'outputs/style_transfer'
    path=output/'metrics.json'
    if not path.exists(): return
    runs=json.loads(path.read_text(encoding='utf-8'))
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['setting','beta','content_loss','style_loss','seconds','closure_calls'])
        for name,row in runs.items():
            writer.writerow([name,row['beta'],row['history'][-1]['content_loss'],
                row['history'][-1]['style_loss'],row['seconds'],row['closure_calls']])
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for name,row in runs.items():
        for ax,key in zip(axes,['content_loss','style_loss']):
            ax.plot([v['step'] for v in row['history']], [v[key] for v in row['history']],label=name)
            ax.set(xlabel='L-BFGS update',ylabel=key,yscale='log')
    axes[1].legend(fontsize=8)
    fig.savefig(output/'loss_curves.png',dpi=180); plt.close(fig)


if __name__=='__main__':
    export()
