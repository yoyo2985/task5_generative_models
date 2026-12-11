"""公共FID接口依赖回归检查；--ambient用于复现原环境SciPy1.18故障。"""
import sys
import numpy as np
from common import ROOT,write_json


def main():
    ambient='--ambient' in sys.argv
    deps=str(ROOT/'outputs/extensions_v3/deps')
    if ambient:sys.path.append(deps)
    else:sys.path.insert(0,deps)
    import scipy
    from pytorch_fid.fid_score import calculate_frechet_distance
    mean=np.zeros(2);cov=np.diag([1.,4.])
    assert abs(calculate_frechet_distance(mean,cov,mean,cov))<1e-10,'identical Gaussians must have zero FID'
    assert abs(calculate_frechet_distance(mean,cov,mean+2,cov)-8)<1e-10,'translation of [2,2] must have FID8'
    if not ambient:
        write_json(ROOT/'outputs/extensions_v3/fid_dependency_check.json',dict(state='passed',scipy=scipy.__version__,
            cases=['identical Gaussian FID0','translated mean FID8'],
            root_cause='pytorch-fid0.3.0 uses sqrtm(disp=False), removed in SciPy1.18',
            fix='workspace-local SciPy1.17.1; official pytorch-fid source unchanged'))
    print('FID public API regression passed, SciPy',scipy.__version__)


if __name__=='__main__':main()
