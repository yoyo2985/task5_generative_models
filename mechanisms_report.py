"""第三批逻辑闭环报告；只引用实际完成的固定矩阵与共同评估口径。"""
import numpy as np
from common import ROOT,write_json
from mechanisms_common import OUT,SEEDS,read


def stat(values,digits=3):return f'{np.mean(values):.{digits}f} ± {np.std(values,ddof=1):.{digits}f}'


def findings(external,latent,style):
    """结论随实测数据生成，保留按种子/素材的配对差异。"""
    result=['## 本批实测结论','']
    base=external['summary']['baseline']['vanilla'];ema=external['summary']['ema']['vanilla']
    result += [f"Vanilla EMA的Inception FID由{base['inception_fid']['mean']:.3f}变为{ema['inception_fid']['mean']:.3f}（越低越好）；Precision变化{ema['precision']['mean']-base['precision']['mean']:+.3f}，Recall变化{ema['recall']['mean']-base['recall']['mean']:+.3f}。应分别读取两种变化，不用FID单项替代覆盖度解释。",'']
    pairs=style['isotime_pairs']
    for pair in ['dancer__picasso','astronaut__mosaic','coffee__candy']:
        group=[r for r in pairs if r['pair']==pair]
        percent=[100*(r['multi_objective']/r['iso_objective']-1) for r in group]
        wins=sum(r['objective_delta_multi_minus_iso']<0 for r in group)
        result += [f"等时间{pair}：多尺度共同目标相对单尺度变化{stat(percent,2)}%，三次计时重复中{wins}次更低；此处SD描述计时重复，仅支持该素材与当前调度的比较。"]
    result += ['']
    for sn in [False,True]:
        differences=[r['cells'][f'sn{int(sn)}_ttur1']-r['cells'][f'sn{int(sn)}_ttur0'] for r in external['factorial']]
        result += [f"SN={sn}时，TTUR候选相对等学习率的配对FID变化为{stat(differences)}，{sum(d<0 for d in differences)}/3种子更低。"]
    combined=[r['cells']['sn1_ttur1']-r['cells']['sn0_ttur0'] for r in external['factorial']]
    result += [f"SN+TTUR相对原始DCGAN基准的配对FID变化为{stat(combined)}，{sum(d<0 for d in combined)}/3种子更低。组合相对单项的交互收益，与组合是否超过原基准，是两个不同问题。"]
    result += ['']
    for name in ['ink_occupancy','soft_ink_mean','moment_shear_angle_deg']:
        ratios=[r['metrics'][name]['fixed_over_shuffled'] for r in latent['morphology']]
        result += [f"cGAN {name}的固定z/打乱z残差方差比为{stat(ratios)}（低于1表示该形态指标更一致）。"]
    result += ['']
    for model in ['dcgan','cgan']:
        for evaluator in ['A','B']:
            changes=[]
            for seed in SEEDS:
                group={r['method']:r for r in latent['interpolation'] if r['model']==model and r['seed']==seed}
                values={m:np.mean(r['evaluators'][evaluator]['confidence_by_alpha'][1:-1]) for m,r in group.items()}
                changes.append(100*(values['slerp']-values['lerp']))
            result += [f"{model}插值内部14帧，Slerp相对Lerp的分类器{evaluator}最大概率变化为{stat(changes,2)}个百分点；这是置信度诊断，不是清晰度评分。"]
    result += ['']
    adain=[r for r in style['rows'].values() if r['method']=='adain' and r['strength']==1]
    speeds=[style['rows'][r['pair']+'__full512']['wall_seconds']/r['wall_seconds'] for r in adain]
    result += [f"AdaIN默认强度的同步推理中位耗时为{min(r['wall_seconds'] for r in adain)*1000:.1f}–{max(r['wall_seconds'] for r in adain)*1000:.1f} ms；相对各素材512/300步Gatys的单张耗时比为{min(speeds):.0f}–{max(speeds):.0f}倍。此比较不含离线预训练成本，质量取舍见共同损失及实图。",'']
    content=style['rows']['dancer__picasso__full512']['metrics'];noise=[r['metrics'] for r in style['rows'].values() if r['method']=='uniform_noise_initialization']
    def sci(values):return f'{np.mean(values):.4g} ± {np.std(values,ddof=1):.3g}'
    result += [f"舞者初始化实验：内容初始化最终内容损失{content['content_loss']:.5g}、风格损失{content['style_loss']:.5g}；三种白噪声初始化分别为{sci([r['content_loss'] for r in noise])}、{sci([r['style_loss'] for r in noise])}。不能预设白噪声初始化必然改善纹理。",'']
    return result


def main():
    external=read(OUT/'external_summary.json');latent=read(OUT/'latent/summary.json');style=read(OUT/'styles/summary.json')
    audit=read(OUT/'sn_constraint_audit.json')['rows'];sn_norms=[r['effective_matrix_spectral_norm'] for r in audit if r['sn']]
    timing=read(OUT/'style_timing_audit/summary.json')
    from style_paradigms import nondominated
    sensitivity_points=[dict(p) for p in style['pareto_points']]
    for p in sensitivity_points:
        if p['id']=='dancer__picasso__beta_100000':p['time']=timing['mean_seconds']
    retimed_frontier=nondominated(sensitivity_points,['content','style','time'])
    changed_members=sorted(set(retimed_frontier)^set(style['nondominated_quality_time3d']))
    write_json(OUT/'style_timing_sensitivity.json',dict(original_frontier=style['nondominated_quality_time3d'],
        replaced_only='dancer__picasso__beta_100000 wall time',replacement_seconds=timing['mean_seconds'],
        retimed_frontier=retimed_frontier,changed_members=changed_members,post_hoc=True))
    lines=['# 任务5第三批：逻辑闭环、机制与范式对照','',
        '本批针对前两批留下的等时间缺口、同源评测器偏差和单一超参解释不足，补充外部特征评测、SN×学习率2×2对照、潜空间机制与AdaIN比较。所有结果仍是在查看先前MNIST测试结果后开展的探索性证据，不能表述为独立确认或普遍最优。',
        '原报告及旧权重保持不变。完整配置与预定范围见protocol.json，逐次指标和索引随各子目录保存；均值±标准差如无另说为三个训练种子的样本标准差。','',
        '## 1. 外部特征FID与Precision/Recall','',
        '使用pytorch-fid 0.3.0的FID专用Inception-v3权重，pool3为2048维。灰度重复成三通道，生成图先round到uint8再除255；网络内部双线性上采样299×299（align_corners=False）并映射[-1,1]。真实参考为全部10000张MNIST测试图，生成10000张，评测噪声固定10042。',
        'FID采用等价的对称PSD特征分解公式，并与pytorch-fid/SciPy在完整2048维上交叉验证；差异记录见fid_formula_validation.json。Precision/Recall采用k=3的近邻球流形：生成点是否落在真实球并集内为Precision，真实点是否落在生成球并集内为Recall。这里使用Inception特征，不能直接与原始VGG特征版本P/R数值互换。',
        '“外部”指特征提取器没有在本MNIST项目上训练，不是新增外部数据集。ImageNet特征仍可能存在域偏差。公开文献中的6–10等数字还依赖参考划分、样本量、训练预算和插值实现；本批不以达到某个文献数字作为调参目标。','',
        '文献锚点已核对：Lucic等的Table2报告MNIST的NS-GAN为6.8±0.5、MM-GAN为9.8±0.9。论文同样用10000张测试图与10000张生成图，但采用64维均匀潜变量、batch64、MNIST20轮，并有大规模超参搜索及每5轮按测试FID选择检查点；本项目采用100维高斯、batch128、固定50轮及三种子，条件GAN还额外使用标签。因此可作背景参照，不能把两者分数差全部归因于算法。[原论文第6–7页](https://proceedings.neurips.cc/paper/2018/file/e46de7e1bcaaced9a54f1e9d0d2f800d-Paper.pdf)。','',
        '| 模型 | 权重 | Inception FID ↓ | Precision ↑ | Recall ↑ |','|---|---|---:|---:|---:|']
    for group in ['baseline','ema']:
        for model in ['vanilla','dcgan','cgan']:
            entry=external['summary'][group][model]
            def fmt(key):return f"{entry[key]['mean']:.3f} ± {entry[key]['sample_std']:.3f}"
            lines+=[f"| {model} | {group} | {fmt('inception_fid')} | {fmt('precision')} | {fmt('recall')} |"]
    lines+=['','DCGAN/cGAN的EMA权重沿用v2的独立噪声BN校准；普通baseline保留训练BN。为避免混淆，另重评六个普通权重/同样BN校准的raw_bncal条件。纯EMA效应应将raw_bncal与EMA比较；Vanilla无BN，可直接比较baseline与EMA。', '',
        '| 模型 | 普通/校准BN FID | EMA/校准BN FID |','|---|---:|---:|']
    for model in ['dcgan','cgan']:
        raw=external['summary']['raw_bncal'][model]['inception_fid'];ema=external['summary']['ema'][model]['inception_fid']
        lines+=[f"| {model} | {raw['mean']:.3f} ± {raw['sample_std']:.3f} | {ema['mean']:.3f} ± {ema['sample_std']:.3f} |"]
    lines+=['','与v2的自训特征结果应联合解读：DCGAN的EMA配对变化在A/B空间分别约+0.609/−0.187，cGAN约−0.466/+0.553，没有共同的稳定方向。Inception提供新增、未在MNIST训练的观察视角；它也不能自动成为感知质量真值。不同特征空间的绝对FD数值不能互换。']
    raw=external['summary']['baseline']['vanilla'];ema=external['summary']['ema']['vanilla']
    lines+=['',f"Vanilla+EMA相对普通权重的均值变化：FID {ema['inception_fid']['mean']-raw['inception_fid']['mean']:+.3f}，Precision {ema['precision']['mean']-raw['precision']['mean']:+.3f}，Recall {ema['recall']['mean']-raw['recall']['mean']:+.3f}。这用于区分保真度与覆盖变化；不自动证明微观训练机制，也不能替代图像核查。",'',
        '![外部指标与2乘2对照](external_comparison.png)','',
        '## 2. 随机像素最近邻：诊断而非无记忆证明','',
        '此前v1已对5000张生成图执行过自训CNN特征最近邻检索。本批补充与自训特征无关的像素审计：每个模型用固定随机种子31042，从10000张生成图中无放回抽32张，在60000张训练图中检索像素L2最近邻；报告归一化像素RMSE及精确像素相等数。完整生成索引、训练索引和距离见external/*/nearest_neighbors.npz。',
        '相似图不等于复制，没有精确相等也不能证明模型学到了流形或排除记忆。真实测试图的同样32个位置提供最近邻距离参考。','',
        '| 模型/权重 | 随机32张最近邻RMSE，跨种子均值±SD | 精确相等总数/96 |','|---|---:|---:|']
    for group in ['baseline','ema']:
        for model in ['vanilla','dcgan','cgan']:
            rows=[r for r in external['rows'] if r['group']==group and r['model']==model]
            lines+=[f"| {model}/{group} | {stat([r['pixel_nn_mean_rmse'] for r in rows],5)} | {sum(r['pixel_exact_matches'] for r in rows)}/96 |"]
    lines+=['','![Vanilla EMA随机最近邻](external/ema_vanilla_42/random32_pixel_neighbors.png)',
        '每四张为两个样本对，每对依次为生成图、最近邻训练图；使用预定随机索引，没有选择好看的样本。','',
        '## 3. SN×学习率策略完整2×2对照','',
        'DCGAN，三个种子42/2026/3407，均训练50轮、每轮60000张。学习率策略为等学习率(G=2e-4,D=2e-4)或TTUR候选(G=1e-4,D=4e-4)。SN仅加在D的三个卷积权重上，BN在四个条件均保留，BCE/Adam/批量/初始化不变。9次新训练加3个复用基准，所有条件不使用EMA或标签平滑。',
        'SN注册u/v时恢复随机状态，避免改变后续训练噪声；检查见sn_logic_check.json。保留BN意味着不能宣称整个判别器具有严格的1-Lipschitz界。文献并不保证TTUR只会在SN/GP下有效，该说法在这里作为待检验假设，而非设计前提。','',
        '结论限定于本DCGAN的BCE+BN架构、指定学习率和50轮预算；不能外推成SN在无BN判别器、hinge损失或其他训练预算下无效。','',
        '| 种子 | 无SN/等LR | 无SN/TTUR | SN/等LR | SN/TTUR | FD交互差值 |','|---|---:|---:|---:|---:|---:|']
    for row in external['factorial']:
        c=row['cells'];lines+=[f"| {row['seed']} | {c['sn0_ttur0']:.3f} | {c['sn0_ttur1']:.3f} | {c['sn1_ttur0']:.3f} | {c['sn1_ttur1']:.3f} | {row['interaction_fd']:+.3f} |"]
    interactions=[r['interaction_fd'] for r in external['factorial']]
    lines+=['',f'交互差值定义为FID(SN,TTUR)−FID(SN,等LR)−FID(无SN,TTUR)+FID(无SN,等LR)，均值±SD为{stat(interactions)}。负值表示在该FD尺度下，组合表现优于简单可加预测；三个种子不足以证明一般机制或必要条件。',
        '同时重评上一批无SN、G=2e-4/D=4e-4三个模型（external_metrics.csv中prior_lrD4e4），避免把本批改变G学习率后的结果与旧策略混为同一条件。','',
        '| SN | 学习率策略 | FID均值±SD | Precision均值±SD | Recall均值±SD |','|---|---|---:|---:|---:|']
    for sn,ttur in [(False,False),(False,True),(True,False),(True,True)]:
        group=[r for r in external['rows'] if r['model']=='dcgan' and r['sn']==sn and r['ttur']==ttur and r['group']==('baseline' if not sn and not ttur else 'sn_factorial')]
        lines+=[f"| {sn} | {'TTUR候选' if ttur else '等LR'} | {stat([r['inception_fid'] for r in group])} | {stat([r['precision'] for r in group])} | {stat([r['recall'] for r in group])} |"]
    lines+=['','无SN时另列新旧学习率策略，明确改变G与只改变D的区别：','',
        '| G/D学习率 | Inception FID均值±SD | Precision均值±SD | Recall均值±SD |','|---|---:|---:|---:|']
    for group,policy in [('baseline','2e-4 / 2e-4'),('prior_lrD4e4','2e-4 / 4e-4'),('sn_factorial','1e-4 / 4e-4')]:
        rows=[r for r in external['rows'] if r['group']==group and r['model']=='dcgan' and not r['sn']]
        lines+=[f"| {policy} | {stat([r['inception_fid'] for r in rows])} | {stat([r['precision'] for r in rows])} | {stat([r['recall'] for r in rows])} |"]
    lines+=['','![SN与学习率的训练动态](sn_training_dynamics.png)',
        '曲线为三种子均值，阴影为种子间样本标准差；D输出取Sigmoid概率。BCE波动与判别器输出只作训练动态描述，不能替代FID/P/R判断生成质量。','',
        f'事后实现核验：在CPU/float64下对W/估计奇异值作精确SVD，18个SN卷积核矩阵的最大奇异值范围为{min(sn_norms):.6f}–{max(sn_norms):.6f}，说明归一化确实生效。这里展开的是卷积核矩阵，不是完整空间卷积算子，不能据此推导整个含BN网络的1-Lipschitz性质。完整逐层结果见sn_constraint_audit.json。','',
        '![SN实际核矩阵奇异值](sn_constraint_audit.png)','',
        '## 4. cGAN形态一致性：控制数字自身差异','',
        '每种子生成2000组×10类。固定z条件每组共用一个z；独立z条件每个类别使用独立噪声。提取阈值0.5前景占比、软墨量和二阶中心矩剪切角atan(mu_xy/mu_yy)。前景占比同时受笔画长度、大小影响，不等于纯笔宽；剪切角也不是唯一风格因子。',
        '先去除每个数字的形态均值，再比较组内方差。另外进行200次各类别列内独立置换，保持类别边际分布不变，只破坏同z的对应关系。比值<1表示固定z的形态残差更一致，不等于完整语义解耦。置换p值针对该训练实例内的随机z组，不把6000组当作6000个独立训练重复；p值未作多重比较校正，仅作探索诊断，优先看效应比例。','',
        '| 种子 | 指标 | 固定z方差/打乱z方差 | 固定z方差/独立z方差 | 置换p（下尾） |','|---|---|---:|---:|---:|']
    for row in latent['morphology']:
        for name,m in row['metrics'].items():lines+=[f"| {row['seed']} | {name} | {m['fixed_over_shuffled']:.3f} | {m['fixed_over_independent']:.3f} | {m['permutation_p_lower']:.4f} |"]
    lines+=['','![形态一致性](latent/morphology_consistency.png)',
        '![cGAN同行同z、同列同标签](latent/condition_grid_42.png)',
        '示例固定seed42，同行同z、同列同类别；定量统计使用全部2000组而不是只用这100张。','',
        '## 5. Lerp与半径插值Slerp','',
        '每个DCGAN/cGAN训练种子固定128对高斯端点、16个位置；cGAN在整条路径保持类别标签不变。Slerp对单位方向沿大圆插值，再线性插值两个端点半径，准确保留端点。',
        '100维标准高斯的概率质量集中于典型半径附近；两个独立端点的Lerp中点半径通常降至约sqrt(100/2)。这不意味着高斯在原点点密度低：点密度在那里最高。本实现的Slerp也不保证每个中间位置严格服从原高斯分布。是否更清晰需看结果，分类器最大概率也不是人工清晰度真值。','',
        '![插值半径与置信度](latent/interpolation_diagnostics.png)',
        '![DCGAN Lerp](latent/dcgan_42_lerp.png)',
        '![DCGAN Slerp](latent/dcgan_42_slerp.png)',
        '![cGAN Lerp固定类别](latent/cgan_42_lerp.png)',
        '![cGAN Slerp固定类别](latent/cgan_42_slerp.png)',
        '前8对端点固定展示；完整128对路径的像素步长、特征步长变异系数、类别切换与置信度曲线见latent/summary.json。不同路径长度和曲率不同，不能只凭步长更小就断定更平滑。','',
        '## 6. 等时间闭环与AdaIN范式比较','',
        '每对素材在本工程内串行执行3次多尺度(256/150→512/150)，随后512单尺度使用该次实际墙钟预算在线停步。三次是计时重复，不是独立训练种子；风格结果的±SD仅描述这三次。时间包括目标特征与优化，不包括图像I/O、模型加载和PNG保存；一次完整外层更新可能轻微超过预算，误差逐次报告，不把步数固定为猜测的170–190。固定先多尺度后单尺度，未随机化次序，因此仍可能受系统时间漂移影响。','',
        '| 素材 | 重复 | 多尺度秒 | 单尺度秒 | 单尺度步数 | 时间误差 | 共同目标差值：多尺度−单尺度 ↓ |','|---|---:|---:|---:|---:|---:|---:|']
    for row in style['isotime_pairs']:
        lines+=[f"| {row['pair']} | {row['repeat']} | {row['multi_seconds']:.2f} | {row['iso_seconds']:.2f} | {row['iso_updates']} | {100*row['time_error']:+.2f}% | {row['objective_delta_multi_minus_iso']:+.5g} |"]
    lines+=['','共同目标为512分辨率保存PNG后的内容损失+1e6×风格损失；多尺度是否真正加速，应首先看这个等时间配对差值，再结合两项损失与实图，不能只与300步单尺度比较。','',
        'AdaIN使用naoto0804/pytorch-AdaIN v0.0.0发布的匹配normalized-VGG编码器和解码器（权重SHA256见asset_sources.json，MIT代码许可证见third_party/adain/LICENSE），没有在这三张测试图上微调。其内部编码器与Gatys的torchvision VGG19+AvgPool不同；统一VGG仅用于事后共同评估。因此这是实际系统/范式的比较，不是严格只改变优化范式的同编码器因果实验。',
        'AdaIN输入RGB[0,1]，内容反射填充到8的倍数、输出裁回原尺寸；不施加ImageNet归一化。默认strength=1，另存0/0.25/0.5/0.75/1五个强度。alpha=0仍经过解码器，不等于原图恒等映射。默认强度每对预热3次、同步计时30次，报告中位数及P10/P90；不包含离线训练成本。','',
        '| 素材 | 方法 | 秒 | 内容损失 | 风格损失 |','|---|---|---:|---:|---:|']
    for pair in ['dancer__picasso','astronaut__mosaic','coffee__candy']:
        for suffix in ['full512','multi_r0','iso_r0','adain_1']:
            row=style['rows'][pair+'__'+suffix];m=row['metrics'];lines+=[f"| {pair} | {row['method']} | {row['wall_seconds']:.4f} | {m['content_loss']:.5g} | {m['style_loss']:.5g} |"]
    lines+=['','默认强度AdaIN的30次同步计时分布（各素材单独预热；单位ms）：','',
        '| 素材 | 中位数 | P10 | P90 |','|---|---:|---:|---:|']
    for pair in ['dancer__picasso','astronaut__mosaic','coffee__candy']:
        row=style['rows'][pair+'__adain_1']
        lines+=[f"| {pair} | {1000*row['wall_seconds']:.2f} | {1000*row['latency_p10']:.2f} | {1000*row['latency_p90']:.2f} |"]
    lines+=['','![范式与闭环对比](styles/paradigm_comparison.png)',
        '共同VGG损失本身是Gatys优化目标，可能有利于Gatys；不能仅由这个损失大小判定AdaIN审美更差。实时推理、预训练成本、内容结构与纹理细节需分别考量。','',
        '## 7. 经验Pareto集、初始化与相对TV','',
        '舞者/Picasso固定alpha=1，新跑beta=1e3/1e4/1e5/1e6/1e7各300步，与等时间、多尺度及AdaIN强度点共同评估。按内容/风格两目标及内容/风格/耗时三目标分别计算非支配点。二维内容—风格图只表达质量取舍，不能单独证明效率边界；这里是有限候选集的经验非支配集合，不是全局Pareto前沿。','',
        '![经验Pareto与时间目标](styles/empirical_pareto.png)',
        f"二维非支配点数：{len(style['nondominated_quality2d'])}；三目标非支配点数：{len(style['nondominated_quality_time3d'])}。完整点名见styles/summary.json。",'',
        '| 风格权重β | 墙钟秒 | closure次数 | PNG内容损失 | PNG风格损失 |','|---|---:|---:|---:|---:|']
    for beta,key in [(1e3,'beta_1000'),(1e4,'beta_10000'),(1e5,'beta_100000'),(1e6,'full512'),(1e7,'beta_1e+07')]:
        row=style['rows']['dancer__picasso__'+key];metric=row['metrics']
        lines += [f"| {beta:.0e} | {row['wall_seconds']:.2f} | {row['histories'][0]['closure_calls']} | {metric['content_loss']:.5g} | {metric['style_loss']:.5g} |"]
    lines += ['',f"β=1e5原始计时{timing['original_seconds']:.2f}秒；事后三次相同设置复测为{stat([r['wall_seconds'] for r in timing['rows']],2)}秒，每次均为300步、{timing['original_closure_calls']}次closure。与原PNG逐像素一致的次数为{sum(r['png_pixel_identical'] for r in timing['rows'])}/3。没有证据把慢点归因于更多线搜索调用；历史耗时突增的环境来源仍未定位。",'',
        '原始经验Pareto图保留349秒记录，不用最快复测替换。额外复测是事后计时诊断，不是新增超参候选；主要数据不改写，三维效率解释应考虑该时间异常。',
        f'敏感性检查：仅将这一点的时间换成三次复测均值，三目标非支配集合成员变化{len(changed_members)}个；完整前后集合见style_timing_sensitivity.json。该分析不修改主图或原始候选表。',
        '![同设置计时复测](style_timing_audit/timing_audit.png)','',
        '初始化对比固定beta=1e6、TV=0、300步：内容初始化与独立RGB均匀白噪声初始化（seed32042/32043/32044），保留各自收敛曲线及输出，不把噪声初始化的更强纹理先验地当成更好。',
        '', '![初始化收敛曲线](styles/initialization_curves.png)',
        '![初始化结果](styles/initialization_comparison.png)','',
        '相对TV使用gamma_eff=f×L_primary(initial)/(TV(initial)+epsilon)，f=0.01或0.1，三对素材各跑两档。它只让初始TV目标值占比接近1%/10%，并不保证梯度范数比例、全程比例或感知约束强度相同。','',
        '| 素材 | 初始占比目标 | 有效gamma | 实际初始占比 | 最终TV | 最终共同目标 | 最终gamma×TV/主损失 |','|---|---:|---:|---:|---:|---:|---:|']
    for row in style['rows'].values():
        if row['method']=='relative_tv':lines+=[f"| {row['pair']} | {row['fraction']:.0%} | {row['effective_gamma']:.4g} | {row['achieved_initial_fraction']:.2%} | {row['metrics']['tv']:.5g} | {row['metrics']['content_plus_style']:.5g} | {row['effective_gamma']*row['metrics']['tv']/row['metrics']['content_plus_style']:.3f} |"]
    lines+=['','最终比例按保存PNG的共同评估计算。主损失在优化中下降后，固定gamma对应的TV占比可能大幅上升；匹配初始1%/10%不能保证后期仍为该比例。因此本批只验证初值归一化是否实现及其代价，不把它直接作为推荐默认设置。']
    tv_rows=[r for r in style['rows'].values() if r['method']=='relative_tv']
    tv_cost=[r['wall_seconds']/style['rows'][r['pair']+'__full512']['wall_seconds'] for r in tv_rows]
    lines += [f"相对TV各设置的300步耗时为对应无TV控制的{min(tv_cost):.2f}–{max(tv_cost):.2f}倍；逐次closure调用数和停滞曲线见各行histories。本结果涉及当前L1-TV、L-BFGS与像素裁剪的共同作用，未以额外对照分离它们，不能把代价全部归因于初值归一化公式。"]
    quality_methods=sorted({p['method'] for p in style['pareto_points'] if p['id'] in style['nondominated_quality2d']})
    time_methods=sorted({p['method'] for p in style['pareto_points'] if p['id'] in style['nondominated_quality_time3d']})
    lines += [f"经验非支配集合按方法归属：仅内容/风格两目标为{', '.join(quality_methods)}；再加入时间后为{', '.join(time_methods)}。这些集合只相对于本批有限候选成立，且共同损失有利于Gatys，不能把被支配等同于审美较差。"]
    if len(style['nondominated_quality_time3d'])==len(style['pareto_points']):
        lines += ['本批三目标下全部12个候选均非支配，集合本身没有筛除能力，不能据此给方法排名。很小的时间差也可能让一个点保留在集合内；因此不将这种集合归属当作真实效率突破，具体加速判断优先依据配对等时间结果。']
    lines+=['','## 8. 复现与边界','',
        '- 队列：python run_mechanisms.py；单项入口：external_gan_metrics.py、latent_mechanisms.py、style_paradigms.py。',
        '- 外部依赖安装至workspace的outputs/extensions_v3/deps，不修改旧Python环境；依赖版本见requirements-mechanisms.txt。',
        '- pytorch-fid0.3.0的SciPy接口兼容问题通过工程内固定SciPy1.17.1解决，公共接口回归检查通过；复现与修复记录见FID_COMPATIBILITY.md。',
        '- 9次新训练，3次复用DCGAN基准；外部重评36个权重/BN条件，均采用10000生成/10000真实样本。',
        '- 形态诊断和插值均有三个训练种子，不把大量生成样本伪装成独立训练重复。',
        '- 最终图像文件与链接进行完整性核验；本批没有完成所有新拼图的人工视觉审阅，主观审美结论保留给实图检查。',
        '', '参考：[pytorch-fid](https://github.com/mseitzer/pytorch-fid)、[P/R定义](https://github.com/kynkaat/improved-precision-and-recall-metric)、[AdaIN论文](https://arxiv.org/abs/1703.06868)、[AdaIN实现与权重](https://github.com/naoto0804/pytorch-AdaIN)、[SN论文](https://arxiv.org/abs/1802.05957)。']
    # 保持详细证据在后，将实际结论放在正文开头。
    lines[5:5]=findings(external,latent,style)
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('Wrote extensions_v3/REPORT.md')


if __name__=='__main__':main()
