"""根据补充实验真实结果生成单独报告，保留原基准报告。"""
import json
from common import ROOT
from extension_common import EXT


def read(path):
    p=EXT/path
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def main():
    lines=['# 任务5补充实验：稳定性、训练轨迹与评测器分歧','',
        '本批实验是在查看原始MNIST测试结果后开展的探索性补充。配置在新训练前固定，未按测试结果筛选新的学习率或架构；末轮仍统一为50。三种子均值与样本标准差仅描述这三个训练实例，不构成独立确认或显著性结论。',
        '原始报告与权重保持原样。主指标始终使用原冻结CNN的128维特征、MNIST测试集前5000张、评测种子10042和5000张生成图；它不是标准Inception FID。独立分类器只做诊断复核，不替换主特征空间。','',
        '## 1. 已有检查点的定量轨迹','']
    trajectories=read('trajectories.json')
    if trajectories:
        lines+=['| 模型 | Epoch 1 FD | Epoch 10 FD | Epoch 30 FD | Epoch 50 FD |','|---|---:|---:|---:|---:|']
        for model in ['vanilla','dcgan','cgan']:
            values=[next(r['mnist_feature_frechet'] for r in trajectories if r['model']==model and r['epoch']==e) for e in [1,10,30,50]]
            lines+=['| '+model+' | '+' | '.join(f'{v:.3f}' for v in values)+' |']
        lines+=['','![检查点轨迹](checkpoint_trajectories.png)','',
            '原始seed=42中，Vanilla与DCGAN的FD在四个已存检查点上持续下降。DCGAN的G损失后期上升，但FD仍下降，说明不能以G损失升高直接判断质量退化。cGAN的FD在第10轮已较低，随后略有回升，显示延长训练未必持续改善该指标。这里只作轨迹分析，不把看过测试结果后挑出的最低FD检查点替换为新主结果。','']
    summary=read('summary.json')
    lines+=['## 2. 三训练种子基准','',
        '训练种子为42、2026、3407；42复用已有完整基准，其余六次训练使用同一套配置。每轮60000张，训练50轮。表中±为三个训练种子的样本标准差（ddof=1），不是标准误或置信区间。','']
    if summary:
        lines+=['| 模型 | MNIST-FD ↓，均值±SD | 类别熵，均值±SD | 条件准确率，均值±SD |','|---|---:|---:|---:|']
        for model,row in summary['baseline_summary'].items():
            fd=row['mnist_feature_frechet'];entropy=row['class_entropy'];acc=row.get('conditional_accuracy')
            a=f"{100*acc['mean']:.2f}% ± {100*acc['sample_std']:.2f}个百分点" if acc else '不适用'
            lines+=[f"| {model} | {fd['mean']:.3f} ± {fd['sample_std']:.3f} | {entropy['mean']:.4f} ± {entropy['sample_std']:.4f} | {a} |"]
        order=sorted(summary['baseline_summary'],key=lambda model:summary['baseline_summary'][model]['mnist_feature_frechet']['mean'])
        lines+=['',f"三个种子的平均FD从低到高为：{' < '.join(order)}。该排序限于此特征空间、训练配置和三个种子。",'',
            '| 训练种子 | Vanilla FD | DCGAN FD | cGAN FD |','|---|---:|---:|---:|']
        for seed in [42,2026,3407]:
            values=[next(row['mnist_feature_frechet'] for row in summary['rows'] if row['variant']=='baseline' and row['model']==model and row['training_seed']==seed) for model in ['vanilla','dcgan','cgan']]
            lines+=['| '+str(seed)+' | '+' | '.join(f'{v:.3f}' for v in values)+' |']
        lines+=['','![三个种子FD](multiseed_fd.png)','',
            '完整逐次结果见 metrics.csv；不只汇报最好种子。cGAN接受均衡类别标签，熵的含义与无条件GAN不同；不同模型容量也不同。','']
    else:lines+=['训练队列尚未全部结束，未填写三种子汇总。','']
    lines+=['## 3. DCGAN单侧标签平滑消融','',
        '仅将判别器真实标签从1.0改为0.9，假标签保持0，生成器目标仍为1；其他训练设置不变。每个训练种子与同种子的DCGAN基准配对。预先固定此消融，不根据测试指标选择平滑强度。','']
    if summary:
        lines+=['| 种子 | 原始FD | 平滑FD | 配对差值：平滑−原始 ↓ |','|---|---:|---:|---:|']
        for row in summary['smoothing_pairs']:
            lines+=[f"| {row['seed']} | {row['baseline']:.3f} | {row['smoothed']:.3f} | {row['fd_delta']:+.3f} |"]
        delta=summary['smoothing_fd_delta_mean'];sd=summary['smoothing_fd_delta_sample_std']
        wins=sum(p['fd_delta']<0 for p in summary['smoothing_pairs'])
        lines+=['',f'配对FD差值均值为 **{delta:+.3f} ± {sd:.3f}**（种子样本标准差）；3个种子中有{wins}个降低。该结果只评价本次0.9设置，不代表标签平滑必然有效。',
            '', '![配对平滑消融](smoothing_paired.png)','']
        if 0<wins<3:
            lines+=['本次配对差值方向不一致，不支持将0.9标签平滑作为稳定改善方案；保留全部结果，默认基准真实标签仍为1.0。','']
    else:lines+=['消融训练尚未全部结束。','']
    lines+=['## 4. cGAN数字5失败复核','']
    audit=read('diagnostics/failure_audit.json');secondary=read('diagnostics/secondary_classifier/metrics.json')
    if audit and secondary:
        lines+=[f"原分类器A在5000张指定标签生成图上报71个条件不一致，其中47张为指定5、预测3。分类器B使用独立初始化seed=2027、55,000训练/5,000分层验证划分（划分seed=31415），预定训练10轮，按验证交叉熵最低选择第{secondary['selected_epoch']}轮，最后一次测试准确率为 **{secondary['test_accuracy']:.2%}**。",
            f"在这47张图中，B判为5的有 **{audit['secondary_failure_counts'][5]}张**，判为3的有 **{audit['secondary_failure_counts'][3]}张**。B对相同5000张生成图的总体条件一致率为 **{audit['secondary_conditional_accuracy']:.2%}**，数字5一致率为 **{audit['secondary_digit5_accuracy']:.2%}**。",
            '这表明两个评测器存在明显分歧：原结果不能直接解释成47张生成器失败。B也不是人工真值，仍可能误判；需要逐图检查，不能把B的判别自动当作纠错标签。两个评测器具有相近架构及同源数据，其误差也不完全独立。','',
            '![全部47张分歧样本](diagnostics/five_to_three_all.png)',
            '标题B为独立分类器预测，#为固定5000样本中的全局索引；该图显示全部47张，没有挑选好看的样本。','',
            '![原评测器下全部条件不一致样本](diagnostics/all_condition_failures.png)',
            '![原评测器判对的前100张5](diagnostics/correct_fives_first100.png)','']
        real_audit=read('diagnostics/real_evaluator_confusion.json')
        if real_audit:
            a,b=real_audit['A'],real_audit['B']
            lines+=[f"真实MNIST测试集中，A对数字5的准确率为{a['per_class_accuracy'][5]:.2%}，5→3比例为{a['digit5_to3_rate']:.2%}（{a['digit5_to3_count']}/{a['digit5_count']}）；B对应为{b['per_class_accuracy'][5]:.2%}与{b['digit5_to3_rate']:.2%}（{b['digit5_to3_count']}/{b['digit5_count']}）。与生成样本的差异用于描述评测器与生成域的相互作用，不用于重新选择GAN权重。",
                '', '![两个评测器在真实测试集上的混淆](diagnostics/real_evaluator_confusion.png)','']
    lines+=['## 5. 类内多样性与训练集最近邻','']
    diversity=read('diagnostics/diversity.json')
    if diversity:
        lines+=['使用原分类器特征，按预测类别分组计算类内两两距离的均方根；该值衡量特征扩散，过大也可能来自噪声，不能直接作为质量分数。最近邻检索覆盖全部60000训练样本，生成图5000张，欧氏距离；真实测试图提供同特征空间参考。','',
            '| 模型 | 生成图到训练集最近邻平均距离 | 真实测试图到训练集最近邻平均距离 | 精确像素重复数 |','|---|---:|---:|---:|']
        for model,row in diversity.items():
            lines+=[f"| {model} | {row['nearest_training_feature_distance_mean']:.3f} | {row['real_test_nearest_training_distance_mean']:.3f} | {row['exact_generated_pixel_duplicates']} |"]
        for model in diversity:
            lines+=['',f'![{model}最近邻](diagnostics/{model}_nearest_neighbor_pairs_first20.png)',
                '连续两张为一组：生成图、训练集特征最近邻。固定展示前20张，完整5000个索引与距离见对应npz。']
        lines+=['','| 数字 | Vanilla RMS/真实 | DCGAN RMS/真实 | cGAN RMS/真实 |','|---|---:|---:|---:|']
        for digit in range(10):
            ratios=[]
            for model in ['vanilla','dcgan','cgan']:
                row=diversity[model]['per_predicted_class'][digit]
                ratios.append(row['feature_pairwise_rms_distance']/row['real_test_pairwise_rms_distance'])
            lines+=['| '+str(digit)+' | '+' | '.join(f'{r:.3f}' for r in ratios)+' |']
        lines+=['','“没有精确重复”不等于没有模式坍塌或没有记忆；最近邻相似也不能单独证明复制。逐类RMS距离和真实参考见 diagnostics/diversity.json。47张分歧样本的全部三个最近邻另有3页图及索引。','']
    lines+=['## 6. 三内容×三风格迁移','',
        '内容为舞者、宇航员、咖啡；风格为Picasso、Mosaic、Candy。固定长边512、内容初始化、alpha=1、beta=1e6、全层风格约束及300次L-BFGS更新，不逐图调参。原舞者/Picasso设置在核对输入哈希与配置后复用；其余8对新运行。','']
    styles=read('style_matrix/metrics.json');style_status=read('style_matrix/status.json')
    if styles and style_status:
        lines+=['![三乘三风格矩阵](style_matrix/matrix.png)','',
            '| 内容 | 风格 | 内容损失 | 风格损失 | 更新次数 | 来源 |','|---|---|---:|---:|---:|---|']
        for key,row in styles.items():
            last=row['history'][-1]
            lines+=[f"| {row['content']} | {row['style']} | {last['content_loss']:.5g} | {last['style_loss']:.5g} | {row['steps']} | {'复用原实验' if row['reused_original'] else '新运行'} |"]
        lines+=['','同一个权重在不同内容/风格上呈现不同纹理与颜色变化，说明不能把单对素材的效果当作通用最优。不同图片的损失目标和尺度不同，表格不作审美排名；矩阵用于检查结构保留、颜色变化及局部伪影。新增教学素材来源与哈希见 data/extensions_v1/sources.json，原素材见 data/asset_sources.json，不声称全部图像属于公有领域。','']
        if (EXT/'style_matrix/interrupted_attempts.json').exists():
            lines+=['调度改为串行前，宇航员/Picasso的一次未完成尝试被主动中断，部分结果未用于汇总；随后从内容初始化重新执行完整300步。中断记录见style_matrix/interrupted_attempts.json，原始日志保留。','']
    else:lines+=['素材矩阵运行尚未全部完成。','']
    lines+=['## 7. 复现与限制','',
        '- 配置与固定范围：protocol.json、configs/extensions_v1/。',
        '- 队列：python run_extensions.py（自动复用已完整完成的训练，未完成时恢复last.pth）。',
        '- 诊断：python extension_diagnostics.py、python audit_evaluators.py；素材：python prepare_extension_assets.py；风格：python extension_styles.py。',
        '- 汇总：python extension_report.py；完整性：python verify_extensions.py。',
        '- 所有原始基准文件哈希保存在original_hashes.json；不覆盖原报告、主分类器或检查点。',
        '- 本次未新增学习率搜索、架构搜索、TV正则或WGAN等实验；结论限于实际列出的实验。',
        '- 各训练曾与诊断或风格任务并行运行，耗时不作为独占GPU下的架构效率比较。',
        '- 训练日志改为GPU累积后每轮读取一次，减少CPU/GPU同步；三模型各20批对照的权重、BN状态和日志累计值逐位一致，见logging_equivalence.json。该小规模检查不是跨平台逐位复现保证。',
        '- 三个训练种子不足以支持广泛统计结论；多种子训练波动与有限生成样本的评测波动不是同一来源。',
        '', '参考：[单侧标签平滑](https://proceedings.neurips.cc/paper/2016/file/8a3363abe792db2d8761d6403605aeb7-Paper.pdf)、[PyTorch示例风格图](https://github.com/pytorch/examples/tree/main/fast_neural_style/images/style-images)、[scikit-image示例内容图](https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data)。']
    (EXT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote outputs/extensions_v1/REPORT.md')


if __name__=='__main__':main()
