"""只汇总预先固定矩阵中的真实产物，分别解释EMA、BN与评测器影响。"""
from common import ROOT
from overnight_common import OUT,read


def fmt(stat,places=3):return f"{stat['mean']:.{places}f} ± {stat['sample_std']:.{places}f}"


def main():
    summary=read(OUT/'summary.json');rows=summary['rows'];replay=read(OUT/'raw_replay.json')
    lines=['# 任务5夜间补充实验：EMA、评测器一致性、学习率与风格正则','',
        '本批在已查看原始和第一批测试结果后开展，属于探索性实验。运行前固定15次训练及全部对照，不按测试FD选择停止轮次；统一末轮50。主评测器A、诊断评测器B保持冻结，不根据新结果更换权重。表中±均为三个训练种子的样本标准差，不是置信区间。',
        '原基准与extensions_v1报告、指标、权重保留；本批位于extensions_v2。主评测噪声固定10042，各模型各生成5000张；真实参考为MNIST测试集前5000张。A/B各自提取128维特征，它们的FD绝对值不可跨评测器比较，也不是标准Inception FID。','',
        '## 1. 固定范围与实现核验','',
        '- 9次基准重放：Vanilla、DCGAN、cGAN各三个种子42/2026/3407，记录G的EMA。',
        '- 6次学习率对照：DCGAN固定lr_G=2e-4，lr_D额外比较1e-4和4e-4，各三种子；基准为2e-4。',
        '- 所有15次训练都使用60000张、50轮、batch128、z100、真实标签1.0和同一Adam/BCE规则。',
        '- EMA从第10轮起，在每次G更新后记录，衰减率0.999；EMA不反馈训练，不消耗训练随机数。',
        '- 普通G与EMA G在相同的独立校准噪声（seed20042，10000张，batch100，均衡标签）上分别重算BN统计。另存普通G原始BN的结果；Vanilla无BN，直接比较普通/EMA。',
        '- 12次新风格优化：三对素材各做512控制、TV=0.1、TV=1、256→512多尺度；另保留三张v1参考图。新增512重复控制在风格优化前登记，用于匹配计时。','',
        '小规模检查确认EMA旁路不改变普通G/D权重，断点恢复后的EMA逐位一致；BN校准只修改统计量，零TV与原优化行为逐位一致。记录见logic_check.json和evaluation_logic_check.json。','',
        f"完整50轮重放中，普通G与原对应权重逐位相同：{sum(r['g_bitwise_equal'] for r in replay)}/{len(replay)}；D逐位相同：{sum(r['d_bitwise_equal'] for r in replay)}/{len(replay)}。完整差异记录见raw_replay.json。即使重放存在数值差异，EMA因果对照也应使用本次同一轨迹的普通G，不用旧文件替代。",'',
        '## 2. 已有模型的双评测器复核','',
        '| 评测器 | 模型 | 三种子FD ↓ | cGAN条件一致率 |','|---|---|---:|---:|']
    for encoder in ['A','B']:
        for model,entry in summary['sensitivity'][encoder].items():
            accuracy=entry.get('conditional_accuracy');acc=f"{100*accuracy['mean']:.2f}% ± {100*accuracy['sample_std']:.2f}个百分点" if accuracy else '不适用'
            lines+=[f"| {encoder} | {model} | {fmt(entry['fd'])} | {acc} |"]
    for encoder in ['A','B']:
        order=sorted(summary['sensitivity'][encoder],key=lambda m:summary['sensitivity'][encoder][m]['fd']['mean'])
        lines+=['',f"{encoder}自身特征空间的平均FD排序：{' < '.join(order)}。"]
    lines+=['','![双评测器敏感性](evaluator_sensitivity.png)','',
        '两个评测器共享任务、数据来源及相近架构，并非完全独立的人类标注。B的一致率不能自动视作生成图真值；它用于定位A的数字5弱项及检验排序敏感性。逐类RMS、指定类FD、A/B混淆和一致率保存在每项evaluation/*/metrics.json。cGAN多样性同时按预测类和指定类分组，避免仅由分类器标签切分造成假象。','',
        '## 3. EMA的配对效果','',
        '以下仅比较本次同一轨迹：普通权重与EMA权重采用相同BN校准；Vanilla无BN。负差值表示EMA的FD更低。',
        '', '| 评测器 | 模型 | 普通FD | EMA FD | 差值：EMA−普通 ↓ | 降低的种子数 |','|---|---|---:|---:|---:|---:|']
    for encoder in ['A','B']:
        for model,entry in summary['ema_summary'][encoder].items():
            lines+=[f"| {encoder} | {model} | {fmt(entry['raw_fd'])} | {fmt(entry['ema_fd'])} | {fmt(entry['delta'])} | {entry['wins']}/3 |"]
    lines+=['','![EMA配对图](ema_pairs.png)','',
        'EMA是否有帮助应结合两个评测器的方向、三个逐次结果、条件一致率及类内RMS判断。FD降低不等于所有类别、多样性和人工观感同时改善；本报告不因某项最好就覆盖原始基准。',
        'BN影响可单独比较同一普通权重的raw与raw_calibrated；EMA影响则比较raw_calibrated与ema_calibrated。对两者同时改变后产生的收益，不能全部归因于EMA。','',
        '## 4. DCGAN学习率与EMA的交叉对照','',
        '| 评测器 | lr_D | 普通/原BN FD | 普通/校准BN FD | EMA/校准BN FD |','|---|---:|---:|---:|---:|']
    for encoder in ['A','B']:
        for lr,entry in summary['lr_summary'][encoder].items():
            lines+=[f"| {encoder} | {float(lr):.0e} | {fmt(entry['raw'])} | {fmt(entry['raw_calibrated'])} | {fmt(entry['ema_calibrated'])} |"]
    lines+=['','![学习率对照](learning_rates.png)','',
        'lr_G固定2e-4。每个点均包含42/2026/3407三个种子，误差线为样本标准差。不能仅凭G/D损失推断应增大或减小D学习率；这里直接给出预先固定的三档结果。各档不再混入标签平滑、谱归一化或新损失。','',
        '## 5. TV与多尺度风格迁移','']
    style=read(OUT/'styles/metrics.json')
    lines+=['三对素材为舞者/Picasso、宇航员/Mosaic、咖啡/Candy。TV定义为水平方向绝对差均值加垂直方向绝对差均值，比较gamma=0、0.1、1；内容/风格权重固定1/1e6。多尺度为256像素150次更新→双线性上采样→512像素150次更新，每阶段重新建立L-BFGS。总更新数同为300，但计算量不同。',
        '三组512控制为本批新运行，便于与多尺度匹配计时；旧v1参考图另存，并检查像素重放差异。所有最终图都以保存的8位PNG在同一512分辨率、同一全层评估器重算内容/风格/TV，避免原始浮点损失和PNG损失混用。','',
        '| 素材 | 设置 | 内容损失 | 风格损失 | TV ↓ | 墙钟秒 | closure次数 |','|---|---|---:|---:|---:|---:|---:|']
    for key,row in style.items():
        m=row['common_metrics']
        lines+=[f"| {row['pair']} | {row['variant']} | {m['content_loss']:.5g} | {m['style_loss']:.5g} | {m['tv']:.5g} | {row['wall_seconds']:.1f} | {row['closure_calls']} |"]
    lines+=['','![TV和多尺度对比](styles/comparison.png)','',
        'TV降低仅意味着像素更平滑；如果内容或风格损失明显增加，可能是过度平滑，不应当成普遍提升。不同素材损失尺度不同，表格不作为跨图片审美排名。墙钟时间为每对素材、每种方法的一次串行测量，不是稳定吞吐基准。','']
    for pair in ['dancer__picasso','astronaut__mosaic','coffee__candy']:
        control=style[pair+'__full512'];multi=style[pair+'__multiscale']
        ratio=multi['wall_seconds']/control['wall_seconds']
        lines+=[f"- {pair}：多尺度耗时/512控制={ratio:.3f}；控制与v1参考最大像素差={control['v1_replay_max_pixel_difference']}。"]
    lines+=['','## 6. 文件与结论边界','',
        '- 全部102项双评测记录：metrics.csv、summary.json；其中旧模型12项、新权重/BN/阶段90项，不能当作102次独立训练。',
        '- 实际新训练为15次，末轮模型采用固定50轮；第10/30轮仅用于轨迹诊断，不事后挑最低测试FD作为确认结果。',
        '- 协议：protocol.json、style_timing_addendum.json；每次训练配置：configs/extensions_v2/；状态：status.json；日志：logs/。',
        '- 推荐方向以预定条件下的完整配对结果为依据；更改后的设置尚无独立新测试集确认，不能宣称普遍最优。',
        '- 未扩展训练新的评测器，也未按本批结果调试A/B分类器；所有旧保护文件的SHA256应保持不变。',
        '- 代码入口：run_overnight.py；单项分析：overnight_evaluate.py、overnight_styles.py；报告：overnight_report.py；核验：verify_overnight.py。','',
        '参考：[EMA](https://arxiv.org/abs/1806.04498)、[G/D独立学习率](https://arxiv.org/abs/1706.08500)、[风格迁移TV](https://www.tensorflow.org/tutorials/generative/style_transfer)。']
    findings=['## 本批主要发现与建议','',
        '1. **Vanilla GAN值得保留EMA分支。** A空间FD从77.604±18.131降至56.561±4.675，均值下降约27.12%；B空间从103.553±18.621降至58.519±4.954。两个评测器均为三个种子全部降低。但Vanilla+EMA的A空间平均FD仍高于原DCGAN和cGAN，不应写成超过卷积模型。',
        '2. **DCGAN/cGAN不宜默认开启EMA。** 在控制BN校准后，DCGAN的A空间平均差值为+0.609、B为-0.187；cGAN的A为-0.466、B为+0.553。改善方向依赖评测器和种子，当前不支持普遍收益。',
        '3. **暂保留原D学习率2e-4。** 降至1e-4时，普通G在两个评测器的均值均变差；升至4e-4只在A略降，B反而升高。没有足够一致的证据替换基准。',
        '4. **TV可作为可选平滑强度。** gamma=1在三对素材上均降低TV，但不代表审美质量同步提高。建议保留0/0.1/1三个输出让使用者检查笔触与边缘，不把更平滑自动等同于更好。',
        '5. **多尺度适合速度优先的展示。** 三对素材的耗时降低约36%–45%，共同内容+风格目标约升高6%–11%。这是速度与目标拟合的取舍，未证明同等质量的无损加速。',
        '6. **评测器偏差未改变总体排序。** A和B各自空间都给出cGAN < DCGAN < Vanilla；原cGAN在B下的三种子条件一致率为99.61%±0.16个百分点。这个值是第二分类器的一致率，不是人工真实正确率。','']
    index=lines.index('## 1. 固定范围与实现核验');lines[index:index]=findings
    lines+=['','数值、权重和图像文件完整性已核验。最终拼图的预览接口超时，未完成本批最终拼图的人工视觉核对；关于审美质量的判断应结合实图进一步检查。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('Wrote extensions_v2/REPORT.md')


if __name__=='__main__':main()
