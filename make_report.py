"""只从实际产物生成中文实验报告；缺失阶段明确列为未完成。"""
import json
from common import ROOT


def read(path):
    path=ROOT/'outputs'/path
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def main():
    from summarize_style import export
    export()
    lines=['# 任务5：生成模型与图像风格迁移实验报告','',
      '## 1. 实验目标与设置','',
      '使用 MLP Vanilla GAN、DCGAN 与类别条件 cGAN 生成 MNIST 手写数字；采用冻结 VGG19 的 Gatys 方法开展图像风格迁移。',
      '正式 GAN 基准为 seed=42、完整训练集 60000 张、28×28 灰度、[-1,1] 归一化、z=100、batch=128、50 epoch；Adam lr=2e-4、betas=(0.5,0.999)，BCEWithLogitsLoss。真实标签默认 1.0，未对单个模型额外调参。',
      'Vanilla G 使用 100→256→512→1024→784 全连接层；DCGAN G 使用 1→7→14→28 转置卷积；cGAN G 拼接 50 维标签嵌入，D 拼接 10 个空间 one-hot 通道。',
      '生成器采用非饱和损失 L_G=BCE(D(G(z)),1)，判别器损失为真假两项之和；表中 D(x) 与 D(G(z)) 为 sigmoid 后概率。',
      '', '## 2. 评测协议与结果','',
      '分类器只在 MNIST 训练集训练。真实参考特征使用测试集前 5000 张；生成图使用独立评测种子 10042，共 5000 张，各模型共享评测噪声，cGAN 标签按 0–9 循环均衡指定。',
      '距离指标为冻结 MNIST CNN 的 128 维 ReLU 特征 Fréchet 距离（下称 MNIST-FD），**不等于标准 Inception FID**。',
      '类别熵采用自然对数，均匀分布为 ln(10)=2.3026。高熵只说明分类器预测类别覆盖，不能单独证明图像质量或类内多样性。条件准确率依赖评测器的可靠性，生成图可能存在域偏移。','']
    classifier=read('classifier/metrics.json')
    if classifier:
        final=classifier['history'][-1]
        lines += [f"评测器训练 {len(classifier['history'])} 轮，最终测试准确率 **{final['test_accuracy']:.2%}**；没有根据测试准确率选择检查点。",'']
    result=read('metrics.json')
    if result:
        lines += ['| 模型 | 完成轮次 | MNIST-FD ↓ | 类别熵 ↑ | 条件准确率 ↑ | 训练耗时（分） |','|---|---:|---:|---:|---:|---:|']
        for name,row in result['models'].items():
            history=read(f'{name}/history.json')
            accuracy=f"{row['conditional_accuracy']:.2%}" if 'conditional_accuracy' in row else '不适用'
            lines += [f"| {name} | {row['epoch']} | {row['mnist_feature_frechet']:.3f} | {row['class_entropy']:.4f} | {accuracy} | {sum(x['seconds'] for x in history)/60:.2f} |"]
        ranking=sorted(result['models'],key=lambda n:result['models'][n]['mnist_feature_frechet'])
        lines += ['',f"本次单种子实验中，{ranking[0]} 的 MNIST-FD 最低，排序为 {' < '.join(ranking)}。这只支持当前训练配置和评测器下的观察，不能外推为模型普遍优劣。",'']
        for name,row in result['models'].items():
            lines += [f"- {name}：预测类别计数 {row['predicted_counts']}；类别熵为 {row['class_entropy']:.4f}。"]
        models=result['models']
        if 'vanilla' in models and 'dcgan' in models:
            reduction=1-models['dcgan']['mnist_feature_frechet']/models['vanilla']['mnist_feature_frechet']
            lines += ['',f"相对 Vanilla，本次 DCGAN 的 MNIST-FD 变化为 {-100*reduction:+.2f}%；该幅度描述本次观测，不包含跨种子不确定性。"]
        if 'cgan' in models:
            row=models['cgan']; per_class=row['per_class_accuracy']
            worst=min(range(10),key=lambda k:per_class[k])
            matrix=row['condition_confusion_matrix']
            off=[(matrix[i][j],i,j) for i in range(10) for j in range(10) if i!=j]
            count,requested,predicted=max(off)
            lines += ['',f"cGAN 总体条件准确率为 {row['conditional_accuracy']:.2%}，最低的是数字 {worst}（{per_class[worst]:.2%}）。最大非对角混淆为指定 {requested} 却预测为 {predicted}，共 {count} 张。这可能包含生成形态不清和评测器误判，需结合图像判断。",
                'cGAN 的指定标签本身为均衡分布，其高预测熵反映了条件服从程度；不能与无条件 GAN 的自发类别覆盖完全等同。']
        lines += ['', '![三模型生成演化](evolution_comparison.png)','']
        for name in result['models']:
            lines += [f'### {name}', '',f'![{name} 训练曲线]({name}/training_curves.png)',
                      f'![{name} 类别分布]({name}/class_distribution.png)','']
        lines += ['![DCGAN 8步插值](dcgan/grids/interpolation.png)',
                  '每行使用一对独立噪声端点，列方向为 8 步线性插值；应观察形态连续性，不能将线性插值直接等同于语义解耦。','',
                  '![cGAN 条件控制](cgan/grids/condition_control.png)',
                  '每行固定同一个 z；每列标签 y 固定为 0–9。比较同一行可检查标签控制，比较同一列可观察笔迹变化。','']
        if 'cgan' in result['models']:
            lines += ['![cGAN 条件混淆矩阵](cgan/conditional_confusion.png)',
                '行表示指定标签，列表示评测器预测，按行归一化；非对角项可定位条件控制的混淆类别。','']
    else:
        lines += ['正式 GAN 统一评测尚未完成；此处不填写推测数值。','']
    lines += ['## 3. 风格迁移与消融','',
      'VGG19 使用 ImageNet 官方预训练权重并冻结，MaxPool 替换为 AvgPool，输入按 ImageNet 均值/标准差归一化；提取命名卷积层的 ReLU 前输出。内容图初始化，长边 512 像素。',
      '目标为 alpha×内容特征均方误差 + beta×各风格层 Gram 均方误差的均值，Gram 按 C×H×W 归一化。alpha=1；内容层 conv4_2。',
      'L-BFGS 每次外层更新 max_iter=1，配 strong_wolfe 线搜索，共 300 次更新；closure 可多次求值，实际次数保存在 metrics.json。每次更新后将像素投影回 [0,1]。',
      '权重扫描 beta∈{1e4,1e5,1e6,1e7}；浅层 conv1_1/conv2_1，全层 conv1_1..conv5_1，深层 conv4_1/conv5_1。全层 beta=1e6 设置复用，因此为 6 个不同实验。','']
    style=read('style_transfer/metrics.json')
    if style:
        lines += ['| 设置 | beta | 内容损失 | 风格损失 | 秒 | closure 次数 |','|---|---:|---:|---:|---:|---:|']
        for name,row in style.items():
            last=row['history'][-1]
            lines += [f"| {name} | {row['beta']:.0e} | {last['content_loss']:.5g} | {last['style_loss']:.5g} | {row['seconds']:.1f} | {row['closure_calls']} |"]
        if 'beta_10000' in style and 'beta_1e+07' in style:
            low,high=style['beta_10000']['history'][-1],style['beta_1e+07']['history'][-1]
            lines += ['',f"同为全层设置，beta 从 1e4 增大到 1e7，内容损失由 {low['content_loss']:.5g} 升至 {high['content_loss']:.5g}，风格损失由 {low['style_loss']:.5g} 降至 {high['style_loss']:.5g}。这支持本例中增强风格匹配会牺牲内容特征保真的判断；不等同于人类审美评分。"]
        lines += ['', '![风格迁移三联图](style_transfer/triptych.png)',
                  '![权重扫描](style_transfer/weight_scan.png)',
                  '![特征层消融](style_transfer/layer_ablation.png)',
                  '![风格迁移损失曲线](style_transfer/loss_curves.png)','',
                  '同一层集合下，可比较 beta 增大后的内容损失与纹理变化。不同层集合的损失定义不同，不能仅凭风格损失大小对浅/深层设置排名。Gram 描述通道相关性，丢失显式空间位置，因此不保证语义结构正确。','']
    else:
        lines += ['风格迁移正式实验尚未完成；运行后重新执行 make_report.py 补充数值和图。','']
    lines += ['## 4. 提高部分与解释边界','',
      '![卷积核](visualizations/conv1_kernels.png)',
      '![特征响应](visualizations/conv2_feature_maps.png)',
      '![PCA](visualizations/feature_pca.png)',
      '![Grad-CAM 与遮挡重要性](visualizations/cam_and_importance.png)','',
      '这些可视化来自独立评测 CNN：卷积核显示局部形状，特征图显示输入相关响应，PCA 展示真实测试图像特征分布，Grad-CAM 解释预测类分数对 conv2 的空间响应。遮挡图为 4×4 背景块遮挡前后预测类概率下降，包含负值。',
      '卷积核和特征图逐通道缩放，不能据此比较绝对响应幅度。Grad-CAM/遮挡属于敏感性解释，不能证明因果；也不代表 GAN 判别器或生成器的机制。网络结构及参数量见各模型 architecture.json 和 README 中的网络图。','',
      '## 5. 总结与局限','',
      '该实验在统一预处理、潜空间维度和优化配置下比较三种 GAN，并以固定噪声追踪训练演化。卷积结构提供空间归纳偏置，条件模型提供可检验的类别控制；实际优劣应结合表格、网格和类别分布判断。',
      'GAN 的损失体现对手之间的动态博弈，不能作为跨模型图像质量的唯一排序依据。单种子、固定样本量的估计没有跨种子不确定性；模型参数量与条件信息也不同，因此统一优化器并不意味着容量或信息完全公平。',
      '风格迁移仅使用一对示例图，权重、分辨率、Gram 归一化和特征层定义共同决定效果，不能把某一 beta 值视为通用最优。',
      '', '## 6. 参考与复现','',
      '- Goodfellow et al., Generative Adversarial Nets (2014): https://arxiv.org/abs/1406.2661',
      '- Radford et al., DCGAN (2015): https://arxiv.org/abs/1511.06434',
      '- Mirza & Osindero, Conditional GANs (2014): https://arxiv.org/abs/1411.1784',
      '- Gatys et al., A Neural Algorithm of Artistic Style (2015): https://arxiv.org/abs/1508.06576',
      '- PyTorch neural style tutorial: https://docs.pytorch.org/tutorials/advanced/neural_style_tutorial.html',
      '', '全部运行命令见项目 README；训练状态 outputs/status.json，日志 outputs/logs，数据与素材来源 data/asset_sources.json，评测模型和检查点哈希见 metrics.json。']
    extra=[]
    for name in ['dcgan','cgan']:
        if (ROOT/f'outputs/visualizations/{name}_g_feature_maps.png').exists():
            extra += [f'### {name} 生成器与判别器特征','',
                f'![{name} 输入](visualizations/{name}_feature_input.png)',
                f'![{name} 生成器特征图](visualizations/{name}_g_feature_maps.png)',
                f'![{name} 判别器特征图](visualizations/{name}_d_feature_maps.png)',
                f'![{name} 判别器图像通道卷积核](visualizations/{name}_d_image_kernels.png)','',
                '输入为第一个固定噪声生成样本（cGAN 条件为 0）。生成器显示第一层转置卷积的前 32 个通道；判别器显示第一层卷积的前 32 个响应，以及仅作用于图像输入通道的核。特征取非线性前输出，逐通道缩放，采用最近邻放大便于查看；不能据此比较通道绝对强弱。','']
    index=lines.index('## 5. 总结与局限')
    lines[index:index]=extra
    (ROOT/'outputs/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote outputs/REPORT.md')


if __name__=='__main__':
    main()
