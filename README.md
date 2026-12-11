# 任务5：GAN 手写数字生成与图像风格迁移

包含有注释的 PyTorch 代码、三模型统一评测、Gatys 风格迁移消融、提高部分可视化和从真实产物自动生成的中文报告。

报告入口：[基础实验](outputs/REPORT.md) · [多种子与诊断](outputs/extensions_v1/REPORT.md) · [EMA与学习率](outputs/extensions_v2/REPORT.md) · [外部评测、机制与范式对照](outputs/extensions_v3/REPORT.md)。完整性记录见各扩展目录的`verification.json`。

## 安装

推荐 Python 3.10+，在工程根目录运行。GPU 版 PyTorch 根据本机 CUDA 环境从 [PyTorch 官方](https://pytorch.org/get-started/locally/)安装。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python self_check.py
```

本次执行使用本机已有 PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128 环境，GPU 为 RTX 5060 Laptop。配置与版本信息保存在 outputs 中；不要求使用相同绝对路径。

## 正式运行

```bash
python models/mnist_classifier.py --train --epochs 5
python train_gan.py --model vanilla --config configs/gan_base.yaml
python train_gan.py --model dcgan --config configs/gan_base.yaml
python train_gan.py --model cgan --config configs/gan_base.yaml
python eval_gan.py --models vanilla dcgan cgan
python visualize.py
python prepare_assets.py
python style_transfer/run_ablation.py --config configs/style_transfer.yaml
python make_report.py
python verify_outputs.py
```

也可以一次执行 `python run_experiments.py --with-style`（提前执行 prepare_assets.py 或放入自己的图片和官方 VGG19 权重）。已有模型训练目录会拒绝覆盖，恢复示例：

```bash
python train_gan.py --model dcgan --resume outputs/dcgan/checkpoints/last.pth
```

每轮保存最近检查点，包含 G/D、优化器、各 RNG 和 DataLoader 状态；训练轮次 1、10、30、50 另存检查点和固定噪声网格。若要开展独立实验，请复制 YAML 修改 output_root。`--limit` 是冒烟测试选项，结果进入模型目录下 smoke/；正式实验不使用它。

## 文件说明

| 入口/目录 | 内容 |
|---|---|
| configs/ | 严格共享 GAN 基准、风格迁移和消融参数 |
| models/ | MLP GAN、DCGAN、cGAN 和独立评测 CNN |
| common.py | 数据、固定种子、图表与保存工具 |
| train_gan.py | 训练、恢复、曲线和固定追踪采样 |
| eval_gan.py | MNIST-FD、类别熵、条件准确率、插值、条件网格 |
| style_transfer/ | 冻结 VGG19、Gram 损失、L-BFGS 优化和消融 |
| visualize.py | 卷积核、特征图、特征 PCA、Grad-CAM、遮挡重要性 |
| outputs/REPORT.md | 从已完成实验自动汇总的中文报告 |
| outputs/status.json、logs/ | 阶段状态与完整训练日志 |

## 网络可视化

```mermaid
flowchart LR
    Z[噪声 z:100] --> MLP[MLP 256 / 512 / 1024]
    MLP --> V[784 + Tanh → 1×28×28]
    V --> VD[MLP 512 / 256 → 1 logit]
    Z --> CG[转置卷积 128×7×7 → 64×14×14]
    CG --> X[1×28×28 + Tanh]
    X --> CD[卷积 64×14×14 → 128×7×7 → 1 logit]
```

```mermaid
flowchart LR
    Y[类别 y:0–9] --> E[Embedding 50]
    Z[噪声 z:100] --> CAT[拼接 150维]
    E --> CAT
    CAT --> G[DCGAN生成器]
    G --> X[生成图 1×28×28]
    Y --> OH[one-hot展开 10×28×28]
    X --> C[拼接 11×28×28]
    OH --> C
    C --> D[卷积判别器 → 1 logit]
```

逐层结构和参数量另存于 `outputs/{model}/architecture.json`。BN 仅在 DCGAN/cGAN 中间层；D 第一层无 BN，最后输出 logit，无 Sigmoid。损失统一使用 BCEWithLogitsLoss；概率曲线单独应用 Sigmoid。

## 评测与可视化解释

- **MNIST-FD**：真实 MNIST 测试图和生成图各 5000 张，用冻结 CNN 的 128 维特征计算 Fréchet 距离。它不是标准 Inception FID，不可与其他特征提取器的数值直接比较。
- **类别熵**：分类器预测分布的自然对数熵，最大值 ln(10)=2.3026。结合网格与置信度判断，避免把高熵的噪声误认为高质量数字。
- **条件准确率**：cGAN 指定标签与分类器预测一致的比例；同时保存逐类准确率和条件混淆矩阵。
- **固定追踪**：三模型使用同一组 z_fixed；cGAN 演化网格每列标签一致。专门条件网格每行同 z、每列同 y；插值每行 8 步。
- **提高部分**：解释对象为独立 MNIST 评测 CNN，卷积核/特征图采用逐通道缩放；Grad-CAM 针对预测类，遮挡重要性为预测类概率下降，不表示因果贡献。PCA 仅描述真实测试样本特征。
- 还会输出 DCGAN/cGAN 的 G 第一层空间特征、D 第一层响应和 D 图像通道卷积核，输入取第一个固定生成样本；图内逐通道缩放，最近邻放大便于观察。
- **公平性边界**：相同数据和训练配置控制了部分变量，但参数量不同、cGAN 获得标签信息；单次 seed=42 不支持跨种子显著性结论。生成样本由评测器标注，可能存在域偏移。

## 风格素材与优化定义

将内容图、风格图放入 `data/content/content.jpg` 和 `data/style/style.jpg`，或修改 YAML。`prepare_assets.py` 提供 PyTorch 教程的 dancing/picasso 示例，并在 `data/asset_sources.json` 保留来源与哈希。示例素材用于教学，不声称属于公有领域。图片按各自宽高比缩放，长边 512，无需同尺寸（Gram 支持不同空间大小）。

VGG19 使用官方 ImageNet 权重，MaxPool 改为 AvgPool；以非原位 ReLU 避免修改已提取卷积输出。内容特征为 conv4_2 的 ReLU 前输出，风格层同理。Gram 归一化为 `C*H*W`，风格项对层取平均。权重大小依赖该损失定义，不能直接套用采用不同归一化的实现。

L-BFGS 执行 300 次外层更新，单次 max_iter=1，采用 strong_wolfe 线搜索，closure 次数另外记录。每次更新后裁剪像素至 [0,1]。风格权重扫描 4 组，浅层/全层/深层比较 3 组；复用全层 beta=1e6，共运行 6 个不同设置。耗时依硬件和线搜索而定，不承诺 15–40 秒。

## 补充实验（extensions_v1）

查看初始测试结果后固定范围，属于探索性补充。原始报告和检查点保留；新增结果在 `outputs/extensions_v1/REPORT.md`，固定协议记录见 `configs/extensions_protocol.yaml`，各次训练实际配置由队列写入 `configs/extensions_v1/`。

```bash
python run_extensions.py
python extension_diagnostics.py
python audit_evaluators.py
python prepare_extension_assets.py
python extension_styles.py
python extension_report.py
python verify_extensions.py
```

`run_extensions.py` 串行执行六次新种子基准训练和三次DCGAN标签平滑训练，再统一评测。三模型seed=42复用原实验，训练种子为42/2026/3407；主分类器及5000个评测噪声固定。队列支持已完成训练跳过及中断恢复，日志见扩展目录logs/。诊断与风格脚本单独运行；报告在这些任务完成后重新生成。

诊断包含已有四阶段检查点评测、独立分类器的验证集选模、全部47张“5→3”分歧图、类内特征距离和训练集最近邻。多素材迁移为三内容×三风格，共九对，其中原舞者/Picasso对核对哈希后复用；其余八对新优化。独立分类器仅用于诊断，不替换主FD特征空间。

训练日志现采用GPU累积、每轮读取，避免每批多次CUDA同步。`check_logging_equivalence.py` 检查三种模型各20批训练后G/D权重、BN状态和日志累计值与原记录方式逐位一致；检查记录位于扩展目录 `logging_equivalence.json`。这属于日志性能优化，未改变GAN损失或更新规则。

## 夜间补充实验（extensions_v2）

固定矩阵包含15次50轮训练：三模型三种子记录EMA，共9次；DCGAN额外两档D学习率各三种子，共6次。主评测器A与诊断评测器B分别汇总特征空间；EMA与普通权重使用独立噪声、相同方式重新校准BN。原权重与旧报告保留，状态见 `outputs/extensions_v2/status.json`，最终报告见该目录 `REPORT.md`。

```bash
python check_overnight_logic.py
python check_overnight_evaluation.py
python run_overnight.py
```

队列依次执行训练、双评测器分析、风格实验、报告和完整性核验。支持从最近检查点恢复；已完整完成的训练会跳过。风格实验为三对素材各四项：512控制、TV=0.1、TV=1、256→512多尺度；另外保留v1图像作为重放参考。所有设置和计时重复说明记录在 `protocol.json` 与 `style_timing_addendum.json`；没有按测试结果自动扩展搜索范围。

`metrics.csv` 的102行包括旧模型复核及多个权重、BN和阶段版本，不代表102次独立训练。EMA不反馈训练；普通G完整重放是否逐位一致另存 `raw_replay.json`。两个评测器的FD不跨特征空间比较绝对数值。

## 逻辑闭环与范式对照（extensions_v3）

新增SN×学习率策略2×2三种子对照（9次新训练、3个旧基准），外部FID专用Inception2048及kNN Precision/Recall、随机像素最近邻、标签中心化形态一致性、Lerp/Slerp、等时间风格迁移、匹配预训练权重的AdaIN、经验Pareto集、白噪声初始化与相对TV。全部旧结果保留，状态和报告在 `outputs/extensions_v3/`。

```bash
python -m pip install --target outputs/extensions_v3/deps --no-deps -r requirements-mechanisms.txt
python check_fid_dependency.py
python check_sn_logic.py
python prepare_mechanism_assets.py
python check_mechanism_analysis.py
python run_mechanisms.py
```

队列会跳过已完成的训练并恢复未完成检查点。外部特征缓存较大（约3GB）；全部计算使用本机，未调用云GPU。FID协议和P/R特征空间见该目录 `protocol.json`，不直接承诺与文献中采用不同样本/插值/划分的分数可比。AdaIN的匹配编码器和共同VGG评估器明确分离；上游代码及MIT许可证在 `third_party/adain/`，权重来源、版本及SHA256在 `asset_sources.json`。

可选依赖固定SciPy1.17.1：pytorch-fid0.3.0使用的`scipy.linalg.sqrtm(disp=False)`在SciPy1.18移除。该兼容依赖仅放在本工程输出目录；`check_fid_dependency.py`在训练前检查公共FID接口的恒等与均值平移用例。
本批可选依赖要求Python3.11+（本次实际3.12.14）；基础实验仍可按前文安装。
新增的CPU核矩阵审计见`sn_constraint_audit.json`。β=1e5的一次349秒慢点另做三次同设置复测，记录在`style_timing_audit/`；原49组结果与原始Pareto时间不覆盖，敏感性分析单独输出。

## 参考资料

- [PyTorch DCGAN tutorial](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- [PyTorch Neural Style tutorial](https://docs.pytorch.org/tutorials/advanced/neural_style_tutorial.html)
- Goodfellow et al., GAN (2014); Radford et al., DCGAN (2015); Mirza & Osindero, cGAN (2014); Gatys et al., Neural Artistic Style (2015)。论文链接见生成的报告。
