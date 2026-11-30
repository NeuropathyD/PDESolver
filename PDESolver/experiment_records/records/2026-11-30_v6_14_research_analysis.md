# v6.14：实现剖析、证据边界与论文研究路线

日期：2026-11-30。范围：当前仓库代码、历史 RD/GS summary、已完成 v6.15 decoder 实验、原始研究论文。本文没有启动训练或重新评估 checkpoint。

配套文件：[实验计划](../plans/2026-11-30_v6_14_paper_experiment_plan.md)、[交给研究模型的完整 prompt](2026-11-30_v6_14_research_prompt.md)。

## 1. 结论与研究问题

建议以 v6.14 为新的实验基线，保留物理场监督和原有 decoder。现有证据支持“v6.14 在当前 RD/GS 历史结果中表现最好”，不支持“EMA 已被证明是提升原因”“记忆已被证明必要”“达到领域 SOTA”。

研究问题应定义为：给定规则网格上的初始三帧物理场，能否在较小空间网格的潜变量中，利用显式历史记忆和多步训练，准确、稳定地预测之后的连续物理场，并在训练和推理成本之间取得更好的折中？潜空间演化有 LE-PDE 先例；长程误差累积及训练分布偏移有 GNS、MP-PDE 的研究依据。[R1][R2][R3]

待检验的细化问题：

1. EMA 表征对齐是否在相同物理监督、训练预算和选点规则下额外改善长程预测？[R4][R5]
2. 压缩状态之外的历史记忆是否确有价值，还是较大参数量或额外非线性带来收益？降阶闭合中的记忆提供动机，但不证明我们的 ConvGRU 就是 Mori–Zwanzig 闭合。[R6]
3. 多步监督能否缩小真实编码状态与自主预测状态的差异？[R2][R3]
4. 高低频解码、通道尺度和弱幅值结构是否影响长程误差？[R7][R8]

这些是待验证假设，不是论文结论。RD 和 GS 均为反应扩散类系统，仅在两者上成功不代表普适 PDE 求解器；后续须增加 NS/SWE 等不同动力学任务。[R8]

## 2. 证据如何阅读

- **实现事实**：来自本仓库；不能用外部论文替代代码证据。
- **实验观察**：来自历史 summary；不能用文献为未做的消融背书。
- **文献支持**：说明方法先例、机制动机、评估惯例；不等于在本数据集上有效。
- **研究假设/设计选择**：需要新实验验证，本文的阈值、种子数与预算是预注册选择，不冒称文献定理。

外部依据采用文末可核查原始论文。没有找到可靠出处的本地 GS 数据来源元信息，明确保留为论文提交前待补项；不能因为目录名是 ENMA 就写成已经核实了论文出处。

## 3. 代码入口与实际继承关系

| 内容 | 实现位置 |
|---|---|
| v6.14 入口、EMA、embedding rollout | `scripts/train_rssm_pde_v6_14_jepa.py` |
| 物理长程课程与损失 | `scripts/train_rssm_pde_v6_13.py` |
| posterior 主路、短分支、尾块物理 mask | `scripts/train_rssm_pde_v6_12.py` |
| 融合后 RK2 预测、验证子集 | `scripts/train_rssm_pde_v6_11.py` |
| 实际模型构造 | `scripts/train_rssm_pde_v6_9.py::build_model` |
| 记忆注意力、零初始化 | `models/rssm_pde_v6_8.py`、`models/rssm_pde_v6_9.py` |
| FNO drift、RK2、decode_parts | `models/rssm_pde_v6_4.py` |
| CNN/attention 编码器 | `models/rssm_pde_v6.py::AttentiveFrameEncoder` |
| 门控低频/细节 decoder | `models/rssm_pde_v6_1.py::LowFreqDetailGatedDecoder` |
| ConvGRU、GroupNorm 残差块 | `models/world.py` |
| 分块与尾帧重复填充 | `temporal_state.py` |
| EMA 更新触发、梯度裁剪 | `scripts/train_rssm_pde_v6_5_comparison.py::run_epoch` |

**重要：v6.14 实际构造 RSSMPDEV69Model，而不是 RSSMPDEV610Model。** 记忆在 RK2 前加到状态上；不是在 RK2 每个 stage 加固定外力。训练预测函数还显式调用 v6.4 的积分实现；以后修改动力学必须同时统一训练和推理入口，不能只改一个继承类。

名称虽保留 RSSM，当前配置 `stochastic_latent=False`，KL 权重为零，实际是确定性潜状态模型；posterior 指“由真实块编码的状态”，不是已定义概率分布的贝叶斯后验。

## 4. 输入、状态和推理链路

设物理场为 x_t∈R^{2×H×W}，三个相邻帧打包成不重叠块 X_k∈R^{6×H×W}。

| 张量/参数 | RD | GS |
|---|---:|---:|
| 物理网格 | 128×128 | 32×32 |
| 序列帧数 / 初始帧数 | 101 / 3 | 20 / 3 |
| 预测有效帧数 | 98 | 17 |
| 包含初始块的块数 | 34 | 7 |
| 预测块数 | 33 | 6 |
| z 空间大小及通道 | 16×32×32 | 16×8×8 |
| m 空间大小及通道 | 64×8×8 | 64×8×8 |
| 编码器/FNO width | 40 | 40 |
| decoder width | 32 | 32 |
| attention | 64 维、4 头 | 64 维、4 头 |
| FNO layers / requested modes | 3 / 8×8 | 3 / 8×8 |
| RK2 substeps / latent_dt | 4 / 1 | 4 / 1 |

注意 GS 的小网格使 FNO 的第二维 modes 被实现裁为 min(8,8/2+1)=5；配置中的 requested modes 不是全部实际可用模式。频带在两个数据集上不完全等价。

编码器：拼接 xy 坐标 → 卷积下采样 → 局部卷积分支和 patch attention 分支 → 拼接精炼 → 1×1 投影到 16 通道。decoder 没有接真实未来帧的 skip connection。

推理状态递推为：

```text
z0 = E_online(X0)
m0 = ConvGRU(pool(z0), zeros)
for k:
    a_k = projection(CrossAttention(Q(z_k), K(m_k), V(m_k)))
    u_k = z_k + a_k
    z_(k+1) = RK2_FNO(u_k, latent_dt=1, substeps=4)
    Xhat_(k+1) = D(z_(k+1))
    m_(k+1) = ConvGRU(pool(z_(k+1)), m_k)
unpack chunks and remove padded tail
```

每个 RK2 子步：k1=f(s)，k2=f(s+Δτ k1/2)，s←s+Δτ k2；Δτ=1/4。每块调用 drift 八次。latent_dt 是学习坐标中的步长，不能直接解释为物理采样间隔或声称二阶 PDE 数值精度。学习向量场与积分器组合有 Neural ODE 先例，但该论文不证明本模型稳定。[R9]

推理仅初始块来自真实场，后续一直反馈预测 z；decoder 输出不重新编码进下一步。记忆每块更新一次，不在 RK2 子步更新。投影到 z 的记忆输出零初始化，初始接近无记忆动力学，但随后能被训练。

记忆动机：压缩后的 z 未必具有足够的 Markov 性，历史可能补偿被压缩的信息。[R6] 但还须排除“多三帧输入已足够”“只是加参数”的解释。

## 5. Decoder：不是严格的高低频正交分解

D(z)=LP(D_low(z))+sigmoid(G(z,low,detail,xy))⊙D_detail(z)。实现使用两级转置卷积上采样及残差卷积，detail 输出层零初始化、gate bias 对应初始概率 0.2。

低频支路显式滤波，但 detail 没有高通约束，gate×detail 也可能产生低频。因此正确叫“低频主干＋门控残差细节”，不能写成数学上严格独立/正交的高低频分解。空间频率对预测质量的重要性可参考 FNO 和 PDE-Refiner，但这种门控公式是当前实现选择，不是上述文献直接提出。[R7][R10]

decoder 只读 z，不直接读 m；记忆通过动力学影响 z 后再影响预测。v6.15 的 D3 优势不能自动迁移到 v6.14 联合训练模型；表示和 decoder 会共同适应，换 decoder 应视为新实验。

## 6. 四条训练路径：哪些输入是真的，哪些是预测的

| 路径 | 初始/后续输入 | 监督 | 记忆处理 |
|---|---|---|---|
| 主路 | 每块都重新编码真实 X_k | 当前块重构、下一块预测 | 每块用真实 posterior 更新 |
| 短分支 | 从主路状态出发，之后用预测 z | 第 2～6 个预测块的 masked MSE | 分支自己的预测记忆，不写回主路 |
| 物理长分支 | 只编码 X0，之后用预测 z | 反归一化物理场 minibatch global relative L2 | 完全自主更新 |
| embedding 长分支 | 只编码 X0，之后用预测 z | EMA 编码真实未来块形成 detached target | 完全自主更新 |

短分支每隔 3 个块启动；第一个预测已由主路监督，所以分支损失只覆盖 horizon 2～K。尾部不足 K 则截断。所有有效“起点×horizon”损失一起平均，不能描述为每个 horizon 等权或每个物理帧全局等权。

物理长分支课程：RD epochs 1/11/21/31 对应 6/12/24/33 块；GS 对应 1/2/4/6 块。训练无 detach，使用 checkpointing 控制激活内存。验证始终完整长度。

**embedding 分支忽略 active_long_rollout_blocks，从第一轮就预测全部 33/6 块。** 它和物理长分支重复计算初始编码与部分相同自主路径，是成本优化机会，但共享计算需梯度等价测试。

MP-PDE 的 pushforward 是训练稳定性的相关思路；本实现有自己的多分支 BPTT，并不能称为严格复现其算法。[R3]

## 7. 实际训练目标与 EMA

当前实际总损失可写成：

L = 0.05 L_post + 1 L_one + 0.01 L_low + 1e-4 L_detail
    + λ_short L_short + λ_long L_long + 1 L_embed。

RD：λ_short=.25，λ_long=.02；GS：.10、.01。gate 稀疏项、raw latent alignment、KL、PDE residual 的有效权重均为零。配置中的 `active_latent_align_weight` 有继承残留值，但 epoch wrapper 根据已置零的 `latent_align_weight` 覆盖它；不能仅据 summary 的残留字段声称 raw alignment 仍生效。

这里的“物理监督”是物理场数据监督，不等于 physics-informed PDE residual。`physics_loss=none`、`physics_weight=0`。不能写成守恒约束网络或 PINN。[R8]

target encoder 在初始化时复制 online encoder 和 encoder_to_z；不参与反向梯度。每次 optimizer step 后：θ_target←.996θ_target+.004θ_online。EMA 不含 dynamics、memory、decoder。没有额外 projector/predictor head，没有 VICReg 方差/协方差正则，也没有 I-JEPA 的空间 masking。[R4][R5][R11]

EMA 在起点同样是未训练特征；其作用是提供缓变目标，不能凭 EMA 本身保证不坍塌。v6.14 同时有非平凡物理场监督，但这是否足够仍应测有效秩、跨样本方差和目标漂移。[R5][R11]

固定 .996 以 optimizer step 为单位。RD 约100 step/epoch，GS约375 step/epoch；半衰期 ln(.5)/ln(.996)≈173 step，分别约1.73与0.46 epoch。因此“相同 EMA 系数”不等于相同 epoch 时间尺度（本地数学计算）。

target 初始化时 eval，但 `model.train()` 会递归改 mode。当前相关模块是 GroupNorm/LayerNorm、attention dropout=0，未发现依赖 running mean 的 BatchNorm，因此不能据此断言已有数值错误；未来加 dropout/BN 时必须显式保持 target.eval 并定义 buffer 更新规则。

## 8. 最优先审计：embedding 目标的尺度

当前对每个样本 flatten(C,H,W) 后做单位 L2 归一化，随后 `smooth_l1_loss(..., reduction='mean', beta=1)`。

设 D=C×h×w。如果所有坐标差处于二次区间且两向量非零，则

L_embed(block) = ||z_unit−t_unit||²/(2D) = (1−cos(z,t))/D。

RD D=16384，GS D=1024；相同夹角下损失相差16倍。二次区间外公式不再严格相等，因此这是带条件的解析说明。即便不在二次区间，由 SmoothL1≤d²/2 仍有单位非零向量损失上界 2/D。

**历史日志实测**（不是新实验）：

| Dataset / epoch | L_total | L_embed | L_embed / L_total |
|---|---:|---:|---:|
| RD / 1 | .22210666 | .000045633 | .02055% |
| RD / 100 | .03378714 | .000021280 | .06298% |
| GS / 1 | .32886996 | .000408836 | .12432% |
| GS / 100 | .01002999 | .000119028 | 1.18672% |

数值小不证明梯度无效，也不证明 JEPA 无用。必须记录分模块梯度范数与梯度夹角，并在训练其他设置完全相同时关闭该项。可测试分辨率无关 global cosine 或每位置 channel-wise cosine；两者是不同语义，不能只换公式不做控制。[R4][R5]

另一重要现象：RD epoch100 的 posterior 重构 MSE≈.63333，权重后≈.03167，占总 loss 约93.7%，而 one-step MSE≈.000637。应分解初始块/过渡块/后期块、通道、频带，核查是否初始高频随机场占据重构损失；目前没有逐块证据，不能直接把该解释写成事实。

## 9. 尾块、选点、优化器等容易漏写的问题

1. RD/GS 最后一块均只有两帧，打包时重复最后一帧补齐。物理损失及评估使用 mask；embedding_rollout_loss 丢弃 valid，target 编码包含填充帧。latent 混合了三帧，不能简单给 latent 一个物理通道 mask。最小控制是仅在完整块计算 embedding loss，保留有效尾帧的物理监督；更复杂的是 mask-aware encoder。
2. 历史每轮 checkpoint 由固定16条验证样本的自主 rollout full L2 选择；最终报告才用全部 RD100/GS1200条验证/测试。正式研究须另建全验证选点协议，并给它独立基线，不能混入历史结果假装同协议。
3. `parameter_count` 在 attach EMA 之前记录；RD1,059,114、GS828,714是构造时在线模型计数，不包含后加的冻结 target。推理/可训练/总存储参数应分别统计。
4. 训练 optimizer 实际由共享 runner 的 `AdamW(model.parameters(), lr=...)` 创建，没有显式传 config weight_decay；本轮默认 .01 恰好等于配置。后续扫 weight_decay 必须先接线并断言 optimizer.param_groups，不能只改配置字段。
5. 历史 cosine 100轮；梯度裁剪1.0，grad_accum=1，归一化只使用训练集，RD800/GS12000样本。当前训练未使用 PDE residual。
6. full L2 是所有样本/帧/通道/像素的总 SSE 与总 target energy 之比再开方，不是每条轨迹 L2 的平均。minibatch relative L2 训练目标的均值也不严格等于全数据 global L2。
7. GS mean/std 和通道量级差异明显，global L2可能掩盖弱通道；必须同时报告逐通道、去均值误差、动态图样/梯度/谱误差。[R8]
8. 固定坐标、卷积边界、FNO频域操作并不自动满足每个数据集物理边界。边界类型、真实dt/dx和参数范围必须从生成器/元数据核实，不能拿配置的physics_dt占位值当原始证据。

## 10. 现有实验究竟证明了什么

下列为历史测试结果；新计划正式表不得直接混用它们。

| 版本 | 预算 | RD full / final | GS full / final |
|---|---|---|---|
| v6.13 较早100轮 | lr=.001，short=.5，long=.05 | .196203 / .234908 | .075058 / .129841 |
| v6.13 稳定版（11/24） | 50轮 | .103136 / .089972 | .062614 / .111714 |
| v6.14 | 联合训练100轮，seed42 | **.058000 / .045850** | **.054273 / .100218** |
| v6.15 + 原小 head | backbone50 + head50 | .201943 / .145323 | .104928 / .167024 |
| v6.15 + D3 | backbone50 + head RD300/GS200，三head种子均值 | .115704 / .089575 | .069218 / .125452 |

v6.13较早100轮超参数不同，稳定版只有50轮；v6.14还改变重构权重、raw alignment和EMA。v6.15改变训练目标/骨干预算/冻结方式。因此上述对比证明历史配置排序，不隔离任何单一模块的因果贡献。三个 head seed 也不等于三个 backbone seed。

v6.14 RD best epoch100、GS92；RD最优落在预算末尾，不能据此断言充分收敛，也不能只给新方法延长训练而不延长基线。

原始证据目录：

- `results/rssm_pde_v6_14_jepa_rd_gs/jepa_e100_s42_20261124_095725/rd/train/20261124_095729/summary.json`
- `results/rssm_pde_v6_14_jepa_rd_gs/jepa_e100_s42_20261124_095725/gs/train/20261126_163626/summary.json`
- `results/rssm_pde_v6_13_stability_rd_gs/stability_e50_s42_20261124_095420/`
- `results/rssm_pde_v6_13_multidata/curriculum_e100_s42_20261119/`
- `results/rssm_pde_v6_15_decoder/decoder_e50_s42_20261127_091028/`
- `results/rssm_pde_v6_15_decoder_selection/selection_20261127_180610/comparison.csv`

## 11. 推荐改进次序及反证条件

| 优先级 | 改动 | 文献动机 | 要证明/排除什么 |
|---|---|---|---|
| P0 | 全验证选点、梯度日志、尾块/EMA/接口测试 | 评估协议依据[R8]；具体审计来自代码 | 先保证有效实验，不作为算法创新 |
| P1 | 无EMA项 vs 原EMA项；统一100轮 | [R4][R5] | 若无显著差异，不能以JEPA作为核心贡献 |
| P1 | global cosine，固定λ=.001/.01/.1三档筛选 | [R4][R5]；尺度推导来自本地实现 | 纠正维度依赖后是否改善，还是压制物理任务 |
| P1 | channel-wise cosine与global cosine单独对照 | [R4]仅支持表征预测动机 | 局部空间结构对齐是否更合适；不直接继承视觉不变性 |
| P1 | embedding horizon与物理课程一致 | [R3]的多步稳定动机 | 是否降低早期不稳定/成本；不宣称原论文使用同一课程 |
| P2 | 无记忆/每步清零/参数匹配控制 | [R6] | 历史信息本身是否有用 |
| P2 | 有界门控的记忆残差，或v6.10式drift forcing | [R6][R9]仅提供动机 | 注入位置和增益是否影响稳定性，必须统一训练/推理接口 |
| P2 | 频带误差诊断后再加弱谱损失 | [R7] | 是否恢复弱幅值结构而非只压低MSE |
| P2 | 训练latent小扰动噪声 | [R2][R3] | 是否提高误差恢复能力；在本latent中有效性未证实 |
| 条件项 | 方差/协方差正则 | [R11] | 仅在确有低有效秩/方差退化且影响预测时加入 |
| 条件项 | GS参数条件化 f,k | 算子学习动机[R10][R12] | 参数已知时提高条件泛化；所有baseline获得相同参数 |

不建议本轮同时堆叠扩散decoder、大Transformer、多种PDE损失和多套记忆。先建立可归因的最小改动，最多合并两个已独立有效的改动。若EMA无收益，可转为“记忆增强的多尺度潜空间预测”研究主题，不为论文预设JEPA一定成功。

候选论文叙事（假设）：任务监督约束的潜状态学习，配合显式记忆与训练—推理一致的多步对齐，改善长程预测的精度/成本。不能称“首次”“理论保证稳定”“无重构预训练”，也不能把已有FNO/RK2/attention/EMA模块本身当作创新。新意要落在被验证的组合机制、尺度修正或训练路径设计上。[R1][R3][R4][R10]

## 12. 文献—论据清单

以下均为原始论文入口，访问日期2026-11-30。条目只支持列出的范围；最终投稿前核对正式BibTeX、章节和实验适用范围。本文不是穷尽截至2026年的相关工作调查，论文定稿需再补充近期同类模型。

| ID | 原始来源 | 支持内容 / 不支持内容 |
|---|---|---|
| R1 | Wu, Maruyama, Leskovec. **Learning to Accelerate Partial Differential Equations via Latent Global Evolution**, NeurIPS 2022. https://arxiv.org/abs/2206.07681 | 潜空间PDE演化先例；不证明本模型加速 |
| R2 | Sanchez-Gonzalez et al. **Learning to Simulate Complex Physics with Graph Networks**, ICML 2020. https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html | 噪声训练与误差累积；粒子图模型效果不可直接移植 |
| R3 | Brandstetter, Worrall, Welling. **Message Passing Neural PDE Solvers**, ICLR 2022. https://arxiv.org/abs/2202.03376 | autoregressive稳定、pushforward与时间块预测；不是我们的训练复现 |
| R4 | Assran et al. **Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture**, CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html | target表征预测与视觉JEPA先例；不证明PDE数值精度 |
| R5 | Grill et al. **Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning**, NeurIPS 2020. https://arxiv.org/abs/2006.07733 | online/target与EMA设计先例；非任意架构防坍塌定理 |
| R6 | Gouasmi, Parish, Duraisamy. **A priori estimation of memory effects in reduced-order models of nonlinear systems using the Mori–Zwanzig formalism**, Proc. R. Soc. A, 2017. https://pmc.ncbi.nlm.nih.gov/articles/PMC5627381/ | 降阶动力学记忆动机；不等价于ConvGRU严格推导 |
| R7 | Lippe et al. **PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers**, NeurIPS 2023. https://arxiv.org/abs/2308.05732 | 弱幅值频率与长程预测；不等于任意谱损失必然有效 |
| R8 | Takamoto et al. **PDEBench: An Extensive Benchmark for Scientific Machine Learning**, NeurIPS Datasets and Benchmarks 2022. https://arxiv.org/abs/2210.07182 | 多PDE基准、多种误差维度；不能引用它证明GS来源 |
| R9 | Chen et al. **Neural Ordinary Differential Equations**, NeurIPS 2018. https://arxiv.org/abs/1806.07366 | 学习连续动力学与积分；不保证本RK2物理精度 |
| R10 | Li et al. **Fourier Neural Operator for Parametric Partial Differential Equations**, ICLR 2021. https://arxiv.org/abs/2010.08895 | Fourier算子与参数化PDE映射；不保证本混合架构分辨率泛化 |
| R11 | Bardes, Ponce, LeCun. **VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning**, ICLR 2022. https://arxiv.org/abs/2105.04906 | 方差/协方差防坍塌机制；不能预设v6.14已坍塌 |
| R12 | Lu et al. **Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators**, Nature Machine Intelligence 2021. https://doi.org/10.1038/s42256-021-00302-5 | 算子基线/参数化映射；实际效率精度要本地验证 |
| R13 | Vaswani et al. **Attention Is All You Need**, NeurIPS 2017. https://arxiv.org/abs/1706.03762 | attention计算原型；不证明物理记忆机制 |
| R14 | Ronneberger, Fischer, Brox. **U-Net: Convolutional Networks for Biomedical Image Segmentation**, MICCAI 2015. https://arxiv.org/abs/1505.04597 | 卷积多尺度baseline架构；PDE适配依据另参R8 |
| R15 | Shi et al. **Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting**, NeurIPS 2015. https://arxiv.org/abs/1506.04214 | 时空递归baseline；ConvLSTM并非本实现ConvGRU |
| R16 | Sun, Yang, Yoo. **A Neural PDE Solver with Temporal Stencil Modeling**, ICML 2023. https://proceedings.mlr.press/v202/sun23o.html | 时序历史与PDE学习相关方法，适合作为进一步强baseline |

对于[ R4 ]使用CVPR官方页面的会议归属，避免arXiv页面comments与正式出版元数据的差异。正文没有依赖博客或二手媒体的技术结论。
