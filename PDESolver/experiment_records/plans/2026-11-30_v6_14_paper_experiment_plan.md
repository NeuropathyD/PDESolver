# v6.14 论文实验计划：归因、改进、消融与泛化

日期：2026-11-30。状态：研究计划已建立，尚未实现本计划的新 runner，尚未启动任何新训练。本文是后续执行依据，不是已完成结果。

关联：[实现与文献分析](../records/2026-11-30_v6_14_research_analysis.md)、[研究模型 prompt](../records/2026-11-30_v6_14_research_prompt.md)。下文[R1]～[R16]对应分析文档中的原始论文。

## 1. 目的与优先级

主问题：在统一预算下，明确 EMA、记忆、多步物理监督分别贡献多少，再构建最小有效改进，而不是先堆模块再解释。以完整自主预测的物理空间 global relative L2 为主指标，final/逐通道误差为保护指标。

执行顺序固定为：协议审计 → EMA因果归因 → 最小改进筛选 → 三种子确认 → 结构消融/外部baseline → 跨PDE与OOD。某阶段失败则回到证据支持的较简单模型，不强行继续既定创新叙事。

## 2. 数据、归一化与公平协议

| 项目 | RD | GS |
|---|---|---|
| 本地数据路径 | `../data/2D/diffusion-reaction/2D_diff-react_NA_NA.h5` | `data/enma/gray_scott/{train,val,test}.h5` |
| 物理通道 / 网格 | 2 / 128×128 | 2 / 32×32 |
| 训练/验证/测试轨迹 | 800/100/100 | 12000/1200/1200 |
| seq / context / future | 101/3/98 | 20/3/17 |
| chunk / 预测块数 | 3 / 33 | 3 / 6 |
| 初始batch / grad accumulation | 8 / 1 | 32 / 1 |
| initial LR | 2e-4 | 1e-4 |
| short / long 权重 | .25 / .02 | .10 / .01 |
| normalization cache | `results/normalization_cache/rd_v6_5_chunk3_seq101_n800.json` | `results/normalization_cache/gs_v6_5_chunk3_fulltraj_seq20_n12000.json` |
| normalization统计样本 | 全部800训练轨迹 | 全部12000训练轨迹 |

固定 split seed42；model/head/data-order seed作为实验种子42/43/44，数据划分不得随模型种子改变。GS官方split中还要审查轨迹ID/参数组，保证无窗口跨split泄漏；文件分开本身不证明独立来源。

训练、验证、测试都不截断 batches，不裁减训练轨迹；test从不参与选模型、调权重、early stopping。归一化不能读取val/test。最后不足3帧的块继续报告两帧物理指标。

未来帧只进入目标或明确标注的teacher-forcing训练支路；所有正式评估仅使用初始三帧，参数条件化另立实验并给所有baseline相同信息。

新正式协议：每个epoch完整验证集自主rollout，选最小full L2的checkpoint；相等时取更早epoch。另存best mixed loss和last用于诊断，不能看test再选checkpoint。历史16样本选点记为historical，不能与新协议混合做显著性分析。

## 3. 模型固定项

基线命名 `B0-v614-original/fullval`：保持v6.14架构及实际损失，改变验证选点和记录接口，训练数值路径应不变。旧版精确复现另标 `H0-v614-historical16`。

- online model：hidden40、latent16、decoder32；FNO3层、requested modes8×8、实际GS第二维5；RK2 substeps4、latent_dt1。
- memory64×8×8、attention dim64/heads4、末投影zero-init；decoder保留原低频/门控细节结构。
- EMA .996；recon .05、one-step1、lowpass .01、detail1e-4、raw alignment0、KL0、PDE residual0。
- AdamW显式lr和wd=.01，betas=(.9,.999)、eps=1e-8；clip1，100epoch cosine至0；grad accumulation1。
- checkpointing启用；精度模式必须写入manifest。基线先用现有FP32数值路径，不在算法比较时顺带改AMP。
- baseline的embedding保持全长及原尾块处理；对它的修正必须有独立实验ID，不能悄悄改基线。

**No hyperparameter changes should be introduced inside these formal runs.** 发生错误停下记录；修复版本重开run ID。不对表现差的配置临时增加预算。

## 4. S0：无训练/小规模诊断与实现验收

所有新命令生成前先在此补齐准确命令和输出路径。当前未跑以下诊断。

| ID | 工作 | 验收条件 |
|---|---|---|
| S0a | checkpoint config、代码SHA、数据SHA/元信息、归一化清单 | 能重建每个输入和模型；GS来源/边界/真实dt列出核实状态 |
| S0b | 训练/推理共享advance函数 | 相同初始z,m预测逐步等价；未来真值扰动不改变自主预测 |
| S0c | EMA复制、stop-grad、step时机、eval mode、参数/缓冲区 | target无梯度；更新公式可数值核对；resume后EMA一致 |
| S0d | chunk尾mask与loss aggregation | 改padding不影响物理指标；记录embedding尾块是否纳入 |
| S0e | 梯度分解 | 固定训练seed42的前8个batch，记录每项对encoder/dynamics/memory/decoder的梯度norm和cosine；不更新权重 |
| S0f | 表示与误差诊断 | epoch0/已有best，完整val的P/online/EMA cosine、norm、有效秩、逐块重构/预测/频带误差 |
| S0g | optimizer配置接线 | CLI wd、lr、seed确实落到optimizer与sampler；断言不是配置装饰项 |
| S0h | 重复长路共享计算 | 共享前后输出与梯度容差≤FP32合理误差；未来输入不泄漏；未验证前不启用 |
| S0i | profile | 各数据集10个训练step含warmup，记录峰值显存/step time；正式预算以实测更新 |

有效秩以固定空间采样的跨轨迹特征协方差谱熵计算，不能构造巨大的CHW×CHW矩阵；报告采样位置、样本数和是否去均值。梯度占比不能用loss数值占比代替。[R11]

## 5. S1：第一批必须做的归因实验（10个完整训练）

每个配置在RD/GS各跑seed42、100epoch，共5×2=10。预训练从零开始，不继承历史最佳权重。

| ID | EMA项 | post recon | raw alignment | 作用 |
|---|---:|---:|---|---|
| A0 = B0 | 原始1×normalized SmoothL1 | .05 | 0 | 新协议基线 |
| A1 | 0 | .05 | 0 | 单独检验EMA项收益 |
| A2 | 0 | .20 | 0 | A1/A2隔离重构权重 |
| A3 | 0 | .05 | RD .001 / GS .0001，warmup20 | A1/A3隔离旧raw alignment |
| A4 | 0 | .20 | 同A3 | 稳定v6.13训练目标的100轮匹配控制 |

所有short/long、架构、lr、wd、数据顺序、cosine和fullval选点相同。A1～A4保留target模块的初始化/RNG顺序或显式独立初始化，防止“关一项损失同时改初始化”。是否计算已乘零的embedding前向只影响成本，必须保证无额外状态/RNG改变。

判定：只有A0相对A1有可重复收益，才支持EMA有额外贡献；若A1已达到A0，论文不能把历史v6.14改善归因于JEPA。A4和历史50轮不是纯epoch消融，因为fullval协议也改变，报告时分开。

## 6. S2：表征对齐与课程的最小改进筛选（最多14个新训练）

两数据集、seed42、100epoch。除了下列单一变化均与A0一致。筛选不读取test。

| ID | 改动 | 默认值与比较对象 |
|---|---|---|
| B1 | embedding只用完整块 | 对照A0，物理尾帧监督保持 |
| B2 | embedding horizon使用物理课程 | 对照A0，保持原对齐公式和尾处理 |
| B3a/b/c | 全局cosine `mean(1-cos(flat z, flat target))` | λ=.001/.01/.1；仅替换公式，其他同A0 |
| B4 | 每空间位置对16通道做cosine后平均 | λ取B3验证选出的值；对照对应B3，不额外同时改课程 |
| B5 | 最多合并两个独立有效改动 | 从B1/B2/B3/B4选择；事先记录组合和理由 |

最多7配置×2=14。B4与B5是顺序依赖项；若前面无改善就停止，不补凑run数。权重网格是本计划设计选择，不是文献给出的最佳值。依据来自[R4][R5]及本地尺度推导。

候选记忆门控、噪声、谱损失暂不进入这14个核心训练；只有诊断提供证据后启用：

- M-gate：`u=z+sigmoid(g)*a`，g初值logit(.1)，保持a末投影zero-init；对照原固定scale1。
- M-drift：块内固定a，drift=f(z)+a，RK2所有stage一致；对照原state injection。必须同时修改训练/推理入口，不能直接切v6.10却保留旧predict函数。
- N-noise：按每通道训练latent标准差的.01加零均值高斯噪声，仅训练自主状态；.001/.03仅在预注册追加筛选中考虑。[R2]
- F-spectrum：只有分频诊断显示结构性问题时设计；明确频带、标准化与真实边界，再冻结公式/λ后运行。[R7]
- V-variance：只有有效秩退化且关联预测恶化时启用；在未单位归一化的跨轨迹表征上定义std阈值，不能把VICReg图像默认阈值机械套到每帧归一化PDE特征。[R11]

这些是条件候选，不是默认全部执行。每启用一项先补齐实验记录与匹配控制，最多新增2项，单种子筛选额外≤4个训练。

## 7. S3：多种子确认与锁定模型

从S1/S2选最多两个候选，加A0，共3配置；补seed43、44，最多3×2数据集×2新增种子=12个训练，seed42复用。

排序只用val的global L2；同一配置对两个数据集均有效优先，但不要求强行共享各数据集LR。不能给不同候选无限次调参。种子是完整训练种子，不是仅decoder seed。

预注册实用标准（项目选择）：

- 相对A0主指标平均改善≥5%；3个种子方向一致；final与最差通道不恶化超过5%。
- 接近（主指标差<2%）优先更低延迟/参数/训练成本；不据微小差别宣称创新。
- 轨迹配对bootstrap2000次、seed2026，SSE/energy聚合；GS存在参数组相关时按独立参数/仿真组重采样。分别报告每种子CI与跨种子均值/std，不把所有像素当独立样本。
- 3个seed只是最低重复要求，不视作充分统计功效；置信区间重叠/方向不一致时标不确定，可预注册追加2个seed，不能只追加不利方法直到显著。
- 最后20轮val最优仍改善>1%，或最佳epoch≥90，标记预算受限。需要延长时A0及所有入选候选均从头用200轮cosine重训，另列“200轮预算”；不能把已衰减到0的100轮cosine简单改总epoch续接为同一实验。

锁定后一次性评估test，并记录selection timestamp/hash。看test后提出的新改动进入下一轮exploratory，不继续用原test作无偏最终证据；论文须披露既有反复使用测试集的历史，必要时生成独立新测试仿真。

## 8. S4：机制消融（锁定模型后执行）

最终完整模型必须逐一关闭其声称贡献的模块。若某模块在S1/S2已做同协议同种子控制，可复用，不重复花费。

| ID | 控制 | 需要的证据 |
|---|---|---|
| C1 | no memory，从零训练 | 相同预测长度是否变差 |
| C2 | 每块重置memory，从零训练 | 历史性而非当前状态额外变换的价值 |
| C3 | 无记忆但用参数匹配feedforward增宽 | 排除参数量解释；报告参数差与延迟差 |
| C4 | short_weight=0 | 短分支价值 |
| C5 | long_weight=0 | 物理自主长路价值；参数校验需允许0 |
| C6 | 从第1轮固定全长物理rollout | 课程价值；epoch相同另报告算力差 |
| C7 | decoder改同量级single branch | 门控低频/细节结构价值，不能同时删低频loss不说明 |

先seed42两数据集筛选，共最多14；对论文要主张的最多3个机制补43/44，再12，共最多26。每项必须说明改动是否同时影响损失，C7最好包含“单支路＋相同低频监督”以隔离结构。

可选RK2消融：Euler8子步与RK2四子步匹配drift调用数；Euler4另作相同子步数控制。每步真实调用数和wall time均报告。[R9] 不把更好结果解释为已证明数值阶数。

推理时清零/打乱memory只作为干预诊断；分布外破坏造成掉点不能替代C1/C2从零训练对照。

## 9. S5：外部基线与论文主表

最低主表：FNO [R10]、autoregressive U-Net [R14,R8]、LE-PDE [R1]、v6.14 A0、最终模型。推荐加ConvLSTM[R15]或TSM[R16]；PDE-Refiner[R7]作为较强长程对照，如果数据和实现可适配。

所有方法相同训练轨迹、split、归一化、初始三帧、有效预测长度和测试集。不能把论文原表数字粘到本地结果表。官方实现优先；记录repo commit、license、数据适配、参数、输入输出接口。LE-PDE等没有本地验证适配前不得标“复现成功”。

每方法最多3组LR候选（{.5,1,2}×预设中心）在seed42/val筛选，再锁定3seed正式训练；统一搜索次数但允许架构合理LR。主要报告100epoch预算，补充相近GPU-hours或收敛预算，不强求不同架构所有超参数相同。默认预测3帧/step；若方法原生1帧/step，标明调用次数，并提供相同context/horizon的公平接口。

3个外部baseline×2数据集×3seed=18个正式训练，调参筛选至多另18个（不能重复计入最终run）；从中复用符合冻结协议的seed42。具体总数在官方适配完成后锁定。

## 10. S6：泛化、低数据、长程与物理可信度

| 测试 | 协议 | 不允许的解释 |
|---|---|---|
| 跨PDE | NS1e-3与SWE，从零训练A0/最终/FNO；实际split与dt待数据审计冻结 | 只在RD/GS提升就称通用PDE |
| 参数OOD | GS按f,k划分不相交参数区域；train/val/test均按组，重新训练所有模型 | 用随机轨迹split冒充参数外推 |
| 长时外推 | 获得同一生成器更长真值后评估2×/4×horizon | 无真值时仅输出不爆炸就称准确 |
| 低数据 | 固定嵌套训练子集10%/25%/100%，归一化仅用对应训练子集 | 把全数据归一化泄漏给小样本模型 |
| 分辨率泛化 | 同物理域/参数生成更高分辨率真值，统一观测/插值协议 | 单纯上采样图像称零样本超分辨率求解 |
| 噪声鲁棒性 | 仅初始3帧施加固定相对训练std的0/.01/.05噪声，共享噪声seed | 把噪声训练方法与未声明额外数据混用 |
| PDE残差 | 核实方程、真实dt/dx、边界和离散式后计算 | RD/GS有反应/源项仍强制总质量守恒 |

以上不全部自动运行。先完成核心两数据集的可归因收益；若无收益，停止扩展。文献依据[R1][R7][R8][R10]支持评价维度，具体划分/阈值属于本计划选择。

## 11. 指标、曲线与物理图

主指标：`sqrt(sum((pred_true_units-target_true_units)^2)/sum(target_true_units^2))`，覆盖所有有效未来帧。报告零能量分母保护策略。

辅助：final L2、逐帧L2、逐通道L2、平均逐轨迹L2、MSE/MAE、去均值nRMSE；低/中/高频相对误差、梯度L2、边界与内部误差；统一用训练统计定义的活跃区域误差。不能只挑有利指标。

RD报告steps1/3/10/20/40/60/98；GS1/3/6/10/15/17。相同模型选点，不按horizon各选一个checkpoint。明确这里step是物理帧而非chunk。

画图：train/val各loss与加权loss、分模块gradnorm/夹角、完整val/test逐帧误差、z/m norm与有效秩、记忆修正/状态幅度比、频谱误差、固定test样本0/1/2及基线误差中位/90分位样本（索引按A0确定后锁定）、真值/预测/误差共享色标。图样不好看的样本不得删除。

效率：同硬件同precision、CUDA同步、预热10次测50次；batch1和实际batch分别报告，包含初始encoder、全部rollout、每帧decoder的端到端时间，另报latent-only；训练含EMA/短分支/验证的总GPU时与峰值显存，不能用latent-only对比别人完整预测。分别记录trainable、inference、frozen-target参数和checkpoint大小。

## 12. 预算与停止规则

- 核心S1最多10、S2最多14、S3最多12，总计最多36个100轮训练；条件改进另≤4。顺序门槛允许提前停止，并非要求一次跑完。
- S4最多26个、S5约18个正式训练另加受限调参；S6预算另立，不在本阶段默认授权启动。
- 历史v6.14一次RD约54.65小时、GS约19.33小时（summary runtime），与当前硬件/并发/全验证选点不一定等价；不能承诺数天完成全部矩阵。
- 首先只生成S0和S1脚本。S0实测后将run数×实测时间写入manifest，用户自行执行。当前没有启动训练。
- NaN/Inf、坏split、缺数据、checkpoint不匹配：非零退出并保存失败原因，不自动换LR或跳过失败seed。失败run和重跑关系全部保留。

## 13. 脚本交付合同与输出规范

将来实现：`scripts/run_v614_paper_suite.py`、`scripts/run_v614_paper_suite.sh`（**目前不存在，不能执行**）。支持 phase audit/attribution/search/confirm/ablation/baseline/report、dataset、experiment-id、split-seed、train-seed、resume、dry-run。

每个run应保存：`resolved_config.json`、`source_manifest.json`、`split_ids.json`、`command.txt`、`train.log`、`history.csv`、`best_full_l2.pt`、`last.pt`、`val_metrics.json`、锁定后`test_metrics.json`、`status.json`。顶层`manifest.csv`、`comparison.csv`、`selection.json`、figures。

目录：`results/v614_paper/<protocol_version>/<dataset>/<experiment_id>/seed<seed>/`；不同代码/协议版本禁止覆盖。resume校验source/data/config hashes，恢复model/EMA/optimizer/scheduler/RNG/sampler。改变目标epoch或schedule算新实验。

S0必须有单元/集成测试：未来泄漏、EMA一次更新、尾帧、损失开关、梯度等价、split独立、完整val选点、连续训练与中断续训等价。

已有历史入口可执行的配置预检（只预检，不属于新正式实验）：

```bash
DRY_RUN=1 bash scripts/run_rssm_pde_v6_14_jepa_rd_gs.sh
```

已有历史训练命令，仅供复现旧协议；**不能拿它替代本计划的fullval、多seed、分离split seed实现**：

```bash
OUTPUT_ROOT=results/rssm_pde_v6_14_jepa_rd_gs/historical_reproduction_20261130 \
NUM_EPOCHS=100 bash scripts/run_rssm_pde_v6_14_jepa_rd_gs.sh
```

未来新入口实现后，必须在本节追加真实可执行的S0/S1启动、resume、report命令并做dry-run，再开始跑。这里不制造尚不存在的可执行命令。

## 14. 正式结果占位

| ID | RD val/test full | RD final | GS val/test full | GS final | seeds | 状态 |
|---|---|---|---|---|---|---|
| A0 | TBD | TBD | TBD | TBD | 42→43/44 | planned |
| A1 | TBD | TBD | TBD | TBD | 42→条件确认 | planned |
| A2 | TBD | TBD | TBD | TBD | 42 | planned |
| A3 | TBD | TBD | TBD | TBD | 42 | planned |
| A4 | TBD | TBD | TBD | TBD | 42 | planned |
| S2入选项 | TBD | TBD | TBD | TBD | 42/43/44 | conditional |

历史结果只放分析文档；本表不预填为新协议结果。

## 15. 执行日志与检查清单

- 2026-11-30：代码与历史summary审计、文献核查、创建计划；未训练。
- [x] 定义研究问题、归因矩阵、主要混杂因素。
- [x] 区分历史协议与新正式协议，列出可执行历史命令。
- [ ] 接收研究模型建议，逐项映射实验ID；无文献/无法证伪的建议不直接纳入。
- [ ] 实现S0/S1入口并补充精确启动/恢复/汇总命令。
- [ ] 验证数据来源、方程/边界、GS参数分布、split和归一化。
- [ ] 验证共享训练/推理接口、loss开关、EMA、尾块和恢复。
- [ ] profile并冻结正式预算；保存代码与环境快照。
- [ ] 顺序执行S1→S2→S3；锁定选择后test。
- [ ] 必要机制消融、外部baseline、跨PDE验证。
- [ ] 回填统计区间/成本/失败run，公开协议限制与负结果。
