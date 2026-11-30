# 可直接交给研究模型的 prompt：v6.14 PDE 潜空间预测研究

配套源码现已整理到本仓库：请从[源码与历史证据索引](v6_14_prompt_support/README.md)进入，包含本文涉及的实现、必要导入依赖、启动脚本和 RD/GS 配置结果节选。

使用方法：复制下方“PROMPT开始”至“PROMPT结束”的全部内容。它可以独立使用；若支持附件，同时提供[完整实现分析](2026-11-30_v6_14_research_analysis.md)和[实验计划](../plans/2026-11-30_v6_14_paper_experiment_plan.md)。将模型回答交回本项目的代码助手，由其核查并实现脚本。这里要求研究设计，不要求对方声称已运行我们的代码。

---

PROMPT开始

你是一位同时熟悉神经PDE求解器、降阶动力学、表征学习和严格实验设计的研究者。请审查并改进以下真实项目，目标是形成有文献支撑、可被消融验证、适合后续论文写作的方法，而不是堆叠流行模块。最终答案要能交给代码助手，直接据此实现模型修改和实验脚本。

请用中文回答。技术细节必须清楚；可质疑我们的假设，也可以建议保留原模型。不要迎合“JEPA一定更好”，不要编造效果、运行时间、引用、DOI或首次性。当前数据来自本地历史实验，没有已经完成的因果消融。

## 一、任务与研究目标

给定规则二维网格物理场的初始3帧，预测之后连续物理场。训练有完整轨迹；推理只有初始块，不能读取未来真值。希望以较小网格潜变量演化，提高长程准确性和效率，并探究显式历史记忆和EMA表征对齐是否有效。

主研究对象是v6.14：带物理场监督的确定性潜动力学模型。它不是纯decoder-free JEPA，不是随机RSSM，不是PINN。我们决定以该版本继续研究，默认保留现有decoder和物理监督。允许在有证据时修改它们，但需要单独控制实验。

数据：

- RD：PDEBench diffusion-reaction，本地 `../data/2D/diffusion-reaction/2D_diff-react_NA_NA.h5`；2通道，128×128；总101帧，初始3帧，预测98帧；800/100/100轨迹train/val/test。
- GS：本地ENMA/Zebra风格Gray–Scott文件 `data/enma/gray_scott/{train,val,test}.h5`；2通道，32×32；总20帧，初始3帧，预测17帧；12000/1200/1200。元信息有f,k，当前未作为模型条件输入；来源论文、真实时间单位、边界和参数分布尚需核实，不要自行补造。
- train-only通道均值/标准差归一化。最终指标反归一化后计算。
- 两者都属于反应扩散类；不得只凭这两个任务宣称通用PDE方法。后续可增加NS/SWE。

## 二、当前真实架构

三帧不重叠分块：X_k∈R^{6×H×W}。尾块不足3帧时重复最后一帧；物理损失/评估有有效帧mask。RD/GS最后一块均只有2个真实帧。

1. Encoder：拼接xy坐标；CNN下采样，局部卷积分支与patch attention分支融合；hidden40；1×1投影得到z，16通道，空间H/4×W/4。RD z=16×32×32，GS z=16×8×8。
2. Memory：显式ConvGRU，m=64×8×8；pool(z)后更新。状态以函数参数传递，没有隐式缓存。只在完整chunk后更新，不在RK2子步更新。
3. Cross-attention：Q来自z，K/V来自m；attention dim64、4头；映射回16通道，a=A(z,m)。最后输出投影zero-init，融合固定u=z+a。
4. Dynamics：FNO drift，width40、3层；requested modes8×8，GS第二维实际裁为5。把u作为初值做RK2，latent_dt=1、4子步，每块8次drift调用。该latent_dt不是已校准的物理时间。
5. Decoder：只读z，不直接读m；width32、两次转置卷积上采样、残差卷积和xy坐标。输出 `LP(low_head)+sigmoid(gate_head)*detail_head`；detail输出zero-init，gate初始bias对应.2。detail未高通，不能称严格正交高低频分解。输出6通道，拆为3帧。
6. EMA target：只复制encoder和encoder_to_z，无梯度；每次optimizer step后 `target=.996*target+.004*online`。不复制memory/dynamics/decoder。没有独立projector，没有VICReg方差/协方差损失，没有I-JEPA空间mask。

推理：

```text
z=E(X0); m=GRU(pool(z),zeros)
repeat:
    u=z+A(z,m)
    z=RK2_FNO(u)
    prediction=D(z)
    m=GRU(pool(z),m)
```

之后不再编码真值，也不把decoder输出再编码；下一步直接用预测z。当前实际基于RSSMPDEV69Model，记忆是RK2前状态残差，不是v6.10式向量场forcing。

## 三、训练路径和loss

并行使用四类路径：

- 主路：逐块编码真实X_k，用真实posterior更新memory；监督当前块重构与下一块预测。
- 短分支：每3块启动一次，从主路状态出发预测最多6块；之后只用预测z和分支memory；监督horizon2～6（horizon1已在主路监督），不把分支memory写回主路。对所有有效起点×horizon平均。
- 物理自主长路：只编码初始块，随后预测；反归一化后算minibatch全局relative L2。RD从epochs1/11/21/31预测6/12/24/33块；GS为1/2/4/6块。完整可微，无detach。
- embedding自主长路：只编码初始块，预测z与EMA编码真实未来块对齐；target detached。**这条路径从第1轮就是完整33/6块，不遵循物理长度课程。** 当前未排除padding target的embedding对齐。

总损失：

```text
L = .05*L_post_reconstruction
  + 1*L_one_step_field_MSE
  + .01*L_lowpass_field_MSE
  + .0001*L_detail_magnitude
  + lambda_short*L_short_field_MSE
  + lambda_long*L_long_physical_relative_L2
  + 1*L_embedding
RD lambda_short=.25, lambda_long=.02
GS lambda_short=.10, lambda_long=.01
```

raw latent alignment、KL、PDE residual、gate稀疏项有效权重均为0。配置中某些active alignment字段有继承残留，但epoch配置覆盖为0。不要据残留字段误读。

L_embedding：每样本flatten整个C×h×w，做单位L2归一化，再SmoothL1(beta=1,reduction=mean)。二次区间且非零向量时，它等于 `(1-cosine)/D`，D=16384(RD)或1024(GS)，存在分辨率依赖的数值缩放。不能仅因为系数=1便称主目标。

## 四、历史结果与已发现问题

测试global relative L2 / final relative L2：

| 方案 | RD | GS |
|---|---|---|
| v6.13早期100轮、较大学习率等不同超参数 | .196203 / .234908 | .075058 / .129841 |
| v6.13稳定版50轮 | .103136 / .089972 | .062614 / .111714 |
| v6.14联合100轮、seed42 | .058000 / .045850 | .054273 / .100218 |
| v6.15纯embedding骨干50轮＋小decoder50轮 | .201943 / .145323 | .104928 / .167024 |
| v6.15同骨干＋更强D3 decoder，RD300/GS200轮 | .115704 / .089575 | .069218 / .125452 |

最后一行为三个head seed均值，不是三个独立backbone训练。v6.14 RD best100、GS best92。预算、监督、decoder、选点不都一致，不能归因“EMA提高了多少”，也不能据v6.15劣势否定所有decoder-free方法。

v6.14历史日志：

- RD epoch100 total=.03378714，embedding=.000021280（约.063%）；post_recon=.633333（权重后约占total93.7%），one-step=.0006373。
- GS epoch100 total=.01002999，embedding=.000119028（约1.19%）。
- 小loss不等于小梯度贡献，需要分项梯度诊断。RD高重构loss是否主要来自初始高频块尚未测，不要当作事实。
- 历史仅用固定16条val轨迹选checkpoint，最终才对全val/test计算指标；新论文协议应完整val选点，并重跑匹配基线。
- RD batch8、lr2e-4；GS batch32、lr1e-4；100epoch cosine，clip1；AdamW默认wd=.01与配置相符，但代码未显式传配置wd，后续扫参需修接口。
- EMA半衰期约173 optimizer step；RD每epoch100步，GS375步，因此按epoch计算的EMA时间尺度不同。
- target初始eval会被父model.train覆盖；目前相关层GroupNorm/LayerNorm且attention dropout0，未证实数值影响。未来引入BN/dropout要明确target mode/buffer策略。
- 参数计数在attach target前完成，RD1,059,114、GS828,714；正式应分别报在线/冻结teacher/推理参数。
- 旧训练入口跨v6.14→13→12→11→9多层复用和monkey patch，修改必须统一训练和推理advance接口。

## 五、我们已有的分阶段计划

固定split seed42；完整训练seed42/43/44；原架构、batch、LR、100epoch预算和物理监督先固定；全val选点，test锁定后才评估。

S0审计：未来信息隔离、EMA一次更新、尾mask、optimizer接线、分项梯度、表征有效秩、逐块重构、训练/推理等价、resume、GPU profile。

S1归因矩阵，RD/GS各seed42，5配置共10训练：

- A0：原v6.14目标，post .05、embedding1、raw alignment0。
- A1：只关闭embedding，其他同A0。
- A2：A1的post改.20。
- A3：A1恢复raw alignment，RD .001/GS .0001、warmup20。
- A4：A3的post改.20，相当于100轮匹配的稳定v6.13目标控制。

S2最多7配置×2数据集：只完整块embedding、embedding跟随课程、global cosine λ=.001/.01/.1、channel-wise cosine对照、最多两个有效改动组合。每项单独控制，不顺带改架构。

S3：A0加最多两个候选补seed43/44；主指标平均提升≥5%、方向一致、final及最差通道不恶化>5%作为项目实用门槛。轨迹配对bootstrap2000次，不能把像素当独立样本。未收敛时所有入选方法统一另开200轮预算，不只延长新方法。

S4：no memory、reset memory、参数匹配无记忆、去short、去physical-long、固定全长无课程、同量级single-branch decoder等必要消融。

S5：FNO、autoregressive U-Net、LE-PDE为最低外部基线；按能力增加ConvLSTM、TSM或PDE-Refiner。统一信息/数据/预测长度，架构允许合理LR调参但搜索预算一致，报告官方代码适配和计算成本。

S6：新增NS/SWE；GS参数组OOD、真实长序列2×/4×、低数据、分辨率/噪声泛化；仅在有真值、已核实生成协议时开展。不能给反应扩散方程盲加总质量守恒。

该计划可被你修订，但必须指出改了什么、为什么，以及额外计算成本。不要设计一个无法承担的大规模全因子网格。先交付最小能证伪核心假说的一批实验。

## 六、可核查的文献起点

以下均为真实原始论文入口，但你仍应核对与具体论据的对应关系，补充检索当前相关工作。不要只凭标题推断内容。能查全文则指出章节/公式/实验；无法查证就标“待核查”，不得捏造页码。

1. Wu et al., LE-PDE, NeurIPS2022: https://arxiv.org/abs/2206.07681
2. Sanchez-Gonzalez et al., Learning to Simulate Complex Physics with Graph Networks, ICML2020: https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html
3. Brandstetter et al., Message Passing Neural PDE Solvers, ICLR2022: https://arxiv.org/abs/2202.03376
4. Assran et al., I-JEPA, CVPR2023: https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html
5. Grill et al., BYOL, NeurIPS2020: https://arxiv.org/abs/2006.07733
6. Gouasmi et al., memory effects / Mori–Zwanzig, Proc.R.Soc.A2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5627381/
7. Lippe et al., PDE-Refiner, NeurIPS2023: https://arxiv.org/abs/2308.05732
8. Takamoto et al., PDEBench, NeurIPS2022: https://arxiv.org/abs/2210.07182
9. Chen et al., Neural ODE, NeurIPS2018: https://arxiv.org/abs/1806.07366
10. Li et al., FNO, ICLR2021: https://arxiv.org/abs/2010.08895
11. Bardes et al., VICReg, ICLR2022: https://arxiv.org/abs/2105.04906
12. Lu et al., DeepONet, Nature Machine Intelligence2021: https://doi.org/10.1038/s42256-021-00302-5
13. Vaswani et al., Attention Is All You Need, NeurIPS2017: https://arxiv.org/abs/1706.03762
14. Ronneberger et al., U-Net, MICCAI2015: https://arxiv.org/abs/1505.04597
15. Shi et al., ConvLSTM, NeurIPS2015: https://arxiv.org/abs/1506.04214
16. Sun et al., Temporal Stencil Modeling, ICML2023: https://proceedings.mlr.press/v202/sun23o.html

文献只支持其实际研究的内容：I-JEPA/BYOL不证明PDE精度；Mori–Zwanzig不证明我们的attention就是严格闭合；RK2不自动赋予学得模型二阶物理精度或稳定性；PDE-Refiner不证明任何高频loss都有效。已有工作已覆盖潜空间演化/EMA/记忆/多步训练，不能把模块拼接直接包装为首次。

## 七、请按下面顺序输出

1. **忠实复述与纠错**：实际解决什么问题、完整训练/推理计算图、必要公式和维度；区分现实现有模块、建议新增模块、未知项。若认为提供的信息自相矛盾，逐项指出。
2. **诊断排序**：列最关键的5个问题，分别给出实现证据、文献动机、可替代解释、最小证伪实验。明确loss数值与梯度贡献、混杂与因果的区别。
3. **相关工作与新意审查**：至少覆盖潜空间PDE、长程稳定/多步训练、memory closure、EMA表征学习、频谱误差；列最接近的3～5个方法及真正差异。补充可核实近期研究；不要声称已做穷尽检索。
4. **最多3条候选改进路线**：每条给方程、模块输入输出维度、梯度流、target更新、推理是否新增成本、最接近文献、预期好处和失败条件。推荐其中一条作为最小主线，解释为何另外两条暂缓。必要时可推荐先不改架构。
5. **损失与课程规格**：写出精确reduction、归一化轴、mask、权重/初值/调度、训练与验证horizon、stop-grad位置、每步memory更新时机，避免“适当增加”“多尺度处理”等无法编码的描述。
6. **实验计划修订**：保留实验ID或明确新ID；给baseline、单因素、组合、参数/计算匹配、3seed、完整val选点、test隔离、失败退出规则；把必做/条件做/后续扩展分开，给run数量与成本估算方式。
7. **论文论证链**：每条claim对应文献、实验和反证；列哪些结论当前能说、哪些只能假设。建议论文问题表述与章节结构；禁止预写虚构结果或“显著优于SOTA”。
8. **给代码助手的实现交接**：列需要改的函数/新模块/CLI/config字段、兼容旧checkpoint策略、测试、日志、CSV字段、训练/恢复/汇总入口。不要假装不存在的脚本已可执行。
9. **可机器读取的JSON规格**：在最后给合法JSON。至少包含 `proposal_id`, `base_version`, `hypotheses`, `changes`, `experiments`, `selection_rule`, `required_tests`, `references`, `unresolved_questions`。每项change含 `target_file_or_symbol`, `operation`, `equation_or_pseudocode`, `config_defaults`, `ablation_id`, `evidence_ids`；每项experiment含 `id`, `phase`, `datasets`, `split_seed`, `train_seeds`, `epochs`, `override`, `control_id`, `primary_metric`, `test_access`, `status`。未知值用null并解释，不伪造本地路径/代码状态。

已有实现入口供交接：

```text
scripts/train_rssm_pde_v6_14_jepa.py:
  _normalize_embedding, _attach_target_encoder, build_config,
  embedding_rollout_loss, trajectory_losses
scripts/train_rssm_pde_v6_13.py:
  rollout_blocks, long_predictions, physical_relative_l2, run_epoch
scripts/train_rssm_pde_v6_12.py:
  short_branch, trajectory_losses, run_epoch
scripts/train_rssm_pde_v6_11.py:
  predict_from_posterior
scripts/train_rssm_pde_v6_9.py:
  build_model
models/rssm_pde_v6_8.py / rssm_pde_v6_9.py:
  fuse_memory, update_memory, initial_rollout_state, advance_rollout_state
models/rssm_pde_v6_4.py:
  FNOLatentDrift, integrate_prior, decode_parts
models/rssm_pde_v6_1.py:
  LowFreqDetailGatedDecoder
scripts/train_rssm_pde_v6_5_comparison.py:
  run_epoch
scripts/train_rssm_pde_v6_4.py:
  shared optimizer/checkpoint runner
temporal_state.py:
  pack_nonoverlapping_chunks, unpack_nonoverlapping_chunks
```

最终答案必须明确：你提出的是研究建议，未运行本地实验；引用支持设计动机，不替代我们自己的实验证据。若核心机制现阶段无法被证明，请优先给出最小验证方案，而不是制造一个复杂新模型。

PROMPT结束
