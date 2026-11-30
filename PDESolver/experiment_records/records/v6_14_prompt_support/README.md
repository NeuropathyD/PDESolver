# v6.14 Prompt 源码与证据索引

本目录配合 [研究 Prompt](../2026-11-30_v6_14_research_prompt.md)、[完整分析](../2026-11-30_v6_14_research_analysis.md) 和 [实验计划](../../plans/2026-11-30_v6_14_paper_experiment_plan.md) 使用。

## 推荐给研究模型的阅读顺序

1. 先读 Prompt 和完整分析，了解真实任务、历史结果、研究假设与证据边界。
2. [v6.14 训练入口](../../../scripts/train_rssm_pde_v6_14_jepa.py)：EMA、embedding损失、总目标扩展。
3. [v6.13](../../../scripts/train_rssm_pde_v6_13.py)、[v6.12](../../../scripts/train_rssm_pde_v6_12.py)、[v6.11](../../../scripts/train_rssm_pde_v6_11.py)：长路、短路、真实编码主路、训练预测接口。
4. [模型构造](../../../scripts/train_rssm_pde_v6_9.py)、[v6.9模型](../../../models/rssm_pde_v6_9.py)、[v6.8记忆](../../../models/rssm_pde_v6_8.py)、[v6.4动力学](../../../models/rssm_pde_v6_4.py)。
5. [编码器](../../../models/rssm_pde_v6.py)、[decoder](../../../models/rssm_pde_v6_1.py)、[公共卷积与ConvGRU](../../../models/world.py)、[FNO](../../../models/fno.py)、[时间分块](../../../temporal_state.py)。
6. [公共epoch循环](../../../scripts/train_rssm_pde_v6_5_comparison.py)、[optimizer/checkpoint runner](../../../scripts/train_rssm_pde_v6_4.py)。其他旧版文件是这些入口实际导入的依赖，不代表新增实验版本。
7. [历史启动脚本](../../../scripts/run_rssm_pde_v6_14_jepa_rd_gs.sh) 与 [下层启动脚本](../../../scripts/run_rssm_pde_v6_13_curriculum_multidata100.sh)。它们仍使用历史16样本选点，不是新论文实验runner。
8. [RD配置与结果节选](rd_historical_evidence.json)、[GS配置与结果节选](gs_historical_evidence.json)：来自原始summary，保留完整config、dataset_summary、最终指标和选定epoch日志；没有伪造新实验结果。

## 上传范围与完整性

`source_manifest.json` 逐项列出源码路径、SHA256和字节数。源码按当前工作区原样复制，未在上传时改算法。包含Prompt中提及的v6.10对照实现，但v6.14不使用它。

源码保留原来的 `models/`、`scripts/` 等路径，使研究模型能沿导入关系阅读。没有复制当前工作区庞大的 `models/__init__.py`，保留远程原有初始化文件，避免连带导入无关模型；并非完整工作区镜像。

本包用于源码审查，不包含HDF5/MAT数据、checkpoint/PT权重、完整训练日志或缓存。Prompt中的数据路径是外部训练输入，未上传。JSON中的历史结果路径是来源记录，不保证远程存在这些原始大文件。

启动脚本保留原服务器的Python路径和相对数据路径；在其他机器运行前需要配置依赖和数据。完整论文实验入口尚未实现，不能将这些历史脚本视为新计划已经可执行。

其他历史版本的比较数字在分析文档中说明；本目录仅附v6.14本身的精简原始证据。接下来研究模型应返回可验证的假设与实现规格，而不是声称已经复现或训练完成。
