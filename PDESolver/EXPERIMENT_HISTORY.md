# PDESolver 实验记录

这个文件用于按时间顺序记录对比实验，方便后续复现实验配置、查看指标和追踪图像输出。

建议使用下面的命令启动一次完整对比实验：

```bash
conda run -n fhh-env python compare_fno_experiment.py
```

如果只是先做一次快速冒烟检查，可以限制 batch 数量：

```bash
conda run -n fhh-env python compare_fno_experiment.py --num-epochs 1 --max-train-batches 2 --max-eval-batches 2
```

后续每次运行脚本时，新的实验结果都会自动追加到这个文件。
## 运行时间：2026-04-19 20:29:24

- 运行目录：`results/comparison_runs/20260419_202924`
- 数据子集：`bc`
- 数据划分：train `39656` / val `4957` / test `4957`
- 设备：`cpu`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | Test MSE | Test MAE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 34,501,378 | 1 | 11.973702 | 12.615650 | 3.108442 | 0.02 |
| fno | 31,759,202 | 1 | 6.027250 | 12.699986 | 3.142849 | 0.03 |

### 主要参数

- batch_size=`16`, num_epochs=`1`, learning_rate=`0.001`
- world model: hidden_dim=`256`, latent_dim=`128`
- fno baseline: modes=`16`, layers=`4`
- seed=`42`

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260419_202924/world/summary.json), [training_curve.png](results/comparison_runs/20260419_202924/world/training_curve.png), [prediction.png](results/comparison_runs/20260419_202924/world/prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260419_202924/fno/summary.json), [training_curve.png](results/comparison_runs/20260419_202924/fno/training_curve.png), [prediction.png](results/comparison_runs/20260419_202924/fno/prediction.png)

## 运行时间：2026-04-19 20:41:27

- 运行目录：`results/comparison_runs/20260419_204127`
- 数据子集：`bc`
- 数据划分：train `39656` / val `4957` / test `4957`
- 设备：`cpu`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 3步 Avg MSE | 3步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 34,501,378 | 1 | 11.973702 | 12.615650 | 3.108442 | 9.661553 | 9.662701 | 0.03 |
| fno | 34,711,970 | 1 | 5.391212 | 11.751492 | 3.003721 | 8.916100 | 8.932300 | 0.05 |

### 主要参数

- batch_size=`16`, num_epochs=`1`, learning_rate=`0.001`
- world model: hidden_dim=`256`, latent_dim=`128`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`3`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 9.660296, step2: 9.661663, step3: 9.662701
- `fno` MSE: step1: 8.914404, step2: 8.901596, step3: 8.932300

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260419_204127/world/summary.json), [training_curve.png](results/comparison_runs/20260419_204127/world/training_curve.png), [prediction.png](results/comparison_runs/20260419_204127/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_204127/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260419_204127/fno/summary.json), [training_curve.png](results/comparison_runs/20260419_204127/fno/training_curve.png), [prediction.png](results/comparison_runs/20260419_204127/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_204127/fno/rollout_prediction.png)

## 运行时间：2026-04-19 20:52:55

- 运行目录：`results/comparison_runs/20260419_205255`
- 数据子集：`bc`
- 数据划分：train `39656` / val `4957` / test `4957`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 34,501,378 | 50 | 0.000411 | 0.000031 | 0.002679 | 96.466799 | 389.777504 | 65.88 |
| fno | 34,711,970 | 50 | 0.000004 | 0.000004 | 0.001158 | 0.000013 | 0.000025 | 79.86 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`256`, latent_dim=`128`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000029, step2: 2.185569, step3: 14.936177, step4: 75.434714, step5: 389.777504
- `fno` MSE: step1: 0.000004, step2: 0.000008, step3: 0.000012, step4: 0.000016, step5: 0.000025

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260419_205255/world/summary.json), [training_curve.png](results/comparison_runs/20260419_205255/world/training_curve.png), [prediction.png](results/comparison_runs/20260419_205255/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_205255/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260419_205255/fno/summary.json), [training_curve.png](results/comparison_runs/20260419_205255/fno/training_curve.png), [prediction.png](results/comparison_runs/20260419_205255/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_205255/fno/rollout_prediction.png)

## 运行时间：2026-04-20 15:06:23

- 运行目录：`results/comparison_runs/20260420_150623`
- 数据子集：`bc`
- 数据划分：train `39580` / val `4995` / test `4995`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 3步 Avg MSE | 3步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 5,397,476 | 1 | 0.896444 | 0.833301 | 0.643369 | 3.737830 | 7.135022 | 0.04 |

### 主要参数

- batch_size=`16`, num_epochs=`1`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`3`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.833301, step2: 3.245168, step3: 7.135022

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_150623/world/summary.json), [training_curve.png](results/comparison_runs/20260420_150623/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_150623/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_150623/world/rollout_prediction.png)

## 运行时间：2026-04-20 15:07:04

- 运行目录：`results/comparison_runs/20260420_150704`
- 数据子集：`bc`
- 数据划分：train `39580` / val `4995` / test `4995`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 5,397,476 | 49 | 0.000001 | 0.000000 | 0.000254 | 0.002901 | 0.009502 | 100.74 |
| fno | 16,798,466 | 50 | 0.000004 | 0.000034 | 0.003091 | 0.000351 | 0.001087 | 111.04 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000000, step2: 0.000136, step3: 0.001065, step4: 0.003804, step5: 0.009502
- `fno` MSE: step1: 0.000034, step2: 0.000042, step3: 0.000159, step4: 0.000435, step5: 0.001087

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_150704/world/summary.json), [training_curve.png](results/comparison_runs/20260420_150704/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_150704/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_150704/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260420_150704/fno/summary.json), [training_curve.png](results/comparison_runs/20260420_150704/fno/training_curve.png), [prediction.png](results/comparison_runs/20260420_150704/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_150704/fno/rollout_prediction.png)

## 运行时间：2026-04-20 15:22:12

- 运行目录：`results/comparison_runs/20260420_152212`
- 数据子集：`bc`
- 数据划分：train `39580` / val `4995` / test `4995`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 5,397,476 | 50 | 0.000001 | 0.000000 | 0.000267 | 0.002850 | 0.009331 | 113.68 |
| fno | 16,798,466 | 50 | 0.000004 | 0.000036 | 0.003148 | 0.000344 | 0.001072 | 104.38 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000000, step2: 0.000137, step3: 0.001052, step4: 0.003732, step5: 0.009331
- `fno` MSE: step1: 0.000037, step2: 0.000039, step3: 0.000148, step4: 0.000426, step5: 0.001072

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_152212/world/summary.json), [training_curve.png](results/comparison_runs/20260420_152212/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_152212/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_152212/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260420_152212/fno/summary.json), [training_curve.png](results/comparison_runs/20260420_152212/fno/training_curve.png), [prediction.png](results/comparison_runs/20260420_152212/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_152212/fno/rollout_prediction.png)

## 运行时间：2026-04-20 16:43:03

- 运行目录：`results/comparison_runs/20260420_164303`
- 数据子集：`bc`
- 数据划分：train `39580` / val `4995` / test `4995`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 5,397,476 | 49 | 0.000001 | 0.000000 | 0.000279 | 0.002730 | 0.008946 | 131.07 |
| fno | 16,798,466 | 50 | 0.000004 | 0.000029 | 0.002911 | 0.000338 | 0.001062 | 48.87 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000001, step2: 0.000128, step3: 0.000999, step4: 0.003576, step5: 0.008946
- `fno` MSE: step1: 0.000029, step2: 0.000038, step3: 0.000146, step4: 0.000412, step5: 0.001062

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_164303/world/summary.json), [training_curve.png](results/comparison_runs/20260420_164303/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_164303/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_164303/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260420_164303/fno/summary.json), [training_curve.png](results/comparison_runs/20260420_164303/fno/training_curve.png), [prediction.png](results/comparison_runs/20260420_164303/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_164303/fno/rollout_prediction.png)

## 运行时间：2026-04-20 20:13:27

- 运行目录：`results/comparison_runs/20260420_201327`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cpu`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 6,710,372 | 1 | 12.055160 | 0.534696 | 0.448395 | 5.315947 | 12.114565 | 0.74 |

### 主要参数

- batch_size=`2`, num_epochs=`1`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.534696, step2: 1.913031, step3: 4.248987, step4: 7.768456, step5: 12.114565

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_201327/world/summary.json), [training_curve.png](results/comparison_runs/20260420_201327/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_201327/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_201327/world/rollout_prediction.png)

## 运行时间：2026-04-20 20:19:30

- 运行目录：`results/comparison_runs/20260420_201930`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`
- 实验目的：验证新版 spatial world model 在“连续时间 5 步自回归 + 只监督 t+5”设定下的正式表现

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 6,710,372 | 50 | 0.000002 | 0.010413 | 0.031308 | 0.008359 | 0.000003 | 432.67 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- 训练序列长度=`6`，即从 `t` 连续预测到 `t+5`
- 训练方式=`autoregressive rollout`
- loss=`MSE(pred_{t+5}, gt_{t+5})`
- 结构改动：`z_t` 由 `x_t + 坐标 + h_{t-1}` 联合编码；预测头由 `h_t` 与 `z_t` 融合后解码
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`
- 后续训练建议：默认可优先尝试 `batch_size=32`，若显存充足再上调到 `64` 以缩短训练时间

### 多步 Rollout 结果

- `world` MSE: step1: 0.010413, step2: 0.017619, step3: 0.010718, step4: 0.003041, step5: 0.000003

### 主要改进模块

- 数据划分改成 `case-level split`，避免同一物理 case 的相邻片段同时落入训练集和测试集
- 编码器从“全局强压缩”改成“空间 latent 编码”，保留局部流场结构
- 在编码阶段重新引入空间坐标，使模型显式知道位置关系
- `z_t` 不再只由当前输入得到，而是由 `x_t` 与 `h_{t-1}` 联合编码
- 时序状态更新由普通隐变量传递改成 `ConvGRU` 式二维空间隐状态更新
- 预测头不再只依赖隐藏状态，而是融合 `h_t` 与 `z_t` 后再解码
- 训练从单步监督改成连续时间自回归 rollout，直接优化长程目标

### 结果解读

- 该设定下模型明显更偏向“终点对齐”，第 `5` 步误差很小，`final_step_mse=3.426e-06`
- 但 `step1-step3` 的误差高于旧版单步监督 world model，说明当前目标函数没有直接约束中间轨迹
- 这说明新版训练目标学到的是“把终点拉准”，而不是“让每一步都准确”
- 如果后续目标是更稳定的 world model rollout，更合适的下一版是“第 5 步主监督 + 中间步弱监督”或“多步加权监督”

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260420_201930/world/summary.json), [training_curve.png](results/comparison_runs/20260420_201930/world/training_curve.png), [prediction.png](results/comparison_runs/20260420_201930/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260420_201930/world/rollout_prediction.png)

## 运行时间：2026-04-19 20:46:16

- 运行目录：`results/comparison_runs/20260419_204616`
- 数据子集：`bc`
- 数据划分：train `39656` / val `4957` / test `4957`
- 设备：`cpu`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 34,501,378 | 50 | 0.000413 | 0.000031 | 0.002685 | 111.317488 | 429.178079 | 652.48 |
| fno | 34,711,970 | 50 | 0.000004 | 0.000004 | 0.001121 | 0.000013 | 0.000024 | 1463.34 |

### 主要参数

- batch_size=`16`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`256`, latent_dim=`128`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000029, step2: 2.690341, step3: 19.934978, step4: 104.784011, step5: 429.178079
- `fno` MSE: step1: 0.000004, step2: 0.000008, step3: 0.000011, step4: 0.000016, step5: 0.000024

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260419_204616/world/summary.json), [training_curve.png](results/comparison_runs/20260419_204616/world/training_curve.png), [prediction.png](results/comparison_runs/20260419_204616/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_204616/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260419_204616/fno/summary.json), [training_curve.png](results/comparison_runs/20260419_204616/fno/training_curve.png), [prediction.png](results/comparison_runs/20260419_204616/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260419_204616/fno/rollout_prediction.png)
## 运行时间：2026-04-21 10:45:21

- 运行目录：`results/comparison_runs/20260421_104521`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`
- 实验目的：补跑与新版 world model 相同训练目标下的 `fno` 对照结果

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fno | 16,798,466 | 15 | 0.000191 | 10.480870 | 2.869946 | 7.235557 | 0.000283 | 18.22 |

### 主要参数

- batch_size=`64`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`, recon=`0.1`, latent_reg=`0.0`
- 训练序列长度=`6`，即从 `t` 连续预测到 `t+5`
- 训练方式=`autoregressive rollout`
- loss=`MSE(pred_{t+5}, gt_{t+5})`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- seed=`42`
- 训练于 `epoch 25` 触发 early stopping
- 备注：本轮 FNO 参数量未与新版 world model 严格匹配，当前 `FNO width=64` 时参数量为 `16.8M`，明显高于 world model 的 `6.71M`

### 多步 Rollout 结果

- `fno` MSE: step1: 10.480870, step2: 6.486805, step3: 8.055307, step4: 11.154518, step5: 0.000283

### 结果解读

- 这次 FNO 也出现了和新版 world model 类似的现象：前几步误差很大，但第 `5` 步误差被明显拉低
- 这说明当前实验结果主要受训练目标驱动，而不是单纯由模型结构决定
- 由于 loss 只监督 `t+5`，模型会倾向于牺牲中间轨迹精度，优先把最终目标点对准
- 因此，本轮 FNO 与新版 world model 的结论应理解为“终点监督设定下的表现”，不应直接解读成“标准单步预测能力”对比
- 另外，这轮 FNO 的参数量显著高于 world model，所以它还不是一轮严格公平的参数量匹配实验

### 与新版 World Model 对照

- 新版 `world`：单步 test MSE=`0.010413`，5步 avg MSE=`0.008359`，5步 final MSE=`0.000003`
- 本轮 `fno`：单步 test MSE=`10.480870`，5步 avg MSE=`7.235557`，5步 final MSE=`0.000283`
- 在当前“只监督第 5 步”的设定下，新版 world model 的最终结果明显优于本轮 FNO
- 但由于 FNO 参数量更大且两者都被终点监督强烈影响，下一步更合理的是补一轮“参数更匹配”的 FNO，或者把监督改成“第5步主监督 + 中间步弱监督”后再比较

### 结果文件

- `fno`: [summary.json](results/comparison_runs/20260421_104521/fno/summary.json), [training_curve.png](results/comparison_runs/20260421_104521/fno/training_curve.png), [prediction.png](results/comparison_runs/20260421_104521/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_104521/fno/rollout_prediction.png)
## 运行时间：2026-04-21 14:23:40

- 运行目录：`results/comparison_runs/20260421_142340`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 28,187,044 | 50 | 0.000001 | 0.000001 | 0.000358 | 0.000002 | 0.000003 | 81.61 |
| fno | 18,545,121 | 50 | 0.000029 | 0.000032 | 0.003659 | 0.000064 | 0.000087 | 79.84 |

### 主要参数

- batch_size=`64`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000001, step2: 0.000001, step3: 0.000002, step4: 0.000002, step5: 0.000003

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260421_142340/world/summary.json), [training_curve.png](results/comparison_runs/20260421_142340/world/training_curve.png), [prediction.png](results/comparison_runs/20260421_142340/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_142340/world/rollout_prediction.png)

## 运行时间：2026-04-21 15:49:47

- 运行目录：`results/comparison_runs/20260421_154947`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fno | 28,252,787 | 11 | 0.000339 | 0.000372 | 0.014084 | 0.000489 | 0.000652 | 25.17 |

### 主要参数

- batch_size=`64`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `fno` MSE: step1: 0.000372, step2: 0.000413, step3: 0.000467, step4: 0.000541, step5: 0.000652

### 结果文件

- `fno`: [summary.json](results/comparison_runs/20260421_154947/fno/summary.json), [training_curve.png](results/comparison_runs/20260421_154947/fno/training_curve.png), [prediction.png](results/comparison_runs/20260421_154947/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_154947/fno/rollout_prediction.png)

## 运行时间：2026-04-21 16:41:51

- 运行目录：`results/comparison_runs/20260421_164151`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fno | 18,545,121 | 50 | 0.000029 | 0.000032 | 0.003659 | 0.000064 | 0.000087 | 79.84 |

### 主要参数

- batch_size=`64`, num_epochs=`50`, learning_rate=`0.001`
- world model: hidden_dim=`160`, latent_dim=`96`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `fno` MSE: step1: 0.000032, step2: 0.000053, step3: 0.000068, step4: 0.000079, step5: 0.000087

### 结果文件

- `fno`: [summary.json](results/comparison_runs/20260421_164151/fno/summary.json), [training_curve.png](results/comparison_runs/20260421_164151/fno/training_curve.png), [prediction.png](results/comparison_runs/20260421_164151/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_164151/fno/rollout_prediction.png)

## 运行时间：2026-04-21 18:23:11

- 运行目录：`results/comparison_runs/20260421_182311`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| world | 3,827,938 | 10 | 0.000014 | 0.000009 | 0.001472 | 0.000026 | 0.000047 | 8.43 |
| fno | 3,806,397 | 10 | 0.000138 | 0.000087 | 0.005375 | 0.000158 | 0.000218 | 5.34 |

### 主要参数

- batch_size=`64`, num_epochs=`10`, learning_rate=`0.001`
- world model: hidden_dim=`96`, latent_dim=`64`
- fno baseline: modes=`16`, layers=`4`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `world` MSE: step1: 0.000009, step2: 0.000017, step3: 0.000024, step4: 0.000035, step5: 0.000047
- `fno` MSE: step1: 0.000087, step2: 0.000131, step3: 0.000163, step4: 0.000191, step5: 0.000218

### 结果文件

- `world`: [summary.json](results/comparison_runs/20260421_182311/world/summary.json), [training_curve.png](results/comparison_runs/20260421_182311/world/training_curve.png), [prediction.png](results/comparison_runs/20260421_182311/world/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_182311/world/rollout_prediction.png)
- `fno`: [summary.json](results/comparison_runs/20260421_182311/fno/summary.json), [training_curve.png](results/comparison_runs/20260421_182311/fno/training_curve.png), [prediction.png](results/comparison_runs/20260421_182311/fno/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_182311/fno/rollout_prediction.png)

## 运行时间：2026-04-21 19:35:47

- 运行目录：`results/comparison_runs/20260421_193547`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deeponet | 2,427,138 | 10 | 0.179278 | 0.253488 | 0.288385 | 0.253599 | 0.253675 | 0.52 |

### 主要参数

- batch_size=`64`, num_epochs=`10`, learning_rate=`0.001`
- world model: hidden_dim=`96`, latent_dim=`64`
- fno baseline: modes=`16`, layers=`4`
- deeponet: width range=`[32, 256]`, branch depth=`3`, trunk depth=`3`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `deeponet` MSE: step1: 0.253488, step2: 0.253599, step3: 0.253604, step4: 0.253628, step5: 0.253675

### 结果文件

- `deeponet`: [summary.json](results/comparison_runs/20260421_193547/deeponet/summary.json), [training_curve.png](results/comparison_runs/20260421_193547/deeponet/training_curve.png), [prediction.png](results/comparison_runs/20260421_193547/deeponet/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_193547/deeponet/rollout_prediction.png)

## 运行时间：2026-04-21 19:49:45

- 运行目录：`results/comparison_runs/20260421_194945`
- 数据子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`
- case 划分：train `40` / val `5` / test `5`
- 划分策略：`case_level`
- 设备：`cuda`

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | 5步 Avg MSE | 5步 Final MSE | 耗时(分钟) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deeponet | 3,830,658 | 5 | 0.010698 | 0.003087 | 0.017011 | 0.027879 | 0.058351 | 11.96 |

### 主要参数

- batch_size=`64`, num_epochs=`10`, learning_rate=`0.001`
- world model: hidden_dim=`96`, latent_dim=`64`
- fno baseline: modes=`16`, layers=`4`
- deeponet: width range=`[32, 256]`, branch depth=`3`, trunk depth=`3`
- rollout steps=`5`
- rollout loss decay=`0.7`
- seed=`42`

### 多步 Rollout 结果

- `deeponet` MSE: step1: 0.003087, step2: 0.011852, step3: 0.025040, step4: 0.041064, step5: 0.058351

### 结果文件

- `deeponet`: [summary.json](results/comparison_runs/20260421_194945/deeponet/summary.json), [training_curve.png](results/comparison_runs/20260421_194945/deeponet/training_curve.png), [prediction.png](results/comparison_runs/20260421_194945/deeponet/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_194945/deeponet/rollout_prediction.png)

