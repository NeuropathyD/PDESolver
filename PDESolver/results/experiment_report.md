# 实验报告

- 运行时间：`2026-04-21 19:49:45`
- 结果目录：`results/comparison_runs/20260421_194945`
- 设备：`cuda`
- 数据集子集：`bc`
- 数据划分：train `39420` / val `4975` / test `4975`

## 核心配置

- batch_size=`64`
- num_epochs=`10`
- learning_rate=`0.001`
- rollout_steps=`5`
- rollout_loss_decay=`0.7`

## 结果总览

| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 5步 Avg MSE | 5步 Final MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deeponet | 3,830,658 | 5 | 0.010698 | 0.003087 | 0.027879 | 0.058351 |

## 逐步 Rollout

- `deeponet`: step1: 0.003087, step2: 0.011852, step3: 0.025040, step4: 0.041064, step5: 0.058351

## 文件输出

- `deeponet`: [summary.json](results/comparison_runs/20260421_194945/deeponet/summary.json), [training_curve.png](results/comparison_runs/20260421_194945/deeponet/training_curve.png), [prediction.png](results/comparison_runs/20260421_194945/deeponet/prediction.png), [rollout_prediction.png](results/comparison_runs/20260421_194945/deeponet/rollout_prediction.png)

