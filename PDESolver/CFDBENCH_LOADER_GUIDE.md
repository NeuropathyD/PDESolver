# CFDBench 圆柱绕流数据集 - 任务清单

**最后更新：** 2026年4月19日  
**环境：** fhh-env (Python 3.9 + PyTorch 2.5.1+cu121)

---

## ✅ 已完成

### 数据加载器开发
- [x] 核心 `CFDBenchCylinderDataset` 类实现
  - 自动 ZIP 解压功能
  - 全局索引映射 (支持多step序列)
  - 内存缓存选项 (可选加速)
  - 四个数据子集支持 (bc, geo, prop, all)

- [x] 辅助功能
  - `extract_zips_if_needed()` - 自动解压
  - `get_case_info()` - 元信息查询
  - 归一化支持






- [x] 文档
  - 完整 API 文档
  - 4个使用示例
  - 快速参考 (命令/代码)
  - FAQ 常见问题解答

### 性能验证
- [x] 基准测试数据 (bc 子集)
  - 加载性能: ~10s (首次缓存)
  - DataLoader epoch: ~30s (batch_size=16)
  - 内存占用: ~4.9GB (bc) / ~18.5GB (all)

### 故障排查
- [x] 5个常见错误及解决方案

---

## 📋 待完成

### 数据加载器扩展
- [ ] **HDF5 支持** - 原生 HDF5 格式加载 (当前仅支持 NPY)
- [ ] **数据增强** - 内置旋转、翻转、缩放等变换
- [ ] **动态缓存** - 支持部分预加载 (内存/速度权衡)
- [ ] **多GPU支持** - DistributedDataLoader 集成

### 模型训练框架
- [ ] 完整训练循环 (train.py)
- [ ] 验证/测试管道
- [ ] Checkpoint 保存/加载
- [ ] 学习率调度和优化器配置
- [ ] 日志记录 (TensorBoard/Wandb)

### 基准模型
- [ ] FNO (Fourier Neural Operator) 实现
- [ ] ResNet-based 基线模型
- [ ] U-Net 架构变种
- [ ] 性能对比报告

### 实验与评估
- [ ] 跨域泛化测试 (bc→geo, bc→prop)
- [ ] 多步 Rollout 预测评估
- [ ] 物理约束验证 (质量/能量守恒)
- [ ] 可视化工具 (预测vs真实对比)

### 文档更新计划
- [ ] 训练教程 (Step-by-Step)
- [ ] 模型架构说明文档
- [ ] 超参数调优指南
- [ ] 论文参考和相关工作综述
- [ ] 性能优化最佳实践

---

## 🚀 快速开始

```python
from cfdbench_loader import CFDBenchCylinderDataset, extract_zips_if_needed
from torch.utils.data import DataLoader

# 1. 解压数据
extract_zips_if_needed("./data/cfdbench/cylinder")

# 2. 加载数据集
dataset = CFDBenchCylinderDataset(
    data_root="./data/cfdbench/cylinder",
    subset="bc",
    seq_len=2,
    use_cache=True
)

# 3. 创建 DataLoader
dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

# 4. 训练循环
for X_t, X_next in dataloader:
    print(f"X_t: {X_t.shape}")  # (16, 2, 64, 64)
    break
```

---

## 📊 数据统计

| 子集 | Case 数 | 样本数 | 内存占用 |
|------|--------|-------|--------|
| bc (边界条件) | 50 | 49,570 | ~4.9 GB |
| geo (几何) | 20 | 19,880 | ~2.0 GB |
| prop (物理参数) | 116 | 115,324 | ~11.6 GB |
| **all** | **186** | **184,774** | **~18.5 GB** |

---

## 🔧 环境配置

```bash
# 激活环境
conda activate fhh-env

# 验证 PyTorch
conda run -n fhh-env python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 📚 API 速查

### CFDBenchCylinderDataset 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `data_root` | str | - | 数据根目录 |
| `subset` | str | "bc" | 子集: bc/geo/prop/all |
| `seq_len` | int | 2 | 时序长度 (2=单步, 10+=多步) |
| `normalize` | bool | False | 是否归一化 |
| `use_cache` | bool | True | 预加载到内存 |

### 返回值

- **seq_len=2**: `(X_t, X_next)` - 单步推演
- **seq_len>2**: `frames` - 整个序列 (seq_len, 2, 64, 64)

---

## ❓ 常见问题

| 问题 | 解决方案 |
|------|---------|
| ImportError: CFDBenchCylinderDataset | 检查 sys.path 或运行目录 |
| AssertionError: 找不到 case 文件夹 | 运行 `extract_zips_if_needed()` |
| CUDA out of memory | 设置 `use_cache=False` 或减小 batch_size |
| 加载缓慢 | 启用 `use_cache=True` 或增加 `num_workers` |

---

## 📝 文档版本历史

| 版本 | 日期 | 内容 |
|------|------|------|
| 1.0 | 2026-04-19 | 初始版本：核心加载器 + API 文档 |
| *1.1* | *计划中* | *训练框架 + 基准模型* |
| *1.2* | *计划中* | *实验结果 + 可视化工具* |

---

## 🔗 资源

- 数据源：[CFDBench](https://github.com/cfdbench/cfdbench)
- 关键论文：Fourier Neural Operators (Li et al., 2020)
- PyTorch Dataset 文档：https://pytorch.org/docs/stable/data.html
