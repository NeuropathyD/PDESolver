import os
import json
import glob
import zipfile
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Dict, Any

# ==========================================
# 工具函数：自动解压 ZIP 文件
# ==========================================
def extract_zips_if_needed(data_dir):
    """检查并自动解压目录下的所有 zip 文件"""
    zip_files = glob.glob(os.path.join(data_dir, "*.zip"))
    
    for zip_path in zip_files:
        extract_to = zip_path.replace(".zip", "")
        # 如果解压后的文件夹不存在，则进行解压
        if not os.path.exists(extract_to):
            print(f"📦 正在解压 {os.path.basename(zip_path)} 到 {extract_to} ... (可能需要几分钟)")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            print(f"✅ {os.path.basename(zip_path)} 解压完成！")
        else:
            print(f"⏭️ {os.path.basename(zip_path)} 已解压，跳过。")

# ==========================================
# 核心：CFDBench 圆柱绕流时序 Dataset
# ==========================================
class CFDBenchCylinderDataset(Dataset):
    """
    CFDBench 圆柱绕流数据集加载器
    
    数据组织结构:
    data_root/
    ├── bc/              (边界条件变化集)
    │   ├── case0000/
    │   │   ├── case.json (物理参数)
    │   │   ├── u.npy (620, 64, 64)
    │   │   └── v.npy (620, 64, 64)
    │   └── ...
    ├── geo/             (几何变化集)
    │   └── ...
    └── prop/            (物理参数变化集)
        └── ...
    """
    
    def __init__(self, data_root: str, subset: str = "bc", seq_len: int = 2, 
                 normalize: bool = False, use_cache: bool = True):
        """
        Args:
            data_root: 数据集根目录 (如 './data/cfdbench/cylinder')
            subset: 要加载的子集 ('bc'=边界条件, 'geo'=几何, 'prop'=物理参数, 'all'=全部)
            seq_len: 每次提取的连续时间步长度 (2用于单步推演, 10+用于Rollout)
            normalize: 是否对速度场进行归一化
            use_cache: 是否将所有数据缓存到内存 (对小数据集有效，节省I/O)
        """
        super().__init__()
        self.seq_len = seq_len
        self.data_root = data_root
        self.subset = subset
        self.normalize = normalize
        self.use_cache = use_cache
        self.cache = {}  # 内存缓存字典
        self.stats = {}  # 存储归一化统计信息
        
        # 1. 扫描数据文件夹，定位所有 case 目录
        self.cases = self._scan_cases()
        assert len(self.cases) > 0, f"❌ 在 {data_root} 下找不到任何 case 文件夹，请确保已经解压！"
        
        print(f"🔍 扫描到 {len(self.cases)} 个 case，正在建立全局时序索引...")
        
        # 2. 建立全局索引映射 (Index Map)
        self.index_map = self._build_index_map()
        print(f"✅ 索引建立完毕！总共可提取 {len(self.index_map)} 个长度为 {seq_len} 的时序片段。")
        
        # 3. 如果启用缓存，预加载所有数据
        if use_cache:
            print(f"💾 启用内存缓存，正在预加载所有数据...")
            self._preload_cache()
            print(f"✅ 缓存加载完毕！")

    def _scan_cases(self) -> list:
        """扫描并收集所有 case 目录"""
        if self.subset == "all":
            # 搜索所有子集下的 case
            patterns = [
                os.path.join(self.data_root, "bc", "case*"),
                os.path.join(self.data_root, "geo", "case*"),
                os.path.join(self.data_root, "prop", "case*"),
            ]
            cases = []
            for pattern in patterns:
                cases.extend(sorted(glob.glob(pattern)))
        else:
            # 搜索特定子集
            pattern = os.path.join(self.data_root, self.subset, "case*")
            cases = sorted(glob.glob(pattern))
        
        return cases

    def _build_index_map(self) -> list:
        """
        建立全局索引映射
        返回: [(case_idx, t_start), ...]
        """
        index_map = []
        
        for case_idx, case_dir in enumerate(self.cases):
            u_path = os.path.join(case_dir, "u.npy")
            
            if not os.path.exists(u_path):
                print(f"⚠️ 跳过 {case_dir}，未找到 u.npy")
                continue
            
            # 只读文件头获取形状，不加载全部数据
            u_shape = np.load(u_path, mmap_mode='r').shape
            time_steps = u_shape[0]
            
            # 计算每个 case 中可以截取出多少个长度为 seq_len 的片段
            valid_starts = max(0, time_steps - self.seq_len + 1)
            
            for t_start in range(valid_starts):
                index_map.append((case_idx, t_start))
        
        return index_map

    def _preload_cache(self):
        """预加载所有数据到内存"""
        for case_idx, case_dir in enumerate(self.cases):
            u_path = os.path.join(case_dir, "u.npy")
            v_path = os.path.join(case_dir, "v.npy")
            
            if not os.path.exists(u_path) or not os.path.exists(v_path):
                continue
            
            u_data = np.load(u_path).astype(np.float32)
            v_data = np.load(v_path).astype(np.float32)
            
            # 叠加成 (T, 2, H, W) 格式
            data = np.stack([u_data, v_data], axis=1)
            
            self.cache[case_idx] = data
            
            # 计算统计信息用于归一化
            if self.normalize:
                self.stats[case_idx] = {
                    'mean': data.mean(),
                    'std': data.std()
                }

    def _load_case_data(self, case_idx: int) -> np.ndarray:
        """
        加载单个 case 的数据
        返回: (T, 2, H, W) 形状的 numpy 数组
        """
        # 如果启用了缓存，直接从缓存读取
        if self.use_cache:
            return self.cache[case_idx]
        
        # 否则从磁盘读取
        case_dir = self.cases[case_idx]
        u_path = os.path.join(case_dir, "u.npy")
        v_path = os.path.join(case_dir, "v.npy")
        
        u_data = np.load(u_path).astype(np.float32)
        v_data = np.load(v_path).astype(np.float32)
        
        # 叠加成 (T, 2, H, W) 格式
        data = np.stack([u_data, v_data], axis=1)
        return data

    def _load_case_metadata(self, case_idx: int) -> Dict[str, Any]:
        """加载单个 case 的元信息"""
        case_dir = self.cases[case_idx]
        json_path = os.path.join(case_dir, "case.json")
        
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                return json.load(f)
        return {}

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取单个数据样本
        
        返回:
            如果 seq_len == 2:
                (X_t, X_{t+1}) - 单步推演
            否则:
                整个序列 (seq_len, 2, H, W)
        """
        # 1. 查字典，定位数据位置
        case_idx, t_start = self.index_map[idx]
        
        # 2. 加载 case 数据
        data = self._load_case_data(case_idx)  # (T, 2, H, W)
        
        # 3. 切片获取连续帧
        frames = data[t_start : t_start + self.seq_len]  # (seq_len, 2, H, W)
        
        # 4. 可选：归一化
        if self.normalize and case_idx in self.stats:
            mean = self.stats[case_idx]['mean']
            std = self.stats[case_idx]['std']
            frames = (frames - mean) / (std + 1e-8)
        
        # 5. 转换为 PyTorch tensor
        frames = torch.from_numpy(frames).float()
        
        # 6. 根据 seq_len 返回不同格式
        if self.seq_len == 2:
            # 单步推演：返回 X_t 和 X_{t+1}
            return frames[0], frames[1]
        
        # 多步 Rollout：返回整个序列
        return frames

    def get_case_info(self, case_idx: int) -> Dict[str, Any]:
        """获取某个 case 的详细信息"""
        case_dir = self.cases[case_idx]
        case_name = os.path.basename(case_dir)
        
        info = {
            'case_name': case_name,
            'case_dir': case_dir,
            'subset': self.subset,
        }
        
        # 加载元信息
        metadata = self._load_case_metadata(case_idx)
        info.update(metadata)
        
        return info


# ==========================================
# 测试与使用示例
# ==========================================
if __name__ == "__main__":
    # 替换为你的实际路径
    data_directory = "./data/cfdbench/cylinder"
    
    # 1. 自动解压（只需运行一次，之后会自动跳过）
    extract_zips_if_needed(data_directory)
    
    # 2. 实例化 Dataset (加载 bc 边界条件集，步长设为2用于单步推演)
    dataset = CFDBenchCylinderDataset(
        data_root=data_directory, 
        subset="bc", 
        seq_len=2,
        normalize=False,
        use_cache=True  # 启用内存缓存
    )
    
    # 3. 创建 DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=16, 
        shuffle=True, 
        num_workers=0,  # use_cache=True 时建议设为 0
        pin_memory=True
    )
    
    # 4. 试跑一个 Batch
    print("-" * 50)
    for batch_idx, (X_current, X_next) in enumerate(dataloader):
        print(f"🔥 成功读取 Batch {batch_idx}:")
        print(f"  X_t (当前帧) 形状: {X_current.shape} | 数据类型: {X_current.dtype}")
        print(f"  X_next (未来帧) 形状: {X_next.shape}")
        print(f"  X_t 值域: [{X_current.min().item():.4f}, {X_current.max().item():.4f}]")
        # 预期输出: torch.Size([16, 2, 64, 64]) -- 16个样本，2个通道(u,v)，64x64网格
        break
    
    print("-" * 50)
    
    # 5. 查看某个 case 的元信息
    print("\n📋 Case 元信息示例:")
    case_info = dataset.get_case_info(0)
    for key, value in case_info.items():
        print(f"  {key}: {value}")
