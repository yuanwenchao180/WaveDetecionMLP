"""数据加载模块：支持读取合成npy数据和真实xlsx数据(8通道×8000点)。

6分类标签: normal=0, bike=1, cone=2, scratch=3, dummy=4, tire=5
"""

import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from src.features import extract_features

# 类别名称到标签的映射
CLASS_MAP = {
    'normal': 0,
    'bike': 1,
    'cone': 2,
    'scratch': 3,
    'dummy': 4,
    'tire': 5,
}
CLASS_NAMES = ['normal', 'bike', 'cone', 'scratch', 'dummy', 'tire']
NUM_CLASSES = 6


class CollisionDataset(Dataset):
    """碰撞检测数据集(6分类)。

    加载合成数据(npy) 和真实数据(xlsx)，提取特征后返回(特征向量, 类别标签)。
    """

    def __init__(self, data_dirs: list, precompute_features: bool = True,
                 wavelet_level: int = 3, window_size: int = 800, window_count: int = 10):
        self.wavelet_level = wavelet_level
        self.window_size = window_size
        self.window_count = window_count
        self.samples = []  # [(signal_or_features, class_label)]

        for data_dir in data_dirs:
            self._load_directory(data_dir)

        if precompute_features:
            self._precompute()

        self.precomputed = precompute_features

    def _load_directory(self, data_dir: str):
        data_dir = Path(data_dir)
        if not data_dir.exists():
            return

        # 加载npy文件
        for npy_file in sorted(data_dir.rglob("*.npy")):
            signal = np.load(npy_file)
            if signal.ndim == 2 and signal.shape[0] == 8000 and signal.shape[1] == 8:
                signal = signal.T  # (8000, 8) → (8, 8000)
            elif signal.ndim == 2 and signal.shape[1] == 8000 and signal.shape[0] == 8:
                pass  # already (8, 8000)
            elif signal.ndim == 2 and signal.shape[1] == 8:
                signal = signal.T
            elif signal.ndim == 2 and signal.shape[0] == 8:
                pass
            else:
                print(f"Warning: unexpected shape {signal.shape} in {npy_file}, skipping")
                continue
            class_label = self._parse_class_label(npy_file.name)
            if class_label is not None:
                self.samples.append((signal, class_label))

        # 加载xlsx文件
        for xlsx_file in sorted(data_dir.rglob("*.xlsx")):
            signal = self._load_xlsx(xlsx_file)
            if signal is not None:
                class_label = self._parse_class_label(xlsx_file.name)
                if class_label is not None:
                    self.samples.append((signal, class_label))

    def _load_xlsx(self, filepath: Path) -> np.ndarray:
        """读取xlsx文件，返回shape (8, 8000)的信号数组。"""
        try:
            import openpyxl
            wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
            ws = wb.active
            data = []
            for row in ws.iter_rows(values_only=True):
                try:
                    row_data = [float(v) if v is not None else 0.0 for v in row]
                    data.append(row_data)
                except (ValueError, TypeError):
                    continue
            wb.close()
            arr = np.array(data, dtype=np.float32)
            # 自适应shape → (8, 8000)
            if arr.shape == (8000, 8):
                return arr.T
            elif arr.shape == (8, 8000):
                return arr
            elif arr.ndim == 2 and arr.shape[1] == 8:
                return arr.T
            elif arr.ndim == 2 and arr.shape[0] == 8:
                return arr
            else:
                print(f"Warning: unexpected shape {arr.shape} in {filepath}")
                return None
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def _parse_class_label(self, filename: str) -> int:
        """从文件名解析6分类标签。

        文件名格式:
        - normal_{idx}.npy → 0
        - bike_ch{N}_{idx}.xlsx / bike_{idx}.npy → 1
        - cone_ch{N}_{idx}.xlsx / cone_{idx}.npy → 2
        - scratch_ch{N}_{idx}.xlsx / scratch_{idx}.npy → 3
        - dummy_ch{N}_{idx}.xlsx / dummy_{idx}.npy → 4
        - tire_ch{N}_{idx}.xlsx / tire_{idx}.npy → 5
        """
        filename_lower = filename.lower()

        for class_name, label in CLASS_MAP.items():
            if filename_lower.startswith(class_name):
                return label

        # 兼容旧格式
        if 'normal' in filename_lower:
            return 0
        if 'collision' in filename_lower:
            # 旧合成数据无法确定类型，跳过
            return None

        return None

    def _precompute(self):
        """预计算所有样本的特征向量。"""
        precomputed = []
        for signal, class_label in self.samples:
            features = extract_features(signal, self.wavelet_level,
                                        self.window_size, self.window_count)
            precomputed.append((features, class_label))
        self.samples = precomputed

    def compute_normalization(self):
        """计算特征的均值和标准差(用于标准化)。

        流式部署中，80ms窗口会随时间在10窗历史里滚动。这里把同一窗口内
        相同通道/特征位置的归一化参数在10个时间窗上共享，便于MCU端只
        量化新增的24维窗口特征，而不是每次推理重算完整240维输入。
        """
        all_features = []
        for data, _ in self.samples:
            if isinstance(data, np.ndarray):
                all_features.append(data)
            else:
                all_features.append(data.numpy() if hasattr(data, 'numpy') else data)
        all_features = np.stack(all_features)

        feature_dim = all_features.shape[1]
        if self.window_count > 1 and feature_dim % self.window_count == 0:
            window_feature_dim = feature_dim // self.window_count
            grouped = all_features.reshape(-1, self.window_count, window_feature_dim)
            window_mean = grouped.mean(axis=(0, 1)).astype(np.float32)
            window_std = grouped.std(axis=(0, 1)).astype(np.float32)
            self.feat_mean = np.tile(window_mean, self.window_count).astype(np.float32)
            self.feat_std = np.tile(window_std, self.window_count).astype(np.float32)
        else:
            self.feat_mean = all_features.mean(axis=0).astype(np.float32)
            self.feat_std = all_features.std(axis=0).astype(np.float32)
        self.feat_std[self.feat_std < 1e-8] = 1.0  # 避免除零
        return self.feat_mean, self.feat_std

    def set_normalization(self, mean: np.ndarray, std: np.ndarray):
        """设置外部提供的归一化参数。"""
        self.feat_mean = mean
        self.feat_std = std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data, class_label = self.samples[idx]

        if not self.precomputed:
            data = extract_features(data, self.wavelet_level,
                                    self.window_size, self.window_count)

        # 特征标准化
        if hasattr(self, 'feat_mean') and self.feat_mean is not None:
            data = (data - self.feat_mean) / self.feat_std

        features = torch.tensor(data, dtype=torch.float32)
        label = torch.tensor(class_label, dtype=torch.long)

        return features, label
