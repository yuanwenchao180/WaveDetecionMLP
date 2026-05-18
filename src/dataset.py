"""数据加载模块：支持读取合成npy数据和真实xlsx数据。"""

import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from src.features import extract_features


class CollisionDataset(Dataset):
    """碰撞检测数据集。

    加载合成数据(npy) 和真实数据(xlsx)，提取特征后返回(特征向量, 碰撞标签, 通道标签)。
    """

    def __init__(self, data_dirs: list, precompute_features: bool = True, wavelet_level: int = 3):
        """
        Args:
            data_dirs: 数据目录列表，会递归搜索npy和xlsx文件
            precompute_features: 是否预计算特征(推荐True，训练更快)
            wavelet_level: 小波分解级数
        """
        self.wavelet_level = wavelet_level
        self.samples = []  # [(signal_or_features, collision_label, channel_label)]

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
            if signal.shape == (1000, 8):
                signal = signal.T  # 转为(8, 1000)
            collision_label, channel_label = self._parse_filename(npy_file.name)
            self.samples.append((signal, collision_label, channel_label))

        # 加载xlsx文件
        for xlsx_file in sorted(data_dir.rglob("*.xlsx")):
            signal = self._load_xlsx(xlsx_file)
            if signal is not None:
                collision_label, channel_label = self._parse_filename(xlsx_file.name)
                self.samples.append((signal, collision_label, channel_label))

    def _load_xlsx(self, filepath: Path) -> np.ndarray:
        """读取xlsx文件，返回shape (8, 1000)的信号数组。"""
        try:
            import openpyxl
            wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
            ws = wb.active
            data = []
            for row in ws.iter_rows(values_only=True):
                # 跳过表头行（含非数字内容）
                try:
                    row_data = [float(v) if v is not None else 0.0 for v in row]
                    data.append(row_data)
                except (ValueError, TypeError):
                    continue
            wb.close()
            arr = np.array(data, dtype=np.float32)
            # 自适应shape: (1000, 8) → (8, 1000)
            if arr.shape == (1000, 8):
                return arr.T
            elif arr.shape == (8, 1000):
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

    def _parse_filename(self, filename: str):
        """从文件名解析标签。

        碰撞文件: {type}_ch{N}_{idx}.xlsx/npy (如 bike_ch4_0.xlsx, collision_ch3_0012.npy)
        正常文件: normal_{idx}.npy
        """
        filename_lower = filename.lower()

        # 正常数据
        if 'normal' in filename_lower:
            return 0, -1

        # 碰撞数据 - 匹配通道号
        match = re.search(r'ch(\d+)', filename_lower)
        if match:
            channel = int(match.group(1))
            # 通道编号从1开始则转为0-based
            if channel >= 1 and channel <= 8:
                channel = channel - 1  # 转为0-based索引
            return 1, channel

        # 默认当作碰撞数据(无通道信息)
        if 'collision' in filename_lower or 'hardcollision' in filename_lower:
            return 1, -1

        return 0, -1

    def _precompute(self):
        """预计算所有样本的特征向量。"""
        precomputed = []
        for signal, collision_label, channel_label in self.samples:
            features = extract_features(signal, self.wavelet_level)
            precomputed.append((features, collision_label, channel_label))
        self.samples = precomputed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data, collision_label, channel_label = self.samples[idx]

        if not self.precomputed:
            data = extract_features(data, self.wavelet_level)

        features = torch.tensor(data, dtype=torch.float32)
        collision = torch.tensor(collision_label, dtype=torch.float32)
        channel = torch.tensor(channel_label, dtype=torch.long)

        return features, collision, channel
