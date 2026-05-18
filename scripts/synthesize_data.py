"""数据合成脚本：基于真实碰撞数据进行增强扩充 + 生成正常数据。

碰撞数据: 从 data/collision/ 读取真实数据，通过数据增强扩充到2000条
正常数据: 基于真实数据的背景特征合成2000条（大部分为0，偶尔0-100波动）
"""

import os
import sys
import re
import numpy as np
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_real_collision_data(collision_dir: Path):
    """加载所有真实碰撞xlsx数据。

    Returns:
        list of (signal: ndarray(8,1000), channel: int_0based, filename: str)
    """
    import openpyxl

    samples = []
    for xlsx_file in sorted(collision_dir.glob("*.xlsx")):
        try:
            wb = openpyxl.load_workbook(xlsx_file, read_only=True, data_only=True)
            ws = wb.active
            data = []
            for row in ws.iter_rows(values_only=True):
                try:
                    data.append([float(v) if v is not None else 0.0 for v in row])
                except (ValueError, TypeError):
                    continue
            wb.close()
            arr = np.array(data, dtype=np.float32)
            if arr.shape == (1000, 8):
                arr = arr.T  # -> (8, 1000)
            elif arr.shape[0] != 8:
                print(f"Warning: skip {xlsx_file.name}, shape={arr.shape}")
                continue

            # 解析通道 (1-based -> 0-based)
            match = re.search(r'ch(\d+)', xlsx_file.name.lower())
            if match:
                channel = int(match.group(1)) - 1
            else:
                continue

            samples.append((arr, channel, xlsx_file.name))
        except Exception as e:
            print(f"Error loading {xlsx_file.name}: {e}")
            continue

    return samples


def augment_signal(signal: np.ndarray, channel: int,
                   rng: np.random.Generator) -> np.ndarray:
    """对碰撞信号进行数据增强。

    增强方式:
    1. 幅度缩放 (0.7~1.3)
    2. 添加小噪声
    3. 时间平移 (左右移动0~50点)
    4. 随机零化部分点 (模拟稀疏性变化)
    """
    aug = signal.copy()

    # 1. 幅度缩放
    scale = rng.uniform(0.7, 1.3)
    aug = aug * scale

    # 2. 添加小噪声 (相对于信号幅度)
    for ch in range(8):
        ch_max = np.max(np.abs(aug[ch]))
        if ch_max > 0:
            noise_level = rng.uniform(0.01, 0.05) * ch_max
            noise = rng.normal(0, noise_level, aug.shape[1])
            aug[ch] += noise

    # 3. 时间平移
    shift = rng.integers(-50, 51)
    if shift != 0:
        aug = np.roll(aug, shift, axis=1)
        if shift > 0:
            aug[:, :shift] = 0
        else:
            aug[:, shift:] = 0

    # 4. 随机零化少量点（5~15%）
    zero_ratio = rng.uniform(0.05, 0.15)
    zero_mask = rng.random(aug.shape) < zero_ratio
    aug[zero_mask] = 0

    # 保持非负整数
    aug = np.maximum(np.round(aug), 0).astype(np.float32)
    return aug


def generate_normal_signal(num_channels: int = 8, num_samples: int = 1000,
                           rng: np.random.Generator = None) -> np.ndarray:
    """生成正常信号: 大部分为0，偶尔有0-100的小波动。

    Returns:
        shape (8, 1000) 的整数信号
    """
    if rng is None:
        rng = np.random.default_rng()

    signal = np.zeros((num_channels, num_samples), dtype=np.float32)

    for ch in range(num_channels):
        # 随机决定这个通道有多少非零点（0~15%）
        nonzero_ratio = rng.uniform(0.0, 0.15)
        num_nonzero = int(num_samples * nonzero_ratio)

        if num_nonzero > 0:
            positions = rng.choice(num_samples, size=num_nonzero, replace=False)
            # 值在0-100之间，大部分较小
            values = rng.exponential(scale=10, size=num_nonzero)
            values = np.clip(values, 0, 100)
            signal[ch, positions] = values

    signal = np.round(signal).astype(np.float32)
    return signal


def synthesize_data(output_dir: str = None, seed: int = 42,
                    normal_count: int = 2000, collision_count: int = 2000):
    """合成训练数据: 碰撞数据从真实数据增强扩充，正常数据合成生成。"""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "synthetic"

    output_dir = Path(output_dir)
    normal_dir = output_dir / "normal"
    collision_dir = output_dir / "collision"
    normal_dir.mkdir(parents=True, exist_ok=True)
    collision_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    labels = []

    # === 加载真实碰撞数据 ===
    real_collision_dir = PROJECT_ROOT / "data" / "collision"
    real_samples = load_real_collision_data(real_collision_dir)
    print(f"Loaded {len(real_samples)} real collision samples")

    if len(real_samples) == 0:
        print("Error: no real collision data found!")
        return

    # === 正常数据合成 ===
    print(f"Generating {normal_count} normal samples...")
    for i in range(normal_count):
        signal = generate_normal_signal(rng=rng)
        filename = f"normal_{i:04d}.npy"
        np.save(normal_dir / filename, signal)
        labels.append((f"normal/{filename}", 0, -1))

    # === 碰撞数据增强扩充 ===
    print(f"Augmenting collision data to {collision_count} samples...")

    # 按通道分组
    channel_samples = {}
    for signal, ch, fname in real_samples:
        channel_samples.setdefault(ch, []).append(signal)

    # 每通道目标数量
    samples_per_channel = collision_count // 8
    remainder = collision_count % 8
    idx = 0

    for ch in range(8):
        target_count = samples_per_channel + (1 if ch < remainder else 0)
        ch_data = channel_samples.get(ch, [])
        # 文件名用1-based通道号(与真实xlsx一致: ch1~ch8)
        ch_name = ch + 1

        if len(ch_data) == 0:
            # 没有该通道的真实数据，从其他通道借用并调整
            available_chs = [c for c in channel_samples if len(channel_samples[c]) > 0]
            for j in range(target_count):
                src_ch = rng.choice(available_chs)
                src_signal = channel_samples[src_ch][rng.integers(len(channel_samples[src_ch]))]
                # 交换通道
                aug = src_signal.copy()
                aug[[ch, src_ch]] = aug[[src_ch, ch]]
                aug = augment_signal(aug, ch, rng)
                filename = f"collision_ch{ch_name}_{idx:04d}.npy"
                np.save(collision_dir / filename, aug)
                labels.append((f"collision/{filename}", 1, ch))
                idx += 1
        else:
            for j in range(target_count):
                # 从该通道的真实数据中随机选一条做增强
                src_signal = ch_data[rng.integers(len(ch_data))]
                if j < len(ch_data):
                    # 前N条直接保存原始数据（不增强）
                    aug = src_signal.copy()
                else:
                    aug = augment_signal(src_signal, ch, rng)
                filename = f"collision_ch{ch_name}_{idx:04d}.npy"
                np.save(collision_dir / filename, aug)
                labels.append((f"collision/{filename}", 1, ch))
                idx += 1

    # === 保存标签文件 ===
    labels_path = output_dir / "labels.csv"
    with open(labels_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'collision', 'channel'])
        writer.writerows(labels)

    # 统计
    ch_counts = {}
    for _, _, ch_label in labels:
        if ch_label >= 0:
            ch_counts[ch_label] = ch_counts.get(ch_label, 0) + 1

    print(f"Done! Total: {normal_count + collision_count} samples")
    print(f"  Normal: {normal_count}")
    print(f"  Collision: {collision_count}")
    print(f"  Per-channel: {dict(sorted(ch_counts.items()))}")
    print(f"  Labels: {labels_path}")


if __name__ == "__main__":
    synthesize_data()
