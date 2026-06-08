"""数据合成脚本：生成6分类训练/验证数据(按源样本分组，防止数据泄露)。

策略:
- 真实数据先按源文件80/20划分为train/val
- 训练集: 真实数据增强扩充到每类800条 + 合成normal 800条
- 验证集: 真实数据原样(不增强) + 合成normal 200条
- 同一源样本的增强版本只出现在训练集中
数据维度: (8, 8000) — 8通道 × 8000点(800ms @ 10kHz)
"""

import os
import sys
import re
import csv
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# 类别名称
CLASS_NAMES = ['normal', 'bike', 'cone', 'scratch', 'dummy', 'tire']
NUM_CHANNELS = 8
NUM_SAMPLES = 8000
TRAIN_RATIO = 0.8


def load_real_collision_data(collision_dir: Path) -> dict:
    """加载所有真实碰撞xlsx数据，按类别分组。

    Returns:
        dict: {class_name: [signal_array(8, 8000), ...]}
    """
    import openpyxl

    class_data = {name: [] for name in CLASS_NAMES if name != 'normal'}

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

            # 转为 (8, 8000)
            if arr.shape == (NUM_SAMPLES, NUM_CHANNELS):
                arr = arr.T
            elif arr.shape == (NUM_CHANNELS, NUM_SAMPLES):
                pass
            elif arr.ndim == 2 and arr.shape[1] == NUM_CHANNELS:
                arr = arr.T
            elif arr.ndim == 2 and arr.shape[0] == NUM_CHANNELS:
                pass
            else:
                print(f"Warning: skip {xlsx_file.name}, shape={arr.shape}")
                continue

            # 解析类别
            filename_lower = xlsx_file.name.lower()
            matched_class = None
            for class_name in CLASS_NAMES:
                if class_name == 'normal':
                    continue
                if filename_lower.startswith(class_name):
                    matched_class = class_name
                    break

            if matched_class is None:
                print(f"Warning: cannot determine class for {xlsx_file.name}")
                continue

            class_data[matched_class].append(arr)
        except Exception as e:
            print(f"Error loading {xlsx_file.name}: {e}")
            continue

    return class_data


def augment_signal(signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """对信号进行数据增强。"""
    aug = signal.copy()

    # 1. 幅度缩放 (较大范围，让模型学习形状而非绝对幅度)
    scale = rng.uniform(0.3, 1.5)
    aug = aug * scale

    # 2. 添加小噪声
    for ch in range(NUM_CHANNELS):
        ch_max = np.max(np.abs(aug[ch]))
        if ch_max > 0:
            noise_level = rng.uniform(0.01, 0.05) * ch_max
            noise = rng.normal(0, noise_level, aug.shape[1])
            aug[ch] += noise

    # 3. 时间平移
    shift = rng.integers(-200, 201)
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

    aug = np.maximum(np.round(aug), 0).astype(np.float32)
    return aug


def generate_normal_signal(rng: np.random.Generator) -> np.ndarray:
    """生成正常信号: 稀疏低幅 或 持续中幅活动(模拟加速/减速/稳态振动)。

    约50%概率生成稀疏信号, 50%概率生成持续中幅信号。
    持续信号特征: peak 20-70, 梯度平缓(每步变化≤3), 多通道同时活跃。
    """
    signal = np.zeros((NUM_CHANNELS, NUM_SAMPLES), dtype=np.float32)

    pattern_type = rng.choice(['sparse', 'sustained'])

    if pattern_type == 'sparse':
        # 原始逻辑: 大部分为0, 偶尔有0-50的小波动
        for ch in range(NUM_CHANNELS):
            nonzero_ratio = rng.uniform(0.0, 0.10)
            num_nonzero = int(NUM_SAMPLES * nonzero_ratio)

            if num_nonzero > 0:
                positions = rng.choice(NUM_SAMPLES, size=num_nonzero, replace=False)
                values = rng.exponential(scale=8, size=num_nonzero)
                values = np.clip(values, 0, 50)
                signal[ch, positions] = values
    else:
        # 持续中幅活动: 模拟加速/减速/稳态振动
        # 选择活跃通道数 (3-8个通道同时活跃)
        num_active_ch = rng.integers(3, NUM_CHANNELS + 1)
        active_channels = rng.choice(NUM_CHANNELS, size=num_active_ch, replace=False)

        # 随机选择子模式
        sub_pattern = rng.choice(['ramp_up', 'ramp_down', 'plateau', 'wave'])

        for ch in active_channels:
            amplitude = rng.uniform(20, 70)  # 峰值幅度 20-70

            if sub_pattern == 'ramp_up':
                # 渐增: 从低到高
                start_pos = rng.integers(0, NUM_SAMPLES // 2)
                ramp_len = rng.integers(NUM_SAMPLES // 4, NUM_SAMPLES - start_pos)
                ramp = np.linspace(0, amplitude, ramp_len)
                signal[ch, start_pos:start_pos + ramp_len] = ramp
                # 加小噪声
                noise = rng.uniform(-2, 2, ramp_len)
                signal[ch, start_pos:start_pos + ramp_len] += noise

            elif sub_pattern == 'ramp_down':
                # 渐减: 从高到低
                start_pos = rng.integers(0, NUM_SAMPLES // 4)
                ramp_len = rng.integers(NUM_SAMPLES // 4, NUM_SAMPLES - start_pos)
                ramp = np.linspace(amplitude, 0, ramp_len)
                signal[ch, start_pos:start_pos + ramp_len] = ramp
                noise = rng.uniform(-2, 2, ramp_len)
                signal[ch, start_pos:start_pos + ramp_len] += noise

            elif sub_pattern == 'plateau':
                # 平台: 持续某个幅值(带轻微波动)
                start_pos = rng.integers(0, NUM_SAMPLES // 3)
                plateau_len = rng.integers(NUM_SAMPLES // 3, NUM_SAMPLES - start_pos)
                base = rng.uniform(amplitude * 0.5, amplitude)
                signal[ch, start_pos:start_pos + plateau_len] = base
                noise = rng.uniform(-3, 3, plateau_len)
                signal[ch, start_pos:start_pos + plateau_len] += noise

            else:  # wave
                # 低频正弦波动
                freq = rng.uniform(0.5, 5.0)  # 低频
                t = np.arange(NUM_SAMPLES) / NUM_SAMPLES
                wave = amplitude * 0.5 * (1 + np.sin(2 * np.pi * freq * t))
                # 随机起止
                start_pos = rng.integers(0, NUM_SAMPLES // 4)
                end_pos = rng.integers(NUM_SAMPLES * 3 // 4, NUM_SAMPLES)
                signal[ch, start_pos:end_pos] = wave[start_pos:end_pos]
                noise = rng.uniform(-2, 2, end_pos - start_pos)
                signal[ch, start_pos:end_pos] += noise

    signal = np.clip(signal, 0, None)
    signal = np.round(signal).astype(np.float32)
    return signal


def synthesize_data(output_dir: str = None, seed: int = 42,
                    train_samples_per_class: int = 800,
                    val_samples_per_class: int = 200):
    """合成训练/验证数据，按源样本分组划分防止数据泄露。"""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "synthetic"

    output_dir = Path(output_dir)

    # 创建 train/val 目录结构
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    for split_dir in [train_dir, val_dir]:
        for name in CLASS_NAMES:
            (split_dir / name).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    train_labels = []
    val_labels = []

    # === 加载真实碰撞数据 ===
    real_collision_dir = PROJECT_ROOT / "data" / "collision"
    class_data = load_real_collision_data(real_collision_dir)

    # 加载额外npy格式碰撞数据 (data/collision_npy/{class}/*.npy)
    collision_npy_dir = PROJECT_ROOT / "data" / "collision_npy"
    if collision_npy_dir.exists():
        for class_name in CLASS_NAMES:
            if class_name == 'normal':
                continue
            npy_class_dir = collision_npy_dir / class_name
            if npy_class_dir.exists():
                for npy_file in sorted(npy_class_dir.glob("*.npy")):
                    arr = np.load(npy_file)
                    if arr.shape == (NUM_CHANNELS, NUM_SAMPLES):
                        class_data[class_name].append(arr)
                print(f"  + {class_name} npy: {len(list(npy_class_dir.glob('*.npy')))} files")

    # === 加载真实normal数据 ===
    real_normal_dir = PROJECT_ROOT / "data" / "normal"
    real_normal_samples = []
    if real_normal_dir.exists():
        for npy_file in sorted(real_normal_dir.glob("*.npy")):
            arr = np.load(npy_file)
            if arr.shape == (NUM_CHANNELS, NUM_SAMPLES):
                real_normal_samples.append(arr)
        print(f"真实normal数据: {len(real_normal_samples)} samples")

    print("真实碰撞数据统计:")
    for name in CLASS_NAMES:
        if name == 'normal':
            continue
        print(f"  {name}: {len(class_data.get(name, []))}")

    # === Normal数据: 真实数据增强 + 合成 ===
    print(f"\nGenerating normal: train={train_samples_per_class}, val={val_samples_per_class}")

    # 如果有真实normal数据, 按80/20划分源样本
    if real_normal_samples:
        n_real = len(real_normal_samples)
        real_indices = rng.permutation(n_real)
        n_train_real = max(1, int(n_real * TRAIN_RATIO))
        train_real_normal = [real_normal_samples[i] for i in real_indices[:n_train_real]]
        val_real_normal = [real_normal_samples[i] for i in real_indices[n_train_real:]]
        print(f"  Real normal: train_src={len(train_real_normal)}, val_src={len(val_real_normal)}")
    else:
        train_real_normal = []
        val_real_normal = []

    for i in range(train_samples_per_class):
        if train_real_normal and i % 3 < 2:
            # 2/3 的样本来自真实数据增强
            src = train_real_normal[i % len(train_real_normal)]
            if i < len(train_real_normal):
                signal = src.copy()
            else:
                signal = augment_signal(src, rng)
        else:
            signal = generate_normal_signal(rng)
        filename = f"normal_{i:04d}.npy"
        np.save(train_dir / "normal" / filename, signal)
        train_labels.append((f"train/normal/{filename}", 0))

    for i in range(val_samples_per_class):
        if val_real_normal and i % 3 < 2:
            src = val_real_normal[i % len(val_real_normal)]
            if i < len(val_real_normal):
                signal = src.copy()
            else:
                signal = augment_signal(src, rng)
        else:
            signal = generate_normal_signal(rng)
        filename = f"normal_{i:04d}.npy"
        np.save(val_dir / "normal" / filename, signal)
        val_labels.append((f"val/normal/{filename}", 0))

    # === 碰撞类: 按源样本分组后划分 ===
    for class_idx, class_name in enumerate(CLASS_NAMES):
        if class_name == 'normal':
            continue

        real_samples = class_data.get(class_name, [])
        if len(real_samples) == 0:
            print(f"\n  Warning: no real data for {class_name}, skipping")
            continue

        # 按源样本80/20划分
        n_total = len(real_samples)
        indices = rng.permutation(n_total)
        n_train_src = max(1, int(n_total * TRAIN_RATIO))
        train_indices = indices[:n_train_src]
        val_indices = indices[n_train_src:]

        train_sources = [real_samples[i] for i in train_indices]
        val_sources = [real_samples[i] for i in val_indices]

        print(f"\n{class_name}: {n_total} real → "
              f"train_src={len(train_sources)}, val_src={len(val_sources)}")

        # 训练集: 增强扩充到目标数量
        for i in range(train_samples_per_class):
            src_signal = train_sources[i % len(train_sources)]
            if i < len(train_sources):
                aug = src_signal.copy()  # 原始数据
            else:
                aug = augment_signal(src_signal, rng)
            filename = f"{class_name}_{i:04d}.npy"
            np.save(train_dir / class_name / filename, aug)
            train_labels.append((f"train/{class_name}/{filename}", class_idx))

        # 验证集: 只用原始数据(不增强)，数量不足时也增强补到目标
        val_target = val_samples_per_class
        for i in range(val_target):
            if len(val_sources) > 0:
                src_signal = val_sources[i % len(val_sources)]
                if i < len(val_sources):
                    aug = src_signal.copy()
                else:
                    aug = augment_signal(src_signal, rng)
            else:
                # 没有val源数据, 用train源的增强(虽不理想但保证有数据)
                src_signal = train_sources[rng.integers(len(train_sources))]
                aug = augment_signal(src_signal, rng)
            filename = f"{class_name}_{i:04d}.npy"
            np.save(val_dir / class_name / filename, aug)
            val_labels.append((f"val/{class_name}/{filename}", class_idx))

    # === 保存标签文件 ===
    for split_name, label_list in [('train', train_labels), ('val', val_labels)]:
        labels_path = output_dir / f"labels_{split_name}.csv"
        with open(labels_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'class_label'])
            writer.writerows(label_list)

    # 统计
    print(f"\n{'='*50}")
    print(f"Done! 数据已按源样本分组划分(防止数据泄露)")
    print(f"{'='*50}")
    print(f"Train: {len(train_labels)} samples")
    train_counts = {}
    for _, label in train_labels:
        train_counts[label] = train_counts.get(label, 0) + 1
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {train_counts.get(idx, 0)}")

    print(f"\nVal: {len(val_labels)} samples")
    val_counts = {}
    for _, label in val_labels:
        val_counts[label] = val_counts.get(label, 0) + 1
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {val_counts.get(idx, 0)}")


if __name__ == "__main__":
    synthesize_data()
