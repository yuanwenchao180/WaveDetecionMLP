"""特征工程模块：从8通道×8000点原始信号中提取240维时域特征向量。

信号切分为10个80ms窗口(每窗口800点)，每窗口每通道提取3个时域特征：
- Energy(绝对能量), Peak(峰值), MaxGradient(最大梯度)

总特征维度: 10 windows × 8 channels × 3 features = 240
"""

import numpy as np


# --- 常量 ---
WINDOW_SIZE = 800       # 80ms × 10kHz
WINDOW_COUNT = 10       # 800ms / 80ms
NUM_CHANNELS = 8
FEATURES_PER_CHANNEL = 3
ENERGY_RIGHT_SHIFT = 1


def extract_time_features(channel_data: np.ndarray) -> np.ndarray:
    """提取单通道时域特征: [energy, peak, max_gradient]。

    - energy: 缩放能量 sum((floor(x / 2))^2)，uint32安全且碰撞信号远高于正常
    - peak: 最大幅值，碰撞通常>100，正常<50
    - max_gradient: 最大梯度 max|diff(x)|，碰撞有极陡上升沿，持续活动变化平缓
    """
    clipped = np.clip(channel_data, 0, 65535).astype(np.uint16)
    scaled = (clipped >> ENERGY_RIGHT_SHIFT).astype(np.uint32)
    energy = float(np.sum(scaled.astype(np.uint64) * scaled.astype(np.uint64)))
    peak = float(np.max(np.abs(channel_data)))

    n = len(channel_data)
    if n > 1:
        max_gradient = float(np.max(np.abs(np.diff(channel_data))))
    else:
        max_gradient = 0.0

    return np.array([energy, peak, max_gradient], dtype=np.float32)


def extract_channel_features(channel_data: np.ndarray, level: int = 3) -> np.ndarray:
    """提取单通道全部特征(3维): 时域3。"""
    return extract_time_features(channel_data)


def extract_window_features(signal_window: np.ndarray, level: int = 3) -> np.ndarray:
    """提取单个窗口的全部通道特征(24维): 8通道 × 3特征。

    Args:
        signal_window: shape (8, window_size) 的单窗口信号
        level: 保留参数用于兼容旧调用，纯时域方案中不使用

    Returns:
        shape (24,) 的特征向量
    """
    features = []
    for ch in range(signal_window.shape[0]):
        ch_feats = extract_channel_features(signal_window[ch], level)
        features.append(ch_feats)
    return np.concatenate(features).astype(np.float32)


def extract_features(signal: np.ndarray, level: int = 3,
                     window_size: int = WINDOW_SIZE,
                     window_count: int = WINDOW_COUNT) -> np.ndarray:
    """从8通道信号中提取完整特征向量(240维)。

    将信号按窗口切分，每窗口提取24维特征(8通道×3特征)，拼接为240维。

    Args:
        signal: shape (8, 8000) 的原始信号数组
        level: 保留参数用于兼容旧调用，纯时域方案中不使用
        window_size: 每窗口采样点数 (default 800)
        window_count: 窗口数量 (default 10)

    Returns:
        shape (240,) 的特征向量
    """
    assert signal.shape[0] == NUM_CHANNELS, f"Expected {NUM_CHANNELS} channels, got {signal.shape[0]}"
    expected_samples = window_size * window_count
    assert signal.shape[1] >= expected_samples, \
        f"Expected at least {expected_samples} samples, got {signal.shape[1]}"

    all_features = []
    for w in range(window_count):
        start = w * window_size
        end = start + window_size
        window_data = signal[:, start:end]  # (8, window_size)
        window_feats = extract_window_features(window_data, level)
        all_features.append(window_feats)

    return np.concatenate(all_features).astype(np.float32)
