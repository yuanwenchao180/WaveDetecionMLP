"""特征工程模块：从8通道×1000点原始信号中提取64维特征向量。

每通道提取8个特征：
- 时域(4): RMS, 峰值, 过零率, 峰值因子
- 小波(4): Haar DWT 3级分解各级能量(cD1, cD2, cD3, cA3)
"""

import numpy as np


def haar_dwt_1level(signal: np.ndarray):
    """单级Haar小波分解，返回(近似系数, 细节系数)。"""
    n = len(signal)
    # 截断为偶数长度
    n = n - (n % 2)
    s = signal[:n]
    approx = (s[0::2] + s[1::2]) / 2.0
    detail = (s[0::2] - s[1::2]) / 2.0
    return approx, detail


def haar_dwt_multilevel(signal: np.ndarray, level: int = 3):
    """多级Haar小波分解，返回[cD1, cD2, ..., cDn, cAn]。"""
    details = []
    approx = signal.copy()
    for _ in range(level):
        approx, detail = haar_dwt_1level(approx)
        details.append(detail)
    return details, approx


def band_energy(coeffs: np.ndarray) -> float:
    """计算系数的能量（均方值）。"""
    return float(np.mean(coeffs ** 2))


def extract_time_features(channel_data: np.ndarray) -> np.ndarray:
    """提取单通道时域特征: [rms, peak, zcr, crest_factor]。"""
    rms = float(np.sqrt(np.mean(channel_data ** 2)))
    peak = float(np.max(np.abs(channel_data)))
    # 过零率
    signs = np.sign(channel_data)
    zcr = float(np.sum(np.abs(np.diff(signs)) > 0)) / len(channel_data)
    # 峰值因子
    crest_factor = peak / rms if rms > 1e-10 else 0.0
    return np.array([rms, peak, zcr, crest_factor], dtype=np.float32)


def extract_wavelet_features(channel_data: np.ndarray, level: int = 3) -> np.ndarray:
    """提取单通道小波特征: [cD1_energy, cD2_energy, cD3_energy, cA3_energy]。"""
    details, approx = haar_dwt_multilevel(channel_data, level)
    energies = [band_energy(d) for d in details]
    energies.append(band_energy(approx))
    return np.array(energies, dtype=np.float32)


def extract_channel_features(channel_data: np.ndarray, level: int = 3) -> np.ndarray:
    """提取单通道全部特征(8维): 时域4 + 小波4。"""
    time_feats = extract_time_features(channel_data)
    wavelet_feats = extract_wavelet_features(channel_data, level)
    return np.concatenate([time_feats, wavelet_feats])


def extract_features(signal: np.ndarray, level: int = 3) -> np.ndarray:
    """从8通道信号中提取完整特征向量(64维)。

    Args:
        signal: shape (8, 1000) 的原始信号数组
        level: 小波分解级数

    Returns:
        shape (64,) 的特征向量
    """
    assert signal.shape[0] == 8, f"Expected 8 channels, got {signal.shape[0]}"
    features = []
    for ch in range(8):
        ch_feats = extract_channel_features(signal[ch], level)
        features.append(ch_feats)
    return np.concatenate(features).astype(np.float32)


def compute_channel_energies(signal: np.ndarray) -> np.ndarray:
    """计算各通道能量，用于碰撞通道定位(argmax)。

    Args:
        signal: shape (8, 1000)

    Returns:
        shape (8,) 各通道能量
    """
    return np.array([np.sum(signal[ch] ** 2) for ch in range(signal.shape[0])],
                    dtype=np.float32)


def locate_collision_channel(signal: np.ndarray) -> int:
    """定位碰撞通道：返回能量最大的通道编号。"""
    energies = compute_channel_energies(signal)
    return int(np.argmax(energies))
