"""特征工程单元测试（8000点窗口化版本）。"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    extract_time_features, extract_channel_features, extract_window_features,
    extract_features,
    WINDOW_SIZE, WINDOW_COUNT, NUM_CHANNELS, FEATURES_PER_CHANNEL,
    ENERGY_RIGHT_SHIFT
)


class TestTimeFeatures:
    def test_output_shape(self):
        channel_data = np.random.randn(800).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats.shape == (3,)

    def test_energy_positive(self):
        channel_data = (np.random.rand(800) * 100).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats[0] > 0  # energy

    def test_energy_uses_uint32_safe_shift(self):
        channel_data = np.ones(800, dtype=np.float32) * 4095
        feats = extract_time_features(channel_data)
        expected = 800 * float((4095 >> ENERGY_RIGHT_SHIFT) ** 2)
        assert feats[0] == np.float32(expected)
        assert expected < float(np.iinfo(np.uint32).max)

    def test_peak_positive(self):
        channel_data = np.random.randn(800).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats[1] > 0  # peak

    def test_max_gradient_zero_signal(self):
        """全零信号的max_gradient应为0。"""
        channel_data = np.zeros(800, dtype=np.float32)
        feats = extract_time_features(channel_data)
        assert feats[2] == 0.0

    def test_max_gradient_constant_signal(self):
        """恒定信号的max_gradient应为0。"""
        channel_data = np.ones(800, dtype=np.float32) * 100
        feats = extract_time_features(channel_data)
        assert feats[2] == 0.0

    def test_max_gradient_step_signal(self):
        """阶跃信号的max_gradient应反映最大相邻差。"""
        channel_data = np.zeros(800, dtype=np.float32)
        channel_data[400:] = 100.0
        feats = extract_time_features(channel_data)
        assert feats[2] == 100.0


class TestChannelFeatures:
    def test_channel_shape(self):
        channel_data = np.random.randn(800).astype(np.float32)
        feats = extract_channel_features(channel_data)
        assert feats.shape == (3,)


class TestWindowFeatures:
    def test_window_shape(self):
        window = np.random.randn(8, 800).astype(np.float32)
        feats = extract_window_features(window)
        assert feats.shape == (24,)
        assert feats.dtype == np.float32


class TestExtractFeatures:
    def test_full_pipeline_shape(self):
        signal = np.random.randn(8, 8000).astype(np.float32)
        features = extract_features(signal)
        assert features.shape == (240,)
        assert features.dtype == np.float32

    def test_window_count_matches(self):
        """验证240维 = 10窗口 × 8通道 × 3特征。"""
        assert WINDOW_SIZE == 800
        assert WINDOW_COUNT == 10
        assert NUM_CHANNELS == 8
        assert FEATURES_PER_CHANNEL == 3
        assert WINDOW_COUNT * NUM_CHANNELS * FEATURES_PER_CHANNEL == 240

    def test_windowing_correctness(self):
        """验证窗口切分的正确性：不同窗口应产生不同特征。"""
        signal = np.zeros((8, 8000), dtype=np.float32)
        # 只在第5个窗口(index=4, 即3200-4000)注入信号
        signal[0, 3200:4000] = 100.0 + 100.0 * np.sin(np.arange(800) * 0.1)

        features = extract_features(signal)
        # 第5个窗口的通道0的energy应远大于其他窗口
        # 窗口4 -> offset = 4 * 24 = 96, 通道0 offset = 0, energy is index 0
        win4_ch0_energy = features[4 * 24 + 0 * 3 + 0]
        win0_ch0_energy = features[0 * 24 + 0 * 3 + 0]
        assert win4_ch0_energy > win0_ch0_energy + 1

    def test_collision_signal_detection(self):
        """碰撞信号应产生显著不同的特征。"""
        normal = np.random.randn(8, 8000).astype(np.float32) * 0.01
        collision = normal.copy()
        # 在通道3第2个窗口注入碰撞脉冲
        t = np.arange(800) / 10000
        collision[3, 800:1600] += 5.0 * np.exp(-50 * t) * np.sin(2 * np.pi * 1000 * t)

        feat_normal = extract_features(normal)
        feat_collision = extract_features(collision)

        # 窗口1通道3的energy
        idx = 1 * 24 + 3 * 3 + 0  # win1, ch3, energy
        assert feat_collision[idx] > feat_normal[idx] * 5

    def test_assertion_on_wrong_channels(self):
        """通道数不对应该报错。"""
        signal = np.random.randn(4, 8000).astype(np.float32)
        with pytest.raises(AssertionError):
            extract_features(signal)

    def test_assertion_on_short_signal(self):
        """信号长度不足应该报错。"""
        signal = np.random.randn(8, 4000).astype(np.float32)
        with pytest.raises(AssertionError):
            extract_features(signal)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
