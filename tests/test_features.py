"""特征工程单元测试。"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    haar_dwt_1level, haar_dwt_multilevel, band_energy,
    extract_time_features, extract_wavelet_features,
    extract_channel_features, extract_features,
    compute_channel_energies, locate_collision_channel
)


class TestHaarDWT:
    def test_1level_output_shape(self):
        signal = np.random.randn(1000).astype(np.float32)
        approx, detail = haar_dwt_1level(signal)
        assert len(approx) == 500
        assert len(detail) == 500

    def test_1level_energy_preservation(self):
        signal = np.random.randn(1000).astype(np.float32)
        approx, detail = haar_dwt_1level(signal)
        # Haar变换近似保能量
        original_energy = np.sum(signal ** 2)
        reconstructed_energy = 2 * (np.sum(approx ** 2) + np.sum(detail ** 2))
        assert abs(original_energy - reconstructed_energy) / original_energy < 0.01

    def test_multilevel_shapes(self):
        signal = np.random.randn(1000).astype(np.float32)
        details, approx = haar_dwt_multilevel(signal, level=3)
        assert len(details) == 3
        assert len(details[0]) == 500  # cD1
        assert len(details[1]) == 250  # cD2
        assert len(details[2]) == 125  # cD3
        assert len(approx) == 125       # cA3


class TestTimeFeatures:
    def test_output_shape(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats.shape == (4,)

    def test_rms_positive(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats[0] > 0  # RMS

    def test_peak_geq_rms(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert feats[1] >= feats[0]  # peak >= rms

    def test_zcr_range(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_time_features(channel_data)
        assert 0 <= feats[2] <= 1  # ZCR in [0, 1]

    def test_crest_factor_geq_1(self):
        channel_data = np.random.randn(1000).astype(np.float32) + 5  # offset to avoid zero
        feats = extract_time_features(channel_data)
        assert feats[3] >= 1.0  # crest_factor >= 1


class TestWaveletFeatures:
    def test_output_shape(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_wavelet_features(channel_data, level=3)
        assert feats.shape == (4,)

    def test_all_positive(self):
        channel_data = np.random.randn(1000).astype(np.float32)
        feats = extract_wavelet_features(channel_data, level=3)
        assert np.all(feats >= 0)


class TestExtractFeatures:
    def test_full_pipeline_shape(self):
        signal = np.random.randn(8, 1000).astype(np.float32)
        features = extract_features(signal)
        assert features.shape == (64,)
        assert features.dtype == np.float32

    def test_collision_signal_higher_energy(self):
        """碰撞通道应有更高特征值。"""
        signal = np.random.randn(8, 1000).astype(np.float32) * 0.01
        # 注入碰撞到通道3
        t = np.arange(800) / 10000
        signal[3, 200:] += 1.0 * np.exp(-50 * t) * np.sin(2 * np.pi * 1000 * t)

        features = extract_features(signal)
        # 通道3的RMS(index=3*8+0)应明显高于其他通道
        ch3_rms = features[3 * 8 + 0]
        other_rms = [features[ch * 8 + 0] for ch in range(8) if ch != 3]
        assert ch3_rms > max(other_rms) * 2


class TestChannelLocation:
    def test_locate_correct_channel(self):
        signal = np.random.randn(8, 1000).astype(np.float32) * 0.01
        # 注入碰撞到通道5
        t = np.arange(800) / 10000
        signal[5, 200:] += 1.5 * np.exp(-40 * t) * np.sin(2 * np.pi * 800 * t)

        channel = locate_collision_channel(signal)
        assert channel == 5

    def test_energies_shape(self):
        signal = np.random.randn(8, 1000).astype(np.float32)
        energies = compute_channel_energies(signal)
        assert energies.shape == (8,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
