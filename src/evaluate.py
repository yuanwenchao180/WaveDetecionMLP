"""评估脚本：碰撞检测 + 通道定位评估。

输出指标:
- 碰撞检测: Accuracy, Precision, Recall, F1, 混淆矩阵
- 通道定位(碰撞样本): argmax(energy)准确率
- 推理延迟统计
"""

import sys
import time
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP
from src.dataset import CollisionDataset
from src.features import locate_collision_channel, extract_features


def load_model(model_path: str, cfg: dict) -> CollisionMLP:
    model = CollisionMLP(
        input_dim=cfg['model']['input_dim'],
        hidden_dims=cfg['model']['hidden_dims']
    )
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def evaluate(config_path: str = None):
    # 加载配置
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = cfg['training']['random_seed']
    torch.manual_seed(seed)

    # 加载数据
    data_dirs = [
        str(PROJECT_ROOT / "data" / "synthetic"),
        str(PROJECT_ROOT / "data" / "collision"),
        str(PROJECT_ROOT / "data" / "normal"),
    ]
    dataset = CollisionDataset(data_dirs, precompute_features=True,
                               wavelet_level=cfg['features']['wavelet']['decomposition_level'])

    # 使用与训练相同的划分获取验证集
    train_ratio = cfg['training']['train_ratio']
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    _, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    # 加载模型
    model_path = PROJECT_ROOT / "outputs" / "best_model.pth"
    if not model_path.exists():
        print(f"Error: model not found at {model_path}")
        print("Please run train.py first.")
        return
    model = load_model(str(model_path), cfg)
    threshold = cfg['inference']['collision_threshold']

    print("=" * 60)
    print("碰撞检测MLP评估报告")
    print("=" * 60)
    print(f"模型参数量: {model.count_parameters()}")
    print(f"评估样本数: {len(val_dataset)}")
    print(f"碰撞阈值: {threshold}")
    print()

    # === 碰撞检测评估 ===
    all_labels = []
    all_preds = []
    all_probs = []
    all_channels_true = []
    all_channels_pred = []

    # 加载不预计算特征的数据集，用于通道定位
    raw_dataset = CollisionDataset(data_dirs, precompute_features=False,
                                   wavelet_level=cfg['features']['wavelet']['decomposition_level'])
    _, raw_val_indices = random_split(
        raw_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    raw_val_indices = raw_val_indices.indices

    with torch.no_grad():
        for i in range(len(val_dataset)):
            features, collision_label, channel_label = val_dataset[i]
            logit = model(features.unsqueeze(0))
            prob = torch.sigmoid(logit).item()
            pred = 1 if prob > threshold else 0

            all_labels.append(int(collision_label.item()))
            all_preds.append(pred)
            all_probs.append(prob)

            # 通道定位评估（仅碰撞样本）
            if int(collision_label.item()) == 1 and int(channel_label.item()) >= 0:
                raw_signal_data = raw_dataset.samples[raw_val_indices[i]][0]
                pred_channel = locate_collision_channel(raw_signal_data)
                all_channels_true.append(int(channel_label.item()))
                all_channels_pred.append(pred_channel)

    # --- 碰撞检测指标 ---
    print("-" * 60)
    print("【碰撞检测 (二分类)】")
    print("-" * 60)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print()
    print("  混淆矩阵 (行=真实, 列=预测):")
    cm = confusion_matrix(all_labels, all_preds)
    print(f"              Pred=0  Pred=1")
    print(f"    True=0    {cm[0][0]:5d}   {cm[0][1]:5d}")
    print(f"    True=1    {cm[1][0]:5d}   {cm[1][1]:5d}")
    print()

    # --- 通道定位评估 ---
    if all_channels_true:
        print("-" * 60)
        print("【通道定位 (能量argmax规则, 仅碰撞样本)】")
        print("-" * 60)
        ch_acc = accuracy_score(all_channels_true, all_channels_pred)
        print(f"  通道定位准确率: {ch_acc:.4f} ({sum(1 for t, p in zip(all_channels_true, all_channels_pred) if t == p)}/{len(all_channels_true)})")
        print()
        print("  逐通道详情:")
        print(classification_report(
            all_channels_true, all_channels_pred,
            labels=list(range(8)),
            target_names=[f"Ch{i}" for i in range(8)],
            zero_division=0
        ))

    # --- 推理延迟 ---
    print("-" * 60)
    print("【推理延迟】")
    print("-" * 60)
    dummy_input = torch.randn(1, cfg['model']['input_dim'])
    # Warmup
    for _ in range(100):
        model(dummy_input)

    latencies = []
    for _ in range(1000):
        t0 = time.perf_counter()
        model(dummy_input)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    print(f"  Mean:   {latencies.mean():.3f} ms")
    print(f"  Median: {np.median(latencies):.3f} ms")
    print(f"  P95:    {np.percentile(latencies, 95):.3f} ms")
    print(f"  P99:    {np.percentile(latencies, 99):.3f} ms")
    print()
    print("=" * 60)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate(config_path)
