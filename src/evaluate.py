"""评估脚本：6分类 + 推理二分类映射评估。

输出指标:
- 6分类: Accuracy, per-class Precision/Recall/F1, 混淆矩阵
- 推理二分类: 碰撞/非碰撞的 Accuracy, Precision, Recall, F1
- 推理延迟统计
"""

import sys
import time
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP
from src.dataset import CollisionDataset, CLASS_NAMES, NUM_CLASSES


def load_model(model_path: str, cfg: dict) -> CollisionMLP:
    model = CollisionMLP(
        input_dim=cfg['model']['input_dim'],
        hidden_dims=cfg['model']['hidden_dims'],
        output_dim=cfg['model']['output_dim'],
    )
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint


def evaluate(config_path: str = None):
    # 加载配置
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = cfg['training']['random_seed']
    torch.manual_seed(seed)

    # 加载验证集(使用预划分的val目录)
    val_dirs = [
        str(PROJECT_ROOT / "data" / "synthetic" / "val"),
    ]
    dataset = CollisionDataset(
        val_dirs,
        precompute_features=True,
        wavelet_level=cfg['features']['wavelet']['decomposition_level'],
        window_size=cfg['features']['window_size'],
        window_count=cfg['features']['window_count'],
    )

    # 加载模型
    model_path = PROJECT_ROOT / "outputs" / "best_model.pth"
    if not model_path.exists():
        print(f"Error: model not found at {model_path}")
        print("Please run train.py first.")
        return
    model, checkpoint = load_model(str(model_path), cfg)

    # 应用特征标准化(从训练集计算的参数)
    if 'feat_mean' in checkpoint and 'feat_std' in checkpoint:
        dataset.set_normalization(checkpoint['feat_mean'], checkpoint['feat_std'])

    collision_classes = cfg['data']['collision_classes']
    threshold = cfg['inference']['collision_threshold']

    print("=" * 60)
    print("碰撞检测MLP评估报告 (6分类)")
    print("=" * 60)
    print(f"模型参数量: {model.count_parameters()}")
    print(f"评估样本数: {len(dataset)}")
    print(f"碰撞类别: {[CLASS_NAMES[i] for i in collision_classes]}")
    print(f"非碰撞类别: {[CLASS_NAMES[i] for i in range(NUM_CLASSES) if i not in collision_classes]}")
    print()

    # === 6分类评估 ===
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for i in range(len(dataset)):
            features, label = dataset[i]
            logits = model(features.unsqueeze(0))
            pred = torch.argmax(logits, dim=1).item()
            all_labels.append(label.item())
            all_preds.append(pred)

    # --- 6分类指标 ---
    print("-" * 60)
    print("【6分类评估】")
    print("-" * 60)
    acc = accuracy_score(all_labels, all_preds)
    print(f"  Overall Accuracy: {acc:.4f}")
    print()
    print("  Per-class Report:")
    print(classification_report(
        all_labels, all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))
    print("  混淆矩阵:")
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    header = "         " + "  ".join(f"{n:>7s}" for n in CLASS_NAMES)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:7d}" for v in row)
        print(f"  {CLASS_NAMES[i]:>7s}  {row_str}")
    print()

    # --- 推理二分类映射评估 ---
    print("-" * 60)
    print("【推理二分类映射 (碰撞/非碰撞)】")
    print("-" * 60)
    binary_labels = [1 if l in collision_classes else 0 for l in all_labels]
    binary_preds = [1 if p in collision_classes else 0 for p in all_preds]

    b_acc = accuracy_score(binary_labels, binary_preds)
    b_prec = precision_score(binary_labels, binary_preds, zero_division=0)
    b_rec = recall_score(binary_labels, binary_preds, zero_division=0)
    b_f1 = f1_score(binary_labels, binary_preds, zero_division=0)

    print(f"  Accuracy:  {b_acc:.4f}")
    print(f"  Precision: {b_prec:.4f}")
    print(f"  Recall:    {b_rec:.4f}")
    print(f"  F1-Score:  {b_f1:.4f}")
    print()
    b_cm = confusion_matrix(binary_labels, binary_preds)
    print("  混淆矩阵 (行=真实, 列=预测):")
    print(f"              Pred=非碰撞  Pred=碰撞")
    print(f"    True=非碰撞    {b_cm[0][0]:5d}      {b_cm[0][1]:5d}")
    print(f"    True=碰撞      {b_cm[1][0]:5d}      {b_cm[1][1]:5d}")
    print()

    # --- 推理延迟 ---
    print("-" * 60)
    print("【推理延迟】")
    print("-" * 60)
    dummy_input = torch.randn(1, cfg['model']['input_dim'])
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
