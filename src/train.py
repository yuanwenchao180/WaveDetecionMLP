"""训练脚本：碰撞检测MLP 6分类训练。"""

import sys
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP, MultiClassFocalLoss
from src.dataset import CollisionDataset, NUM_CLASSES


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_class_weights(dataset, num_classes: int) -> torch.Tensor:
    """根据数据集中各类样本数量计算类别权重(inverse frequency)。"""
    class_counts = np.zeros(num_classes)
    for i in range(len(dataset)):
        _, label = dataset[i]
        class_counts[label.item()] += 1

    total = class_counts.sum()
    weights = total / (num_classes * class_counts + 1e-6)
    return torch.tensor(weights, dtype=torch.float32)


def train(config_path: str = None):
    cfg = load_config(config_path)
    seed = cfg['training']['random_seed']
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 数据加载: 使用预划分的train/val目录
    train_dirs = [
        str(PROJECT_ROOT / "data" / "synthetic" / "train"),
    ]
    val_dirs = [
        str(PROJECT_ROOT / "data" / "synthetic" / "val"),
    ]

    train_dataset = CollisionDataset(
        train_dirs,
        precompute_features=True,
        wavelet_level=cfg['features']['wavelet']['decomposition_level'],
        window_size=cfg['features']['window_size'],
        window_count=cfg['features']['window_count'],
    )
    val_dataset = CollisionDataset(
        val_dirs,
        precompute_features=True,
        wavelet_level=cfg['features']['wavelet']['decomposition_level'],
        window_size=cfg['features']['window_size'],
        window_count=cfg['features']['window_count'],
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # 统计各类样本数
    class_names = cfg['data']['classes']
    for split_name, ds in [("Train", train_dataset), ("Val", val_dataset)]:
        class_counts = np.zeros(NUM_CLASSES, dtype=int)
        for i in range(len(ds)):
            _, label = ds[i]
            class_counts[label.item()] += 1
        print(f"  {split_name}: " + ", ".join(f"{class_names[i]}={class_counts[i]}" for i in range(NUM_CLASSES)))

    # 特征标准化: 只在训练集上计算
    feat_mean, feat_std = train_dataset.compute_normalization()
    val_dataset.set_normalization(feat_mean, feat_std)
    print(f"Feature normalization (from train only): "
          f"mean range [{feat_mean.min():.2f}, {feat_mean.max():.2f}], "
          f"std range [{feat_std.min():.4f}, {feat_std.max():.2f}]")

    train_loader = DataLoader(train_dataset, batch_size=cfg['training']['batch_size'],
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg['training']['batch_size'],
                            shuffle=False, num_workers=0)

    # 模型
    model = CollisionMLP(
        input_dim=cfg['model']['input_dim'],
        hidden_dims=cfg['model']['hidden_dims'],
        output_dim=cfg['model']['output_dim'],
    )
    print(f"Model parameters: {model.count_parameters()}")

    # Focal Loss + 类别权重
    class_weights = compute_class_weights(train_dataset, NUM_CLASSES)
    print(f"Class weights: {class_weights.numpy()}")
    focal_gamma = cfg['training'].get('focal_gamma', 2.0)
    loss_fn = MultiClassFocalLoss(gamma=focal_gamma, alpha=class_weights)
    print(f"Loss: Focal Loss (gamma={focal_gamma})")

    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['training']['learning_rate'],
        weight_decay=cfg['training']['weight_decay']
    )

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min',
        patience=cfg['training'].get('scheduler_patience', 10),
        factor=cfg['training'].get('scheduler_factor', 0.5),
        min_lr=1e-6
    )

    # 训练循环
    epochs = cfg['training']['epochs']
    patience = cfg['training']['early_stopping_patience']
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for features, labels in train_loader:
            logits = model(features)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * features.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += features.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for features, labels in val_loader:
                logits = model(features)
                loss = loss_fn(logits, labels)

                val_loss += loss.item() * features.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += features.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        # 学习率衰减
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                  f"LR: {current_lr:.6f}")

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # 保存最佳模型 + 归一化参数
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model_path = output_dir / "best_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'val_loss': best_val_loss,
        'feat_mean': feat_mean,
        'feat_std': feat_std,
    }, model_path)
    print(f"\nBest model saved to {model_path}")
    print(f"Best val loss: {best_val_loss:.4f}")

    # === 训练完成后: 输出各分类详细指标 ===
    collision_classes = cfg['data']['collision_classes']

    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for features, labels in val_loader:
            logits = model(features)
            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.numpy().tolist())

    print("\n" + "=" * 60)
    print("【训练阶段 - 验证集6分类评估】")
    print("=" * 60)
    print(classification_report(
        all_labels, all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    ))

    # 推理二分类映射
    binary_labels = [1 if l in collision_classes else 0 for l in all_labels]
    binary_preds = [1 if p in collision_classes else 0 for p in all_preds]
    print("-" * 60)
    print("【训练阶段 - 推理二分类映射 (碰撞/非碰撞)】")
    print("-" * 60)
    print(classification_report(
        binary_labels, binary_preds,
        target_names=['非碰撞(normal+scratch)', '碰撞(bike+cone+dummy+tire)'],
        zero_division=0
    ))

    return model, cfg


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    train(config_path)
