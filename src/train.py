"""训练脚本：碰撞检测MLP训练。"""

import sys
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP, FocalLoss
from src.dataset import CollisionDataset


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_loss_fn(cfg: dict):
    loss_type = cfg['training']['loss_type']
    if loss_type == 'focal':
        return FocalLoss(
            gamma=cfg['training']['focal_gamma'],
            alpha=cfg['training']['focal_alpha']
        )
    elif loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def train(config_path: str = None):
    cfg = load_config(config_path)
    seed = cfg['training']['random_seed']
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 数据加载
    data_dirs = [
        str(PROJECT_ROOT / "data" / "synthetic"),
        str(PROJECT_ROOT / "data" / "collision"),
        str(PROJECT_ROOT / "data" / "normal"),
    ]
    dataset = CollisionDataset(data_dirs, precompute_features=True,
                               wavelet_level=cfg['features']['wavelet']['decomposition_level'])

    print(f"Total samples: {len(dataset)}")

    # 划分训练/验证集
    train_ratio = cfg['training']['train_ratio']
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    print(f"Train: {train_size}, Val: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=cfg['training']['batch_size'],
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg['training']['batch_size'],
                            shuffle=False, num_workers=0)

    # 模型
    model = CollisionMLP(
        input_dim=cfg['model']['input_dim'],
        hidden_dims=cfg['model']['hidden_dims']
    )
    print(f"Model parameters: {model.count_parameters()}")

    # 优化器 & Loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['training']['learning_rate'],
        weight_decay=cfg['training']['weight_decay']
    )
    loss_fn = get_loss_fn(cfg)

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

        for features, labels, _ in train_loader:
            labels = labels.unsqueeze(1)  # (B, 1)
            logits = model(features)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * features.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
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
            for features, labels, _ in val_loader:
                labels = labels.unsqueeze(1)
                logits = model(features)
                loss = loss_fn(logits, labels)

                val_loss += loss.item() * features.size(0)
                preds = (torch.sigmoid(logits) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += features.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        # 打印进度
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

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

    # 保存最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model_path = output_dir / "best_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'val_loss': best_val_loss,
    }, model_path)
    print(f"\nBest model saved to {model_path}")
    print(f"Best val loss: {best_val_loss:.4f}")

    return model, cfg


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    train(config_path)
