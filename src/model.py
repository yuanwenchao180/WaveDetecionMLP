"""MLP碰撞检测模型：6分类(normal/bike/cone/scratch/dummy/tire)。

训练时6分类，推理时将指定类映射为碰撞/非碰撞二分类。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# 默认推理映射: normal(0)+scratch(3)=非碰撞, bike(1)+cone(2)+dummy(4)+tire(5)=碰撞
DEFAULT_COLLISION_CLASSES = [1, 2, 4, 5]


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss for imbalanced classification."""

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # per-class weights, shape (num_classes,)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class CollisionMLP(nn.Module):
    """轻量MLP 6分类模型。

    默认结构: Input(240) → Linear(240,8) → ReLU → Linear(8,4) → ReLU → Linear(4,6)
    """

    def __init__(self, input_dim: int = 240, hidden_dims: list = None, output_dim: int = 6):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [8, 4]

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回6分类logits，shape: (batch, 6)。"""
        return self.net(x)

    def predict_class(self, x: torch.Tensor) -> torch.Tensor:
        """返回预测类别索引，shape: (batch,)。"""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

    def predict_collision(self, x: torch.Tensor,
                          collision_classes: list = None) -> torch.Tensor:
        """推理时二分类: 返回碰撞概率，shape: (batch,)。

        将collision_classes对应类别的softmax概率求和作为碰撞概率。
        """
        if collision_classes is None:
            collision_classes = DEFAULT_COLLISION_CLASSES
        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        collision_prob = probs[:, collision_classes].sum(dim=1)
        return collision_prob

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
