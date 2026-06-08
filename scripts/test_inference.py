"""测试推理脚本：加载test.xlsx，按8000点分组，逐组推理检测碰撞。"""

import sys
import numpy as np
import torch
import openpyxl
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP
from src.features import extract_features
from src.dataset import CLASS_NAMES

# 加载模型
checkpoint = torch.load(
    PROJECT_ROOT / "outputs" / "best_model.pth",
    map_location="cpu", weights_only=False
)
cfg = checkpoint["config"]
model = CollisionMLP(
    input_dim=cfg["model"]["input_dim"],
    hidden_dims=cfg["model"]["hidden_dims"],
    output_dim=cfg["model"]["output_dim"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

feat_mean = checkpoint["feat_mean"]
feat_std = checkpoint["feat_std"]

# 读取xlsx
if len(sys.argv) > 1:
    test_file = Path(sys.argv[1])
else:
    test_file = PROJECT_ROOT / "data" / "test" / "test.xlsx"
print(f"Loading {test_file}...")
wb = openpyxl.load_workbook(test_file, read_only=True, data_only=True)
ws = wb.active
data = []
for i, row in enumerate(ws.iter_rows(values_only=True)):
    if i == 0:
        continue  # skip header
    data.append([float(v) if v is not None else 0.0 for v in row])
wb.close()

data = np.array(data, dtype=np.float32)  # (N, 8)
print(f"Data shape: {data.shape}")

# 分组
group_size = 8000
n_groups = len(data) // group_size
remainder = len(data) % group_size
print(f"Total groups: {n_groups} (discarding last {remainder} rows)\n")

# 推理
collision_count = 0
collision_classes = [1, 2, 4, 5]  # bike, cone, dummy, tire

header = f"{'Group':>6} | {'Prediction':>10} | {'ClassID':>7} | Collision?"
print(header)
print("-" * len(header))

for g in range(n_groups):
    segment = data[g * group_size: (g + 1) * group_size]  # (8000, 8)
    signal = segment.T  # (8, 8000)

    # 提取特征
    features = extract_features(signal)
    features_tensor = torch.tensor(features, dtype=torch.float32)

    # 标准化
    features_tensor = (features_tensor - feat_mean) / feat_std

    # 推理
    with torch.no_grad():
        logits = model(features_tensor.unsqueeze(0))
        pred_class = torch.argmax(logits, dim=1).item()

    is_collision = pred_class in collision_classes
    if is_collision:
        collision_count += 1

    marker = "  <<<" if is_collision else ""
    print(f"{g+1:>6} | {CLASS_NAMES[pred_class]:>10} | {pred_class:>7} | {is_collision}{marker}")

print(f"\n{'=' * 50}")
print(f"总组数: {n_groups}")
print(f"碰撞次数: {collision_count}")
print(f"非碰撞次数: {n_groups - collision_count}")
