"""导出模型为ONNX格式。"""

import sys
import yaml
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CollisionMLP


def export_onnx(config_path: str = None):
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # 加载模型
    model_path = PROJECT_ROOT / "outputs" / "best_model.pth"
    if not model_path.exists():
        print(f"Error: model not found at {model_path}")
        return

    model = CollisionMLP(
        input_dim=cfg['model']['input_dim'],
        hidden_dims=cfg['model']['hidden_dims']
    )
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 导出ONNX
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    onnx_path = output_dir / "model.onnx"

    dummy_input = torch.randn(1, cfg['model']['input_dim'])
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=['features'],
        output_names=['collision_logit'],
        dynamic_axes={'features': {0: 'batch'}, 'collision_logit': {0: 'batch'}},
        opset_version=11
    )

    print(f"ONNX model exported to: {onnx_path}")
    print(f"Model size: {onnx_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    export_onnx(config_path)
