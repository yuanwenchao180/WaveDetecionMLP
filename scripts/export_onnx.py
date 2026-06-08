"""导出模型为ONNX格式并进行INT8量化。"""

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
        hidden_dims=cfg['model']['hidden_dims'],
        output_dim=cfg['model']['output_dim'],
    )
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 导出ONNX (float32)
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    onnx_path = output_dir / "model.onnx"

    dummy_input = torch.randn(1, cfg['model']['input_dim'])
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=['features'],
        output_names=['class_logits'],
        dynamic_axes={'features': {0: 'batch'}, 'class_logits': {0: 'batch'}},
        opset_version=11
    )

    fp32_size = onnx_path.stat().st_size / 1024
    print(f"ONNX (float32) exported to: {onnx_path}")
    print(f"  Size: {fp32_size:.1f} KB")

    # INT8 动态量化
    quantized_path = output_dir / "model_int8.onnx"
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            str(onnx_path),
            str(quantized_path),
            weight_type=QuantType.QUInt8,
        )
        int8_size = quantized_path.stat().st_size / 1024
        print(f"\nONNX (INT8 quantized) exported to: {quantized_path}")
        print(f"  Size: {int8_size:.1f} KB")

        max_size = cfg['export']['max_size_kb']
        if int8_size <= max_size:
            print(f"  ✓ 满足大小约束 ({int8_size:.1f} KB <= {max_size} KB)")
        else:
            print(f"  ✗ 超过大小约束 ({int8_size:.1f} KB > {max_size} KB)")
    except ImportError:
        print("\nWarning: onnxruntime not installed, skipping INT8 quantization")
        print("  Install with: pip install onnxruntime")

    # 验证推理一致性
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(str(quantized_path) if quantized_path.exists() else str(onnx_path))
        test_input = np.random.randn(1, cfg['model']['input_dim']).astype(np.float32)

        # PyTorch推理
        with torch.no_grad():
            pt_output = model(torch.tensor(test_input)).numpy()

        # ONNX推理
        ort_output = sess.run(None, {'features': test_input})[0]

        max_diff = np.max(np.abs(pt_output - ort_output))
        print(f"\n推理一致性验证: max_diff = {max_diff:.6f}")
        if max_diff < 0.1:
            print("  ✓ 推理结果一致")
        else:
            print("  ⚠ 量化后存在较大偏差(INT8预期行为)")
    except ImportError:
        pass


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    export_onnx(config_path)
