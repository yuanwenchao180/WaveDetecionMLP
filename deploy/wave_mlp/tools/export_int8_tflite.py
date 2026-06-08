#!/usr/bin/env python3
"""Export the trained PyTorch MLP as full-int8 TFLite and C arrays."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Iterable

import numpy as np
import tensorflow as tf
import torch


ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import CollisionDataset  # noqa: E402


def build_keras_from_checkpoint(checkpoint_path: pathlib.Path) -> tuple[tf.keras.Model, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    model = tf.keras.Sequential(
        [
            tf.keras.layers.InputLayer(input_shape=(cfg["model"]["input_dim"],), name="features"),
            tf.keras.layers.Dense(cfg["model"]["hidden_dims"][0], activation="relu", name="dense0"),
            tf.keras.layers.Dense(cfg["model"]["hidden_dims"][1], activation="relu", name="dense1"),
            tf.keras.layers.Dense(cfg["model"]["output_dim"], name="logits"),
        ]
    )
    state = checkpoint["model_state_dict"]
    model.layers[0].set_weights(
        [state["net.0.weight"].numpy().T, state["net.0.bias"].numpy()]
    )
    model.layers[1].set_weights(
        [state["net.2.weight"].numpy().T, state["net.2.bias"].numpy()]
    )
    model.layers[2].set_weights(
        [state["net.4.weight"].numpy().T, state["net.4.bias"].numpy()]
    )
    return model, checkpoint


def load_representative_features(
    checkpoint: dict,
    max_samples: int,
) -> np.ndarray:
    cfg = checkpoint["config"]
    data_dir = ROOT / "data" / "synthetic" / "train"
    feat_mean = np.asarray(checkpoint["feat_mean"], dtype=np.float32)
    feat_std = np.asarray(checkpoint["feat_std"], dtype=np.float32)

    if data_dir.exists():
        dataset = CollisionDataset(
            [str(data_dir)],
            precompute_features=True,
            wavelet_level=cfg["features"]["wavelet"]["decomposition_level"],
            window_size=cfg["features"]["window_size"],
            window_count=cfg["features"]["window_count"],
        )
        features = []
        for raw_feature, _label in dataset.samples[:max_samples]:
            z = (np.asarray(raw_feature, dtype=np.float32) - feat_mean) / feat_std
            features.append(z.astype(np.float32))
        if features:
            return np.stack(features)

    rng = np.random.default_rng(42)
    return rng.normal(0.0, 1.0, size=(max_samples, cfg["model"]["input_dim"])).astype(np.float32)


def representative_dataset(features: np.ndarray) -> Iterable[list[np.ndarray]]:
    for row in features:
        yield [row[np.newaxis, :].astype(np.float32)]


def convert_float32(model: tf.keras.Model, out_path: pathlib.Path) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    return tflite_model


def convert_int8(model: tf.keras.Model, rep_features: np.ndarray, out_path: pathlib.Path) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(rep_features)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    return tflite_model


def format_bytes(data: bytes, cols: int = 12) -> str:
    lines = []
    for i in range(0, len(data), cols):
        chunk = data[i : i + cols]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    return "\n".join(lines)


def format_floats(values: np.ndarray, cols: int = 4) -> str:
    vals = [f"{float(v):.9e}f" for v in values.reshape(-1)]
    lines = []
    for i in range(0, len(vals), cols):
        lines.append("    " + ", ".join(vals[i : i + cols]) + ",")
    return "\n".join(lines)


def write_model_arrays(tflite_model: bytes, out_dir: pathlib.Path) -> None:
    h = out_dir / "model_data.h"
    cc = out_dir / "model_data.cc"
    h.write_text(
        """#ifndef WAVE_MLP_MODEL_DATA_H_
#define WAVE_MLP_MODEL_DATA_H_

#ifdef __cplusplus
extern "C" {
#endif

extern const unsigned char wave_mlp_tflite_model[];
extern const unsigned int wave_mlp_tflite_model_len;

#ifdef __cplusplus
}
#endif

#endif  // WAVE_MLP_MODEL_DATA_H_
""",
        encoding="utf-8",
    )
    cc.write_text(
        f"""#include "model_data.h"

const unsigned char wave_mlp_tflite_model[] = {{
{format_bytes(tflite_model)}
}};

const unsigned int wave_mlp_tflite_model_len = {len(tflite_model)}u;
""",
        encoding="utf-8",
    )


def write_mu_sigma(checkpoint: dict, out_dir: pathlib.Path) -> None:
    mean = np.asarray(checkpoint["feat_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feat_std"], dtype=np.float32)
    (out_dir / "mu_sigma.h").write_text(
        f"""#ifndef WAVE_MLP_MU_SIGMA_H_
#define WAVE_MLP_MU_SIGMA_H_

#define WAVE_MLP_MU_SIGMA_FEATURE_DIM {mean.size}

static const float wave_mlp_feature_mean[WAVE_MLP_MU_SIGMA_FEATURE_DIM] = {{
{format_floats(mean)}
}};

static const float wave_mlp_feature_std[WAVE_MLP_MU_SIGMA_FEATURE_DIM] = {{
{format_floats(std)}
}};

#endif  // WAVE_MLP_MU_SIGMA_H_
""",
        encoding="utf-8",
    )


def verify_tflite(model: tf.keras.Model, tflite_model: bytes, features: np.ndarray) -> None:
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    in_scale, in_zero = input_detail["quantization"]
    out_scale, out_zero = output_detail["quantization"]

    agree = 0
    max_abs_diff = 0.0
    n = min(len(features), 256)
    for row in features[:n]:
        fp_logits = model(row[np.newaxis, :], training=False).numpy()[0]
        q = np.round(row / in_scale + in_zero).astype(np.int32)
        q = np.clip(q, -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], q[np.newaxis, :])
        interpreter.invoke()
        q_out = interpreter.get_tensor(output_detail["index"])[0].astype(np.int32)
        int8_logits = (q_out - out_zero).astype(np.float32) * out_scale
        if int(np.argmax(fp_logits)) == int(np.argmax(int8_logits)):
            agree += 1
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(fp_logits - int8_logits))))

    print(f"[verify] argmax agreement: {agree}/{n} = {agree / max(n, 1):.3f}")
    print(f"[verify] max abs logit diff: {max_abs_diff:.6f}")
    print(f"[verify] input quantization: scale={in_scale:.9g}, zero_point={in_zero}")
    print(f"[verify] output quantization: scale={out_scale:.9g}, zero_point={out_zero}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=pathlib.Path, default=ROOT / "outputs" / "best_model.pth")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "deploy" / "wave_mlp" / "model")
    parser.add_argument("--max-calibration-samples", type=int, default=512)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, checkpoint = build_keras_from_checkpoint(args.checkpoint)
    rep_features = load_representative_features(checkpoint, args.max_calibration_samples)

    float_path = args.out_dir / "model_float32.tflite"
    int8_path = args.out_dir / "model_int8.tflite"
    convert_float32(model, float_path)
    int8_model = convert_int8(model, rep_features, int8_path)
    write_model_arrays(int8_model, args.out_dir)
    write_mu_sigma(checkpoint, args.out_dir)
    verify_tflite(model, int8_model, rep_features)

    print(f"[ok] float32 tflite: {float_path} ({float_path.stat().st_size} bytes)")
    print(f"[ok] int8 tflite: {int8_path} ({int8_path.stat().st_size} bytes)")
    print(f"[ok] C arrays: {args.out_dir / 'model_data.h'}, {args.out_dir / 'model_data.cc'}")
    print(f"[ok] normalization: {args.out_dir / 'mu_sigma.h'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
