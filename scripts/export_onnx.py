#!/usr/bin/env python3
"""Export a promptscan model to FP32 ONNX (and optionally dynamic INT8 ONNX).

  uv run --extra onnx python scripts/export_onnx.py models/release

Writes models/onnx-fp32/ (plus models/onnx-int8/ with --int8). Each holds
model.onnx with the source config and tokenizer, so `--model DIR` or
`PROMPTSCAN_MODEL=DIR` loads it through ONNX Runtime. Check quality with
scripts/eval_suite.py before use; dynamic INT8 failed the quality gate.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument(
        "--int8",
        action="store_true",
        help="also write models/onnx-int8 (experimental; fails quality gate)",
    )
    a = p.parse_args()
    fp32, int8 = a.out / "onnx-fp32", a.out / "onnx-int8"
    targets = (fp32, int8) if a.int8 else (fp32,)
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        for file in a.src.iterdir():
            if file.is_file() and file.suffix != ".safetensors":
                shutil.copy2(file, target / file.name)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.src, dtype=torch.float32, use_safetensors=True
    ).eval()
    ids = torch.ones((2, 16), dtype=torch.long)
    axes = {0: "batch", 1: "sequence"}
    torch.onnx.export(
        model,
        (ids, torch.ones_like(ids)),
        fp32 / "model.onnx",
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": axes,
            "attention_mask": axes,
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    if a.int8:
        quantize_dynamic(
            fp32 / "model.onnx", int8 / "model.onnx", weight_type=QuantType.QInt8
        )
    for target in targets:
        size = (target / "model.onnx").stat().st_size / 2**20
        print(f"{target / 'model.onnx'}: {size:.0f} MB")


if __name__ == "__main__":
    main()
