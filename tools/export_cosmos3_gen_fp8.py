#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn

from tensorrt_edgellm.models.cosmos3.export import _write_component_config
from tensorrt_edgellm.models.cosmos3.modeling_gen import (
    build_cosmos3_gen,
    gen_config_from_transformer,
    make_gen_config,
)
from tensorrt_edgellm.models.cosmos3.weights import (
    load_config_json,
    split_transformer_weights,
)
from tensorrt_edgellm.models.linear import FP8Linear
from tensorrt_edgellm.onnx.export_encoder import _run_dynamo_export


FP8_MAX = 448.0


def target_names(num_layers: int):
    suffixes = (
        "cross_attention.to_q",
        "cross_attention.to_k",
        "cross_attention.to_v",
        "cross_attention.to_out",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    for index in range(num_layers):
        for suffix in suffixes:
            yield f"layers.{index}.{suffix}"


def replace_with_fp8(model: nn.Module, name: str, input_scale: float):
    parent_name, child_name = name.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    source = getattr(parent, child_name)
    if not isinstance(source, nn.Linear):
        raise TypeError(f"{name} is {type(source).__name__}, expected nn.Linear")

    quantized = FP8Linear(
        source.in_features,
        source.out_features,
        bias=source.bias is not None,
    )
    weight = source.weight.detach().float().cpu()
    weight_scale = max(float(weight.abs().amax()) / FP8_MAX, 1e-12)
    weight_scale_tensor = torch.tensor(weight_scale, dtype=torch.float16)
    weight_scale = float(weight_scale_tensor)
    if weight_scale <= 0.0:
        raise RuntimeError(f"FP16 weight scale underflow for {name}")

    quantized.weight = (weight / weight_scale).clamp(
        -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    quantized.weight_scale = weight_scale_tensor
    quantized.input_scale = torch.tensor(input_scale, dtype=torch.float16)
    if source.bias is not None:
        quantized.bias = source.bias.detach().to(torch.float16).cpu().contiguous()
    quantized.eval()
    setattr(parent, child_name, quantized)
    return weight_scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scales", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-und-len", type=int, default=512)
    parser.add_argument("--action-chunk-size", type=int, default=16)
    parser.add_argument("--num-frames", type=int, default=17)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max-video-subsample-factor", type=int, default=4)
    args = parser.parse_args()

    os.umask(0o022)
    scale_document = json.loads(args.scales.read_text(encoding="utf-8"))
    if scale_document.get("format") != "fp8_e4m3fn_w8a8_per_tensor":
        raise ValueError(f"Unexpected scale format: {scale_document.get('format')}")

    transformer_dir = os.path.join(args.checkpoint, "transformer")
    transformer_config = load_config_json(args.checkpoint, "transformer")
    _, gen_weights = split_transformer_weights(transformer_dir)
    config = gen_config_from_transformer(
        transformer_config,
        action_chunk_size=args.action_chunk_size,
        num_frames=args.num_frames,
    )
    model = build_cosmos3_gen(config, gen_weights, torch.float16).to("cpu")

    names = list(target_names(config.num_hidden_layers))
    scale_layers = scale_document["layers"]
    missing = [name for name in names if name not in scale_layers]
    if missing:
        raise KeyError(f"Missing activation scales: {missing[:8]}")

    weight_scales = {}
    for name in names:
        input_scale = float(scale_layers[name]["input_scale"])
        if input_scale <= 0.0:
            raise ValueError(f"Invalid input scale for {name}: {input_scale}")
        weight_scales[name] = replace_with_fp8(model, name, input_scale)

    export_args, input_names, output_names, dynamic_shapes = \
        model.get_onnx_export_args(args.max_und_len, "cpu")
    output_dir = args.output_root / "gen"
    output_dir.mkdir(parents=True, exist_ok=True)
    _run_dynamo_export(
        model,
        export_args,
        str(output_dir / "model.onnx"),
        input_names,
        output_names,
        dynamic_shapes,
    )

    component_config = make_gen_config(
        config,
        transformer_config,
        args.max_und_len,
        fps=args.fps,
        max_video_subsample_factor=args.max_video_subsample_factor,
    )
    component_config["quantization"] = "fp8_e4m3fn_w8a8_per_tensor"
    component_config["fp8_linear_count"] = len(names)
    _write_component_config(str(output_dir), component_config)
    (output_dir / "fp8_weight_scales.json").write_text(
        json.dumps(weight_scales, indent=2) + "\n", encoding="utf-8")
    print(f"exported {len(names)} FP8 linears to {output_dir / 'model.onnx'}")


if __name__ == "__main__":
    main()
