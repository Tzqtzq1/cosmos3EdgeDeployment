#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from PIL import Image


FP8_MAX = 448.0


def layer_name_pairs(num_layers: int):
    suffixes = (
        ("self_attn.add_q_proj", "cross_attention.to_q"),
        ("self_attn.add_k_proj", "cross_attention.to_k"),
        ("self_attn.add_v_proj", "cross_attention.to_v"),
        ("self_attn.to_add_out", "cross_attention.to_out"),
        ("mlp_moe_gen.up_proj", "mlp.up_proj"),
        ("mlp_moe_gen.down_proj", "mlp.down_proj"),
    )
    for index in range(num_layers):
        for ref_suffix, export_suffix in suffixes:
            yield (f"layers.{index}.{ref_suffix}",
                   f"layers.{index}.{export_suffix}")


def read_manifest(path: Path, limit: int):
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "image" not in record or "prompt" not in record:
                raise ValueError(
                    f"{path}:{line_number}: requires image and prompt")
            image_path = Path(record["image"])
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            records.append({**record, "image": image_path.resolve()})
            if len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No calibration records in {path}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--action-chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from diffusers import Cosmos3OmniPipeline
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import \
        CosmosActionCondition

    records = read_manifest(args.manifest, args.num_samples)
    pipe = Cosmos3OmniPipeline.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
    )
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval()

    num_layers = int(pipe.transformer.config.num_hidden_layers)
    pairs = list(layer_name_pairs(num_layers))
    activation_amax = {export_name: 0.0 for _, export_name in pairs}
    handles = []

    for reference_name, export_name in pairs:
        module = pipe.transformer.get_submodule(reference_name)

        def collect(_module, inputs, name=export_name):
            tensor = inputs[0]
            value = float(tensor.detach().abs().amax().float().cpu())
            activation_amax[name] = max(activation_amax[name], value)

        handles.append(module.register_forward_pre_hook(collect))

    try:
        for index, record in enumerate(records):
            with Image.open(record["image"]) as source:
                image = source.convert("RGB").resize((736, 544), Image.Resampling.BILINEAR)
            action = CosmosActionCondition(
                mode="policy",
                chunk_size=args.action_chunk_size,
                domain_name="droid_lerobot",
                resolution_tier=480,
                image=image,
                view_point=record.get("view_point", "ego_view"),
            )
            generator = torch.Generator(device=args.device).manual_seed(
                args.seed + index)
            pipe(
                prompt=record["prompt"],
                action=action,
                fps=args.fps,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=generator,
                output_type="latent",
                enable_safety_check=False,
            )
            print(f"calibrated {index + 1}/{len(records)}: {record['image']}")
    finally:
        for handle in handles:
            handle.remove()

    missing = [name for name, value in activation_amax.items() if value <= 0.0]
    if missing:
        raise RuntimeError(f"No activation statistics for: {missing[:8]}")

    layers = {}
    for name, amax in activation_amax.items():
        scale = max(amax / FP8_MAX, 1e-12)
        scale_fp16 = float(torch.tensor(scale, dtype=torch.float16))
        if scale_fp16 <= 0.0:
            raise RuntimeError(f"FP16 scale underflow for {name}: amax={amax}")
        layers[name] = {"input_amax": amax, "input_scale": scale_fp16}

    output = {
        "format": "fp8_e4m3fn_w8a8_per_tensor",
        "fp8_max": FP8_MAX,
        "num_samples": len(records),
        "steps": args.steps,
        "guidance": args.guidance,
        "fps": args.fps,
        "action_chunk_size": args.action_chunk_size,
        "layers": layers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(layers)} activation scales to {args.output}")


if __name__ == "__main__":
    main()
