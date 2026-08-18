#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def to_pil(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.ndim == 3 and value.shape[0] in (1, 3, 4):
            value = value.permute(1, 2, 0)
        value = value.numpy()
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        if value.max() <= 1.0:
            value = value * 255.0
        value = np.clip(value, 0, 255).astype(np.uint8)
    return Image.fromarray(value).convert("RGB")


def scalar_int(value):
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        return int(value.reshape(-1)[0])
    return int(value)


def resolve_task(dataset, sample, task_index):
    task = sample.get("task")
    if isinstance(task, str) and task.strip():
        return task.strip()
    tasks = getattr(dataset.meta, "tasks", None)
    if isinstance(tasks, dict):
        task = tasks.get(task_index, tasks.get(str(task_index)))
        if isinstance(task, str):
            return task
    if hasattr(tasks, "iloc"):
        row = tasks.iloc[task_index]
        for key in ("task", "name"):
            if key in row and isinstance(row[key], str):
                return row[key]
    raise RuntimeError(
        f"Cannot resolve task text for task_index={task_index}; inspect dataset.meta.tasks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True,
                        help="Path ending in Cosmos3-DROID/success")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--camera-key", default="observation.image.exterior_image_1_left")
    parser.add_argument("--view-point", default="ego_view")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(args.dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    randomizer = random.Random(args.seed)
    seen_tasks = set()
    records = []
    attempts = 0
    max_attempts = args.num_samples * 100

    while len(records) < args.num_samples and attempts < max_attempts:
        attempts += 1
        sample = dataset[randomizer.randrange(len(dataset))]
        task_index = scalar_int(sample["task_index"])
        if task_index in seen_tasks:
            continue
        prompt = resolve_task(dataset, sample, task_index)
        image = to_pil(sample[args.camera_key])
        output_image = image_dir / f"{len(records):04d}.jpg"
        image.save(output_image, quality=95)
        records.append({
            "image": str(output_image.resolve()),
            "prompt": prompt,
            "view_point": args.view_point,
            "task_index": task_index,
        })
        seen_tasks.add(task_index)

    if len(records) < args.num_samples:
        raise RuntimeError(
            f"Only found {len(records)} distinct tasks after {attempts} attempts")
    with manifest_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records to {manifest_path}")


if __name__ == "__main__":
    main()
