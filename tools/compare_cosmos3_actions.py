#!/usr/bin/env python3
import argparse
import json

import numpy as np


def load_action(path):
    with open(path, encoding="utf-8") as stream:
        return np.asarray(json.load(stream)["action"], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fp16")
    parser.add_argument("fp8")
    args = parser.parse_args()
    reference = load_action(args.fp16)
    candidate = load_action(args.fp8)
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {candidate.shape}")
    error = candidate - reference
    denominator = np.linalg.norm(reference.ravel()) * np.linalg.norm(candidate.ravel())
    cosine = float(np.dot(reference.ravel(), candidate.ravel()) / denominator) if denominator else float("nan")
    print(f"shape={reference.shape}")
    print(f"max_abs={np.max(np.abs(error)):.8g}")
    print(f"mean_abs={np.mean(np.abs(error)):.8g}")
    print(f"rmse={np.sqrt(np.mean(error ** 2)):.8g}")
    print(f"cosine={cosine:.10f}")
    print(f"finite={np.isfinite(candidate).all()}")


if __name__ == "__main__":
    main()
