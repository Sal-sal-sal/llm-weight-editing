"""Decode every stored weight to check numerical health, without modifying files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from gguf.constants import GGML_QUANT_SIZES
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize


def role(name):
    if name == "token_embd.weight":
        return "token_embeddings"
    if name == "output.weight":
        return "output_projection"
    if "norm" in name:
        return "normalization"
    if ".ffn_" in name:
        return "feed_forward"
    return "attention"


def inspect_tensor(tensor):
    raw = tensor.data.reshape(-1)
    _, block_bytes = GGML_QUANT_SIZES[tensor.tensor_type]
    step = 2_097_152 if tensor.data.dtype == np.float32 else 8192 * block_bytes
    count = finite_count = zero_count = 0
    total = squared = 0.0
    minimum, maximum = float("inf"), float("-inf")
    for start in range(0, raw.size, step):
        values = dequantize(raw[start:start + step], tensor.tensor_type).ravel()
        count += values.size
        mask = np.isfinite(values)
        finite_count += int(np.count_nonzero(mask))
        values = values[mask]
        if values.size:
            zero_count += int(np.count_nonzero(values == 0))
            total += float(np.sum(values, dtype=np.float64))
            squared += float(np.sum(values.astype(np.float64) ** 2))
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
    if count != tensor.n_elements:
        raise ValueError(f"Decoded element count mismatch in {tensor.name}")
    mean = total / finite_count if finite_count else None
    rms = (squared / finite_count) ** 0.5 if finite_count else None
    result = {"name": tensor.name, "role": role(tensor.name),
              "shape_rows_columns": tensor.shape[::-1].tolist(),
              "quantization": tensor.tensor_type.name, "parameters": count,
              "nonfinite": count - finite_count, "zeros": zero_count,
              "all_zero": zero_count == count, "min": minimum, "max": maximum,
              "mean": mean, "rms": rms}
    return result


def audit(path, output):
    started = time.monotonic()
    reader = GGUFReader(path)
    tensors = []
    for index, tensor in enumerate(reader.tensors):
        tensors.append(inspect_tensor(tensor))
        if index % 24 == 0:
            print(f"{Path(path).name}: audited {index + 1}/{len(reader.tensors)} tensors", flush=True)
    groups = defaultdict(list)
    for tensor in tensors:
        family = ".".join(tensor["name"].split(".")[2:]) if tensor["name"].startswith("blk.") else tensor["name"]
        groups[family].append(tensor)
    for family, entries in groups.items():
        median = float(np.median([entry["rms"] or 0 for entry in entries]))
        for entry in entries:
            entry["rms_relative_to_family_median"] = entry["rms"] / median if median else None
            entry["scale_review_flag"] = bool(median and (entry["rms"] > 8 * median or entry["rms"] < median / 8))
    result = {"file": str(Path(path).resolve()), "seconds": round(time.monotonic() - started, 2),
              "tensor_count": len(tensors), "parameters_checked": sum(t["parameters"] for t in tensors),
              "nonfinite": sum(t["nonfinite"] for t in tensors),
              "all_zero_tensors": [t["name"] for t in tensors if t["all_zero"]],
              "scale_review_flags": [t["name"] for t in tensors if t["scale_review_flag"]],
              "scale_flag_rule": "RMS outside [family median/8, family median*8]; a flag is not proof of error",
              "tensors": tensors}
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def samples(paths, output):
    names = ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
             "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_up.weight",
             "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "output.weight", "output_norm.weight"]
    result = {}
    for label, path in paths.items():
        tensors = {tensor.name: tensor for tensor in GGUFReader(path).tensors}
        result[label] = {}
        for name in names:
            tensor = tensors[name]
            decoded = dequantize(tensor.data[:4] if tensor.data.ndim == 2 else tensor.data[:16], tensor.tensor_type)
            sample = decoded[:4, :8].tolist() if decoded.ndim == 2 else decoded.tolist()
            result[label][name] = {"shape_rows_columns": tensor.shape[::-1].tolist(),
                                   "quantization": tensor.tensor_type.name,
                                   "indexing": "first 4 rows, first 8 columns; vectors: first 16 entries",
                                   "dequantized_values": sample}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()
    report = audit(args.model, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "tensors"}, indent=2))
