"""Explicit tensor edits on a copy; no gradients, autograd or optimizer."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct

from gguf_index import read_index

ORIGINAL_HASH = "b1c3bf2995e96cb792a0031e4e1497a500e9244c68ba17c24a7e6edf1fc59019"
BLOBS = Path.home() / ".ollama/models/blobs"
ORIGINAL = BLOBS / ("sha256-" + ORIGINAL_HASH)
BASE = BLOBS / "sha256-81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa"
CANDIDATES = {
    "ffn-tail-095": {"suffix": "ffn_norm.weight", "scale": 0.95, "first_layer": 20},
    "ffn-tail-105": {"suffix": "ffn_norm.weight", "scale": 1.05, "first_layer": 20},
    "attn-tail-095": {"suffix": "attn_norm.weight", "scale": 0.95, "first_layer": 20},
    "attn-tail-105": {"suffix": "attn_norm.weight", "scale": 1.05, "first_layer": 20},
    "restore-tail": {"restore": True, "first_layer": 20},
    "restore-attention-tail": {"restore": True, "first_layer": 16, "attention_only": True},
}
SECOND_CANDIDATES = {
    "attn-tail-090": {"suffix": "attn_norm.weight", "scale": 0.90, "first_layer": 20},
    "attn-tail-080": {"suffix": "attn_norm.weight", "scale": 0.80, "first_layer": 20},
    "restore-attention-all": {"restore": True, "first_layer": 0, "attention_only": True},
    "restore-ffn-all": {"restore": True, "first_layer": 0, "ffn_only": True},
    "restore-all": {"restore": True, "first_layer": 0},
}
ALL_CANDIDATES = {**CANDIDATES, **SECOND_CANDIDATES}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def edit(name, output):
    output = Path(output).resolve()
    if output == ORIGINAL.resolve() or output == BASE.resolve() or output.is_symlink():
        raise ValueError("Refusing to modify an original or symlink")
    spec = ALL_CANDIDATES[name]
    if sha256(ORIGINAL) != ORIGINAL_HASH:
        raise ValueError("Original file checksum mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ORIGINAL, output)
    _, tensors = read_index(output)
    base = {t.name: t for t in read_index(BASE)[1]} if spec.get("restore") else {}
    changes = []
    with output.open("r+b") as target, BASE.open("rb") as base_file:
        for tensor in tensors:
            parts = tensor.name.split(".")
            if parts[0] != "blk" or int(parts[1]) < spec["first_layer"]:
                continue
            if spec.get("restore"):
                if spec.get("attention_only") and not parts[2].startswith("attn_"):
                    continue
                if spec.get("ffn_only") and not parts[2].startswith("ffn_"):
                    continue
                previous = base[tensor.name]
                if (tensor.kind, tensor.shape, tensor.size) != (previous.kind, previous.shape, previous.size):
                    raise ValueError("Base tensor layout mismatch")
                target.seek(tensor.offset)
                before = target.read(tensor.size)
                base_file.seek(previous.offset)
                after = base_file.read(previous.size)
                if before == after:
                    continue
                target.seek(tensor.offset)
                target.write(after)
                changes.append({"tensor": tensor.name, "operation": "restore-from-base",
                                "stored_bytes": tensor.size, "before_sha256": hashlib.sha256(before).hexdigest(),
                                "after_sha256": hashlib.sha256(after).hexdigest()})
            elif tensor.name.endswith(spec["suffix"]):
                if tensor.kind != 0:
                    raise ValueError("Only F32 normalization weights may be scaled")
                target.seek(tensor.offset)
                before = struct.unpack(f"<{tensor.elements}f", target.read(tensor.elements * 4))
                after = [x * spec["scale"] for x in before]
                if not all(math.isfinite(x) for x in after):
                    raise ValueError("Nonfinite edited weight")
                raw = struct.pack(f"<{tensor.elements}f", *after)
                after = struct.unpack(f"<{tensor.elements}f", raw)
                target.seek(tensor.offset)
                target.write(raw)
                changes.append({"tensor": tensor.name, "operation": "multiply", "scale": spec["scale"],
                                "parameters": tensor.elements, "offset": tensor.offset,
                                "before_sample": before[:8], "after_sample": after[:8]})
    if not changes:
        raise ValueError("No weights changed")
    result = {"candidate": name, "spec": spec, "source": str(ORIGINAL),
              "source_sha256": ORIGINAL_HASH, "output_sha256": sha256(output), "changes": changes}
    output.with_suffix(".edits.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"candidate": name, "tensors_changed": len(changes),
                      "sha256": result["output_sha256"]}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", choices=ALL_CANDIDATES)
    parser.add_argument("output")
    args = parser.parse_args()
    edit(args.candidate, args.output)
