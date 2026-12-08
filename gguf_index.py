"""Read GGUF v3 tensor locations without decoding quantized matrices."""
from dataclasses import dataclass
import math
from pathlib import Path
import struct

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}


@dataclass
class Tensor:
    name: str
    shape: tuple
    kind: int
    offset: int
    size: int = 0

    @property
    def elements(self):
        return math.prod(self.shape)


def number(stream, fmt):
    size = struct.calcsize("<" + fmt)
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("Truncated GGUF")
    return struct.unpack("<" + fmt, raw)[0]


def string(stream):
    return stream.read(number(stream, "Q")).decode("utf-8")


def value(stream, kind):
    if kind in SCALARS:
        return number(stream, SCALARS[kind])
    if kind == 8:
        return string(stream)
    if kind == 9:
        child, count = number(stream, "I"), number(stream, "Q")
        if child in SCALARS:
            stream.seek(struct.calcsize("<" + SCALARS[child]) * count, 1)
        elif child == 8:
            for _ in range(count):
                stream.seek(number(stream, "Q"), 1)
        else:
            for _ in range(count):
                value(stream, child)
        return None
    raise ValueError(f"Unsupported GGUF metadata type {kind}")


def read_index(path):
    path = Path(path)
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or number(stream, "I") != 3:
            raise ValueError("Expected little-endian GGUF v3")
        count, metadata_count = number(stream, "Q"), number(stream, "Q")
        metadata = {}
        for _ in range(metadata_count):
            name = string(stream)
            metadata[name] = value(stream, number(stream, "I"))
        tensors = []
        for _ in range(count):
            name, dimensions = string(stream), number(stream, "I")
            shape = tuple(number(stream, "Q") for _ in range(dimensions))
            tensors.append(Tensor(name, shape, number(stream, "I"), number(stream, "Q")))
        alignment = metadata.get("general.alignment", 32)
        start = (stream.tell() + alignment - 1) // alignment * alignment
    tensors.sort(key=lambda tensor: tensor.offset)
    for index, tensor in enumerate(tensors):
        tensor.offset += start
        end = tensors[index + 1].offset + start if index + 1 < len(tensors) else path.stat().st_size
        tensor.size = end - tensor.offset
        if tensor.size <= 0 or end > path.stat().st_size:
            raise ValueError("Invalid GGUF tensor bounds")
    return metadata, tensors
