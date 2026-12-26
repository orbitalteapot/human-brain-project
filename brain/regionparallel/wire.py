"""The only way anything crosses between a sense and the core: named tensors as bytes.

``pack`` turns a dict of tensors (or None) into a JSON-ready description and one body
of raw bytes; ``unpack`` turns them back. The in-process harness uses this exactly as
the network does, so a step that runs with a sense split off in-process has already
proven that nothing but these tensors is needed — no Python object, no shared module,
no reference into the other side's graph.

Large blobs (a region's weights and optimizer state at a checkpoint or a hand-over)
travel as several frames: ``send_blob`` / ``BlobAssembler``. Each frame's body is
checksummed by the transport; the whole blob also carries its own sha256, checked
before it is loaded, and it is loaded with ``weights_only=True`` — tensors and plain
data, never code.
"""

from __future__ import annotations

import hashlib
import io
from typing import Dict, List, Optional, Tuple

import torch

#: Frames a blob is cut into stay well under the transport's per-frame body limit.
BLOB_CHUNK = 32 * 1024 * 1024

_DTYPES = {
    "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16,
    "float64": torch.float64, "int64": torch.int64, "int32": torch.int32,
    "int16": torch.int16, "int8": torch.int8, "uint8": torch.uint8, "bool": torch.bool,
}
_NAMES = {dtype: name for name, dtype in _DTYPES.items()}


class WireError(ValueError):
    """A frame or blob that does not decode to what the wire promises."""


def pack(tensors: Dict[str, Optional[torch.Tensor]]) -> Tuple[List[dict], bytes]:
    """``(meta, body)`` for a dict of tensors; None values travel as ``None``."""
    meta: List[dict] = []
    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors):
        tensor = tensors[name]
        if tensor is None:
            meta.append({"name": name, "none": True})
            continue
        if not torch.is_tensor(tensor):
            raise WireError(f"{name}: only tensors cross the wire, not {type(tensor).__name__}")
        if tensor.dtype not in _NAMES:
            raise WireError(f"{name}: dtype {tensor.dtype} cannot cross the wire")
        flat = tensor.detach().to("cpu").contiguous()
        raw = flat.reshape(-1).view(torch.uint8).numpy().tobytes() if flat.numel() else b""
        meta.append({"name": name, "dtype": _NAMES[tensor.dtype],
                     "shape": list(flat.shape), "offset": offset, "size": len(raw)})
        chunks.append(raw)
        offset += len(raw)
    return meta, b"".join(chunks)


def unpack(meta: List[dict], body: bytes, device: Optional[torch.device] = None
           ) -> Dict[str, Optional[torch.Tensor]]:
    """The tensors ``pack`` described, on ``device`` (CPU by default)."""
    if not isinstance(meta, list):
        raise WireError("tensor description is not a list")
    buffer = bytearray(body)
    out: Dict[str, Optional[torch.Tensor]] = {}
    for entry in meta:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str):
            raise WireError("tensor without a name")
        if entry.get("none"):
            out[name] = None
            continue
        dtype = _DTYPES.get(entry.get("dtype"))
        shape = entry.get("shape")
        offset, size = entry.get("offset"), entry.get("size")
        if dtype is None or not isinstance(shape, list) or not all(
                isinstance(n, int) and n >= 0 for n in shape):
            raise WireError(f"{name}: bad dtype or shape")
        if not isinstance(offset, int) or not isinstance(size, int) or offset < 0 \
                or size < 0 or offset + size > len(buffer):
            raise WireError(f"{name}: bytes out of range")
        count = 1
        for n in shape:
            count *= n
        itemsize = torch.empty((), dtype=dtype).element_size()
        if count * itemsize != size:
            raise WireError(f"{name}: {size} bytes for shape {shape} of {entry['dtype']}")
        if size:
            raw = torch.frombuffer(buffer, dtype=torch.uint8, count=size, offset=offset)
            tensor = raw.view(dtype).reshape(shape).clone()
        else:
            tensor = torch.empty(shape, dtype=dtype)
        out[name] = tensor if device is None else tensor.to(device)
    return out


def nbytes(tensors: Dict[str, Optional[torch.Tensor]]) -> int:
    """Bytes the tensors take on the wire (the body ``pack`` would build)."""
    return sum(t.numel() * t.element_size() for t in tensors.values() if t is not None)


# -------------------------------------------------------------------------- blobs
def to_bytes(obj) -> bytes:
    """``obj`` saved with ``torch.save`` into bytes, ready for ``send_blob``."""
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def from_bytes(data: bytes):
    """The object ``to_bytes`` made, loaded onto the CPU with ``weights_only=True``:
    tensors and plain data only, never code."""
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def send_blob(connection, kind: str, data: bytes, **fields) -> int:
    """Send ``data`` as numbered frames of type ``blob``; returns the frame count."""
    digest = hashlib.sha256(data).hexdigest()
    parts = max(1, -(-len(data) // BLOB_CHUNK))
    for index in range(parts):
        piece = data[index * BLOB_CHUNK:(index + 1) * BLOB_CHUNK]
        connection.send("blob", kind, body=piece, part=index, parts=parts,
                        total=len(data), digest=digest, **fields)
    return parts


class BlobAssembler:
    """Collects the frames of one blob, in order, and checks the whole."""

    def __init__(self):
        self.pieces: List[bytes] = []
        self.parts: Optional[int] = None
        self.digest: Optional[str] = None
        self.fields: dict = {}

    def add(self, header: dict, body: bytes) -> Optional[bytes]:
        """Take one ``blob`` frame. Returns the whole blob once its last frame has
        arrived and the joined bytes match the digest the frames carry, None while
        frames are still to come. A frame out of order, or with part numbers that
        disagree with the first's, raises ``WireError``."""
        part, parts = header.get("part"), header.get("parts")
        if not isinstance(part, int) or not isinstance(parts, int) or parts < 1:
            raise WireError("blob frame without part numbers")
        if part != len(self.pieces) or (self.parts is not None and parts != self.parts):
            raise WireError(f"blob frame {part} of {parts} out of order")
        self.parts, self.digest = parts, header.get("digest")
        self.fields = {k: v for k, v in header.items()
                       if k not in ("type", "id", "size", "sha256", "part", "parts")}
        self.pieces.append(body)
        if len(self.pieces) < parts:
            return None
        data = b"".join(self.pieces)
        if hashlib.sha256(data).hexdigest() != self.digest:
            raise WireError("blob does not match its digest")
        return data
