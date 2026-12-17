# SPDX-License-Identifier: Apache-2.0
"""Cross-platform DSIM binary framing, FlatBuffers ImageMeta encoder, and Dorobot Studio projectors.

Carries the exact byte-identical FlatBuffers payloads and FNV-1a tags defined by
``dora_isaac_sim_ucx.wire_codec`` over any stream transport (TCP, Unix socket, Dora Arrow)
so macOS/Linux clients share 100% of the wire codec with Linux GPU-Direct UCX.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

import flatbuffers
import numpy as np

try:
    from dora_isaac_sim_ucx.wire_codec import (
    DL_CPU,
    DL_UINT,
    IMAGE_ENCODING_CHANNELS_BPP,
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    WireDecodeError,
    WireImageMeta,
    WireJointState,
    _build_header,
)
except ImportError:
    from wire_codec import (
    DL_CPU,
    DL_UINT,
    IMAGE_ENCODING_CHANNELS_BPP,
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    WireDecodeError,
    WireImageMeta,
    WireJointState,
    _build_header,
)

DSIM_MAGIC = b"DSIM"
DSIM_HEADER_FMT = "<4sIII"  # magic(4), tag(u32), meta_len(u32), blob_len(u32)
DSIM_HEADER_SIZE = struct.calcsize(DSIM_HEADER_FMT)
MAX_META_BYTES = 1024 * 1024       # 1 MiB FlatBuffers metadata ceiling
MAX_BLOB_BYTES = 32 * 1024 * 1024  # 32 MiB raw image tensor ceiling

ENCODING_NAME_TO_ID = {
    "rgb8": 1,
    "rgba8": 2,
    "bgr8": 3,
    "bgra8": 4,
    "mono8": 7,
    "mono16": 8,
}


class FramingError(ValueError):
    """Raised on malformed, truncated, or oversized DSIM frames."""


@dataclass(frozen=True)
class DsimFrame:
    tag: int
    meta: bytes
    blob: bytes = b""


def pack_dsim_frame(tag: int, meta: bytes, blob: bytes = b"") -> bytes:
    """Serialize one DSIM frame (16B header + FlatBuffers metadata + optional raw tensor blob)."""
    if len(meta) > MAX_META_BYTES:
        raise FramingError(f"meta_len {len(meta)} exceeds {MAX_META_BYTES}")
    if len(blob) > MAX_BLOB_BYTES:
        raise FramingError(f"blob_len {len(blob)} exceeds {MAX_BLOB_BYTES}")
    hdr = struct.pack(DSIM_HEADER_FMT, DSIM_MAGIC, int(tag) & 0xFFFFFFFF, len(meta), len(blob))
    return hdr + meta + blob


def unpack_dsim_frame(buf: bytes | bytearray | memoryview) -> Tuple[DsimFrame, int]:
    """Decode one DSIM frame from a contiguous byte buffer, returning (frame, bytes_consumed)."""
    raw = memoryview(buf)
    if len(raw) < DSIM_HEADER_SIZE:
        raise FramingError(f"Buffer shorter than {DSIM_HEADER_SIZE}-byte DSIM header")
    magic, tag, meta_len, blob_len = struct.unpack_from(DSIM_HEADER_FMT, raw, 0)
    if magic != DSIM_MAGIC:
        raise FramingError(f"Invalid DSIM magic {magic!r}")
    if meta_len > MAX_META_BYTES or blob_len > MAX_BLOB_BYTES:
        raise FramingError(f"DSIM payload exceeds safety ceiling (meta={meta_len}, blob={blob_len})")
    total = DSIM_HEADER_SIZE + meta_len + blob_len
    if len(raw) < total:
        raise FramingError(f"Truncated DSIM frame: need {total} bytes, got {len(raw)}")
    meta = bytes(raw[DSIM_HEADER_SIZE : DSIM_HEADER_SIZE + meta_len])
    blob = bytes(raw[DSIM_HEADER_SIZE + meta_len : total])
    return DsimFrame(tag=tag, meta=meta, blob=blob), total


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("Peer closed DSIM stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_dsim_frame(sock: socket.socket) -> DsimFrame:
    """Read one complete DSIM frame from a blocking TCP/Unix socket."""
    hdr = _recv_exact(sock, DSIM_HEADER_SIZE)
    magic, tag, meta_len, blob_len = struct.unpack(DSIM_HEADER_FMT, hdr)
    if magic != DSIM_MAGIC:
        raise FramingError(f"Invalid DSIM magic {magic!r}")
    if meta_len > MAX_META_BYTES or blob_len > MAX_BLOB_BYTES:
        raise FramingError(f"DSIM payload exceeds safety ceiling (meta={meta_len}, blob={blob_len})")
    meta = _recv_exact(sock, meta_len)
    blob = _recv_exact(sock, blob_len)
    return DsimFrame(tag=tag, meta=meta, blob=blob)


def encode_image_meta(
    width: int,
    height: int,
    timestamp_ns: int,
    *,
    encoding: str = "rgb8",
    frame_id: str = "camera_front",
) -> bytes:
    """Encode an ``isaac.Image`` metadata FlatBuffer compatible with ``dora_isaac_sim_ucx.wire_codec.decode_image_meta``."""
    if width <= 0 or height <= 0:
        raise WireDecodeError(f"Invalid dimensions {width}x{height}")
    enc_id = ENCODING_NAME_TO_ID.get(encoding)
    if enc_id is None:
        raise WireDecodeError(f"Unsupported image encoding {encoding!r}")
    channels, bpp = IMAGE_ENCODING_CHANNELS_BPP[enc_id]

    builder = flatbuffers.Builder(256)
    header_off = _build_header(builder, timestamp_ns, frame_id)

    # Tensor shape: [height, width, channels] (int64 vector)
    shape = (int(height), int(width), int(channels))
    builder.StartVector(8, len(shape), 8)
    for dim in reversed(shape):
        builder.PrependInt64(dim)
    shape_off = builder.EndVector()

    # Empty inline data vector (pixels travel in stage-2 raw tensor blob)
    data_off = builder.CreateByteVector(b"")

    # Tensor table (slots: 0=data, 1=shape, 2=DLDataType, 3=DLDevice, 4=ndim)
    builder.StartObject(5)
    builder.PrependUOffsetTRelativeSlot(0, data_off, 0)
    builder.PrependUOffsetTRelativeSlot(1, shape_off, 0)
    builder.Prep(2, 4)
    builder.PrependUint16(1)                # lanes = 1
    builder.PrependUint8(int(bpp * 8))      # bits = 8 or 16
    builder.PrependUint8(DL_UINT)           # code = DL_UINT
    builder.Slot(2)
    builder.Prep(4, 8)
    builder.PrependInt32(0)                 # device_id = 0
    builder.PrependInt32(DL_CPU)            # device_type = DL_CPU
    builder.Slot(3)
    builder.PrependUint32Slot(4, len(shape), 0)
    tensor_off = builder.EndObject()

    # Image table (slots: 0=header, 1=height, 2=width, 3=encoding, 4=tensor)
    builder.StartObject(5)
    builder.PrependUOffsetTRelativeSlot(0, header_off, 0)
    builder.PrependInt32Slot(1, int(height), 0)
    builder.PrependInt32Slot(2, int(width), 0)
    builder.PrependUint8Slot(3, int(enc_id), 0)
    builder.PrependUOffsetTRelativeSlot(4, tensor_off, 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())


# ------------------------------------------------------------------ Dorobot Studio Projectors


def project_joint_state_to_studio_pose_frame(
    js: WireJointState,
    *,
    robot_id: str,
    session_id: str,
    model_id: str,
    sequence: int,
    capture_monotonic_ns: int,
) -> Tuple[str, Mapping[str, Any]]:
    """Project a WireJointState into Dorobot Studio's exact ``dorobot/telemetry/v1`` PoseFrame schema.

    Matches ``crates/dorobot-studio-core/src/api/telemetry/wire.rs`` validation rules:
      - topic: ``dorobot/telemetry/v1/robots/{robot_id}/sessions/{session_id}/joint_state``
      - version == 1, 1..=128 unique finite named joints with unit ``rad``.
    """
    topic = f"dorobot/telemetry/v1/robots/{robot_id}/sessions/{session_id}/joint_state"
    joints = [
        {"name": str(name), "position": float(pos), "unit": "rad"}
        for name, pos in zip(js.names, js.position.tolist())
    ]
    payload: dict[str, Any] = {
        "version": 1,
        "robot_id": robot_id,
        "session_id": session_id,
        "model_id": model_id,
        "sequence": int(sequence),
        "capture_monotonic_ns": int(capture_monotonic_ns),
        "capture_utc_ns": None,
        "joints": joints,
    }
    return topic, payload


def project_image_to_nexus_preview(meta: WireImageMeta, rgb: bytes, sequence: int) -> bytes:
    """Project an ``isaac.Image`` + raw RGB tensor into Studio's ``NexusPreview`` wire packet (``>QHH`` + rgb)."""
    expected = meta.width * meta.height * 3
    if len(rgb) != expected:
        raise ValueError(f"RGB length {len(rgb)} != {meta.width}x{meta.height}x3 ({expected})")
    return struct.pack(">QHH", int(sequence), int(meta.width), int(meta.height)) + rgb


__all__ = [
    "DSIM_HEADER_SIZE",
    "DSIM_MAGIC",
    "DsimFrame",
    "FramingError",
    "TAG_IMAGE",
    "TAG_JOINT_COMMAND",
    "TAG_JOINT_STATE",
    "TAG_TIME",
    "encode_image_meta",
    "pack_dsim_frame",
    "project_image_to_nexus_preview",
    "project_joint_state_to_studio_pose_frame",
    "recv_dsim_frame",
    "unpack_dsim_frame",
]
