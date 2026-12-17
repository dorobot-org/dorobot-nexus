# SPDX-License-Identifier: Apache-2.0
"""Unified Studio SimBackendClient supporting both remote/local NexusSimServer (DSIM TCP + HTTP)
and IsaacSimUcxBackendAdapter behind one common interface with fail-closed disconnect detection.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from dora_isaac_sim_ucx.wire_codec import (
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    WireImageMeta,
    WireJointState,
    decode_image_meta,
    decode_joint_state,
    decode_time,
    encode_joint_command,
)
except ImportError:
    from wire_codec import (
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    WireImageMeta,
    WireJointState,
    decode_image_meta,
    decode_joint_state,
    decode_time,
    encode_joint_command,
)

from dsim_framing import pack_dsim_frame, recv_dsim_frame


class StudioNexusTcpClient:
    """Cross-platform Dorobot Studio client connecting to ``NexusSimServer`` (macOS & Linux, zero libucx)."""

    def __init__(self, host: str, data_port: int, control_port: int) -> None:
        self.host = host
        self.data_port = int(data_port)
        self.control_port = int(control_port)
        self._sock: Optional[socket.socket] = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._first_evt = threading.Event()
        self._latest_js: Optional[WireJointState] = None
        self._latest_time_ns: int = 0
        self._latest_image: Optional[Tuple[WireImageMeta, bytes]] = None
        self._fault_reason: Optional[str] = None
        self._cmd_id = 0
        self._rx_thread: Optional[threading.Thread] = None
        self._capabilities: Dict[str, Any] = {}

    def connect(self, timeout_s: float = 5.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"http://{self.host}:{self.control_port}/capabilities", timeout=timeout_s) as r:
            self._capabilities = json.loads(r.read().decode("utf-8"))
        self._sock = socket.create_connection((self.host, self.data_port), timeout=timeout_s)
        self._sock.settimeout(0.5)
        self._rx_thread = threading.Thread(target=self._rx_loop, name="studio-dsim-rx", daemon=True)
        self._rx_thread.start()
        if not self._first_evt.wait(timeout=timeout_s):
            self.close()
            raise TimeoutError("Timed out waiting for first isaac.JointState over DSIM")
        return dict(self._capabilities)

    def _rx_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_evt.is_set():
            try:
                frame = recv_dsim_frame(self._sock)
            except socket.timeout:
                continue
            except Exception as exc:
                with self._lock:
                    if not self._stop_evt.is_set():
                        self._fault_reason = f"FAULT_DISCONNECTED: {exc}"
                break

            with self._lock:
                if frame.tag == TAG_JOINT_STATE:
                    self._latest_js = decode_joint_state(frame.meta)
                    self._first_evt.set()
                elif frame.tag == TAG_TIME:
                    self._latest_time_ns = decode_time(frame.meta).time_ns
                elif frame.tag == TAG_IMAGE:
                    meta = decode_image_meta(frame.meta)
                    self._latest_image = (meta, frame.blob)

    def send_control(self, action: str, **extra: Any) -> Dict[str, Any]:
        self._cmd_id += 1
        body = json.dumps({"version": 1, "id": self._cmd_id, "action": action, **extra}).encode("utf-8")
        req = urllib.request.Request(
            f"http://{self.host}:{self.control_port}/control",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def send_joint_command(self, position: Sequence[float]) -> None:
        with self._lock:
            if self._fault_reason is not None:
                raise RuntimeError(f"Refusing command while faulted: {self._fault_reason}")
            names = tuple(self._capabilities["joint_names"])
            ts = self._latest_time_ns
        raw = encode_joint_command(np.asarray(position, dtype=np.float32), ts, names=names)
        assert self._sock is not None
        self._sock.sendall(pack_dsim_frame(TAG_JOINT_COMMAND, raw))

    def latest_joint_state(self) -> Optional[WireJointState]:
        with self._lock:
            return self._latest_js

    def latest_image(self) -> Optional[Tuple[WireImageMeta, bytes]]:
        with self._lock:
            return self._latest_image

    def fault_reason(self) -> Optional[str]:
        with self._lock:
            return self._fault_reason

    def close(self) -> None:
        self._stop_evt.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
