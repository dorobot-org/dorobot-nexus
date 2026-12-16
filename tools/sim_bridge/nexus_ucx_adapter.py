# SPDX-License-Identifier: Apache-2.0
"""Linux UCX tagged-FlatBuffers server adapter for ``dorobot-nexus``.

Exposes the exact NVIDIA Isaac Sim 6.2 UCX tags (``TAG_JOINT_STATE``, ``TAG_TIME``,
``TAG_IMAGE``, ``TAG_JOINT_COMMAND`` with ``"IJCM"``) over ``ucxx._lib.libucxx`` so any
``dora-isaac-sim-ucx`` or Isaac OS / Holoscan client can talk directly to a live
``dorobot-nexus`` simulation backend (either real MuJoCo or kinematic fallback).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional, Sequence

import numpy as np

try:
    from dora_isaac_sim_ucx.wire_codec import (
        TAG_IMAGE,
        TAG_JOINT_COMMAND,
        TAG_JOINT_STATE,
        TAG_TIME,
        decode_joint_command,
        encode_joint_state,
        encode_time,
    )
except ImportError:
    from wire_codec import (
        TAG_IMAGE,
        TAG_JOINT_COMMAND,
        TAG_JOINT_STATE,
        TAG_TIME,
        decode_joint_command,
        encode_joint_state,
        encode_time,
    )

from dsim_framing import encode_image_meta
from mujoco_backend import KinematicPhysicsBackend, SimPhysicsBackend


class NexusUcxTaggedServer:
    """Linux UCX listener speaking Isaac Sim 6.2 tagged FlatBuffers backed by ``SimPhysicsBackend``."""

    def __init__(
        self,
        joint_names: Sequence[str] = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ),
        *,
        robot_id: str = "dora-nexus",
        dt_s: float = 0.02,
        backend: Optional[SimPhysicsBackend] = None,
        lock: Optional[threading.Lock] = None,
        publish_images: bool = False,
        step_locally: bool = True,
        sleep_s: float = 0.005,
    ) -> None:
        self._owns_backend = backend is None
        self.backend: SimPhysicsBackend = (
            backend
            if backend is not None
            else KinematicPhysicsBackend(robot_id=robot_id, joint_names=joint_names, dt_s=dt_s)
        )
        self.joint_names = self.backend.joint_names
        self.robot_id = self.backend.robot_id
        self.dt_s = float(self.backend.dt_s)
        self.num_joints = len(self.joint_names)
        self._lock = lock if lock is not None else threading.Lock()
        self._publish_images = bool(publish_images)
        self._step_locally = bool(step_locally)
        self._sleep_s = float(sleep_s)

        self._stop_evt = threading.Event()
        self._ep_evt = threading.Event()
        self._ep = None
        self._ctx = None
        self._worker = None
        self._listener = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0
        self.frames_sent: int = 0
        self.commands_received: int = 0

    def start(self, port: int = 0) -> int:
        os.environ.setdefault("UCX_CM_USE_ALL_DEVICES", "n")
        os.environ.setdefault("UCX_TLS", "tcp,self")
        os.environ.setdefault("UCX_WARN_UNUSED_ENV_VARS", "n")

        import ucxx._lib.libucxx as lib  # noqa: PLC0415

        self._ctx = lib.UCXContext()
        self._worker = lib.UCXWorker(self._ctx, False, False)
        self._worker.start_progress_thread(False)

        def _on_conn(ep) -> None:
            self._ep = ep
            self._ep_evt.set()

        self._listener = lib.UCXListener.create(
            worker=self._worker,
            port=int(port),
            cb_func=_on_conn,
            deliver_endpoint=True,
        )
        self.port = int(self._listener.port)
        self._thread = threading.Thread(target=self._serve_loop, name="nexus-ucx-server", daemon=True)
        self._thread.start()
        return self.port

    def _serve_loop(self) -> None:
        from ucxx._lib.arr import Array  # noqa: PLC0415
        import ucxx._lib.libucxx as lib  # noqa: PLC0415

        while not self._stop_evt.is_set() and not self._ep_evt.wait(timeout=0.05):
            pass
        if self._stop_evt.is_set() or self._ep is None:
            return

        ep = self._ep
        cmd_buf = np.empty(65536, dtype=np.uint8)
        cmd_req = ep.tag_recv(Array(cmd_buf), lib.UCXXTag(TAG_JOINT_COMMAND))
        inflight = []

        while not self._stop_evt.is_set() and ep.alive:
            inflight = [(r, b) for (r, b) in inflight if not r.completed]
            if cmd_req.completed:
                try:
                    cmd_req.check_error()
                    wire_cmd = decode_joint_command(cmd_buf.tobytes())
                    if wire_cmd.position.size == self.num_joints:
                        with self._lock:
                            self.backend.set_joint_target(wire_cmd.position.astype(np.float64))
                        self.commands_received += 1
                except Exception:
                    break
                cmd_req = ep.tag_recv(Array(cmd_buf), lib.UCXXTag(TAG_JOINT_COMMAND))

            with self._lock:
                snap = self.backend.step() if self._step_locally else self.backend.snapshot()
                rgb = self.backend.render_rgb() if self._publish_images else None

            if len(inflight) < 16:
                js_raw = encode_joint_state(
                    snap.positions,
                    snap.velocities,
                    snap.sim_time_ns,
                    names=snap.joint_names,
                    frame_id=self.robot_id,
                )
                js_arr = np.frombuffer(js_raw, dtype=np.uint8).copy()
                inflight.append((ep.tag_send(Array(js_arr), lib.UCXXTag(TAG_JOINT_STATE)), js_arr))

                t_raw = encode_time(snap.sim_time_ns, time.monotonic_ns())
                t_arr = np.frombuffer(t_raw, dtype=np.uint8).copy()
                inflight.append((ep.tag_send(Array(t_arr), lib.UCXXTag(TAG_TIME)), t_arr))

                if rgb is not None:
                    im_meta = encode_image_meta(
                        self.backend.cam_w,
                        self.backend.cam_h,
                        snap.sim_time_ns,
                        encoding="rgb8",
                        frame_id="camera_front",
                    )
                    m_arr = np.frombuffer(im_meta, dtype=np.uint8).copy()
                    b_arr = np.frombuffer(rgb, dtype=np.uint8).copy()
                    inflight.append((ep.tag_send(Array(m_arr), lib.UCXXTag(TAG_IMAGE)), m_arr))
                    inflight.append((ep.tag_send(Array(b_arr), lib.UCXXTag(TAG_IMAGE)), b_arr))

                self.frames_sent += 1

            if self._sleep_s > 0:
                time.sleep(self._sleep_s)

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._worker is not None:
            try:
                self._worker.cancel_inflight_requests()
            except Exception:
                pass
        if self._ep is not None:
            try:
                self._ep.close_blocking(100, 5)
            except Exception:
                pass
            self._ep = None
        self._listener = None
        if self._worker is not None:
            try:
                self._worker.stop_progress_thread()
            except Exception:
                pass
            self._worker = None
        self._ctx = None
        if self._owns_backend:
            self.backend.close()
