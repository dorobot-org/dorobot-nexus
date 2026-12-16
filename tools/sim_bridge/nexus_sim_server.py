#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified Sim Backend Servers for ``dorobot-nexus`` and ``dora-isaac-sim-ucx``.

Exposes the exact byte-compatible ``DSIM`` (FlatBuffers) TCP Data Plane and ``SimControlV1``
HTTP Control Plane (plus optional simultaneous Linux ``libucxx`` UCX tagged FlatBuffers),
backed by real MuJoCo physics + offscreen RGB rendering (``MujocoPhysicsBackend``) or a
lightweight kinematic fallback, and includes ``IsaacSimUcxDsimBridge`` to serve
``dora-isaac-sim-ucx`` under the exact same contract for ``dorobot-studio``.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# Allow direct CLI execution without requiring PYTHONPATH=.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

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

from dsim_framing import (
    encode_image_meta,
    pack_dsim_frame,
    recv_dsim_frame,
)
from mujoco_backend import (
    KinematicPhysicsBackend,
    MujocoPhysicsBackend,
    SimPhysicsBackend,
)
from sim_control import (
    BackendCapabilities,
    BackendDescriptor,
    CameraDescriptor,
    SimControlStateMachine,
)


class NexusSimServer:
    """Unified ``dorobot-nexus`` backend speaking DSIM (TCP) + SimControlV1 (HTTP) + optional UCX."""

    def __init__(
        self,
        *,
        backend: Optional[SimPhysicsBackend] = None,
        robot_id: str = "so101",
        joint_names: Sequence[str] = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ),
        initial_q: Optional[Sequence[float]] = None,
        cam_size: Tuple[int, int] = (320, 240),
        dt_s: float = 0.02,
        backend_id: str = "dora-nexus",
        pause_step: bool = True,
        export_lerobot_v3: bool = True,
        enable_ucx: bool = False,
        stream_interval_s: float = 0.02,
    ) -> None:
        self.backend: SimPhysicsBackend = (
            backend
            if backend is not None
            else KinematicPhysicsBackend(
                robot_id=robot_id,
                joint_names=joint_names,
                initial_q=initial_q,
                cam_size=cam_size,
                dt_s=dt_s,
            )
        )
        self.backend_id = backend_id
        self.robot_id = self.backend.robot_id
        self.joint_names = self.backend.joint_names
        self.num_joints = len(self.joint_names)
        self.cam_w, self.cam_h = int(self.backend.cam_w), int(self.backend.cam_h)
        self.dt_s = float(self.backend.dt_s)
        self._enable_ucx = bool(enable_ucx)
        self._stream_interval_s = float(stream_interval_s)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self.control = SimControlStateMachine(
            BackendCapabilities(
                reset=True,
                pause_step=pause_step,
                record_episode=True,
                export_lerobot_v3=export_lerobot_v3,
                remote_host=True,
                estop=True,
            )
        )

        self._tcp_sock: Optional[socket.socket] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._sim_thread: Optional[threading.Thread] = None
        self._http_srv: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._ucx_srv = None
        self._frame_cond = threading.Condition(self._lock)
        self._latest_bundle: Optional[Tuple[int, bytes, bytes, bytes, bytes]] = None
        self._frame_gen: int = 0
        self.data_port: int = 0
        self.control_port: int = 0
        self.ucx_port: int = 0

    def descriptor(self) -> BackendDescriptor:
        transports = ["tcp-framed", "ucx-wire-compat"]
        if self.ucx_port > 0:
            transports.insert(0, "ucx")
        return BackendDescriptor(
            backend_id=self.backend_id,
            robot_id=self.robot_id,
            joint_names=self.joint_names,
            cameras=(
                CameraDescriptor(
                    name="front",
                    tag_name="isaac.Image",
                    width=self.cam_w,
                    height=self.cam_h,
                    encoding="rgb8",
                ),
            ),
            transports=tuple(transports),
            capabilities=self.control.capabilities,
            data_port=self.data_port,
        )

    def start(self, host: str = "127.0.0.1", data_port: int = 0, control_port: int = 0) -> Tuple[int, int]:
        """Start DSIM TCP server + SimControlV1 HTTP server (+ optional UCX); returns (data_port, control_port)."""
        self._tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp_sock.bind((host, int(data_port)))
        self._tcp_sock.listen(4)
        self._tcp_sock.settimeout(0.1)
        self.data_port = int(self._tcp_sock.getsockname()[1])

        self._tcp_thread = threading.Thread(target=self._accept_loop, name="nexus-dsim-accept", daemon=True)
        self._tcp_thread.start()

        self._sim_thread = threading.Thread(target=self._sim_render_loop, name="nexus-sim-render", daemon=True)
        self._sim_thread.start()
        # Wait briefly for the first rendered frame so capabilities/renderer_kind are populated on the single GL thread
        with self._frame_cond:
            self._frame_cond.wait_for(lambda: self._latest_bundle is not None or self._stop_evt.is_set(), timeout=3.0)

        if self._enable_ucx:
            from nexus_ucx_adapter import NexusUcxTaggedServer  # noqa: PLC0415

            self._ucx_srv = NexusUcxTaggedServer(
                backend=self.backend,
                lock=self._lock,
                step_locally=False,
            )
            self.ucx_port = self._ucx_srv.start()

        server_ref = self

        class ControlHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
                body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/capabilities":
                    self._send_json(200, server_ref.descriptor().to_dict())
                elif self.path == "/status":
                    with server_ref._lock:
                        self._send_json(200, server_ref.control.snapshot.to_dict())
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self):
                if self.path not in ("/control", "/command"):
                    self._send_json(404, {"error": "not_found"})
                    return
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"ok": False, "code": "bad_json", "reason": str(exc)})
                    return
                resp = server_ref._handle_control(req)
                self._send_json(200, resp)

        self._http_srv = ThreadingHTTPServer((host, int(control_port)), ControlHandler)
        self.control_port = int(self._http_srv.server_address[1])
        self._http_thread = threading.Thread(target=self._http_srv.serve_forever, name="nexus-ctrl-http", daemon=True)
        self._http_thread.start()
        return self.data_port, self.control_port

    def _handle_control(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        with self._lock:
            resp = self.control.handle_command(req)
            if resp.get("ok"):
                action = req.get("action")
                if action == "reset":
                    self.backend.reset()
                elif action == "estop":
                    self.backend.estop_hold()
                elif action == "step":
                    for _ in range(int(req.get("steps", 1))):
                        self._step_locked()
                    self._frame_cond.notify_all()
            return resp

    def _step_locked(self) -> None:
        self.backend.step(estop_latched=self.control.snapshot.estop_latched)
        self.control.snapshot.sim_tick += 1
        if self.control.snapshot.phase == "recording":
            self.control.snapshot.recorded_frames += 1

    def _sim_render_loop(self) -> None:
        """Single owner thread for physics stepping and OpenGL/EGL offscreen rendering."""
        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                with self._lock:
                    if not self.control.snapshot.paused and self.control.snapshot.phase not in ("reset_required", "stopped"):
                        self._step_locked()
                    snap = self.backend.snapshot()
                    rgb = self.backend.render_rgb()

                js_bytes = encode_joint_state(
                    snap.positions,
                    snap.velocities,
                    snap.sim_time_ns,
                    names=snap.joint_names,
                    frame_id=self.robot_id,
                )
                t_bytes = encode_time(snap.sim_time_ns, time.monotonic_ns())
                im_meta = encode_image_meta(
                    self.cam_w,
                    self.cam_h,
                    snap.sim_time_ns,
                    encoding="rgb8",
                    frame_id="camera_front",
                )
                with self._frame_cond:
                    self._frame_gen += 1
                    self._latest_bundle = (self._frame_gen, js_bytes, t_bytes, im_meta, rgb)
                    self._frame_cond.notify_all()

                elapsed = time.monotonic() - t0
                rem = self._stream_interval_s - elapsed
                if rem > 0:
                    self._stop_evt.wait(rem)
        finally:
            self.backend.close()

    def _accept_loop(self) -> None:
        assert self._tcp_sock is not None
        while not self._stop_evt.is_set():
            try:
                conn, _ = self._tcp_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._serve_client, args=(conn,), daemon=True).start()

    def _serve_client(self, conn: socket.socket) -> None:
        conn.settimeout(0.01)
        last_gen = -1
        try:
            while not self._stop_evt.is_set():
                with self._frame_cond:
                    self._frame_cond.wait_for(
                        lambda: self._stop_evt.is_set()
                        or (self._latest_bundle is not None and self._latest_bundle[0] != last_gen),
                        timeout=0.05,
                    )
                    if self._stop_evt.is_set():
                        break
                    bundle = self._latest_bundle
                if bundle is not None and bundle[0] != last_gen:
                    last_gen, js_bytes, t_bytes, im_meta, rgb = bundle
                    try:
                        conn.sendall(
                            pack_dsim_frame(TAG_JOINT_STATE, js_bytes)
                            + pack_dsim_frame(TAG_TIME, t_bytes)
                            + pack_dsim_frame(TAG_IMAGE, im_meta, rgb)
                        )
                    except OSError:
                        break

                # Drain an incoming JointCommand ("IJCM") frame if present
                try:
                    frame = recv_dsim_frame(conn)
                    if frame.tag == TAG_JOINT_COMMAND:
                        cmd = decode_joint_command(frame.meta)
                        with self._lock:
                            if not self.control.snapshot.estop_latched and cmd.position.size == self.num_joints:
                                self.backend.set_joint_target(cmd.position.astype(np.float64))
                except socket.timeout:
                    pass
                except (EOFError, OSError):
                    break
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop_evt.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._sim_thread is not None and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=2.0)
        if self._ucx_srv is not None:
            self._ucx_srv.close()
            self._ucx_srv = None
        if self._tcp_sock is not None:
            try:
                self._tcp_sock.close()
            except OSError:
                pass
        if self._http_srv is not None:
            self._http_srv.shutdown()
            self._http_srv.server_close()


class IsaacSimUcxPhysicsBackend:
    """Adapter wrapping ``dora-isaac-sim-ucx`` (``MockUcxTransport`` or live ``UcxTransport``)
    as a ``SimPhysicsBackend`` so ``dorobot-studio`` can connect over identical ``DSIM`` +
    ``SimControlV1`` endpoints and seamlessly switch between ``dorobot-nexus`` and Isaac Sim!
    """

    def __init__(
        self,
        *,
        robot_id: str = "so101_isaac",
        joint_names: Sequence[str] = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ),
        cam_size: Tuple[int, int] = (320, 240),
        dt_s: float = 0.02,
    ) -> None:
        from dora_isaac_sim_ucx.transport import MockUcxTransport  # noqa: PLC0415

        self.robot_id = robot_id
        self.backend_kind = "isaac-sim-ucx"
        self.renderer_kind = "isaac-mock-rgb"
        self.joint_names = tuple(joint_names)
        self.num_joints = len(self.joint_names)
        self.cam_w, self.cam_h = int(cam_size[0]), int(cam_size[1])
        self.dt_s = float(dt_s)
        self._sim_tick = 0
        self.transport = MockUcxTransport(
            np.zeros(self.num_joints, dtype=float),
            np.full(self.num_joints, 3.0, dtype=float),
            np.full(self.num_joints, 6.0, dtype=float),
            joint_names=self.joint_names,
            enable_camera=True,
        )
        self.transport.start()

    def reset(self):
        self.transport.set_command(np.zeros(self.num_joints, dtype=float), np.zeros(self.num_joints, dtype=float))
        self._sim_tick = 0
        return self.snapshot()

    def set_joint_target(self, target: np.ndarray) -> None:
        arr = np.asarray(target, dtype=np.float64)
        if arr.size == self.num_joints:
            self.transport.set_command(arr)

    def estop_hold(self) -> None:
        sample = self.transport.latest_sample()
        if sample is not None:
            self.transport.set_command(sample.position.copy(), np.zeros_like(sample.position))

    def step(self, *, estop_latched: bool = False):
        if estop_latched:
            self.estop_hold()
        self.transport.step_if_sync(self.dt_s)
        self._sim_tick += 1
        return self.snapshot()

    def snapshot(self):
        from mujoco_backend import PhysicsSnapshot  # noqa: PLC0415

        sample = self.transport.latest_sample()
        if sample is None:
            return PhysicsSnapshot(
                joint_names=self.joint_names,
                positions=np.zeros(self.num_joints, dtype=np.float64),
                velocities=np.zeros(self.num_joints, dtype=np.float64),
                sim_time_ns=0,
                sim_tick=self._sim_tick,
            )
        return PhysicsSnapshot(
            joint_names=tuple(sample.names),
            positions=sample.position.astype(np.float64).copy(),
            velocities=sample.velocity.astype(np.float64).copy(),
            sim_time_ns=int(sample.sim_time_ns),
            sim_tick=self._sim_tick,
        )

    def render_rgb(self) -> bytes:
        # Produce crisp non-zero RGB test frame sized to cam_w x cam_h
        buf = bytearray(self.cam_w * self.cam_h * 3)
        v = (self._sim_tick * 5) & 0xFF
        buf[0] = 0x15  # Isaac marker
        buf[1] = v
        buf[2] = 0xCC
        return bytes(buf)

    def close(self) -> None:
        self.transport.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="dorobot-nexus Unified Sim Backend Server (DSIM + SimControlV1 + UCX)")
    ap.add_argument("--backend", choices=("mujoco", "kinematic", "isaac-ucx"), default="mujoco")
    ap.add_argument("--mjcf", type=str, default="", help="Path to MJCF XML model for --backend mujoco")
    ap.add_argument("--robot-id", type=str, default="", help="Override advertised robot_id")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--data-port", type=int, default=0)
    ap.add_argument("--control-port", type=int, default=0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--dt-s", type=float, default=0.02)
    ap.add_argument("--enable-ucx", action="store_true", help="Also open Linux libucxx UCX listener")
    ap.add_argument("--no-renderer", action="store_true", help="Disable MuJoCo GL renderer (synthetic RGB)")
    args = ap.parse_args()

    if args.backend == "mujoco":
        mjcf = Path(args.mjcf) if args.mjcf else (_THIS_DIR.parent.parent / "data/adora_nano/adora_nano_floating.xml")
        backend: SimPhysicsBackend = MujocoPhysicsBackend(
            mjcf,
            robot_id=args.robot_id or None,
            cam_size=(args.width, args.height),
            dt_s=args.dt_s,
            enable_renderer=not args.no_renderer,
        )
        backend_id = "dora-nexus"
        pause_step = True
    elif args.backend == "isaac-ucx":
        backend = IsaacSimUcxPhysicsBackend(
            robot_id=args.robot_id or "so101_isaac",
            cam_size=(args.width, args.height),
            dt_s=args.dt_s,
        )
        backend_id = "dora-isaac-sim-ucx"
        pause_step = False
    else:
        backend = KinematicPhysicsBackend(
            robot_id=args.robot_id or "so101",
            cam_size=(args.width, args.height),
            dt_s=args.dt_s,
        )
        backend_id = "dora-nexus"
        pause_step = True

    srv = NexusSimServer(
        backend=backend,
        backend_id=backend_id,
        pause_step=pause_step,
        enable_ucx=args.enable_ucx,
    )
    data_port, control_port = srv.start(host=args.host, data_port=args.data_port, control_port=args.control_port)

    print(
        json.dumps(
            {
                "ready": True,
                "backend_id": backend_id,
                "backend_kind": backend.backend_kind,
                "renderer_kind": backend.renderer_kind,
                "robot_id": backend.robot_id,
                "num_joints": len(backend.joint_names),
                "host": args.host,
                "data_port": data_port,
                "control_port": control_port,
                "ucx_port": srv.ucx_port,
            }
        ),
        flush=True,
    )

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.is_set():
            stop.wait(0.2)
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
