# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & integration tests for ``dorobot-nexus`` Unified Sim Backend Bridge."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SIM_DIR.parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from dsim_framing import (
    encode_image_meta,
    pack_dsim_frame,
    project_image_to_nexus_preview,
    project_joint_state_to_studio_pose_frame,
    unpack_dsim_frame,
)
from mujoco_backend import MujocoPhysicsBackend
from nexus_sim_server import IsaacSimUcxPhysicsBackend, NexusSimServer
from studio_client import StudioNexusTcpClient

try:
    from dora_isaac_sim_ucx.wire_codec import (
        TAG_IMAGE,
        TAG_JOINT_COMMAND,
        TAG_JOINT_STATE,
        TAG_TIME,
        decode_image_meta,
        decode_joint_state,
        decode_time,
        encode_joint_command,
        encode_joint_state,
    )
except ImportError:
    from wire_codec import (
        TAG_IMAGE,
        TAG_JOINT_COMMAND,
        TAG_JOINT_STATE,
        TAG_TIME,
        decode_image_meta,
        decode_joint_state,
        decode_time,
        encode_joint_command,
        encode_joint_state,
    )


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _wait_until(pred, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


def test_dsim_framing_and_projections():
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6], dtype=np.float32)
    qd = np.zeros_like(q)
    raw = encode_joint_state(q, qd, 123_456_789, names=("j0", "j1", "j2", "j3", "j4", "j5"), frame_id="so101")
    packed = pack_dsim_frame(TAG_JOINT_STATE, raw)
    frame, consumed = unpack_dsim_frame(packed)
    assert consumed == len(packed)
    assert frame.tag == TAG_JOINT_STATE
    js = decode_joint_state(frame.meta)
    np.testing.assert_allclose(js.position, q, atol=1e-6)
    topic, pose = project_joint_state_to_studio_pose_frame(
        js,
        robot_id="so101",
        session_id="s1",
        model_id="so101_v1",
        sequence=1,
        capture_monotonic_ns=123_456_789,
    )
    assert topic == "dorobot/telemetry/v1/robots/so101/sessions/s1/joint_state"
    assert pose["robot_id"] == "so101"
    assert len(pose["joints"]) == 6

    im_meta = encode_image_meta(64, 48, 999, encoding="rgb8", frame_id="cam")
    meta = decode_image_meta(im_meta)
    blob = bytes([7] * (64 * 48 * 3))
    preview = project_image_to_nexus_preview(meta, blob, sequence=5)
    assert len(preview) == 12 + 64 * 48 * 3


def test_kinematic_nexus_sim_server_full_lifecycle_and_fail_closed():
    srv = NexusSimServer(cam_size=(160, 120), stream_interval_s=0.01)
    dp, cp = srv.start()
    try:
        cli = StudioNexusTcpClient("127.0.0.1", dp, cp)
        desc = cli.connect()
        assert desc["backend_id"] == "dora-nexus"
        assert desc["capabilities"]["pause_step"] is True

        assert cli.send_control("reset")["ok"] is True
        assert cli.send_control("pause")["ok"] is True
        step_resp = cli.send_control("step", steps=3)
        assert step_resp["ok"] is True
        assert step_resp["snapshot"]["sim_tick"] >= 3

        assert cli.send_control("resume")["ok"] is True
        cli.send_joint_command([0.25, -0.15, 0.1, 0.0, 0.0, 0.4])

        assert _wait_until(
            lambda: cli.latest_joint_state() is not None and float(cli.latest_joint_state().position[0]) > 0.15
        )
        assert _wait_until(lambda: cli.latest_image() is not None)
        meta, blob = cli.latest_image()
        assert (meta.width, meta.height) == (160, 120)
        assert len(blob) == 160 * 120 * 3

        # E-stop latches and bumps control_epoch
        es = cli.send_control("estop")
        assert es["ok"] is True
        assert es["snapshot"]["estop_latched"] is True

        # Abrupt server close triggers fail-closed disconnect
        srv.close()
        assert _wait_until(lambda: cli.fault_reason() is not None, timeout_s=3.0)
        assert "FAULT_DISCONNECTED" in (cli.fault_reason() or "")
        with pytest.raises(RuntimeError):
            cli.send_joint_command([0.0] * 6)
        cli.close()
    finally:
        srv.close()


@pytest.mark.skipif(not _has_module("mujoco"), reason="mujoco not installed in this Python env")
def test_real_mujoco_adora_nano_physics_and_egl_rendering():
    mjcf = REPO_ROOT / "data" / "adora_nano" / "adora_nano_floating.xml"
    assert mjcf.is_file(), f"Expected MJCF at {mjcf}"
    backend = MujocoPhysicsBackend(mjcf, cam_size=(160, 120), dt_s=0.02, enable_renderer=True)
    srv = NexusSimServer(backend=backend, stream_interval_s=0.01)
    dp, cp = srv.start()
    try:
        cli = StudioNexusTcpClient("127.0.0.1", dp, cp)
        desc = cli.connect()
        assert desc["backend_id"] == "dora-nexus"
        assert desc["robot_id"] == "adora_nano_floating"
        assert len(desc["joint_names"]) == 17

        assert cli.send_control("reset")["ok"] is True
        target = np.zeros(len(desc["joint_names"]), dtype=np.float32)
        target[3] = 0.45  # head_pan_joint
        target[5] = 0.35  # left_j1_yaw
        cli.send_joint_command(target.tolist())

        assert _wait_until(
            lambda: cli.latest_joint_state() is not None
            and (abs(float(cli.latest_joint_state().position[3])) > 0.02
                 or abs(float(cli.latest_joint_state().position[5])) > 0.02),
            timeout_s=4.0,
        ), "Real MuJoCo joints must physically respond to JointCommand"

        assert _wait_until(
            lambda: cli.latest_image() is not None
            and np.frombuffer(cli.latest_image()[1], dtype=np.uint8).std() > 1.0,
            timeout_s=4.0,
        ), f"Expected real rendered RGB frame (renderer={backend.renderer_kind})"

        meta, blob = cli.latest_image()
        assert (meta.width, meta.height) == (160, 120)
        assert len(blob) == 160 * 120 * 3
        assert cli.latest_joint_state().timestamp_ns > 0
        cli.close()
    finally:
        srv.close()


@pytest.mark.skipif(
    not (_has_module("ucxx") and _has_module("dora_isaac_sim_ucx")),
    reason="ucxx or dora_isaac_sim_ucx not installed in this Python env",
)
def test_live_libucxx_tagged_flatbuffers_and_isaac_dsim_bridge():
    os.environ.setdefault("UCX_TLS", "tcp,self")
    os.environ.setdefault("UCX_CM_USE_ALL_DEVICES", "n")
    import ucxx._lib.libucxx as lib
    from ucxx._lib.arr import Array
    from nexus_ucx_adapter import NexusUcxTaggedServer

    # 1) Live libucxx tagged FlatBuffers throughput & round-trip
    ucx_srv = NexusUcxTaggedServer(sleep_s=0.001)
    port = ucx_srv.start()
    ctx = lib.UCXContext()
    worker = lib.UCXWorker(ctx, False, False)
    worker.start_progress_thread(False)
    ep = worker.create_endpoint_from_hostname("127.0.0.1", port, True)
    try:
        cmd_raw = encode_joint_command(
            np.array([0.2, -0.1, 0.3, 0.0, 0.1, 0.5], dtype=np.float32),
            1000,
            names=ucx_srv.joint_names,
        )
        cmd_arr = np.frombuffer(cmd_raw, dtype=np.uint8).copy()
        sreq = ep.tag_send(Array(cmd_arr), lib.UCXXTag(TAG_JOINT_COMMAND))
        while not sreq.completed:
            time.sleep(0.0005)
        sreq.check_error()

        t0 = time.monotonic()
        n_recv = 25
        last_q = None
        for _ in range(n_recv):
            js_buf = np.empty(65536, dtype=np.uint8)
            t_buf = np.empty(4096, dtype=np.uint8)
            r1 = ep.tag_recv(Array(js_buf), lib.UCXXTag(TAG_JOINT_STATE))
            r2 = ep.tag_recv(Array(t_buf), lib.UCXXTag(TAG_TIME))
            while not (r1.completed and r2.completed):
                time.sleep(0.0005)
            r1.check_error()
            r2.check_error()
            last_q = decode_joint_state(js_buf.tobytes())
            assert decode_time(t_buf.tobytes()).time_ns > 0
        elapsed = time.monotonic() - t0
        assert last_q is not None and float(last_q.position[0]) > 0.05
        assert elapsed < 3.0
    finally:
        ep.close_blocking(100, 5)
        worker.stop_progress_thread()
        ucx_srv.close()

    # 2) IsaacSimUcxPhysicsBackend served over identical DSIM + SimControlV1 endpoints
    isaac_backend = IsaacSimUcxPhysicsBackend(cam_size=(160, 120))
    srv = NexusSimServer(
        backend=isaac_backend,
        backend_id="dora-isaac-sim-ucx",
        pause_step=False,
        stream_interval_s=0.01,
    )
    dp, cp = srv.start()
    try:
        cli = StudioNexusTcpClient("127.0.0.1", dp, cp)
        desc = cli.connect()
        assert desc["backend_id"] == "dora-isaac-sim-ucx"
        assert desc["capabilities"]["pause_step"] is False
        assert cli.send_control("reset")["ok"] is True
        assert cli.send_control("pause")["ok"] is False
        assert _wait_until(lambda: cli.latest_image() is not None)
        cli.close()
    finally:
        srv.close()
