# SPDX-License-Identifier: Apache-2.0
"""Real MuJoCo physics & offscreen RGB rendering backend for ``dorobot-nexus`` sim bridge.

Drives real ``mujoco.mj_step`` dynamics and ``mujoco.Renderer`` offscreen RGB frames on any
``dorobot-nexus`` MJCF model (e.g., ``data/adora_nano/adora_nano_floating.xml``) while also
providing a zero-MuJoCo kinematic fallback backend for lightweight CI hosts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PhysicsSnapshot:
    joint_names: Tuple[str, ...]
    positions: np.ndarray      # float64 (N,)
    velocities: np.ndarray     # float64 (N,)
    sim_time_ns: int
    sim_tick: int


class SimPhysicsBackend(Protocol):
    robot_id: str
    backend_kind: str
    renderer_kind: str
    joint_names: Tuple[str, ...]
    cam_w: int
    cam_h: int
    dt_s: float

    def reset(self) -> PhysicsSnapshot: ...
    def set_joint_target(self, target: np.ndarray) -> None: ...
    def estop_hold(self) -> None: ...
    def step(self, *, estop_latched: bool = False) -> PhysicsSnapshot: ...
    def snapshot(self) -> PhysicsSnapshot: ...
    def render_rgb(self) -> bytes: ...
    def close(self) -> None: ...


class KinematicPhysicsBackend:
    """Deterministic pure-NumPy kinematic backend for environments without MuJoCo."""

    def __init__(
        self,
        *,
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
    ) -> None:
        self.robot_id = robot_id
        self.backend_kind = "kinematic"
        self.renderer_kind = "synthetic"
        self.joint_names = tuple(joint_names)
        self.num_joints = len(self.joint_names)
        self.cam_w, self.cam_h = int(cam_size[0]), int(cam_size[1])
        self.dt_s = float(dt_s)

        self._q0 = (
            np.zeros(self.num_joints, dtype=np.float64)
            if initial_q is None
            else np.asarray(initial_q, dtype=np.float64).copy()
        )
        self._q = self._q0.copy()
        self._qd = np.zeros(self.num_joints, dtype=np.float64)
        self._q_target = self._q0.copy()
        self._sim_time_ns = 0
        self._sim_tick = 0

    def reset(self) -> PhysicsSnapshot:
        self._q = self._q0.copy()
        self._qd[:] = 0.0
        self._q_target = self._q0.copy()
        self._sim_time_ns = 0
        self._sim_tick = 0
        return self.snapshot()

    def set_joint_target(self, target: np.ndarray) -> None:
        arr = np.asarray(target, dtype=np.float64)
        if arr.size == self.num_joints:
            self._q_target = arr.copy()

    def estop_hold(self) -> None:
        self._q_target = self._q.copy()
        self._qd[:] = 0.0

    def step(self, *, estop_latched: bool = False) -> PhysicsSnapshot:
        if estop_latched:
            self._qd[:] = 0.0
        else:
            err = self._q_target - self._q
            max_step = 3.0 * self.dt_s
            dq = np.clip(err, -max_step, max_step)
            self._qd = dq / self.dt_s
            self._q = self._q + dq
        self._sim_time_ns += int(round(self.dt_s * 1e9))
        self._sim_tick += 1
        return self.snapshot()

    def snapshot(self) -> PhysicsSnapshot:
        return PhysicsSnapshot(
            joint_names=self.joint_names,
            positions=self._q.copy(),
            velocities=self._qd.copy(),
            sim_time_ns=self._sim_time_ns,
            sim_tick=self._sim_tick,
        )

    def render_rgb(self) -> bytes:
        buf = bytearray(self.cam_w * self.cam_h * 3)
        val = self._sim_tick & 0xFF
        buf[0] = val
        buf[1] = (val * 3) & 0xFF
        buf[2] = 0xAA
        return bytes(buf)

    def close(self) -> None:
        return


class MujocoPhysicsBackend:
    """Real MuJoCo physics + headless EGL/OSMesa RGB camera backend for ``dorobot-nexus``."""

    def __init__(
        self,
        mjcf_path: str | Path,
        *,
        robot_id: Optional[str] = None,
        cam_size: Tuple[int, int] = (320, 240),
        camera_name: Optional[str] = None,
        dt_s: float = 0.02,
        enable_renderer: bool = True,
        kp: float = 20.0,
        kd: float = 2.0,
    ) -> None:
        # Prefer headless EGL on Linux servers unless user already configured MUJOCO_GL
        if os.name == "posix" and not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"

        import mujoco  # noqa: PLC0415

        self._mj = mujoco
        self.mjcf_path = Path(mjcf_path).resolve()
        if not self.mjcf_path.is_file():
            raise FileNotFoundError(f"MJCF file not found: {self.mjcf_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.robot_id = robot_id or self.mjcf_path.stem
        self.backend_kind = "mujoco"
        self.cam_w, self.cam_h = int(cam_size[0]), int(cam_size[1])
        self.camera_name = camera_name
        self.dt_s = float(dt_s)
        self._substeps = max(1, int(round(self.dt_s / float(self.model.opt.timestep))))
        self._kp = float(kp)
        self._kd = float(kd)

        # Discover all 1-DoF hinge/slide joints (skip 7-DoF freejoints)
        names: list[str] = []
        qpos_adrs: list[int] = []
        dof_adrs: list[int] = []
        jnt_ids: list[int] = []
        for jid in range(self.model.njnt):
            jtype = int(self.model.jnt_type[jid])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
                names.append(jname)
                qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
                dof_adrs.append(int(self.model.jnt_dofadr[jid]))
                jnt_ids.append(jid)

        if not names:
            raise ValueError(f"No hinge/slide joints found in MJCF: {self.mjcf_path}")

        self.joint_names = tuple(names)
        self.num_joints = len(self.joint_names)
        self._qpos_adrs = np.asarray(qpos_adrs, dtype=np.int64)
        self._dof_adrs = np.asarray(dof_adrs, dtype=np.int64)

        # Map actuators targeting our joints (if any exist in the MJCF)
        jid_to_idx = {jid: idx for idx, jid in enumerate(jnt_ids)}
        self._act_pairs: list[Tuple[int, int]] = []
        for aid in range(self.model.nu):
            trnid = int(self.model.actuator_trnid[aid, 0])
            if trnid in jid_to_idx:
                self._act_pairs.append((aid, jid_to_idx[trnid]))

        self._q_target = np.zeros(self.num_joints, dtype=np.float64)
        self._sim_tick = 0
        self._enable_renderer = bool(enable_renderer)
        self._renderer = None
        self._renderer_failed = False
        self.renderer_kind = "mujoco-pending" if enable_renderer else "synthetic"
        self.reset()

    def _ensure_renderer(self) -> bool:
        if not self._enable_renderer or self._renderer_failed:
            return False
        if self._renderer is not None:
            return True
        try:
            self._renderer = self._mj.Renderer(self.model, height=self.cam_h, width=self.cam_w)
            self.renderer_kind = f"mujoco-{os.environ.get('MUJOCO_GL', 'default')}"
            return True
        except Exception:
            self._renderer_failed = True
            self.renderer_kind = "synthetic-fallback"
            return False

    def reset(self) -> PhysicsSnapshot:
        self._mj.mj_resetData(self.model, self.data)
        self._mj.mj_forward(self.model, self.data)
        self._q_target = self.data.qpos[self._qpos_adrs].astype(np.float64).copy()
        self._sim_tick = 0
        return self.snapshot()

    def set_joint_target(self, target: np.ndarray) -> None:
        arr = np.asarray(target, dtype=np.float64)
        if arr.size == self.num_joints:
            self._q_target = arr.copy()

    def estop_hold(self) -> None:
        self._q_target = self.data.qpos[self._qpos_adrs].astype(np.float64).copy()
        self.data.qvel[self._dof_adrs] = 0.0
        self.data.qfrc_applied[:] = 0.0

    def step(self, *, estop_latched: bool = False) -> PhysicsSnapshot:
        if estop_latched:
            self.estop_hold()
        for _ in range(self._substeps):
            q = self.data.qpos[self._qpos_adrs]
            qd = self.data.qvel[self._dof_adrs]
            if self._act_pairs:
                for aid, jidx in self._act_pairs:
                    self.data.ctrl[aid] = float(self._q_target[jidx])
            else:
                # Passive/floating MJCF (nu == 0): apply bounded PD joint torques through real MuJoCo dynamics
                tau = np.clip(self._kp * (self._q_target - q) - self._kd * qd, -25.0, 25.0)
                self.data.qfrc_applied[self._dof_adrs] = tau
            self._mj.mj_step(self.model, self.data)
        self._sim_tick += 1
        return self.snapshot()

    def snapshot(self) -> PhysicsSnapshot:
        q = self.data.qpos[self._qpos_adrs].astype(np.float64).copy()
        qd = self.data.qvel[self._dof_adrs].astype(np.float64).copy()
        t_ns = int(round(float(self.data.time) * 1e9))
        return PhysicsSnapshot(
            joint_names=self.joint_names,
            positions=q,
            velocities=qd,
            sim_time_ns=t_ns,
            sim_tick=self._sim_tick,
        )

    def render_rgb(self) -> bytes:
        if self._ensure_renderer():
            assert self._renderer is not None
            if self.camera_name:
                self._renderer.update_scene(self.data, camera=self.camera_name)
            else:
                self._renderer.update_scene(self.data)
            rgb = self._renderer.render()
            return np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
        buf = bytearray(self.cam_w * self.cam_h * 3)
        val = self._sim_tick & 0xFF
        buf[0] = val
        buf[1] = (val * 3) & 0xFF
        buf[2] = 0xAA
        return bytes(buf)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
