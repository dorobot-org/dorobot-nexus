# SPDX-License-Identifier: Apache-2.0
"""Unified SimControlV1 capability advertisement and 15-phase state machine.

Generalizes ``dorobot-studio-core/src/api/nexus.rs`` and ``tools/nexus_workflow/capture.py``
so both ``dora-nexus`` (full reset/pause/step/record/save) and ``dora-isaac-sim-ucx``
(capability-negotiated subset + fail-closed estop/epoch fencing) share one control plane.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CONTROL_PROTOCOL_VERSION = 1

VALID_PHASES = frozenset(
    {
        "starting",
        "reset_required",
        "resetting",
        "ready",
        "paused",
        "recording",
        "review",
        "saving",
        "saved",
        "training",
        "running",
        "stopping",
        "stopped",
        "completed",
        "failed",
        "estopped",
    }
)

ACTION_ALLOWED_PHASES: Dict[str, frozenset[str]] = {
    "reset": frozenset({"starting", "reset_required", "ready", "paused", "saved", "stopped", "estopped"}),
    "pause": frozenset({"ready"}),
    "resume": frozenset({"paused"}),
    "step": frozenset({"paused"}),
    "record": frozenset({"ready"}),
    "finish": frozenset({"recording"}),
    "save": frozenset({"review"}),
    "discard": frozenset({"review"}),
    "estop": VALID_PHASES,
    "rearm": frozenset({"estopped"}),
    "stop": VALID_PHASES,
}


@dataclass(frozen=True)
class CameraDescriptor:
    name: str
    tag_name: str
    width: int
    height: int
    encoding: str = "rgb8"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tag_name": self.tag_name,
            "width": int(self.width),
            "height": int(self.height),
            "encoding": self.encoding,
        }


@dataclass(frozen=True)
class BackendCapabilities:
    reset: bool = True
    pause_step: bool = True
    record_episode: bool = True
    export_lerobot_v3: bool = True
    remote_host: bool = True
    estop: bool = True

    def to_dict(self) -> Dict[str, bool]:
        return {
            "reset": self.reset,
            "pause_step": self.pause_step,
            "record_episode": self.record_episode,
            "export_lerobot_v3": self.export_lerobot_v3,
            "remote_host": self.remote_host,
            "estop": self.estop,
        }


@dataclass(frozen=True)
class BackendDescriptor:
    backend_id: str
    robot_id: str
    joint_names: Tuple[str, ...]
    cameras: Tuple[CameraDescriptor, ...]
    transports: Tuple[str, ...]
    capabilities: BackendCapabilities
    data_port: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_version": CONTROL_PROTOCOL_VERSION,
            "backend_id": self.backend_id,
            "robot_id": self.robot_id,
            "joint_names": list(self.joint_names),
            "cameras": [c.to_dict() for c in self.cameras],
            "transports": list(self.transports),
            "capabilities": self.capabilities.to_dict(),
            "data_port": int(self.data_port),
        }


@dataclass
class ControlSnapshot:
    version: int = CONTROL_PROTOCOL_VERSION
    phase: str = "reset_required"
    message: str = "Backend ready for scene reset"
    ack: int = 0
    control_epoch: int = 1
    reset_id: int = 0
    sim_tick: int = 0
    paused: bool = False
    estop_latched: bool = False
    recorded_frames: int = 0
    saved_episodes: int = 0
    task_success: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "phase": self.phase,
            "message": self.message,
            "ack": self.ack,
            "control_epoch": self.control_epoch,
            "reset_id": self.reset_id,
            "sim_tick": self.sim_tick,
            "paused": self.paused,
            "estop_latched": self.estop_latched,
            "recorded_frames": self.recorded_frames,
            "saved_episodes": self.saved_episodes,
            "task_success": self.task_success,
        }


class SimControlStateMachine:
    """Deterministic SimControlV1 state machine enforcing monotonic command IDs, capabilities, and fail-closed estop."""

    def __init__(self, capabilities: BackendCapabilities) -> None:
        self.capabilities = capabilities
        self.snapshot = ControlSnapshot()

    def handle_command(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        version = req.get("version")
        cmd_id = req.get("id")
        action = req.get("action")

        if type(version) is not int or version != CONTROL_PROTOCOL_VERSION:
            return {"ok": False, "code": "unsupported_version", "snapshot": self.snapshot.to_dict()}
        if type(cmd_id) is not int or cmd_id <= self.snapshot.ack:
            return {
                "ok": False,
                "code": "stale_command_id",
                "reason": f"id {cmd_id!r} must exceed ack {self.snapshot.ack}",
                "snapshot": self.snapshot.to_dict(),
            }
        if not isinstance(action, str) or action not in ACTION_ALLOWED_PHASES:
            self.snapshot.ack = cmd_id
            return {"ok": False, "code": "unknown_action", "snapshot": self.snapshot.to_dict()}

        # Capability check before state mutation
        if action in ("pause", "resume", "step") and not self.capabilities.pause_step:
            self.snapshot.ack = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "pause_step unsupported by backend", "snapshot": self.snapshot.to_dict()}
        if action in ("record", "finish") and not self.capabilities.record_episode:
            self.snapshot.ack = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "record_episode unsupported", "snapshot": self.snapshot.to_dict()}
        if action == "save" and not self.capabilities.export_lerobot_v3:
            self.snapshot.ack = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "export_lerobot_v3 unsupported", "snapshot": self.snapshot.to_dict()}

        if self.snapshot.phase not in ACTION_ALLOWED_PHASES[action]:
            self.snapshot.ack = cmd_id
            return {
                "ok": False,
                "code": "invalid_phase",
                "reason": f"Action {action!r} unavailable while phase={self.snapshot.phase!r}",
                "snapshot": self.snapshot.to_dict(),
            }

        self.snapshot.ack = cmd_id

        if action == "estop":
            self.snapshot.estop_latched = True
            self.snapshot.control_epoch += 1
            self.snapshot.paused = False
            self.snapshot.phase = "estopped"
            self.snapshot.message = f"Fail-closed estop latched (control_epoch={self.snapshot.control_epoch})"
            return {"ok": True, "code": "ok", "snapshot": self.snapshot.to_dict()}

        if action == "rearm":
            self.snapshot.estop_latched = False
            self.snapshot.control_epoch += 1
            self.snapshot.phase = "reset_required"
            self.snapshot.message = f"Rearmed cleanly (control_epoch={self.snapshot.control_epoch}); reset scene to proceed"
            return {"ok": True, "code": "ok", "snapshot": self.snapshot.to_dict()}

        if action == "reset":
            self.snapshot.estop_latched = False
            self.snapshot.paused = False
            self.snapshot.reset_id += 1
            self.snapshot.recorded_frames = 0
            self.snapshot.task_success = None
            self.snapshot.phase = "ready"
            self.snapshot.message = f"Scene reset #{self.snapshot.reset_id} confirmed"
        elif action == "pause":
            self.snapshot.paused = True
            self.snapshot.phase = "paused"
            self.snapshot.message = "Simulation paused"
        elif action == "resume":
            self.snapshot.paused = False
            self.snapshot.phase = "ready"
            self.snapshot.message = "Simulation resumed"
        elif action == "step":
            steps = int(req.get("steps", 1))
            if steps < 1 or steps > 1000:
                return {"ok": False, "code": "bad_request", "reason": "steps must be 1..1000", "snapshot": self.snapshot.to_dict()}
            self.snapshot.sim_tick += steps
            self.snapshot.message = f"Stepped {steps} tick(s) to sim_tick={self.snapshot.sim_tick}"
        elif action == "record":
            self.snapshot.recorded_frames = 0
            self.snapshot.task_success = None
            self.snapshot.phase = "recording"
            self.snapshot.message = "Recording synchronized episode"
        elif action == "finish":
            self.snapshot.phase = "review"
            self.snapshot.task_success = True
            self.snapshot.message = f"Captured {self.snapshot.recorded_frames} frames; awaiting save/discard"
        elif action == "save":
            self.snapshot.saved_episodes += 1
            self.snapshot.phase = "saved"
            self.snapshot.message = f"Saved LeRobot v3 episode #{self.snapshot.saved_episodes}"
        elif action == "discard":
            self.snapshot.recorded_frames = 0
            self.snapshot.task_success = None
            self.snapshot.phase = "reset_required"
            self.snapshot.message = "Episode discarded; reset required"
        elif action == "stop":
            self.snapshot.phase = "stopped"
            self.snapshot.message = "Session stopped cleanly"

        return {"ok": True, "code": "ok", "snapshot": self.snapshot.to_dict()}
