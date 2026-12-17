# `dorobot-nexus` Unified Sim Backend Bridge (`DSIM` + `SimControlV1` + Linux UCX)

Exposes real `dorobot-nexus` MuJoCo physics and offscreen RGB camera rendering over:
1. **Cross-platform `DSIM` TCP Data Plane + `SimControlV1` HTTP Control Plane** — directly consumed by `dorobot-studio` (`crates/dorobot-sim-protocol` + `NexusSettings.remote_endpoint`) on Linux, macOS, and Windows with zero C++ dependencies.
2. **Linux Native `libucxx` UCX Tagged FlatBuffers (`--enable-ucx`)** — byte-identical to NVIDIA Isaac Sim 6.2 / `dora-isaac-sim-ucx` (`TAG_JOINT_STATE`, `TAG_TIME`, `TAG_IMAGE`, `TAG_JOINT_COMMAND` `"IJCM"`).

## Quickstart

```bash
# 1. Launch dorobot-nexus with real MuJoCo physics & headless EGL RGB rendering
MUJOCO_GL=egl python3 tools/sim_bridge/nexus_sim_server.py \
  --backend mujoco \
  --mjcf data/adora_nano/adora_nano_floating.xml \
  --width 320 --height 240 \
  --data-port 18400 --control-port 18401

# 2. Optional: also expose Linux libucxx UCX tagged FlatBuffers listener
python3 tools/sim_bridge/nexus_sim_server.py --backend kinematic --enable-ucx

# 3. Run test suite
pytest -v tools/sim_bridge/tests/
```
