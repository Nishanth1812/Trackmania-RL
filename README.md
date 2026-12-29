<p align="center">
  <img src="docs/brand/banner.png" width="100%" alt="Trackmania-RL: telemetry-only SAC for Trackmania 2020 with local 20 Hz Windows inference and remote Modal T4 GPU training.">
</p>

# Trackmania-RL

[Website](https://nishanth1812.github.io/Trackmania-RL/) &middot; [Implementation plan](PLAN.md) &middot; [Brand guide](docs/brand/README.md)

**Status:** Active work in progress. Local telemetry/control/reset plumbing, the `tracks/v1` reference route (`1,291.3 m`, `42.53 s`), route-based observation/reward rules, and the Modal T4 GPU trainer verification (M6) are in place. Full live policy training (Phase J) has **not** been run yet; this repository makes no claim of a trained finishing lap.

## Architecture

- **Windows (real-time game + inference):** Trackmania 2020, Openplanet (`TMRL_GrabData` on localhost TCP 9000), a custom `rtgym` telemetry environment, `vgamepad` continuous Xbox controller (`[gas, brake, steer]`), and one TMRL `RolloutWorker` running CPU PyTorch at 20 Hz. Driving actions never wait on the network.
- **Modal T4 GPU (off-policy trainer):** One Modal function runs the TMRL `Server`, replay memory (`1,000,000` transitions), and SAC `Trainer` (`SquashedGaussianMLPActor` + `MLPActorCritic`, hidden sizes `256×256`) with checkpoints stored on a Modal Volume.
- **Authenticated encrypted transport:** Experiences and actor weight snapshots cross a Modal raw-TCP tunnel (`port 55555`) protected by TMRL TLS with a pinned self-signed certificate and a unique shared password stored in a Modal Secret.

## Observation & reward boundary

Stock TMRL LIDAR extracts rays from screenshots; V1 explicitly excludes screenshots and CNNs. Instead, the actor receives a 3-tuple of **21 `float32` values**:

- `15` normalized telemetry and recorded-route features (speed, motion, lateral offset within a `±10 m` corridor, upcoming route turns, validity flag).
- `2 × 3` previous continuous actions (`[gas, brake, steer]` appended by `rtgym`).

This is **map-assisted telemetry driving** against a locally recorded route (`tracks/v1/route.npz`), not physical LIDAR. See [tracks/v1/metadata.json](tracks/v1/metadata.json) for recorded caveats (including a 4.985 s stationary window-focus gap at spawn and unverified speed-unit calibration).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/env/` | `TelemetryClient` (44-byte `<11f` packet decoder with reconnect/freshness checks) and `TelemetryInterface` |
| `src/reward/` | `Route` projection, 15-float feature builder, and `ProgressReward` |
| `src/pipeline.py` | Shared spaces, explicit TMRL/SAC constructor bindings, and `run_worker()` |
| `deployment/modal_app.py` | Modal T4 image, trainer function, TCP tunnel, and GPU/benchmark checks |
| `scripts/` | Config bootstrap (`bootstrap_config.py`), local & pipeline smoke checks, TLS cert helper, route recorder, offline lap replay |
| `configs/` | `common.json` plus `local.json`, `windows.json`, and `modal.json` overlays |
| `tracks/v1/` | Reference route (`route.npz`, `1,292` points at 1 m spacing) and `metadata.json` |
| `tests/self_check.py` | Offline contract verification for packets, spaces, reward fixtures, and replay boundaries |
| `train.py` | Entry point (`--role server|trainer|worker --profile windows|modal`) |

## Quick checks

```powershell
# Offline contract checks (no game or Modal required)
.\.venv\Scripts\python.exe tests\self_check.py

# Prepare local smoke config and verify pipeline round-trip
.\.venv\Scripts\python.exe scripts\bootstrap_config.py --profile local --server 127.0.0.1 --run-name pipeline_smoke --smoke
.\.venv\Scripts\python.exe scripts\smoke_pipeline.py local --updates 1
```

See [PLAN.md](PLAN.md) for the complete Phases A–L engineering specification, safety watchdogs, and verification gates.
