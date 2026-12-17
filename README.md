# Project Alfred: Locomotion  
**Unitree R1 – From Flat‑Ground Baseline to Hardware‑Verified Running & Push Recovery**

---

## The Story

This project is a four‑phase journey to make a Unitree R1 humanoid walk, recover, and run — not just in simulation, but on the physical robot.

**Phase 1** was the baseline: the official `unitree_rl_mjlab` flat‑terrain training on an L40S — a reliable walking policy.

**Phase 2** added domain randomization (friction, mass, COM offset, sensor noise) and fine‑tuned on an A100. **Deployed to the physical R1 — uncabled walking around a house with zero falls.**

**Phase 3** tackled real‑world imperfections: hardware jitter from unmodeled actuator dynamics and recovery from heavy pushes. Retrained from scratch with a larger network, actuator‑dynamics randomization, and jitter‑reduction penalties — **and deployed**.

**Phase 4** upgraded the gait from walking to **running** — a true flight phase, energy‑efficient enough for a 1‑mile dirt track — while keeping the deploy‑compatible 83‑dim observation vector. **Hardware‑verified on the physical R1**.

---

## Phase 1: Baseline (No DR)

| **Hardware** | NVIDIA L40S (48 GB VRAM) |
| :--- | :--- |
| **Environments** | 4096 parallel sims |
| **Terrain** | Flat plane |
| **Domain Randomization** | None |
| **Final Reward** | ~30–40 |
| **Episode Length** | 1000 (max) – never falls |
| **Fall Rate** | < 5% |

The baseline policy learned to walk forward, turn, and recover from small disturbances.

---

## Phase 2: Domain Randomization & First Hardware Deployment

| **Hardware** | NVIDIA A100 (40 GB VRAM) |
| :--- | :--- |
| **Environments** | 8192 parallel sims |
| **Terrain** | Flat plane (forced) |
| **Final Reward** | ~58 |
| **Fall Rate** | 0% |

**Sim‑to‑Real success:** the Phase 2 ONNX policy was deployed to the physical R1 via the C++ pipeline. The robot walked uncabled in an unstructured real‑world environment without falling.

### Domain Randomization Parameters
- **Foot friction:** 0.2 – 1.5
- **COM offset:** ±0.07 m
- **Body mass:** 0.8 – 1.2× (scaled)
- **Sensor noise:** Gaussian (0.02 – 0.1 std)
- **Side‑walking fix:** narrowed lateral commands (`lin_vel_y`) and boosted forward reward weight (1.0 → 2.0)

---

## Phase 3: From‑Scratch Robustness (Jitter & Push Recovery) — Deployed

After Phase 2's deployment, two issues remained: slight high‑frequency jitter (unmodeled actuator dynamics in MuJoCo) and an inability to recover from large pushes. Retrained from scratch.

| **Hardware** | NVIDIA A100 (40 GB VRAM) |
| :--- | :--- |
| **Environments** | 8192 parallel sims |
| **Network Size** | 1024×512×256 (up from 512×256×128) |
| **Final Reward** | ~58 |
| **Episode Length** | 1000 (max) – zero falls |

### Key Upgrades
- **Actuator Dynamics Randomization:** PD gains (`kp`/`kd`), effort limits, joint armature, joint friction — forced the policy to learn robust actions that don't rely on perfect sim actuators.
- **Jitter Reduction:** `action_rate_l2` penalty — explicitly discourages high‑frequency action changes.
- **Push Recovery:** widened random push magnitude (x/y to ±0.7) and widened lateral command ranges to ±0.5 to encourage lateral recovery steps.

### Hardware Result (verified on R1 EDU)
- **Uncabled walking:** joystick‑controlled, zero falls around the house.
- **Jitter:** eliminated (actuator DR + action‑rate penalty did their job).
- **Push recovery:** held under physical shoves — ~99.99% survival under persistent random pushes in sim, verified on hardware.
- **Deployment:** FSM sequence `L2+Up` (FixStand) → `R2+A` (Velocity), detached run via `nohup`, DDS network on `eth10`, MD5‑verified policy swap on the robot.

---

## Phase 4: Running Policy (Flight Phase) — Hardware‑Verified

Upgraded from walking to running — a true flight phase — while keeping the deploy‑compatible 83‑dim actor obs. Goal: a 1‑mile run on a dirt track in cold weather (40–65°F) with push recovery.

| **Hardware** | NVIDIA A100 (40 GB VRAM) |
| :--- | :--- |
| **Environments** | 8192 parallel sims |
| **Terrain** | Flat plane (deploy‑compatible, 83‑dim obs) |
| **Network** | 1024×512×256 PPO |
| **Final Reward** | ~61 |
| **Flight Phase** | 0.28 (both feet airborne) |
| **Fall Rate** | 0.0 |

### Key Upgrades
- **Flight‑Phase Reward:** custom binary reward (`both feet found==0`) gated on forward speed > 1.5 m/s — forces a true running gait instead of a fast walk. Ungated weight 3.0 in the fine‑tuned stage was 10× Unitree H1's published flight_phase weight (0.3) — explains the "Mario hop" in early runs.
- **Joint‑Torque Penalty:** `-1e-5` on `joint_torques_l2` — keeps motors cool enough for a 1‑mile run.
- **Multi‑Stage Fine‑Tune:** run‑only (`lin_vel_x=(1.5,2.5)`, `rel_standing=0.0`) → full range (`(-0.5,2.5)`, `rel_standing=0.05`) → jitter fix (`rel_standing=0.15`, `action_rate_l2 -0.01 → -0.025`) → final model: **reward 60.9, flight_phase 0.28, action_rate_l2 -0.427, fell_over 0.0**.
- **Actuator + Cold‑Weather DR:** actuator dynamics (PD gains, effort limits, joint armature, joint friction 0.85–1.15×), effort limits 0.8–1.0× for 40°F derating, friction 0.3–1.2, mass 0.8–1.2×, COM ±0.07 m, Gaussian sensor noise, random pushes every 4–6 s.
- **Deploy‑Compatible Obs:** Flat task (no `height_scan`) — 83‑dim actor obs exactly matching the deploy spec.

### Hardware Result (verified on R1 EDU)
- **Sprint:** 2.5 m/s with visible flight phase.
- **Standing stability:** stick centered → clean stance, no jitter.
- **Stopping:** immediate stop from zero command (Stage C reward engineering — the sim metric `stop_ok_frac` was measuring the wrong population; hardware was never as bad as the logs suggested).
- **Push recovery:** holds under physical shoves.
- **Joystick control:** full FSM sequence; left stick forward = 2.5 m/s, ease back before turns.

---

## Results Comparison

| Metric | Phase 1 (Baseline) | Phase 2 (DR Walker) | Phase 3 (Push Recovery) | Phase 4 (Running) |
| :--- | :--- | :--- | :--- | :--- |
| Mean reward | 30–40 | 58 | 58 | ~61 |
| Episode length | 1000 | 1000 | 1000 | 1000 |
| Sim Fall Rate | <5% | 0% | 0% | 0.0% |
| **Real‑World Walk** | N/A | **Success (0 falls)** | **Success** | — |
| **Real‑World Run** | N/A | N/A | N/A | **Success (2.5 m/s, flight phase)** |
| **Real‑World Jitter** | High | Noticeable | **Reduced / gone** | **Gone** |
| **Push Recovery** | None | None | **Verified** | **Verified** |
| Flight phase | — | — | — | **0.28** |

---

## Engineering Wins (the parts that made it deploy)

- **Silent curriculum override:** found that the stock `velocity_env_cfg.py` `command_vel` curriculum was overwriting training command ranges every reset — first to `lin_vel_x=(-0.5, 1.0)` for 120k steps, then `(-1.0, 2.0)`. The policy was **never commanded 2.5 m/s** — the root cause of every prior run converging to a walk. Fixed by popping `command_vel` (and `terrain_levels`) from the Flat cfg, setting `rel_standing_envs=0.0` for the run stage, and using `lin_vel_x=(1.5, 2.5)`.
- **`rel_standing_envs` default = 0.05** — only 5% of envs ever commanded 0, the root cause of standing jitter and weak stop behavior. Raised to 0.15 in the jitter‑fix stage.
- **17× throughput recovery:** `[WARNING] CUDA Graphs disabled: driver 12.2 < 12.4` → env stepping CPU‑bound at ~8k steps/sec. Upgraded the driver to 550 → **150k steps/sec**.
- **`warp-lang` version vs. CUDA driver:** `1.19.0` refuses to run on driver 12.2 (`Invalid device identifier: cuda:0` / `Failed to allocate ... on device`). Force‑downgraded to `1.17.0` after every `pip install -e .`.
- **`pip install -e .` silently upgraded torch to 2.9.1+cu128** — re‑pinned to `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124`.
- **Checkpoint‑selector bug:** `ls -t model_*.pt | head -1` was picking from a polluted directory. Fixed by identifying the good checkpoint via `action_std` (0.299 vs. 0.575) and explicit `--agent.load-run` / `--agent.load-checkpoint`.
- **ONNX overwritten on every 100‑iter save** — `policy.onnx` is latest, not peak. Peak checkpoints had to be re‑exported.
- **Log buffering through tee** — fixed with `PYTHONUNBUFFERED=1 python -u`.
- **Post‑resume episode‑accumulator refill** — looks like bad reward for ~40 iters; episode length climbs +24/iter to 1000.

---

## Export‑Verification Pipeline (eliminates the 270→83 deploy failure)

The failure that killed the previous Rough‑trained policy: 270‑dim actor obs (with `height_scan`) fed 83 dims by the deploy → policy froze in "arms‑up, no‑step" pose. The checklist that structurally prevents this:

- `actor_state_dict['mlp.0.weight']` shape **`(1024, 83)`** — not `(1024, 270)`.
- **ONNX input `[1, 83]`, output `[1, 24]`** — verified before scp.
- **ONNX metadata `observation_names`** in exact deploy order: `base_ang_vel, projected_gravity, command, phase, joint_pos, joint_vel, actions`.
- **Observation normalizer baked into ONNX:** `obs_normalizer._mean [1, 83]` + `onnx::Div_24 [1, 83]`.
- **`gait_phase` period 0.6 s** on both sides.
- **Action scale / stiffness / damping / `default_joint_pos`** matching.
- **`deploy.yaml` `lin_vel_x: [-0.5, 2.5]`** patched to match training (was `[-0.5, 1.0]` — hardcapped walking speed).

---

## Domain Randomization (sim‑to‑real)

**Actuator dynamics:**
- PD gains (0.85–1.15×), effort limits (0.85–1.15× walker; 0.8–1.0× running for cold‑weather derating), joint armature, joint friction.

**Dynamics / geometry:**
- Foot friction (0.2–1.5 walker; 0.3–1.2 running), body mass (0.8–1.2×), COM offset (±0.07 m).

**Sensors:**
- Gaussian noise on `base_ang_vel` (0.05), `projected_gravity` (0.02), `joint_pos` (0.01), `joint_vel` (0.1); encoder bias ±0.015 rad.

**Disturbances:**
- Random 6‑axis pushes every 4–6 s (x / y / z / roll / pitch / yaw).

**Terrain:**
- Flat plane (deploy‑compatible 83‑dim obs). Rough curriculum used in earlier phases; flat forced for the deployable phases.

---

## Key Code Modifications

The custom configuration lives in `src/tasks/velocity/config/r1/`:

- **`env_cfgs.py`:** modified `unitree_r1_rough_env_cfg` and `unitree_r1_flat_env_cfg` — force flat terrain, inject actuator dynamics randomization (`pd_gains`, `effort_limits`, `joint_armature`, `joint_friction`), widen push‑recovery ranges, add `action_rate_l2` penalty, add the custom `flight_reward`, extend `lin_vel_x` to `(-0.5, 2.5)` with `rel_standing_envs` tuning, pop the silent `command_vel` curriculum, and enforce the 83‑dim actor obs (no `height_scan`).
- **`rl_cfg.py`:** scaled the PPO actor and critic networks to `(1024, 512, 256)`, `obs_normalization=True`, learning rate `3.0e-4` (lowered for from‑scratch running).

---

## Literature Reviewed

- **Safe‑Stop** (UC Berkeley / CMU / Stanford, arXiv 2609.02358) — σ(v)=exp(−v²/v₀²) posture gating, capture region, braking step, smooth stop profile; separate stop policy + stoppability estimators on G1.
- **Gait‑Conditioned RL** (UCL, arXiv 2505.20619) — gait‑ID reward routing for W2S / R2W transitions.
- **SD‑AMP** (HKU, arXiv 2605.18611) — single policy for walk / run / recovery, no mode command at deploy.
- **CLF‑RL** (Caltech, arXiv 2509.19573) — CLF‑guided running, no heuristic rewards.
- **GaitSpan** (Michigan, arXiv 2607.12114) — skill growth from walking to running.
- **Unitree H1's own flight_phase reward** (weight 0.3, gated > 2.0 m/s) — our 3.0 was 10× theirs, explaining the early "Mario hop".

---

## Deployment

Policies are exported as **ONNX** (`policy.onnx`, ~2.9 MB, 83‑dim input) and deployed via the built‑in C++ pipeline:

```bash
cd deploy/robots/r1
mkdir build && cd build
cmake .. && make
./r1_ctrl --network=eth10      # real robot (DDS interface is eth10 on R1 EDU)
# or
./r1_ctrl --network=lo          # simulation test
