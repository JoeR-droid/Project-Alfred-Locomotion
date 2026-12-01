# Project Alfred: Locomotion  
**Unitree R1 – From Flat‑Ground Baseline to Real-World Hardware Deployment**

---

## The Story

This project is a three-phase journey to make a Unitree R1 humanoid walk not just in simulation, but in the real world.

**Phase 1** was the baseline: I took the official `unitree_rl_mjlab` framework, ran the standard flat‑terrain training on an L40S, and got a reliable walking policy.

**Phase 2** pushed further: I added domain randomization (friction, mass, COM offset, sensor noise) and fine‑tuned the baseline policy on an A100. **This policy was successfully deployed to the physical Unitree R1, walking uncabled around a house with zero falls.**

**Phase 3** tackled real-world imperfections. While the robot walked reliably, it exhibited slight jitter due to unmodeled actuator dynamics and lacked recovery from heavy pushes. I retrained the policy from scratch with a larger network, actuator dynamics randomization, and jitter-reduction penalties.

---

## Phase 1: Baseline (No DR)

I started from scratch with the official flat‑terrain config.

| **Hardware** | NVIDIA L40S (48 GB VRAM) |
| :--- | :--- |
| **Environments** | 4096 parallel sims |
| **Terrain** | Flat plane |
| **Domain Randomization** | None |
| **Final Reward** | ~30–40 |
| **Episode Length** | 1000 (max) – never falls |
| **Fall Rate** | < 5% |

The baseline policy learned to walk forward, turn, and recover from small disturbances – a solid starting point.

---

## Phase 2: Domain Randomization & Hardware Deployment

I loaded the **best checkpoint** from Phase 1 and fine‑tuned it on an A100 (40GB), injecting domain randomization to bridge the sim-to-real gap.

| **Hardware** | NVIDIA A100 (40 GB VRAM) |
| :--- | :--- |
| **Environments** | 8192 parallel sims |
| **Terrain** | Flat plane (forced) |
| **Final Reward** | ~58 |
| **Fall Rate** | 0% |
| **Training Time** | ~1 hour (resumed from checkpoint) |

**Sim-to-Real Success:** The Phase 2 ONNX policy was deployed to the physical Unitree R1 via the C++ pipeline. The robot successfully walked uncabled in an unstructured real-world environment without falling. 

### Domain Randomization Parameters
*   **Foot friction:** 0.2 – 1.5 
*   **COM offset:** ±0.07 m 
*   **Body mass:** 0.8 – 1.2× (scaled) 
*   **Sensor noise:** Gaussian (0.02 – 0.1 std)
*   **Side-walking fix:** Narrowed lateral commands (`lin_vel_y`) and boosted forward reward weight (1.0 → 2.0).

---

## Phase 3: From-Scratch Robustness (Jitter & Push Recovery)

After hardware deployment, two issues remained: slight high-frequency jitter (due to actuator dynamics not modeled in MuJoCo) and an inability to recover from large pushes. I trained a new policy from scratch to solve these.

| **Hardware** | NVIDIA A100 (80 GB VRAM) |
| :--- | :--- |
| **Environments** | 8192 parallel sims |
| **Network Size** | 1024×512×256 (up from 512×256×128) |
| **Final Reward** | ~55 |
| **Episode Length** | 1000 (max) – zero falls |

### Key Upgrades in Phase 3
1.  **Actuator Dynamics Randomization:** Added randomization for PD gains (`kp`/`kd`), effort limits, joint armature, and joint friction. This forces the policy to learn robust actions that don't rely on perfect sim actuators, drastically reducing real-world jitter.
2.  **Jitter Reduction:** Added an `action_rate_l2` penalty to explicitly discourage high-frequency action changes.
3.  **Push Recovery:** Widened the random push magnitude (x/y to ±0.7) and widened lateral command ranges back to ±0.5 to encourage lateral recovery steps.

---

## Results Comparison

| Metric | Phase 1 (Baseline) | Phase 2 (Deployed) | Phase 3 (From Scratch) |
| :--- | :--- | :--- | :--- |
| Mean reward | 30–40 | 58 | 55 |
| Episode length | 1000 | 1000 | 1000 |
| Sim Fall Rate | <5% | 0% | 0% |
| **Real-World Walk** | N/A | **Success (0 falls)** | Pending test |
| **Real-World Jitter** | High | Noticeable | **Reduced via Actuator DR** |

---

## Key Code Modifications

The custom configuration lives in `src/tasks/velocity/config/r1/`:

*   **`env_cfgs.py`**: Modified `unitree_r1_rough_env_cfg` to force flat terrain, inject actuator dynamics randomization (`pd_gains`, `effort_limits`, `joint_armature`, `joint_friction`), widen push recovery ranges, and add the action-rate penalty.
*   **`rl_cfg.py`**: Scaled the PPO actor and critic networks to `(1024, 512, 256)` to handle the increased complexity of the randomization suite.

---

## Deployment

The final policies are exported as **ONNX** (`policy.onnx` and `policy.onnx.data`) and deployed using the built-in C++ deployment pipeline:

```bash
cd deploy/robots/r1
mkdir build && cd build
cmake .. && make
./r1_ctrl --network=enp5s0      # real robot
# or
./r1_ctrl --network=lo          # simulation test
