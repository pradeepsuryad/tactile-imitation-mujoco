# Study protocol (v1)

This is the protocol of the study: the task, the interfaces between the modules, the training and evaluation rules, and every clarification decided while the study ran. Section numbers are stable; code, tests and the README cite them as `docs/PROTOCOL.md §N`. The protocol identifier written into result files (`"protocol": "CONTRACTS v1"` in `results/summary.json` and `data/manifest.json`) refers to this version. A few simulator, controller and expert source files (`sim/*.py`, `control/*.py`, `expert/scripted.py`) and the generated file `data/raw/summary.json` cite this document by its earlier file name, `CONTRACTS.md`, with the same section numbers. The source files are left byte-for-byte as they were evaluated, because the evaluation records store a hash of them (`env_fingerprint` for the simulator and controller, `policy_fingerprint` for the expert). For the same reason, the comment on `CONTROLLER_FORCE_LIMIT_N` in `sim/constants.py` still says that the controller "stops pushing down" above the limit; it stops further descent but does not lift the end-effector (§10.20). `python -m eval.recompute_check` verifies that all records carry the same simulator hash and that each policy fingerprint matches the current checkpoint or expert source; `python -m eval.run_all` compares the simulator hash with the current source.

The clarifications in §10 are listed in the order they were decided. Each heading says what existed at that moment; none was decided from a result of the study's evaluation. This copy was edited for publication after the study: references to development files and measured development values that are not part of this repository were removed or replaced, some sections were reworded or shortened, headings give dates instead of clock times, a few notes on what happened later were added (for example in §10.18), corrections made after the study are marked where they were made (§10.20, §10.22), and a clause removed from §10.28 is listed in `review/AUDIT.md` (finding 4).

---

## 0. Task in one paragraph

A Franka Panda (MuJoCo Menagerie) holds a cylindrical peg in its gripper by friction and must insert it into a tight square hole in a fixture on the table. Each episode, the hole's true position is randomised. The policy sees only a **noisy estimate** of it, so it has to make contact and search. **Touch** is 2 × 9 normal-force taxels on the finger pads plus a 6-axis wrist force/torque sensor. The research question: does adding touch to ACT and Diffusion Policy improve insertion success, time and contact force?

## 1. Geometry and physics

These are task constants; `sim/constants.py` holds them.

| Item | Value |
|---|---|
| Physics timestep | 0.002 s (500 Hz) |
| Control rate | 20 Hz, so **25 physics substeps per `step()`** |
| Peg | cylinder, radius 10.0 mm, length 60 mm, mass 0.05 kg |
| Hole | square opening of side 20.0 mm + 2 × clearance, made of 4 wall boxes plus a floor; depth 30 mm |
| Radial clearance | **0.5 mm** (constant `CLEARANCE_M = 0.0005`) |
| Hole true position | nominal (0.50, 0.00) m in the robot base frame, plus uniform ±10 mm in x and y, re-sampled every episode |
| Hole estimate given to the policy | true xy + N(0, σ²) per axis; σ ∈ {2 mm (train and eval), 4 mm (eval, out of distribution)} |
| Success | peg bottom ≥ **15 mm** below the hole's top surface, within **300 steps** (15 s) |
| Force safety limit | wrist force magnitude > **60 N** counts as a "force violation" (logged, not terminal) |

## 2. Environment API (`sim/env.py`)

```python
class TactileInsertionEnv:
    def __init__(self, seed: int, noise_sigma_mm: float = 2.0, render: bool = False,
                 max_steps: int = 300, menagerie_root: str = "third_party/mujoco_menagerie"): ...
    def reset(self, seed: int | None = None) -> dict: ...            # returns obs
    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """action: shape (3,), float32, Cartesian end-effector displacement [dx, dy, dz] in metres,
        clipped to +/- 0.005 per step. Orientation is held fixed (peg vertical); the gripper stays closed.
        Returns obs, reward (= success as 1.0 else 0.0), terminated (success), truncated (max_steps), info."""
    def render_frame(self) -> np.ndarray | None: ...                  # RGB, or None if no GL backend
```

**`obs` dict (all float32 numpy arrays):**

| Key | Shape | Content |
|---|---|---|
| `state` | (4,) | end-effector x, y, z (m, base frame), gripper width (m) |
| `hole_estimate` | (2,) | noisy hole x, y (m) |
| `touch_taxels` | (18,) | left pad 3×3 then right pad 3×3, normal force (N), row-major |
| `wrist_ft` | (6,) | fx, fy, fz (N), tx, ty, tz (N·m) at the hand site, gravity-compensated using the free-space reading at reset |

**`info` dict:** `success` (bool), `insertion_depth_m` (float), `peak_wrist_force_n` (float, running max), `force_violation` (bool), `contact_made` (bool), and **`true_hole_xy`** (2,).
`true_hole_xy` is for evaluation and tests **only**. It must never enter `obs`, a dataset or a policy input; `tests/test_no_leakage.py` enforces this.

## 3. Controller API (`control/cartesian.py`)

```python
class CartesianController:
    def __init__(self, model, data, ee_site: str, joint_names: list[str]): ...
    def command(self, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
        """Damped-least-squares IK (SE(3) error, adaptive damping, null-space posture bias).
        Returns joint position targets for the arm actuators. Must reach targets in free space
        to < 1 mm within 5 control steps."""
```

## 4. Expert API (`expert/scripted.py`)

```python
class ScriptedInsertionExpert:
    """Uses ONLY what the policy can see: obs['state'], obs['hole_estimate'], obs['touch_taxels'], obs['wrist_ft'].
    Phases: APPROACH -> DESCEND (until contact) -> SEARCH (spiral, light downward push, touch-biased) -> INSERT -> HOLD."""
    def __init__(self, seed: int): ...
    def reset(self) -> None: ...
    def act(self, obs: dict) -> np.ndarray: ...       # same action format as env.step
```

`expert/generate.py --n_episodes N --sigma_mm 2 --workers K --out data/raw/` writes one `.npz` per episode with arrays `state (T,4)`, `hole_estimate (T,2)`, `touch_taxels (T,18)`, `wrist_ft (T,6)`, the action arrays (see §10.25), plus scalars `success`, `seed`, `sigma_mm`, `steps`. Episodes are **kept even when the expert fails**, and the dataset step filters them, logging counts.

## 5. Datasets (`data/`)

Two LeRobot datasets, built from the **same** successful expert episodes:

| Dataset | Root | `observation.state` | `observation.environment_state` | `action` |
|---|---|---|---|---|
| touch | `data/lerobot/tactile_touch` | (4,) | (26,) = hole_estimate(2) + touch_taxels(18) + wrist_ft(6) | (3,) |
| notouch | `data/lerobot/tactile_notouch` | (4,) | (2,) = hole_estimate | (3,) |

- fps = 20; task string "insert the peg into the hole".
- Same episode list and split for both: 90% train / 10% held-out, by episode, with seed 0.
- `data/manifest.json` records counts (generated, successful, used), split episode ids, LeRobot version and feature shapes.
- Planned fallback if LeRobot's dataset API could not be used: `data/npz/{touch,notouch}/` with the same schema and `"format": "npz_fallback"` in the manifest, disclosed in the README. (Not needed: the LeRobot format was used.)

## 6. Training (`policies/`)

The grid is fixed: **policy ∈ {act, diffusion} × obs ∈ {touch, notouch} × seed ∈ {0, 1, 2} = 12 runs.**

- Run name: `{policy}_{obs}_s{seed}`; outputs go to `runs/{run_name}/` (not committed), with metrics copied to `results/train/{run_name}.json`.
- **Identical** training budget across the touch and notouch runs of the same policy: same steps, batch, learning-rate schedule and model size. Only the input dimension may differ.
- Starting configs (adjust only from the throughput benchmark, and equally for all runs of a policy):
  - **ACT:** dim_model 256, n_heads 8, dim_feedforward 1024, encoder layers 2, decoder layers 1, chunk_size 20, n_action_steps 10, VAE on, kl_weight 10, lr 1e-4, batch 64.
  - **Diffusion Policy:** n_obs_steps 2, horizon 16, n_action_steps 8, down_dims [64, 128, 256], DDIM, 100 training timesteps, 10 inference steps, lr 1e-4, batch 64.
- CPU: `torch.set_num_threads(T)` with T = max(1, physical_cores // concurrent_runs).
- Training metrics JSON: `{"run": str, "policy": str, "obs": str, "seed": int, "steps": int, "wall_s": float, "final_train_loss": float, "val_loss": float|null, "framework": "lerobot-<ver>"|"fallback-<impl>"}`.

## 7. Policy inference wrapper (`policies/infer.py`)

```python
class PolicyRunner:
    def __init__(self, run_dir: str, obs_mode: str, device: str = "cpu"): ...
    def reset(self) -> None: ...                       # clears action queues at episode start
    def act(self, obs: dict) -> np.ndarray: ...        # builds observation.state and observation.environment_state per obs_mode
```

## 8. Evaluation protocol (`eval/`)

- **Paired episodes:** eval seeds are `10_000 + i` for i in 0..49, the **same** list for every run and condition.
- σ ∈ {2 mm, 4 mm}, so 50 episodes × 12 runs × 2 σ = 1,200 policy episodes, plus the expert (50 × 2) as a reference.
- Per-episode record: run, policy, obs, seed, sigma_mm, eval_seed, success, steps, time_s (= steps / 20), insertion_depth_m, peak_wrist_force_n, force_violation, contact_made, failure_mode.
- `failure_mode` ∈ {`none`, `no_contact`, `stuck_on_surface`, `jammed`, `timeout_searching`, `diverged`}, using rules written in `eval/metrics.py`.
- Outputs: `results/eval/{run}_sigma{σ}.jsonl` and `results/summary.json`, with per-condition fields (`success_rate`, `success_ci95`, `n_episodes`, `per_seed_success`, `median_time_s_success`, `mean_peak_force_n`, `force_violation_rate`, `failure_modes`), per-comparison fields (`touch_minus_notouch`, `paired_bootstrap_ci95`, `mcnemar_p`) and the expert reference.
- 95% CIs: **Wilson** for success rates, pooled over 3 seeds × 50 episodes; **paired bootstrap** (10,000 resamples over eval seeds) for touch-minus-notouch; **McNemar** on paired episodes.

## 9. Code layout

| Folder | Contents |
|---|---|
| `sim/` | scene, environment, task constants, simulator acceptance tests |
| `control/` | Cartesian controller |
| `expert/` | scripted expert and demonstration generation |
| `data/` | dataset build, normalisation, manifest |
| `policies/` | ACT and Diffusion Policy configs, training launcher, inference wrapper, in-memory data path |
| `scripts/colab/`, `colab/` | Colab bundle, queue, import |
| `eval/` | evaluation runner, metrics, statistics, recompute check, offline diagnostics |
| `analysis/` | figures, README and claims table generator |
| `results/` | every reported number: per-episode records, summary, training metrics, proofs, diagnostics |
| `tests/` | test suite |

## 10. Clarifications

### Decided before work started (no interface above is changed)

1. **Imports and entry points.** Every top-level folder is a Python package. Entry points run from the repo root as modules: `python -m expert.generate`, `python -m data.build_datasets`, `python -m policies.train`, `python -m eval.run_all`, `python -m eval.recompute_check`, `python -m analysis.make_report`. The Makefile calls them this way.
2. **Shared task constants** live in `sim/constants.py`: `CONTROL_HZ = 20`, `PHYSICS_SUBSTEPS = 25`, `ACTION_LIMIT_M = 0.005`, `MAX_STEPS = 300`, `PEG_RADIUS_M`, `PEG_LENGTH_M`, `CLEARANCE_M`, `HOLE_DEPTH_M`, `HOLE_NOMINAL_XY`, `HOLE_XY_RANGE_M`, `SUCCESS_DEPTH_M = 0.015`, `FORCE_LIMIT_N = 60.0`, `CONTROLLER_FORCE_LIMIT_N = 40.0`, `HOLE_TOP_Z_M` and `PEG_BOTTOM_BELOW_EE_M`. These describe fixed task geometry, so the expert, evaluation and analysis may import them. The hole's true xy is never a constant.
3. **End-effector site.** The scene adds a site named `ee_site` on the Panda hand, between the fingertips. `obs["state"][:3]` is that site's position in the robot base frame.
4. **Env and controller.** `env.step` keeps an integrated Cartesian target: `target += clip(action, ±ACTION_LIMIT_M)`. It calls `CartesianController.command_with_force_limit(target_pos, target_quat, wrist_force_n, limit_n=CONTROLLER_FORCE_LIMIT_N)`, where `wrist_force_n` is the magnitude of the gravity-compensated wrist force. While that force is above the limit, a negative `dz` is not added to the target either, so the target cannot wind up below a surface. This applies identically to the expert and to every policy.
5. **Expert constructor:** `ScriptedInsertionExpert(seed: int, action_noise_mm: float = 0.0)`. Noise is off by default (evaluation uses the default); `expert.generate` passes 0.3.
6. **Training launcher.** `python -m policies.train --policy {act,diffusion} --obs {touch,notouch} --seed N --steps S --threads T`, plus `--dataset_root PATH` and `--run_name NAME` overrides for benchmarks and smoke tests. `policies/act/config.py` and `policies/diffusion/config.py` each define `policy_cli_args() -> list[str]`: the LeRobot `--policy.*` overrides for that policy, the same list for touch and notouch. A run whose name starts with `_` writes under `runs/_scratch/` and never writes into `results/`.
7. **`results/` holds real pipeline outputs only.** Synthetic or placeholder data used to develop code lives in `tests/fixtures/`, `analysis/fixtures/` or `runs/_scratch/`, and is never copied into `results/`, `README.md`, `docs/` or `media/`.
8. **Synthetic development datasets** (same schema as §5, random values) are written by the `data/` tooling to `data/lerobot/_synth_touch` and `data/lerobot/_synth_notouch`.
9. **Evaluation runner options.** `python -m eval.run_all` accepts `--sigmas`, `--n_episodes`, `--workers`, `--runs` (glob) and `--skip_expert`, and is resume-safe.

### Decided 2026-12-09, before any demonstration data, training run or evaluation existed

10. **Normalisation statistics (decided from sensor physics, not from results).** A cylindrical peg between flat pads touches each pad along one line, so many taxels may never carry load. A channel that is constant in training has a standard deviation of zero, and LeRobot divides by it. The rule, applied by one code path in `data/build_datasets.py` to both dataset variants and to every feature:
    - Statistics in `meta/stats.json` are computed from the **training-split episodes**; the manifest records `stats_scope`.
    - A channel is **inactive** when its standard deviation over those frames is below `1e-6` (SI units), or, for the 18 taxel channels, below 10% of the largest taxel standard deviation.
    - An inactive channel is **masked**: its statistics are written as mean 0, std `1e6`, min `-1e6`, max `1e6`, so both mean/std and min/max normalisation map it to about 0 whatever it reads, in training and at test time. Active channels keep their measured statistics unchanged.
    - `data/manifest.json` records `normalisation: {stats_scope, inactive_rule, masked_channels, n_active_taxels}`. The README states how many of the 18 taxels are active.
    - If an end-effector position channel (`observation.state[0:3]`) or any `action` channel is flagged inactive, the build stops with an error. The gripper width (`observation.state[3]`) is constant by design, because the gripper stays closed (§2), so it is masked like any other inactive channel, in both variants (amended before the real dataset build).
11. **Policy runner seeding.** `PolicyRunner.reset(seed: int | None = None)`. Evaluation calls `runner.reset(seed=eval_seed)` at the start of every episode and `runner.act(obs)` at every control step, so the sampling noise of Diffusion Policy is reproducible and the same for touch and notouch on the same evaluation seed.
12. **Diffusion inference steps: 8, not 10** (deviation from §6, listed in the README). The rule set before measuring was: if a 10-step DDIM action chunk takes more than 50 ms on one CPU thread, use 8 steps for every diffusion run. A development benchmark on this machine measured it above that budget (the benchmark output is not part of the committed results; `policies/diffusion/dev/bench_infer.py` reproduces it).
13. **Controller acceptance (§3) regime.** "Within 5 control steps" is measured for target displacements up to the per-step action limit (5 mm), which is all the environment can command.
14. **Sensor layout freeze.** Once the environment was declared ready, the scene, sensor layout and contact parameters change only to fix a confirmed physics bug.

### Decided 2026-12-09, still before any demonstration data for the study, training run or evaluation existed

15. **Finger-pad layout: `dome3`.** Each pad is a 3 × 3 grid of small spherical bumps whose tips lie on the peg's surface, one bump per taxel (`PAD_LAYOUT = "dome3"` in `sim/constants.py`; `"flat"` stays available). Reason: on flat pads a cylinder touches only the middle column, so most taxels never carried load. With `dome3`, all 18 are loaded at rest and the full simulator acceptance passes (`sim/acceptance_results.json`). The README describes the pads this way and says the bumps were shaped to fit the peg.
16. **Sensor saturation.** The environment clips the tared observation channels to a fixed range: each `touch_taxels` channel to ±70 N (the clamping force of one finger), each wrist force component to ±150 N, each wrist torque component to ±15 N·m. No physical load in this task comes near these limits; only simulator contact spikes do (`sim/acceptance_results.json`, `grasp_motion`). The limits are constants in `sim/constants.py` (`TAXEL_RANGE_N`, `WRIST_FORCE_RANGE_N`, `WRIST_TORQUE_RANGE_NM`). `info` metrics (`peak_wrist_force_n`, `peak_wrist_force_raw_n`, `force_violation`) are computed from the unclipped signal. The expert, the datasets and every policy see the same clipped observation.
17. **Normalisation mode of `observation.environment_state`: mean/std for both policies.** ACT already uses it. Diffusion Policy changes from min/max to mean/std for this one feature, in both its touch and notouch runs; its `observation.state` and `action` keep min/max. Reason, from sensor physics: touch channels are heavy-tailed (contact transients reach the saturation limit), and under min/max scaling a single transient sets the scale of a whole channel.
18. **Schedule cuts, in this order and identical for every condition, triggered only by wall-clock time (never by any result):** (1) σ = 4 mm is evaluated on the first 25 evaluation seeds for all 12 runs; (2) then fewer episodes, never below 30, for every run and σ; (3) then fewer training seeds, never below 2, for every condition. Every cut is listed in the README. (No cut was needed.)
19. **Additional statistics** (decided before any result existed). `results/summary.json` keeps every §8 field and adds, per condition: `success_ci95_clustered` (Wilson with a design effect over evaluation-seed clusters), `design_effect`, `n_effective`, `median_time_s_capped` (failures counted as 15 s); per comparison: `signflip_p` (exact sign-flip test on the per-evaluation-seed differences), `signflip_p_holm` (Holm over the 4 comparisons), `per_seed_touch`, `per_seed_notouch`, `seed_ranges_overlap`. README rules (two-sided): σ = 2 mm is the primary comparison; for each comparison the README says "touch helped" only if the paired-bootstrap CI lies entirely above 0 **and** every touch seed is above every notouch seed, "touch hurt" only if the CI lies entirely below 0 **and** every touch seed is below every notouch seed, and otherwise "no detectable difference", quoting the CI bounds; each run's held-out validation loss is reported next to its success rate; a comparison where both arms are at 0% or at 100% is called uninformative; intervals describe evaluation-episode uncertainty for the trained networks, not training-seed variance.
20. **Force limiter, unchanged and disclosed.** While the wrist force is above the limit, the §10.4 limiter stops further descent and raises the target to at most 1 mm below the end-effector (`sim/env.py`), but it does not lift the end-effector, so a policy that keeps pushing down keeps pressing on the surface: in the simulator acceptance test, descents onto the fixture rim at 0.25 to 2 mm per step reached peaks of 44 N to 74 N, and the force at the last step of each descent was 25 N to 38 N (`contact_speed` block of `sim/acceptance_results.json`; one step, not an average). Pressing on the fixture rim can produce simulator contact spikes that saturate taxels (§10.16, §10.23; rim-press test in `results/sim/gripper_decision.json`). The expert descends slowly near contact. All of this applies identically to every condition. The README states that force results are partly bounded by this limiter and vary with approach speed, and that simulator contact spikes can drive taxel readings to their clipping limit. (Corrected after the study; the decision is unchanged. The original item cited a development probe that is not in this repository: descents at 1 to 5 mm per step, run before the 1 mm rule above was added later the same day, before any study demonstration data, so that the code meets §10.4's rule that the target cannot wind up below a surface. In that probe the force left after a descent grew with descent speed and fast impacts on the rim saturated taxels; the item committed the README to saying so and was not updated after the change. Acceptance results from before the change are in `sim/acceptance_results_pre_physics_batch.json` (last-step forces of 42 N to 66 N at 0.25 to 2 mm per step). The item now cites files in this repository and states what they show, and the README follows them.)

### Decided 2026-12-09, after a training throughput rehearsal and before any training run

21. **Model sizes from the throughput benchmark (as §6 allows; identical for every run of a policy, touch and notouch alike).** A rehearsal with all 12 runs training in parallel on the laptop CPU at the §6 sizes gave far too few training steps in the time budget to learn the task. The §6 sizes were chosen for image-conditioned policies; this task has at most 30 input numbers. New sizes: **ACT** dim_model 128, n_heads 4, dim_feedforward 512 (encoder layers 2, decoder layers 1, VAE encoder layers 2, chunk 20, n_action_steps 10, kl_weight 10, lr 1e-4, batch 64 unchanged). **Diffusion Policy** down_dims [32, 64, 128] (everything else unchanged). The step counts are set by §10.22.

### Decided 2026-12-09, before any study training run, demonstration set or evaluation existed

22. **Training runs on Google Colab GPUs, not on the laptop.** The laptop runs the simulator, demonstrations, datasets, evaluation and report. Rules:
    - `policies.train` gains `--device {cpu,cuda,auto}` (default `cpu`), `--save_every N`, `--resume` and `--num_workers`. With `--device cuda` it switches on deterministic GPU settings: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministic algorithms, cuDNN deterministic with benchmark off, TF32 off. It records which of them took effect.
    - `results/train/<run>.json` adds `device`, `gpu_name`, the torch, CUDA, cuDNN and LeRobot versions, `n_resumes`, the determinism flags and `steps_per_s`.
    - **Fairness.** The touch and notouch runs of the same policy and seed train on the same GPU type with the same software. If possible, all 12 runs train on one GPU type. Any difference is listed in the README.
    - **Data integrity.** Colab trains from a bundle built on the laptop. Before training, the Colab job checks every dataset folder's sha256 against `data/manifest.json` and stops on a mismatch. Returned runs are imported with `scripts/colab/import_results.py`, which checks the file hashes written on Colab.
    - **Budget, fixed before any study training run and never from a result of the study's evaluation.** Model sizes stay as in §10.21. Target length: 100,000 steps at batch 64 for both policies (LeRobot's default training length). If a short Colab throughput benchmark showed that the 12 runs did not fit in the available Colab time, the step count would be cut to the largest multiple of 10,000 that fits, equally for every run of that policy. Checkpoints are saved every 10% of the run, for resuming only; only the final checkpoint is evaluated. A resumed run restores the optimiser, scheduler, step and RNG states. Each run's `n_resumes` is listed in the README.
    - **Learnability pilot.** A short local CPU pilot (ACT notouch only, outside the evaluation seeds) is development evidence only and is not reported as a result; its outputs are not part of this repository. It informed two settings: the training budget (this item) and, through an analysis of the demonstrations it was trained on, the clean action labels (§10.25). (Corrected after the study: this bullet said the pilot was not used to choose any setting, and the budget bullet said "never from any success rate"; the pilot's results informed the budget.)
23. **One attempt to fix the grasp spikes, judged only on simulator criteria and time-boxed.** Simulator contact spikes occur when one finger pad loses contact under a saturated, undamped grip.
    - The candidate replaces the saturated constant-force grip with a stiff, damped hold at the grasp width, with a softer pad contact if needed.
    - The candidate is adopted as a fix of a confirmed physics bug (§10.14) only if it meets all of these: on the rim-press protocol at ±2 mm jitter (50 seeds), at most 5 of 50 spike episodes and 0 drops; grasp hold 0 of 100 drops; full simulator acceptance `all_pass`; expert at least 85% at σ = 2 mm on seeds 20000 to 20049; the expert's own contact forces reported before and after.
    - If adopted, demonstrations and datasets are rebuilt, and the README describes the gripper. Otherwise the physics stays frozen and the spikes are disclosed (§10.16, §10.20). No policy result existed or was used. The decision and its evidence are in `results/sim/gripper_decision.json` and `results/proofs/gs4/`.
24. **Sustained force metrics (added before any policy evaluation).**
    - Every §8 field stays.
    - Each episode also records `sustained_peak_wrist_force_n`: the maximum over the episode of the rolling median of the unclipped wrist-force magnitude over 5 control steps (0.25 s).
    - Each episode also records `force_violation_sustained`: that value above the same threshold as `force_violation`.
    - `results/summary.json` adds `mean_sustained_peak_force_n` and `force_violation_sustained_rate` per condition.
    - The README shows both versions and explains that single-step peaks include simulator contact spikes.

### Decided 2026-12-13, still before any study data, training run or evaluation existed

- **§10.23 time box, renewed.** The grasp-fix attempt is time-boxed to 45 minutes from its start. The adoption bar is unchanged.

25. **Clean action labels (DART-style).**
    - **Execution is unchanged.** At every step the expert computes its intended action. The executed action is that action plus the injected noise, using the same noise stream as before, then clipped to the per-step limit and cast to float32. The executed trajectories, and so the expert's success rates, are therefore unchanged.
    - **The training label changes.** The dataset `action` becomes the expert's clean, intended action, after the same per-step clip and float32 cast.
    - **Raw episodes keep both** `action_clean` and `action_executed`. `--audit_env` replays `action_executed`.
    - **Interface change (amends §4):** raw episodes no longer contain `action`. Readers must use `action_clean` or `action_executed`, and the dataset builder rejects old-format raw files. `tests/test_dart_labels.py` checks this.
    - Touch and notouch use the same labels. The README discloses the choice.
    - **Reason:** in the search phase the injected noise is a large share of the action variance, so noisy labels teach the policy to copy noise. The noise is still executed so that the demonstrations keep visiting the off-nominal states a policy must recover from.
26. **Colab budget and GPU type.**
    - **Budget.** The available Colab compute is enough for the §10.22 target, so both policies train for 100,000 steps at batch 64, with no cut.
    - **GPU type.** One type is chosen once, from the Colab benchmark and before any study training run: the type with the shortest total wall time for all 12 runs whose estimated cost fits within half the available compute, leaving room for reruns. All 12 runs use it.
    - **Transfer.** The training bundle reaches Colab by upload to Google Drive. Checkpoints and outputs are written to Drive, so a run that loses its runtime resumes (§10.22).
27. **Fast data path, allowed only if exact.** An in-memory replacement for LeRobot's dataset may be used for training only if the following are shown on the real datasets and saved as a proof file (`results/proofs/fastdata_proof.json`):
    - for every index and for both policies' sampling windows, it returns items identical to LeRobot's `__getitem__`: the same keys, dtypes, shapes, values and padding masks;
    - 20 CPU training steps with it and without it give bit-identical losses.

    It is then used for all 12 runs or for none. It changes speed only, never which samples are seen.

### Added after evaluation (2026-12-14), reporting only

28. **Offline diagnostics.** After the evaluation showed ACT without touch near 0% on all three seeds, an offline diagnostic was added: `python -m eval.offline_diagnostics` runs every trained policy on the held-out demonstration episodes and writes `results/diagnostics/offline_diagnostics.json` (R² of the predicted action against the label per axis, and the response of the commanded dx to a shift of the hole estimate). It reads only trained checkpoints and held-out demonstrations; no evaluation seed is used and nothing was retrained. The README labels this analysis as added after the results.
