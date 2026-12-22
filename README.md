# Does touch help imitation-learned peg insertion? A paired study in MuJoCo

A simulated Franka Panda must insert a peg (radius 10 mm) into a square hole with 0.5 mm radial clearance, knowing the hole position only from a noisy estimate: the true position plus Gaussian noise with standard deviation σ per axis (2 mm, as in the demonstrations, or 4 mm). **Does adding touch (18 simulated normal-force taxels plus a 6-axis wrist force/torque sensor) raise the success of ACT and Diffusion Policy trained by imitation?** Simulation only, scripted-expert demonstrations, no tactile images.

![Demo: same evaluation episode, three trained policies](media/demo.gif)

*Three runs on one test scene; the runs and the scene were both chosen after the evaluation (the first evaluation seed at the primary noise level, training seed 0; see [Video](#video)). Left to right: Diffusion Policy with touch (success after 3.20 s), Diffusion Policy without touch (stuck on surface), ACT without touch (timeout while searching; it failed to train on every training seed, see [Key finding](#key-finding-act-without-touch-failed-to-train)).*

**Answer.** For Diffusion Policy, yes, at both noise levels, and every touch seed beat every no-touch seed. ACT cannot answer it: its runs without touch failed to train, so Diffusion Policy is the comparison that speaks to the value of touch ([Key finding](#key-finding-act-without-touch-failed-to-train)).

| Policy | σ | With touch | Without touch | Difference | Paired bootstrap 95% CI | Reading by the fixed rule |
|---|---|---|---|---|---|---|
| Diffusion Policy | 2 mm (primary) | 78.0% | 44.0% | +34.0 pp | [+21.3, +46.7] pp | supported: touch raised success |
| Diffusion Policy | 4 mm | 60.0% | 14.7% | +45.3 pp | [+34.0, +56.7] pp | supported: touch raised success |
| ACT | 2 mm (primary) | 63.3% | 0.0% | +63.3 pp | [+55.3, +71.3] pp | supported by the rule, but not evidence about touch: ACT without touch failed to train |
| ACT | 4 mm | 46.0% | 1.3% | +44.7 pp | [+34.0, +55.3] pp | supported by the rule, but not evidence about touch: ACT without touch failed to train |

pp = percentage points. An arm is one policy trained with or without touch. Each success rate in the table is over 150 episodes: 3 training seeds per arm, each on the same 50 test scenes, so touch and no-touch episodes are paired. σ = 4 mm is outside the training distribution. Scripted expert: 98.0% at σ = 2 mm, 72.0% at σ = 4 mm.

**How far to trust it**

- Touch and no-touch runs share demonstrations, training budget, model size and test scenes; all 12 runs are reported; nothing was tuned on evaluation results.
- *Supported* needs the paired-bootstrap 95% interval to lie above zero **and** the per-seed success ranges not to overlap, a rule fixed before any training run. Intervals cover evaluation episodes, not training-run variation (3 seeds per arm).
- Every number in the text and tables, outside code formatting, is generated from the files in this repository and listed with its source in [docs/REPORT.md](docs/REPORT.md).

**What this study shows**

- Without touch, Diffusion Policy still reached the surface but more often failed to find the opening (stuck on surface: 82 of 150 episodes at σ = 2 mm, against 26 with touch).
- Validation loss can hide a collapsed policy: ACT without touch scored 0.0% at σ = 2 mm with a validation loss close to ACT with touch (0.327 to 0.330 against 0.324 to 0.330); per-axis R² and a hole-shift test, added after the evaluation, exposed it.

**What it does not show**

- Real-robot or real-sensor results: the sensors are simulated and noise-free.
- That the fingertip taxels help: they always came with the wrist force/torque, which is what the expert's decisions use.
- That touch is necessary: the no-touch policies imitate an expert that acts on forces they cannot see.
- Anything about ACT and touch, or an effect on time or force (reported, not tested).
- Generality: one task, one peg, one scripted expert, 3 training seeds per arm.

## Contents

- [Question and decision rule](#question-and-decision-rule)
- [How the study works](#how-the-study-works)
- [Setup](#setup)
- [Method](#method)
- [Results](#results): [success rates](#success-rates), [paired comparisons](#paired-comparisons-touch-minus-no-touch), [time and force](#time-and-force), [failure modes and search paths](#failure-modes-and-search-paths), [video](#video)
- [Key finding: ACT without touch failed to train](#key-finding-act-without-touch-failed-to-train)
- [What the result says about touch](#what-the-result-says-about-touch)
- [Limitations and scope](#limitations-and-scope)
- [Deviations from plan](#deviations-from-plan)
- [Compute](#compute)
- [How to reproduce](#how-to-reproduce)
- [Repository layout](#repository-layout)
- [Where the numbers come from](#where-the-numbers-come-from)
- [References](#references)

## Question and decision rule

Does adding touch (fingertip taxels and wrist force/torque) to the inputs of ACT and Diffusion Policy improve insertion success, insertion time or contact force on a tight peg-in-hole task where the hole position is uncertain?

- **Primary comparison.** Success with touch minus success without touch, for each policy, at σ = 2 mm, the noise level of the demonstrations. σ = 4 mm is secondary.
- **Reading rule (`docs/PROTOCOL.md §10.19`).** *Supported* only if the paired-bootstrap 95% interval lies above zero and the per-seed success ranges of the two arms do not overlap; *touch lowered success* in the mirror case; *uninformative* if both arms are at 0% or both at 100%; otherwise *no detectable difference*, with the interval bounds. The p-values are reported but do not decide the reading.
- **Time and force** are reported descriptively. No test was run on them.
- **Fixed in advance.** Every decision in `docs/PROTOCOL.md` except `§10.28` was made before any study training run or evaluation: the task and sensors, model sizes, training budget, evaluation scenes, statistics and this rule. No condition was tuned on evaluation results. The repository was published as a single commit, so its history cannot show this order; the record of it is the dated headings in `docs/PROTOCOL.md` and the dated reviews in `review/AUDIT.md`. Both files were edited for publication after the study, as each says at the top.
- **Added after the results.** The offline diagnostics (`docs/PROTOCOL.md §10.28`) were made to examine the ACT failure and then applied to all runs; the hole-shift and R² measurements of Diffusion Policy under [What the result says about touch](#what-the-result-says-about-touch) come from them. They describe the runs and changed none of the fixed rule's readings. Apart from these, only descriptive summaries of the evaluation, training and dataset records were made after the results; the demo video's runs and episode rule (`analysis/demo_video.py`) were also chosen after them.

## How the study works

```mermaid
flowchart LR
    sim["Simulator and controller<br/>sim/, control/"] --> demos["Scripted expert demonstrations<br/>expert.generate"]
    demos --> data["Touch and no-touch datasets<br/>data.build_datasets"]
    data --> train["ACT and Diffusion Policy training<br/>policies.train"]
    train --> evalrun["Paired evaluation<br/>eval.run_all"]
    train --> diag["Offline diagnostics<br/>eval.offline_diagnostics"]
    evalrun --> check["Independent recomputation<br/>eval.recompute_check"]
    evalrun --> report["README, claims table, figures<br/>analysis.make_report"]
    diag --> report
```

| Stage | Command | Writes |
|---|---|---|
| Demonstrations | `make demos` | `data/raw/` (episodes are not committed; `data/raw/summary.json` is) |
| Datasets | `make datasets` | `data/lerobot/tactile_touch`, `data/lerobot/tactile_notouch`, `data/manifest.json` |
| Training | `make train` (CPU), or the Colab tools in `scripts/colab/` (used for the reported runs) | `runs/<run>/` (checkpoints, not committed), `results/train/<run>.json` |
| Evaluation | `make eval` | `results/eval/<run>_sigma<σ>.jsonl`, `results/summary.json` |
| Offline diagnostics | `python -m eval.offline_diagnostics` | `results/diagnostics/offline_diagnostics.json` |
| Demo video | `MUJOCO_GL=egl python -m analysis.demo_video` | `media/demo.gif`, `media/demo.mp4`, `media/demo_meta.json` |
| Report | `make report` | `README.md`, `docs/REPORT.md`, `media/*.png` |

What each policy receives:

| Input | Touch policies | No-touch policies |
|---|---|---|
| End-effector position and gripper width (`observation.state`) | yes | yes |
| Hole estimate: the true hole position plus Gaussian noise | yes | yes |
| Taxel readings, tared at reset | yes | no |
| Wrist force/torque, tared at reset | yes | no |
| True hole position | never | never |

`observation.state` has 4 numbers for every policy. `observation.environment_state` holds the hole estimate, taxels and wrist force/torque with touch (26 numbers) and the hole estimate alone without touch (2). The action is a Cartesian end-effector displacement (3 numbers). `tests/test_no_leakage.py` checks that the true hole position reaches no observation, dataset column or policy input.

## Setup

- **Scene.** Franka Panda from MuJoCo Menagerie. A cylindrical peg (radius 10 mm, length 60 mm) is held in the gripper by friction. The hole is a square opening with 0.5 mm radial clearance and depth 30 mm. It is built from four box walls and a floor, so its edges are sharp, with no chamfer (`sim/scene.py`).
- **Task.** Each episode the hole is moved by up to ±10 mm in x and y. The policy receives the true position plus Gaussian noise, so it must make contact and search. Success means the peg bottom is at least 15 mm below the hole's top surface within 300 control steps (15 s at 20 Hz).
- **Actions.** Cartesian end-effector displacements, clipped to 5 mm per step. Orientation is fixed and the gripper stays closed. While the wrist force is above 40 N, the controller stops further descent but does not lift the end-effector, so the peg can keep pressing on a surface; this applies equally to the expert and to every policy.
- **Touch.** 18 normal-force taxels (2 pads of 3 × 3, one pad per finger; MuJoCo touch sensors) and a 6-axis wrist force/torque sensor (MuJoCo force and torque sensors). Neither gives camera-based tactile images. Both are tared at reset, averaged over the 25 physics substeps of each control step and clipped to fixed ranges (see Deviations). The taxels measure normal force only, without shear, and no sensor noise is added.
- **Noise.** σ, the standard deviation of the hole-estimate noise per axis, is 2 mm or 4 mm. Demonstrations were generated at σ = 2 mm, so any larger evaluation σ is out of the training distribution. Over the 50 evaluation scenes, the median distance between the estimate and the true hole is 3.17 mm at σ = 2 mm and 6.35 mm at σ = 4 mm; the 4 mm scenes are the 2 mm scenes with the error scaled up. Under the noise model the median distance at σ = 2 mm is 2.35 mm (σ·√(2 ln 2)), so these fixed scenes have larger errors than typical.
- **Force.** A wrist force above 60 N is logged as a force violation. It does not end the episode.

## Method

- **Expert and data.** A scripted expert (approach, descend to contact, spiral search, insert) that reads only what the touch policies can read produced 240 episodes; 239 succeeded and 239 were used. The failed expert episode is listed in `data/raw/summary.json` and excluded from the datasets. The expert's contact, search and insertion decisions use the wrist force/torque; it reads the taxels only to stop if the peg is lost, which never happened in the demonstrations (see Deviations). The demonstrations use seeds 0 to 239, and `expert.generate` refuses seeds that overlap the evaluation seeds.
- **Datasets.** Two datasets are built from the same successful episodes with the same train/held-out split: one with the hole estimate, taxels and wrist force/torque, one with the hole estimate only. The true hole position is in neither. Dataset format: `lerobot`. Split by episode: 215 training episodes (17,014 frames) and 24 held-out episodes (2,016 frames; used for the validation loss and the offline diagnostics). Normalisation statistics come from the training frames only. The training label is the expert's clean, intended action, not the noisy executed one (DART-style labels; see Deviations and [References](#references)).
- **ACT.** 6 runs (touch and no touch, training seeds 0, 1, 2), 100,000 steps each at batch size 64, mean wall time 4672 s per run on Colab GPUs (`NVIDIA L4`). Implementation: `lerobot-0.7.0`.
- **Diffusion Policy.** 6 runs (touch and no touch, training seeds 0, 1, 2), 100,000 steps each at batch size 64, mean wall time 5628 s per run on Colab GPUs (`NVIDIA L4`). Implementation: `lerobot-0.7.0`.
- **Identical budgets.** For each policy, the touch and no-touch runs use the same steps, batch size, learning-rate schedule and model size. Only the input dimension differs.
- **Evaluation.** Every run is evaluated on the same list of evaluation seeds at each σ (50 seeds, 10000 to 10049); σ = 2 mm is the primary comparison. A seed fixes the scene and, for Diffusion Policy, the sampling noise, so the touch and no-touch runs face the same scenes with the same noise (`docs/PROTOCOL.md §10.11`): 150 episodes per condition, 1,200 policy episodes in total.
- **Statistics.** Success rates are pooled over training seeds with two Wilson 95% intervals: one that treats every episode as independent, and one widened by the design effect of episodes that share an evaluation seed (effective sample size shown). Touch minus no touch is reported with a paired bootstrap 95% interval over evaluation seeds (10,000 resamples), a McNemar test on episodes paired by training seed and evaluation seed, and an exact sign-flip test on the per-evaluation-seed differences with a Holm adjustment over the 4 comparisons. Each comparison is read with the [fixed rule](#question-and-decision-rule). All intervals and tests describe evaluation-episode uncertainty for the trained networks, not training-seed variance.

<details>
<summary>Hyperparameters: LeRobot flags, identical for touch and no touch</summary>

ACT:

```
--policy.type=act
--policy.dim_model=128
--policy.n_heads=4
--policy.dim_feedforward=512
--policy.n_encoder_layers=2
--policy.n_decoder_layers=1
--policy.n_vae_encoder_layers=2
--policy.chunk_size=20
--policy.n_action_steps=10
--policy.use_vae=true
--policy.kl_weight=10.0
--policy.optimizer_lr=0.0001
--policy.normalization_mapping={"VISUAL":"MEAN_STD","STATE":"MEAN_STD","ENV":"MEAN_STD","ACTION":"MEAN_STD"}
```

Diffusion Policy:

```
--policy.type=diffusion
--policy.n_obs_steps=2
--policy.horizon=16
--policy.n_action_steps=8
--policy.drop_n_last_frames=7
--policy.down_dims=[32,64,128]
--policy.kernel_size=5
--policy.n_groups=8
--policy.diffusion_step_embed_dim=128
--policy.use_film_scale_modulation=true
--policy.noise_scheduler_type=DDIM
--policy.num_train_timesteps=100
--policy.num_inference_steps=8
--policy.beta_schedule=squaredcos_cap_v2
--policy.beta_start=0.0001
--policy.beta_end=0.02
--policy.prediction_type=epsilon
--policy.clip_sample=true
--policy.clip_sample_range=1.0
--policy.optimizer_lr=0.0001
--policy.optimizer_betas=[0.95,0.999]
--policy.optimizer_eps=1e-08
--policy.optimizer_weight_decay=1e-06
--policy.scheduler_name=cosine
--policy.scheduler_warmup_steps=500
--policy.normalization_mapping={"VISUAL":"MEAN_STD","STATE":"MIN_MAX","ENV":"MEAN_STD","ACTION":"MIN_MAX"}
```

</details>

## Results

![Success by condition](media/success_by_condition.png)

### Success rates

| Policy | Inputs | σ | Success (k of n) | Wilson 95% CI, episodes independent | Wilson 95% CI, clustered by evaluation seed (design effect, effective n) | Per-seed success |
|---|---|---|---|---|---|---|
| Diffusion Policy | touch | 2 mm | 78.0% (117 of 150) | [70.7%, 83.9%] | [68.8%, 85.1%] (design effect 1.55, n = 96) | 80.0% / 78.0% / 76.0% |
| Diffusion Policy | no touch | 2 mm | 44.0% (66 of 150) | [36.3%, 52.0%] | [33.0%, 55.6%] (design effect 2.12, n = 71) | 48.0% / 44.0% / 40.0% |
| ACT | touch | 2 mm | 63.3% (95 of 150) | [55.4%, 70.6%] | [55.1%, 70.9%] (design effect 1.07, n = 140) | 58.0% / 50.0% / 82.0% |
| ACT | no touch | 2 mm | 0.0% (0 of 150) | [0.0%, 2.5%] | [0.0%, 7.1%] (design effect undefined: every episode has the same outcome, n = 50) | 0.0% / 0.0% / 0.0% |
| Diffusion Policy | touch | 4 mm | 60.0% (90 of 150) | [52.0%, 67.5%] | [50.3%, 69.0%] (design effect 1.47, n = 102) | 56.0% / 58.0% / 66.0% |
| Diffusion Policy | no touch | 4 mm | 14.7% (22 of 150) | [9.9%, 21.2%] | [8.4%, 24.3%] (design effect 1.97, n = 76) | 18.0% / 14.0% / 12.0% |
| ACT | touch | 4 mm | 46.0% (69 of 150) | [38.2%, 54.0%] | [36.2%, 56.2%] (design effect 1.64, n = 92) | 58.0% / 32.0% / 48.0% |
| ACT | no touch | 4 mm | 1.3% (2 of 150) | [0.4%, 4.7%] | [0.2%, 7.2%] (design effect 2.03, n = 74) | 2.0% / 0.0% / 2.0% |

Per-seed success lists training seeds 0, 1 and 2 in that order. The ACT runs without touch collapsed in training (see [Key finding](#key-finding-act-without-touch-failed-to-train)), so ACT's touch-versus-no-touch gap is not evidence about the value of touch.

Scripted expert on the same evaluation seeds (reference, not a learned policy): σ = 2 mm: 98.0% (49 of 50); σ = 4 mm: 72.0% (36 of 50).

### Paired comparisons: touch minus no touch

| Policy | σ | Difference in success | Paired bootstrap 95% CI | McNemar p; sign-flip p (Holm) | Per-seed ranges overlap | Reading |
|---|---|---|---|---|---|---|
| Diffusion Policy | 2 mm (primary) | +34.0 pp | [+21.3, +46.7] pp | < 0.001; < 0.001 (< 0.001) | no | supported: touch raised success |
| Diffusion Policy | 4 mm | +45.3 pp | [+34.0, +56.7] pp | < 0.001; < 0.001 (< 0.001) | no | supported: touch raised success |
| ACT | 2 mm (primary) | +63.3 pp | [+55.3, +71.3] pp | < 0.001; < 0.001 (< 0.001) | no | supported by the rule, but not evidence about touch: ACT without touch failed to train |
| ACT | 4 mm | +44.7 pp | [+34.0, +55.3] pp | < 0.001; < 0.001 (< 0.001) | no | supported by the rule, but not evidence about touch: ACT without touch failed to train |

(pp = percentage points.) The per-seed success rates behind the overlap column are in the table above. Pairs in which only one arm succeeded (touch only / no touch only, of 150): Diffusion Policy 61 / 10 at σ = 2 mm and 77 / 9 at σ = 4 mm; ACT 95 / 0 at σ = 2 mm and 68 / 1 at σ = 4 mm. These discordant pairs are what the McNemar test uses.

### Time and force

Time and force are descriptive: no test was run on them. Peak force and force violations are partly bounded by the controller, which stops further descent above 40 N but does not lift the end-effector (`docs/PROTOCOL.md §10.20`). Peak forces also vary with approach speed: in the simulator acceptance test (`sim/acceptance_results.json`), descents onto the fixture rim at 0.25 to 2 mm per step reached peaks of 44 N to 74 N, the highest at the fastest descent. The mean peak force is taken over all episodes, and a failed episode runs to the step limit, so it has more time to register a high peak than a quick success.

| Policy | Inputs | σ | Median time among successful episodes (k of n) | Median time, failures counted as 15 s |
|---|---|---|---|---|
| Diffusion Policy | touch | 2 mm | 5.90 s (117 of 150) | 7.75 s |
| Diffusion Policy | no touch | 2 mm | 7.18 s (66 of 150) | 15.00 s |
| ACT | touch | 2 mm | 5.65 s (95 of 150) | 8.88 s |
| ACT | no touch | 2 mm | n/a (0 of 150) | 15.00 s |
| Diffusion Policy | touch | 4 mm | 7.72 s (90 of 150) | 12.97 s |
| Diffusion Policy | no touch | 4 mm | 7.62 s (22 of 150) | 15.00 s |
| ACT | touch | 4 mm | 8.20 s (69 of 150) | 15.00 s |
| ACT | no touch | 4 mm | 6.68 s (2 of 150) | 15.00 s |

The medians among successful episodes are taken over different sets of episodes.

| Policy | Inputs | σ | Mean peak wrist force, single step | Force violations, single step (count of n) | Mean peak wrist force, sustained | Force violations, sustained (count of n) |
|---|---|---|---|---|---|---|
| Diffusion Policy | touch | 2 mm | 38.2 N | 2 of 150 | 27.1 N | 2 of 150 |
| Diffusion Policy | no touch | 2 mm | 47.1 N | 3 of 150 | 35.2 N | 2 of 150 |
| ACT | touch | 2 mm | 33.2 N | 0 of 150 | 23.4 N | 0 of 150 |
| ACT | no touch | 2 mm | 36.3 N | 1 of 150 | 28.1 N | 0 of 150 |
| Diffusion Policy | touch | 4 mm | 40.4 N | 0 of 150 | 28.1 N | 0 of 150 |
| Diffusion Policy | no touch | 4 mm | 50.8 N | 2 of 150 | 37.6 N | 1 of 150 |
| ACT | touch | 4 mm | 35.0 N | 0 of 150 | 24.9 N | 0 of 150 |
| ACT | no touch | 4 mm | 36.4 N | 0 of 150 | 28.4 N | 0 of 150 |

Touch minus no touch in mean single-step peak force: Diffusion Policy -8.9 N at σ = 2 mm and -10.4 N at σ = 4 mm; ACT -3.1 N and -1.4 N.

<details>
<summary>How time and force are measured, with figures</summary>

Each force is shown twice (`docs/PROTOCOL.md §10.24`): the single-step peak, which includes simulator contact spikes lasting one control step, and the sustained peak, the largest 5-step rolling median (0.25 s), which a one-step spike cannot raise once the window is full. For the first 4 control steps of an episode the window is not yet full, so the rolling median is taken over the steps so far. At the first step it is that step's force, so a spike there counts in full in the sustained peak. At the second step it is the mean of the two forces, so a spike there is averaged with the first step's force. Both use the unclipped wrist force, averaged over each control step (the 20 Hz signal described under [Setup](#setup)), and the same threshold.

![Time to insert](media/time_to_insert_cdf.png)

![Peak wrist force](media/peak_force.png)

</details>

### Failure modes and search paths

Every failed episode gets exactly one label (definitions below). Counts are episodes, out of 150 for each policy condition and 50 for the scripted expert.

| Condition | σ | No contact | Stuck on surface | Jammed | Timeout while searching | Diverged |
|---|---|---|---|---|---|---|
| Diffusion Policy, touch | 2 mm | 0 | 26 | 2 | 5 | 0 |
| Diffusion Policy, no touch | 2 mm | 0 | 82 | 1 | 1 | 0 |
| ACT, touch | 2 mm | 0 | 11 | 0 | 44 | 0 |
| ACT, no touch | 2 mm | 8 | 97 | 0 | 45 | 0 |
| Scripted expert | 2 mm | 0 | 1 | 0 | 0 | 0 |
| Diffusion Policy, touch | 4 mm | 0 | 46 | 3 | 11 | 0 |
| Diffusion Policy, no touch | 4 mm | 0 | 124 | 0 | 4 | 0 |
| ACT, touch | 4 mm | 0 | 24 | 3 | 54 | 0 |
| ACT, no touch | 4 mm | 9 | 101 | 0 | 38 | 0 |
| Scripted expert | 4 mm | 0 | 14 | 0 | 0 | 0 |

The ACT rows without touch describe networks that failed to train (see [Key finding](#key-finding-act-without-touch-failed-to-train)), not the effect of removing touch.

<details>
<summary>Failure labels</summary>

Labels are checked in the order listed, and the first that matches is used (`eval/metrics.py`; thresholds in `eval/protocol.py`):

- *Diverged*: the end-effector moved more than 80 mm horizontally from the hole estimate, or a value became non-finite.
- *No contact*: the peg, hand and fingers never touched the fixture or the table.
- *Jammed*: the peg ended over the opening, between 1 mm and 15 mm deep.
- *Stuck on surface*: the wrist force was above 1 N in at least 60% of the control steps (steps before the first contact count as not in contact), and the peg ended less than 1 mm deep.
- *Timeout while searching*: any other failure that ran out of steps, for example intermittent contact while searching around the hole.

Depth counts only if the end-effector ended within 11 mm of the hole centre, over the opening; otherwise it is taken as zero, so a peg that ends beside the opening is never *jammed*. A dropped peg has no label of its own; `peg_dropped` is recorded beside the label.

</details>

![Failure modes](media/failure_modes.png)

![Search paths](media/search_paths.png)

The path figure shows the first evaluation seeds in order for training seed 0. They were not selected by outcome.

### Video

[media/demo.gif](media/demo.gif) ([mp4](media/demo.mp4)) shows MuJoCo renders of 3 trained policies on the same evaluation episode (evaluation seed 10000, σ = 2 mm), side by side: `diffusion_touch_s0`: success after 3.20 s; `diffusion_notouch_s0`: failure (stuck on surface); `act_notouch_s0`: failure (timeout while searching). The runs and the episode rule (the first evaluation seed at the primary noise level, training seed 0) were chosen after the evaluation; they replace the rule written before the results in `analysis/video.py` (an expert episode, then the best run's first success and first failure). Each replay gives the same outcome and step count as the run's evaluation record.

## Key finding: ACT without touch failed to train

**ACT, no touch: 0.0% success at σ = 2 mm on all 3 training seeds. This is a training failure of these networks, not evidence about the value of touch.**

- **What the networks learned.** The 3 runs learned to output almost no x or y motion: on the 24 held-out demonstration episodes, their predicted x and y actions explain almost none of the label variance (R² -0.002 to 0.007 for x and 0.000 to 0.008 for y), while z is predicted about as well as by the other policies (R² 0.811 to 0.834).
- **They ignore the hole estimate.** Moving the hole estimate by +5 mm in x changes their commanded x motion over the first 40 frames by -0.075 mm to -0.005 mm, against +4.991 mm to +5.556 mm for ACT with touch and +6.502 mm to +7.216 mm for Diffusion Policy without touch.
- **In closed loop** the robot therefore descends from its start position and never moves toward the hole. At σ = 2 mm the median final distance between the end-effector and the hole centre is 7.86 mm to 8.01 mm per run, against 0.70 mm to 0.83 mm for ACT with touch.
- **Validation loss hid it.** Their final training L1 loss is higher (0.302 to 0.307, against 0.270 to 0.276 with touch), but the held-out validation loss barely separates the arms (0.327 to 0.330 against 0.324 to 0.330). Validation loss alone would have hidden this failure.
- **Cause not established.** The offline diagnostic above was added after the evaluation (`docs/PROTOCOL.md §10.28`); it shows what the networks learned, not why.

Diffusion Policy without touch did learn to follow the hole estimate, so **Diffusion Policy is the comparison that speaks to the value of touch in this study.** The runs were reported as they are: nothing was retrained or tuned after the evaluation. A fix (for example a different loss for ACT) would have to be decided in advance and applied to every ACT run.

<details>
<summary>Offline diagnostics for all 12 runs</summary>

Source: `results/diagnostics/offline_diagnostics.json`, from `python -m eval.offline_diagnostics`; added after the results, see `docs/PROTOCOL.md §10.28`. R² compares the predicted action with the clean label on the held-out demonstration episodes, with the policy fed the recorded observations (teacher forcing) rather than those of its own rollouts. The response is the change of the commanded x motion, summed over the first 40 frames, when the hole estimate is moved by +5 mm in x. A run is marked *collapsed* when its x and y R² are both below 0.05 and its response is below 10% of the shift; these thresholds were set after seeing the results and only describe the table.

| Run | Success, σ = 2 mm | R² x / y / z | Response to the hole shift | Final training loss / held-out validation loss | Collapsed |
|---|---|---|---|---|---|
| `diffusion_touch_s0` | 80.0% | 0.547 / 0.577 / 0.843 | +6.948 mm | 0.0385 / 0.0466 | no |
| `diffusion_touch_s1` | 78.0% | 0.558 / 0.586 / 0.837 | +6.111 mm | 0.0380 / 0.0479 | no |
| `diffusion_touch_s2` | 76.0% | 0.559 / 0.592 / 0.843 | +7.170 mm | 0.0398 / 0.0465 | no |
| `diffusion_notouch_s0` | 48.0% | 0.480 / 0.507 / 0.826 | +7.216 mm | 0.0435 / 0.0473 | no |
| `diffusion_notouch_s1` | 44.0% | 0.494 / 0.509 / 0.824 | +6.502 mm | 0.0432 / 0.0484 | no |
| `diffusion_notouch_s2` | 40.0% | 0.494 / 0.502 / 0.826 | +6.610 mm | 0.0450 / 0.0478 | no |
| `act_touch_s0` | 58.0% | 0.718 / 0.733 / 0.836 | +5.108 mm | 0.2699 / 0.3241 | no |
| `act_touch_s1` | 50.0% | 0.720 / 0.720 / 0.835 | +5.556 mm | 0.2745 / 0.3296 | no |
| `act_touch_s2` | 82.0% | 0.716 / 0.732 / 0.840 | +4.991 mm | 0.2762 / 0.3285 | no |
| `act_notouch_s0` | 0.0% | -0.002 / 0.000 / 0.834 | -0.005 mm | 0.3019 / 0.3285 | yes |
| `act_notouch_s1` | 0.0% | -0.002 / 0.000 / 0.819 | -0.007 mm | 0.3046 / 0.3272 | yes |
| `act_notouch_s2` | 0.0% | 0.007 / 0.008 / 0.811 | -0.075 mm | 0.3065 / 0.3299 | yes |

Training losses are on each policy's own scale (ACT: L1 plus a KL term; Diffusion Policy: noise-prediction MSE), so compare them only within a policy. In all 6 ACT runs, with and without touch, the KL term of the final training loss (`kld_loss`, before the KL weight is applied) is between 8.8 × 10⁻⁷ and 2.6 × 10⁻⁶, so the ACT training loss is almost entirely the L1 term, and the KL term does not separate the collapsed runs from the others.

</details>

## What the result says about touch

This section reads only the Diffusion Policy comparison, because the ACT comparison is confounded by its training failure. The one exception is the validation-loss check under *What it cannot say*, which was fixed for every run and so also reports ACT. Values are at σ = 2 mm unless stated. Apart from success, nothing here was tested statistically.

**The task forces a search in contact.** The hole estimate is off by a median of 3.17 mm at σ = 2 mm and 6.35 mm at σ = 4 mm, while the peg fits only if it is within 0.5 mm of the hole centre on each axis. So in at least 48 of the 50 scenes at σ = 2 mm (estimate error above 0.71 mm), a policy that goes straight down at the estimate lands on the fixture top beside the opening and must find the opening by moving in contact.

**What the measurements show**

- *Both arms use the estimate.* In the offline test, a +5 mm shift of the hole estimate changes the commanded x motion by +6.111 mm to +7.170 mm with touch and by +6.502 mm to +7.216 mm without.
- *Both arms reach the surface.* No Diffusion Policy episode, with or without touch, at either noise level, failed for lack of contact (0 *no contact* labels).
- *Without touch, the search fails more often.* The most common failure is *stuck on surface* (in contact for most of the episode and not inserted): 82 of 150 episodes without touch against 26 with touch, and 124 against 46 at σ = 4 mm.
- *With touch, the policy predicts the expert's lateral actions better.* On the held-out demonstrations, Diffusion Policy with touch predicts the expert's x and y actions with R² 0.547 to 0.559 and 0.577 to 0.592, against 0.480 to 0.494 and 0.502 to 0.509 without touch.
- *Without touch, forces are higher.* Mean peak wrist force is 47.1 N against 38.2 N with touch (sustained: 35.2 N against 27.1 N), and a taxel reached its clipping limit in 24.0% of episodes against 4.7% with touch (the taxels are simulated in every episode, even when the policy does not see them). Failed episodes run longer, which by itself raises peaks.
- *Touch did not help in every episode.* Of the 150 episode pairs, only the touch policy succeeded in 61 and only the no-touch policy in 10.
- *Successes were faster with touch* (median 5.90 s against 7.18 s), but these medians are over different sets of episodes.
- *Touch did not reach the expert:* 78.0% against the expert's 98.0% on the same scenes (60.0% against 72.0% at σ = 4 mm).

**Reading.** The expert searches with force feedback: it detects contact from the wrist force, regulates its downward push to about 4 N, and steers its spiral away from the centre of pressure computed from the wrist force/torque. A policy with touch inputs receives the signals these decisions depend on; a policy without them sees the same motions in the demonstrations but not the signals that triggered them. The measurements above fit this: both arms move toward the estimate alike, and the no-touch arm then shows higher peak forces and finds the opening less often. The result therefore supports a narrow statement: in this task, giving Diffusion Policy the wrist force/torque its expert acted on, together with the fingertip taxels, raised its success under the same imprecise position estimates. That it does so by reproducing the expert's force-guided search is the most direct reading, but no experiment here isolates it.

**What it cannot say**

- *Whether the fingertip taxels matter.* The touch arm receives taxels and wrist force/torque together, and the expert acts only on the wrist force/torque (it reads the taxels only for a lost-peg stop that never fired in the demonstrations). The gain may come from the wrist sensor alone. Taxel-only and wrist-only arms would answer this; neither was run.
- *Whether touch is needed for the task.* The no-touch policies imitate an expert whose actions depend on signals they cannot observe, so the gap may partly measure the cost of imitating that expert without its inputs. An expert that searches without force feedback, more demonstrations or larger models might narrow the gap; none was tried.
- *Whether the benefit grows with noise.* The gap is larger at σ = 4 mm (+45.3 pp against +34.0 pp), but the two intervals overlap, the scenes are shared, and no interaction test was run.
- *Whether the touch signal was fully used.* A check fixed before any training run (`review/AUDIT.md`, condition (c) under the `§10.21` analysis) requires the README to say the networks may not have extracted the touch signal within this budget if the held-out validation loss with touch is not lower than without; it does not say how runs are compared. Seed by seed, the loss with touch is higher for ACT training seed 1 (0.3296 against 0.3272) and lower for every Diffusion Policy training seed. By range, the losses with and without touch overlap for ACT (0.3241 to 0.3296 against 0.3272 to 0.3299) and Diffusion Policy (0.0465 to 0.0479 against 0.0473 to 0.0484). By mean, they are lower with touch for ACT (0.3274 against 0.3285) and Diffusion Policy (0.0470 against 0.0479). By at least one of these readings, then, the ACT and Diffusion Policy networks may not have extracted the touch signal within this budget. For Diffusion Policy, whose success rose with touch, this means that its networks may not have extracted all of it. Validation loss did not separate the failed ACT runs from the working ones, so the check is weak evidence either way.
- *Anything about real sensors.* The simulated taxels report noise-free normal force only. Real tactile sensors are noisy, and many also measure shear or produce images; real contact also differs from MuJoCo contact.

## Limitations and scope

- **Simulation only.** Nothing here was run on a real robot.
- **Scripted expert.** The demonstrations come from a hand-written controller, not from human teleoperation. The result is about imitating this controller, whose contact and search decisions use the wrist force/torque that the no-touch policies cannot see.
- **Touch is simulated.** "Touch" means 18 simulated normal-force taxels plus a 6-axis wrist force/torque sensor. It is not a vision-based tactile sensor and gives no tactile images.
- **Noise-free sensors.** The simulated taxels and the wrist force/torque sensor have no sensor noise. The only injected observation noise is in the hole-position estimate.
- **Taxels and wrist force/torque are not separated.** No arm has only one of them, so the gain cannot be attributed to either. The expert never acted on the taxels in the demonstrations (see the scripted-expert item under [Deviations from plan](#deviations-from-plan)).
- **ACT without touch did not train.** Its runs were reported as they are, with no retraining or tuning after the evaluation, so the ACT comparison does not measure the value of touch.
- **Few training seeds.** Each arm has 3 training seeds, so the intervals above do not cover variation between training runs. The per-seed condition of the reading rule is the only guard against a lucky or unlucky seed.
- **The two noise levels share their test scenes.** σ = 4 mm reuses the σ = 2 mm scenes with the estimate error scaled up, so the two levels are not independent samples of scenes.
- **Smaller models, no weight averaging, fewer diffusion steps.** Both policies are smaller than planned, Diffusion Policy keeps no exponential moving average of its weights, and it samples with 8 DDIM steps instead of the planned 10. Each choice is the same for touch and no touch; whether it changes the gap was not tested.
- **Action chunks run open loop.** ACT executes 10 predicted actions and Diffusion Policy 8 before predicting again, so touch can change the plan only once per chunk. A policy that replans at every step may use touch differently.
- **Grasp contact spikes.** Simulator contact spikes that last one control step remain (a time-boxed fix missed its bar; see Deviations). At σ = 2 mm a taxel reached its clipping limit in 2.0% (ACT) and 4.7% (Diffusion Policy) of the touch policies' episodes, while the demonstrations contain 1 frame at that limit. No evaluation episode recorded a dropped peg (0 of 1,300).
- **Force limiter.** For the expert and every policy, the controller stops further descent while the wrist force is above 40 N but does not lift the end-effector, so peak forces and force violations are partly set by the controller.
- **One task, one peg, one expert.** The finger pads were shaped to fit this peg, and the hole has sharp edges with no chamfer. Other shapes, clearances, sensors or experts were not tested.

## Deviations from plan

Every change to the plan in `docs/PROTOCOL.md`, and every choice a reader should know about, is listed below. Each applies in the same way to the touch and no-touch runs of a policy, and none of the changes to training or evaluation was chosen from evaluation results. Apart from descriptive summaries of the evaluation, training and dataset records, the offline diagnostics (with their collapse thresholds) are the only analysis added after the results; the demo video's runs and episode were also chosen after them (see [Video](#video)). The items that matter most for reading the results are the clean action labels, the smaller models, the missing weight averaging in Diffusion Policy, the grasp contact spikes and the shared test scenes of the two noise levels.

<details>
<summary>Every deviation, with its source</summary>

- **Training on Google Colab GPUs (`docs/PROTOCOL.md §10.22`).** The 12 training runs ran on Colab GPUs (`NVIDIA L4`) instead of the study's laptop CPU, because CPU training was too slow for the planned budget. Demonstrations, datasets, evaluation and this report ran on the laptop (see Compute). A short CPU learnability pilot (ACT without touch) was used as development evidence only; none of its numbers are reported here. It informed the training budget and, through an analysis of the demonstrations it was trained on, the clean action labels (`docs/PROTOCOL.md §10.22`, `§10.25`).
- **PyTorch version differs between training and evaluation.** Training used `2.14.1` (`results/train/*.json`); evaluation used `2.15.0` (`results/summary.json`, `eval_environment`). Every run is evaluated with the same local version, so the difference is the same for touch and no touch.
- **Clean action labels (`docs/PROTOCOL.md §10.25`).** The demonstrations execute the expert's action plus small injected noise, so they visit off-nominal states a policy must recover from, but the dataset label is the expert's intended (clean) action, clipped to the per-step limit. Noisy labels would teach the policies to copy the noise. Touch and no touch use the same labels (`data/manifest.json`).
- **Grasp spikes disclosed (`docs/PROTOCOL.md §10.23`).** One time-boxed attempt to replace the grip did not meet the simulator criteria fixed before it, so the physics stayed as it was. Simulator contact spikes that last a single control step remain; they raise single-step peak forces and can saturate touch readings, in the same way for every condition (`results/sim/gripper_decision.json`). On the rim-press test (pressing on the fixture rim with ±2 mm random motion), 42 of 50 episodes had a spike with the frozen physics; the best candidate still had 23 of 50 (the bar was at most 5), so it was not adopted. The policies never see a spike above the saturation limits, but spikes up to those limits are in their touch inputs.
- **Two force metrics (`docs/PROTOCOL.md §10.24`).** Peak wrist force is reported twice: the single-step peak, and the sustained peak (the largest 5-step rolling median, 0.25 s). Single-step peaks include simulator contact spikes that last one control step, which are not a load the peg actually held, so the sustained version shows the force a policy kept up. How the window starts is described under [Time and force](#time-and-force).
- **In-memory training data (`docs/PROTOCOL.md §10.27`).** The 12 training runs read samples from an in-memory copy of the LeRobot dataset instead of LeRobot's loader. Before use it was shown to return the same items as LeRobot for every index and to give bit-identical training losses on CPU (proof: `results/proofs/fastdata_proof.json`). It changes speed only, not which samples are seen.
- **Finger pads shaped to fit the peg (`docs/PROTOCOL.md §10.15`).** Each finger pad is a grid of small spherical bumps (layout `dome3`), one bump per taxel, with the bump tips placed on the peg's surface. The bumps were shaped to fit this peg. On flat pads a cylinder touches only the middle column of each grid, so most taxels never carried load; with the bumps, all 18 taxels are loaded when the peg is held.
- **Sensor saturation (`docs/PROTOCOL.md §10.16`).** The observation clips each taxel to ±70 N, each wrist force component to ±150 N and each wrist torque component to ±15 N·m. Only simulator contact spikes reach these limits. The expert, the datasets and every policy see the same clipped signal; the peak-force and force-violation metrics use the unclipped signal.
- **Tared touch signals.** Taxels are reported as the change from their reading at the start of the episode, so they stay near zero in free space and can be negative. The wrist force/torque is gravity-compensated with its free-space reading at reset (`docs/PROTOCOL.md §2`).
- **Masked inactive channels (`docs/PROTOCOL.md §10.10`).** Normalisation statistics are computed from the training-split episodes. A channel that barely varies in those frames is masked so that it normalises to about zero in training and at test time. 18 of the 18 taxels are active. Masked channels: `gripper_width`, in both datasets, because the gripper stays closed.
- **Diffusion Policy normalisation of the environment state (`docs/PROTOCOL.md §10.17`).** Diffusion Policy normalises `observation.environment_state` (hole estimate, taxels, wrist force/torque) with mean and standard deviation instead of minimum and maximum, in both its touch and no-touch runs, because contact transients would otherwise set the scale of a whole channel. ACT already uses mean and standard deviation.
- **Fewer diffusion inference steps (`docs/PROTOCOL.md §10.12`).** Diffusion Policy samples with 8 DDIM steps instead of the planned 10, for every diffusion run. The rule, set before measuring, was to use fewer steps if one action chunk took longer than a fixed time budget on one CPU thread; it did.
- **Smaller models than planned (`docs/PROTOCOL.md §10.21`).** ACT uses `dim_model` 128, `n_heads` 4 and `dim_feedforward` 512 instead of 256, 8 and 1024. Diffusion Policy uses `down_dims` [32, 64, 128] instead of [64, 128, 256]. The sizes were chosen from a CPU throughput benchmark with all training runs of the grid in parallel, before any training run of the study, because the planned sizes allowed too few training steps in the time budget. Every run of a policy uses the same size, touch and no touch alike. They were kept when training moved to Colab GPUs, also before any training run (`docs/PROTOCOL.md §10.22`); the planned sizes were chosen for image-conditioned policies, while this task's inputs are short vectors (`docs/PROTOCOL.md §10.21`).
- **No weight averaging in Diffusion Policy training.** The diffusion runs are evaluated with their final weights. LeRobot's training loop keeps no exponential moving average (EMA) of the weights, which the original Diffusion Policy implementation uses.
- **Force limiter, unchanged (`docs/PROTOCOL.md §10.20`).** While the wrist force is above 40 N, the controller stops further descent and raises its target to just below the end-effector, but it does not lift the end-effector, so the peg keeps pressing on the fixture rim while descent is still commanded. In the simulator acceptance test, such descents at 0.25 to 2 mm per step reached peaks of 44 N to 74 N, and the force at the last step of each descent was 25 N to 38 N (one step, not an average); faster descents, up to the 5 mm action limit per step, are not covered by that test. The limiter applies identically to the expert and every policy, so peak force and force violations are partly bounded by this controller.
- **Scripted expert details.** The expert reads only what the touch policies can read. It detects contact from the vertical wrist force alone (above 3 N); a second cue, a left/right pad imbalance, exists in the code but is switched off (`contact_taxel_cue` in `data/raw/summary.json`). During the search it regulates its downward push to about 4 N instead of pushing at a fixed rate. It biases the spiral search away from the centre of pressure computed from the wrist force/torque (lever 152.9 mm); it does not use the taxels for this. It also pauses and probes downward when the load drops below 0.8 N, caps the insertion force between 10 N and 20 N, and wiggles when insertion stalls. It reads the taxels only to stop if the peg is lost (both pads' summed readings fall more than 30 N below their values at reset); that stop never fired in the 240 demonstrations, so no demonstrated action depended on the taxels. Demonstrations add 0.3 mm action noise in the approach, descent and search phases only (which action is the training label is stated in its own item of this list).
- **Platform.** The simulator, demonstrations, datasets, evaluation and report ran on a Windows laptop, in Linux under WSL2, on CPU. Where training ran is listed in the Compute section, read from the training metrics.
- **The two noise levels share their test scenes.** An evaluation seed fixes the hole position and the direction of the estimate error. At the larger noise level the same scenes are reused with the error scaled up in proportion, so the two levels are not independent samples of scenes (`estimate_error_mm` in `results/eval/*.jsonl`).
- **Offline diagnostics added after the results (`docs/PROTOCOL.md §10.28`).** The held-out action fit and the hole-estimate sensitivity test were not planned. They were added after evaluation to examine how ACT without touch failed, and were then run on every policy (`results/diagnostics/offline_diagnostics.json`).

</details>

## Compute

All 12 training runs used Colab GPUs (`NVIDIA L4`), each in one uninterrupted session, and were imported with hash checks. Everything else ran on a laptop CPU, in Linux under WSL2: the 240 demonstrations took 36 s with 3 worker processes, and the evaluation of all 1,300 episodes, policies and expert, took 222 s with 8 worker processes.

<details>
<summary>Hardware, software versions and every training run</summary>

| Stage | Where it ran | Source |
|---|---|---|
| Demonstrations and datasets | local laptop CPU, Linux under WSL2 | `docs/PROTOCOL.md §10.22` |
| Training | Google Colab GPU: `NVIDIA L4` (12 of 12 runs) | `results/train/*.json` |
| Evaluation | local laptop CPU, `Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39` | `results/summary.json` (`eval_environment`) |
| Figures and this README | local laptop CPU, `Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39` | read when the report is built |

| Software | Training | Evaluation (local) |
|---|---|---|
| PyTorch | `2.14.1+cu130` | `2.15.0+cpu` |
| CUDA | `13.0` | none (device `cpu`) |
| cuDNN | `92900` | none (device `cpu`) |
| LeRobot | `0.7.0` | `0.7.0` |
| Python | not recorded | `3.12.3` |
| MuJoCo | not used | `4.1.0` |

| Run | Device | GPU | Steps | Resumes (`n_resumes`) | Steps per second | Wall time, all sessions |
|---|---|---|---|---|---|---|
| `act_notouch_s0` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 22.39 | 4470 s |
| `act_notouch_s1` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 22.39 | 4470 s |
| `act_notouch_s2` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 19.77 | 5063 s |
| `act_touch_s0` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 22.42 | 4465 s |
| `act_touch_s1` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 22.26 | 4496 s |
| `act_touch_s2` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 19.76 | 5065 s |
| `diffusion_notouch_s0` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 16.95 | 5906 s |
| `diffusion_notouch_s1` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 17.64 | 5675 s |
| `diffusion_notouch_s2` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 18.86 | 5307 s |
| `diffusion_touch_s0` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 17.31 | 5783 s |
| `diffusion_touch_s1` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 17.34 | 5772 s |
| `diffusion_touch_s2` | `cuda` | `NVIDIA L4` | 100,000 | 0 | 18.80 | 5326 s |

Every run trained in one uninterrupted session (`n_resumes` = 0, one entry in `sessions`), all on the same GPU type, with deterministic GPU settings recorded in each run's metrics.

The 12 Colab runs were brought back with `scripts/colab/import_results.py`, which checked every file against the hashes written on Colab. Source: `results/train/colab_import.json`.

</details>

## How to reproduce

### Install

Linux; the Python version is noted in `requirements.txt`. The Franka model comes from MuJoCo Menagerie at the commit used here; it is not stored in this repository:

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # exact environment: pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
git clone https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
make test
```

`make test` runs the fast tests. Tests that need files this repository does not contain (raw episodes, datasets, checkpoints) are skipped, and one test in `tests/test_grasp_spike.py` is an expected failure that documents the disclosed grasp spikes.

### Check the published numbers

This needs no checkpoint:

```
python -m eval.recompute_check --require_full --no_checkpoints
python -c "from eval.run_all import env_fingerprint, policy_fingerprint; print(env_fingerprint(False), policy_fingerprint({'impl': 'scripted_expert'}))"
mkdir -p runs/_scratch/rebuild/media && cp media/demo_meta.json runs/_scratch/rebuild/media/
python -m analysis.make_report --strict --skip_rollouts --video keep --out_dir runs/_scratch/rebuild
diff README.md runs/_scratch/rebuild/README.md
```

- The first command recomputes `results/summary.json` from the per-episode records with its own implementation, checks every record and the pairing of episodes across runs, and asserts the complete protocol. With checkpoints present, leave out `--no_checkpoints` to also check that each record came from the checkpoint on disk.
- The second prints the hashes of the current simulator and controller sources and of the scripted expert. They should equal `env_fingerprint` and `policy_fingerprint` in `results/eval/expert_sigma2.jsonl`: `29943fb2f59e8771` and `8e3a292e294e835e`.
- The last three rebuild this README, `docs/REPORT.md` and the figures from `results/` and `data/` into a scratch folder. `--strict` stops with an error if a number in the README is missing from the claims table or if `results/summary.json` disagrees with the per-episode records. On a fresh clone the rebuilt README differs from this one only where the search-path figure would be, because its replays need the checkpoints, and, on another machine, in the platform named under Compute.

### Run the study again

The trained checkpoints are not published, so evaluation, diagnostics, video and report need the training step first. Training skips a run whose metrics file exists, and evaluation refuses records made with other checkpoints, so move the published results away before starting:

```
mkdir published && mv results/train results/eval results/summary.json published/
make test
make demos N_DEMOS=240
make datasets
make train S_ACT=100000 S_DP=100000
make eval      # python -m eval.run_all, then python -m eval.recompute_check
python -m eval.offline_diagnostics     # results/diagnostics/offline_diagnostics.json (CPU)
MUJOCO_GL=egl python -m analysis.demo_video   # media/demo.gif and media/demo.mp4 (offscreen render, CPU)
make report    # python -m analysis.make_report --strict --video keep: figures, this README and docs/REPORT.md
```

The reported training runs were made on Colab GPUs instead (see Compute and the steps below), because CPU training at this budget was too slow on the study's laptop. `make train` is the CPU fallback with the same step counts, batch size, model sizes and seeds. It reads the data through LeRobot's own loader rather than the in-memory copy (this changes speed only; see Deviations). A rerun trains new networks, on other hardware and possibly another PyTorch build, so its numbers will not match the published ones exactly. `make demos` and `make datasets` rewrite `data/raw/summary.json` and `data/manifest.json`; the dataset folder hashes change with every build, because `meta/split.json` records the build time and LeRobot writes the keys of `meta/stats.json` in a varying order.

<details>
<summary>Train on Colab GPUs, as the reported runs did</summary>

Build the data and the training bundle locally (step-by-step notes: [colab/README.md](colab/README.md)):

```
mkdir published && mv results/train results/eval results/summary.json published/
make demos N_DEMOS=240
make datasets
make colab-bundle      # dist/colab_bundle.tar.gz and dist/colab_bundle.sha256
```

Upload both files to a Google Drive folder `MyDrive/tactile-il/`, open a Colab notebook on a GPU runtime (the reported runs used `NVIDIA L4`), mount Drive in a Python cell (`from google.colab import drive; drive.mount('/content/drive')`), then set up the runtime in a `%%bash` cell:

```
(cd /content/drive/MyDrive/tactile-il && sha256sum -c colab_bundle.sha256)
mkdir -p /content/til && cd /content/til
tar xzf /content/drive/MyDrive/tactile-il/colab_bundle.tar.gz
python scripts/colab/verify_bundle.py --root .
python scripts/colab/colab_setup.py --out /content/drive/MyDrive/tactile-il/out --smoke
```

Measure the throughput, then start the training queue with the number of runs to train at once that the benchmark prints (`recommended_concurrency`) as `K`:

```
cd /content/til && python scripts/colab/bench.py --out /content/drive/MyDrive/tactile-il/out/bench.json
cd /content/til && python scripts/colab/run_queue.py --out /content/drive/MyDrive/tactile-il/out --concurrency K --detach
```

Progress is in `out/queue_status.json`. If the runtime disconnects, mount Drive again, run the set-up cell again and start the queue again: finished runs are skipped and the others continue from their last checkpoint on Drive, with the same optimiser, step and random state (each run's `n_resumes` is recorded). When every run has finished, pack the outputs:

```
cd /content/til && python scripts/colab/pack_outputs.py --out /content/drive/MyDrive/tactile-il/out
```

Then download `colab_out.tar.gz` and `colab_out.sha256` from `MyDrive/tactile-il/out/` into a `colab_returns/` folder at the repository root and continue locally:

```
make colab-import
make eval
python -m eval.offline_diagnostics
MUJOCO_GL=egl python -m analysis.demo_video
make report
```

`make colab-import` checks the archive hash, every file against the hashes written on Colab, that each touch and no-touch pair trained with the same steps, batch size, configuration, GPU type and software, and that the dataset hashes match `data/manifest.json`. It refuses to import if anything differs, and records the checks in `results/train/colab_import.json`.

</details>

<details>
<summary>Known pitfalls</summary>

- **Menagerie version.** The Panda model is read from `third_party/mujoco_menagerie/franka_emika_panda/panda.xml`. The simulator hash in the records (`env_fingerprint`) covers `sim/*.py` and `control/*.py` only, so a different Menagerie commit would not be detected. Check out the commit given above.
- **Checkpoints are not published.** `make eval`, `python -m eval.offline_diagnostics`, `analysis.demo_video` and `make report` need trained runs in `runs/`. Without them, use the checks above (the `--skip_rollouts` build there leaves out the search-path figure). `make report` without them stops with an error, and `make eval` still rewrites `results/summary.json` and appends to `results/eval/timing.json` before its check fails (`git checkout -- results` restores both).
- **The published results block a rerun.** `scripts/train_all.sh` skips every run whose `results/train/<run>.json` exists; `eval.run_all` refuses existing records made with other checkpoints (use `--out_dir` for a separate folder, or `--replace_mismatched`); `make colab-import` does not overwrite existing files unless `scripts/colab/import_results.py` is given `--overwrite`.
- **`make train` needs the step counts.** `S_ACT` and `S_DP` default to `0`, which stops with an error.
- **Rendering needs an offscreen OpenGL backend.** Run `analysis.demo_video` with `MUJOCO_GL=egl`; `python -m analysis.check_render` tests rendering on your machine. `make report` uses `--video keep`: it reuses `media/demo_meta.json` and does not render.
- **CPU build of PyTorch.** `requirements.txt` pins the CPU build. Training on a local GPU needs a CUDA build of PyTorch and `python -m policies.train ... --device cuda`; `make train` always uses the CPU; on Colab, `scripts/colab/colab_setup.py` keeps Colab's own CUDA build and installs `colab/requirements-colab.txt` around it.
- **Rebuilding into another folder.** `--video keep` reads `media/demo_meta.json` inside `--out_dir`, so copy it there first, as above.

</details>

## Repository layout

| Path | Contents |
|---|---|
| `sim/` | MuJoCo scene built in code on the unmodified Menagerie Panda, the environment (observations, taring, clipping, success and force metrics), task constants, simulator acceptance tests |
| `control/` | Cartesian controller with the downward force limiter, and its acceptance tests |
| `expert/` | Scripted expert, rollouts that record the clean and executed actions, demonstration generation |
| `data/` | Dataset builder (split, normalisation, leak and replay audits), feature layout, and the committed `manifest.json` and `raw/summary.json` |
| `policies/` | Training launcher around LeRobot, the inference wrapper used in evaluation, ACT and Diffusion Policy settings, the in-memory data path (`fastdata/`) |
| `eval/` | Paired evaluation runner, rollout and scoring, the fixed protocol, failure labels, statistics, the independent recomputation, the offline diagnostics |
| `analysis/` | Report generator, claims table and number audit, figures, demo video, deviations template |
| `scripts/` | Parallel CPU training (`train_all.sh`) and the Colab bundle, queue and import tools (`colab/`) |
| `colab/` | Colab steps and package list |
| `results/` | Every reported number: per-episode records, summary, training metrics, diagnostics, the grasp-fix decision, proofs |
| `media/` | Figures and the demo video |
| `docs/` | Study protocol (`PROTOCOL.md`) and the generated claims table (`REPORT.md`) |
| `review/` | Design reviews and the final audit of an earlier version of this README (`AUDIT.md`) |
| `tests/` | Test suite; `make test` runs the fast tests |

Not in the repository: `third_party/` (Menagerie, cloned at setup), the raw episodes `data/raw/*.npz` and the datasets `data/lerobot/` (rebuilt by `make demos` and `make datasets`), and `runs/` (checkpoints and scratch output).

## Where the numbers come from

`README.md` and `docs/REPORT.md` are generated by `python -m analysis.make_report` (text in `analysis/report.py`, deviations template in `analysis/deviations_public.md`) from the files in `results/` and `data/`, the demo metadata in `media/demo_meta.json`, the task constants in `sim/constants.py` and `eval/protocol.py`, the policy settings in `policies/` and the protocol in `docs/PROTOCOL.md`. Every number in this README's text and tables, outside code formatting, is listed with its source file in [docs/REPORT.md](docs/REPORT.md), together with consistency checks between `results/summary.json` and the per-episode records; with `--strict` the build stops if the README contains a number that is not in that table. `python -m eval.recompute_check` recomputes `results/summary.json` from `results/eval/*.jsonl` with a separate implementation. The design reviews and the final audit are in [review/AUDIT.md](review/AUDIT.md).

## References

- Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). Robotics: Science and Systems (RSS), 2023.
- Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, Shuran Song. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. Robotics: Science and Systems (RSS), 2023.
- Michael Laskey, Jonathan Lee, Roy Fox, Anca Dragan, Ken Goldberg. *DART: Noise Injection for Robust Imitation Learning*. Conference on Robot Learning (CoRL), 2017.
- Remi Cadene et al. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch*, 2024. [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot)
- Emanuel Todorov, Tom Erez, Yuval Tassa. *MuJoCo: A physics engine for model-based control*. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2012.
- Kevin Zakka, Yuval Tassa, MuJoCo Menagerie contributors. *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo*, 2022. [github.com/google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
