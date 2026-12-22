# Internal audit

This file records the audits of the study. The final audit (2026-12-15) comes first; it was made on an earlier version of the README (see the note after its Resolution table). The earlier design-gate reviews follow as a historical record. Since the audits were written, the original introduction (with its status legend) and the empty Gate 2 placeholder were removed, references in the design-gate reviews to the protocol's earlier file name `CONTRACTS.md` were changed to `docs/PROTOCOL.md`, clock times of day were replaced by the date or the order of events, pointers to working notes and scripts that are not part of this repository were reworded or removed (including the last sentences of Check 8), the final audit's heading and the Resolution heading were shortened, and two notes were added: one on the later README restructure and one on values quoted from the simulator acceptance file in Gate 1. The audits do not change code or results; they list findings and proposed fixes.

---

## Final audit (Gate 2), 2026-12-15

**Verdict: PASS WITH NOTES.** No number in the README or the claims table was found that does not match its source file, no run or noise level is left out, the ACT no-touch collapse is reported prominently and correctly framed, the scope is labelled plainly, and no path from `info["true_hole_xy"]` to a policy input was found. One reporting error must be fixed before publication (finding 1: the README says no demo video was produced, although it embeds one). The other findings are reproducibility and wording notes.

**Scope.** The file set that would be published: `git ls-files` plus `git ls-files --others --exclude-standard` (311 files, 9.7 MB in total, no file above 5 MB). Checks were run read-only from the repository root; scratch outputs went to `runs/_scratch/` (not published).

**Commands and outcomes.**

| Command | Outcome |
|---|---|
| `python -m eval.recompute_check --require_full` | `OK, 21814 checks on 1300 episode records in results (full protocol required)`; checkpoint fingerprints checked against `runs/`; exit 0 |
| `python -m pytest -m "not slow"` | 251 passed, 1 xfailed (the disclosed grasp-spike artefact, `tests/test_grasp_spike.py::test_no_taxel_spike_when_pressing_with_jitter`), 5 slow tests deselected and not run; exit 0 |
| `python -m analysis.make_report --strict --skip_rollouts --video none --out_dir runs/_scratch/audit_b` | exit 0; 0 problems, 0 untraced numbers; `README.md` and `docs/REPORT.md` identical byte for byte to the files in the working tree |
| `python -m analysis.make_report --strict --skip_rollouts --video keep --out_dir runs/_scratch/audit_a` | exit 0; 0 problems, 0 untraced numbers; differs from the working tree (finding 1) |
| `env_fingerprint()` and `policy_fingerprint(scripted_expert)` from `eval/run_all.py`, against the records | current simulator/controller hash `29943fb2f59e8771` equals `results/summary.json` `env_fingerprints`; scripted-expert hash `8e3a292e294e835e` equals the expert records; `git diff HEAD -- sim control expert/scripted.py` is empty |

`analysis.make_report` has no non-writing check mode; it was run into a scratch output directory, so nothing in the working tree was written.

### Findings

| # | Severity | Finding | Evidence | Fix |
|---|---|---|---|---|
| 1 | **Must fix** | `README.md:198` lists "No demo video was produced." under Deviations, but `README.md:9` embeds `media/demo.gif`, and `media/demo.gif`, `media/demo.mp4` and `media/demo_meta.json` exist (`demo_meta.json`: `"mode": "render"`, 3 panels, each `"matches_eval_record": true`). The README also lacks the paragraph that names the three runs, the episode (evaluation seed 10000, σ = 2 mm) and the selection rule; the rule is stated only in `analysis/demo_video.py:6-8` and `media/demo_meta.json`. Cause: the report was last built without the video (`make report` runs `--video auto`, which re-renders and needs `MUJOCO_GL=egl`; a render failure is caught and turned into that deviation line). | Rebuilding with `--video none` reproduces the current README exactly; rebuilding with `--video keep` removes the line, adds the video paragraph ("The episode was chosen by a fixed rule (the first evaluation seed at the primary noise level, training seed 0), not by its outcome. Each replay gives the same outcome and step count as the run's evaluation record.") and adds 3 claims rows and 1 figure row to `docs/REPORT.md`, with 0 untraced numbers. | Run `python -m analysis.make_report --strict --skip_rollouts --video keep` (or `MUJOCO_GL=egl make report`) and publish the regenerated `README.md`, `docs/REPORT.md`. |
| 2 | Medium | Reproduction steps are incomplete for a fresh clone. (a) No install step (`requirements.txt`, `requirements-lock.txt` exist but are not mentioned) and no instruction to obtain MuJoCo Menagerie: `sim/scene.py:93-94` reads `third_party/mujoco_menagerie/franka_emika_panda/panda.xml`, `third_party/` is git-ignored, and the Menagerie commit used is not recorded in any published file. (b) Trained checkpoints (`runs/`) are not published, so `make eval`, `python -m eval.offline_diagnostics` and `analysis.demo_video` need retraining first; the README does not say so. (c) On a clone, `make train` trains nothing: `scripts/train_all.sh:22-25` skips every run whose `results/train/<run>.json` exists, and all 12 are published. `make eval` then refuses the existing result files as fingerprint mismatches unless `--replace_mismatched` or another `--out_dir` is used (`eval/run_all.py:374-383`). (d) `README.md:231` says `make report` runs `make_report --strict`; `Makefile:34-35` runs it without `--strict` and with the default `--video auto`. | Files and lines cited. | Add an environment step (`pip install -r requirements.txt`, Menagerie clone at a pinned commit into `third_party/mujoco_menagerie`), record the Menagerie commit, state that checkpoints are not included, explain how to re-run into a fresh output directory (or move existing results aside), and make the `report` target match the README comment. |
| 3 | Low | The README does not state that the σ = 4 mm episodes reuse the σ = 2 mm scenes with the same noise direction (the estimate error is exactly doubled), so the two noise levels are paired, not independent samples. The Gate 1 ledger (row 8 below) asked for this sentence. | Expert records: ratio of `estimate_error_mm` at σ = 4 to σ = 2 per evaluation seed is 1.99995 to 2.00002 over all 50 seeds. | One sentence in Setup ("Noise") or Evaluation. |
| 4 | Low | The Deviations section has no item for the offline diagnostics added after the evaluation (`docs/PROTOCOL.md §10.28`). It is disclosed in the Key finding paragraph ("added after the results", thresholds "set after seeing the results") and in Limitations, so nothing is hidden; listing it under Deviations would make the list complete. `§10.28` also says "the pipeline was checked for a bug" without pointing to an artefact of that check. | `README.md:17`, `README.md:155`, `README.md:196-215`; `docs/PROTOCOL.md:221`. | Add a Deviations item; either cite the bug-check evidence or reword to what `results/diagnostics/` shows. |
| 5 | Low | Remaining references to `CONTRACTS.md` (the protocol's earlier file name). In `sim/*.py`, `control/*.py` and `expert/scripted.py` they are acceptable: these sources are hashed into every evaluation record, the hashes still match (see commands above), and `docs/PROTOCOL.md:3` explains this. `data/raw/summary.json:22` also cites "CONTRACTS.md §10.25" and is not covered by that explanation. `docs/PROTOCOL.md:3` also says `eval.recompute_check` verifies the stored hashes; it verifies the scripted-expert hash and the checkpoint hashes against current files, but for the simulator hash it checks only that all records share one value (`eval/recompute_check.py:339-340`); the match with the current sources is checked by `eval.run_all` on resume and was confirmed by this audit. | Files and lines cited. | Extend the `docs/PROTOCOL.md:3` sentence to the generated `data/raw/summary.json`, and make the recompute-check wording exact (or add the current-source comparison to `recompute_check`). |
| 6 | Low | Some decision evidence is outside the repository: the grasp-fix probe script (`results/sim/gripper_decision.json`, "a development script kept outside the repository", identified by sha256; its outputs are in `results/proofs/gs4/`), and the §10.12 DDIM timing measurement ("not part of the committed results"; `policies/diffusion/dev/bench_infer.py` reproduces it). Both are disclosed where they are cited. | `results/sim/gripper_decision.json` `protocol.script`; `docs/PROTOCOL.md:161`. | Optional: commit the probe script and the timing output. |
| 7 | Info | `results/proofs/fastdata_proof.json` `provenance` contains a machine host name, and timestamps across files use three time zones (UTC, +0530, -0500). Neither is personal data beyond what the git author line already shows. | `fastdata_proof.json` `provenance.runs.run_1.host`. | Optional. |
| 8 | Info | All six ACT runs, with and without touch, end with a KL term of about 1e-6 (`final_train_loss_terms.kld_loss`, 8.8e-07 to 2.6e-06), so the ACT latent is effectively unused in both arms. This does not distinguish the collapsed runs from the working ones and does not change any reported conclusion; it may interest a reader of the Key finding. | `results/train/act_*_s?.json`. | Optional mention. |
| 9 | Low | `results/sim/gripper_decision.json` cites commit `578db33`, which will not exist in a single-commit publication. The other uncommitted edits to existing result files (`results/`, `data/manifest.json`) change only document citations, path prefixes and one mis-encoded character; no measured value changed. | `git diff -- results data/manifest.json`. | Replace the commit reference with the file hash already quoted next to it. |

### Resolution (added after the audit)

The findings above describe the state before these changes. The verdict was not re-issued.

| # | Status | Change |
|---|---|---|
| 1 | Fixed | README and claims table rebuilt with `--video keep`; the contradicting line is gone and the episode-selection rule is stated. |
| 2 | Fixed | README has setup steps with the Menagerie commit pinned, says that checkpoints are not published, and says how to move the published results aside before a re-run. `make report` now runs `--strict --video keep`. A follow-up check on an exported copy showed that `eval.recompute_check` refused to run without checkpoints, so the explicit option `--no_checkpoints` was added with tests; the default is unchanged. On that copy, the check and the non-slow tests pass. The full re-run from training was not repeated. |
| 3 | Fixed | Stated under Deviations. |
| 4 | Fixed | Diagnostics listed under Deviations. The clause in `docs/PROTOCOL.md` §10.28 about a bug check, which cited no artefact, was removed; the README makes no such claim. |
| 5 | Fixed | `docs/PROTOCOL.md` introduction corrected. |
| 6 | Not changed | Disclosed where cited. |
| 7 | Partly fixed | Host name removed; time zones left as recorded. |
| 8 | Fixed | The KL note is in the README's offline-diagnostics block. |
| 9 | Fixed | Commit reference removed; the file hash remains. |

After the changes above, the README was restructured and regenerated. Line numbers, section names, quotations and counts in this audit refer to the audited version. The regenerated README passes `python -m analysis.make_report --strict --skip_rollouts --video keep` with 0 problems and 0 untraced numbers; this audit was not repeated on it.

### Check 1: every number traces to a file

The claims table (`docs/REPORT.md`) lists 398 rows and its README number audit reports 0 untraced numbers; the strict rebuild confirmed both. Independently of that generator, the per-episode records were re-aggregated from `results/eval/*.jsonl`, and the training, diagnostics and manifest files were read directly. All values below match the README as printed (more than 40 checked).

| README value | Recomputed from |
|---|---|
| ACT touch σ2: 95 of 150, 63.3%, per seed 58.0 / 50.0 / 82.0, median 5.65 s, capped 8.88 s (8.875), peak 33.2 N, sustained 23.4 N, 0 violations, 44 timeouts | `results/eval/act_touch_s*_sigma2.jsonl` |
| ACT no touch σ2: 0 of 150, peak 36.3 N, 1 violation, sustained 0, 97 stuck on surface | `results/eval/act_notouch_s*_sigma2.jsonl` |
| DP touch σ2: 117 of 150, 78.0%, 80 / 78 / 76, median 5.90 s, capped 7.75 s, 38.2 N, 2 + 2 violations, 26 stuck | `results/eval/diffusion_touch_s*_sigma2.jsonl` |
| DP no touch σ2: 66 of 150, 44.0%, 48 / 44 / 40, median 7.18 s (7.175), 47.1 N, 35.2 N, 3 and 2 violations, 82 stuck | `results/eval/diffusion_notouch_s*_sigma2.jsonl` |
| ACT touch σ4: 69 of 150, 46.0%, 58 / 32 / 48, 8.20 s, 54 timeouts; ACT no touch σ4: 2 of 150, 1.3%, 2 / 0 / 2, 6.68 s, 101 stuck | `results/eval/act_*_sigma4.jsonl` |
| DP touch σ4: 90 of 150, 60.0%, 56 / 58 / 66, 7.72 s, capped 12.97 s (12.975), 40.4 N, 46 stuck; DP no touch σ4: 22 of 150, 14.7%, 18 / 14 / 12, 7.62 s, 50.8 N, 37.6 N, 2 and 1 violations, 124 stuck | `results/eval/diffusion_*_sigma4.jsonl` |
| Expert: 98.0% (49 of 50) and 72.0% (36 of 50) | `results/eval/expert_sigma{2,4}.jsonl` |
| Differences +63.3 / +34.0 / +44.7 / +45.3 pp; bootstrap CIs [+55.3, +71.3], [+21.3, +46.7], [+34.0, +55.3], [+34.0, +56.7]; all McNemar and Holm sign-flip p below 0.001; `seed_ranges_overlap` false for all four | `results/summary.json` `comparisons` |
| Wilson [55.4%, 70.6%], clustered [55.1%, 70.9%], design effect 1.07, n = 140 (ACT touch σ2) | `results/summary.json` `conditions` |
| R² x/y/z, hole-shift response for all 12 runs (e.g. `act_notouch_s2`: 0.007 / 0.008 / 0.811, -0.075 mm; `diffusion_notouch_s0`: +7.216 mm) | `results/diagnostics/offline_diagnostics.json` |
| Final training and validation losses for all 12 runs (e.g. 0.3065 / 0.3299 for `act_notouch_s2`) | `results/train/*.json` |
| 100,000 steps, batch 64, `NVIDIA L4`, `n_resumes` 0 and one session for all 12; steps per second and wall times in the Compute table; mean wall 4672 s (ACT) and 5628 s (DP) from `train_wall_s_all_sessions` | `results/train/*.json` |
| 240 generated, 239 successful, 239 used; split 215 / 24; 18 of 18 taxels active; only `gripper_width` masked | `data/manifest.json` |
| 42 of 50 and 23 of 50 rim-press spike episodes, bar 5 | `results/sim/gripper_decision.json` |

### Check 2: completeness and framing

- All 12 runs appear in the diagnostics table and the Compute table; all 8 conditions at both σ (2 and 4 mm) appear in the results table and all 4 comparisons in the paired table. Failed conditions (ACT no touch at 0.0% and 1.3%) are reported in full.
- The same evaluation seeds (10000 to 10049, 50 per file) were used for every run at both σ; `recompute_check` checks this and the per-seed estimate errors. Demonstration seeds (0 to 239 in `data/manifest.json`) are disjoint from them. Within each policy the touch and no-touch runs share steps, batch size and `config_hash` (`results/train/colab_import.json`, `pairs`: `aa5961306beccdf8` for ACT, `84577ff19c3e75db` for DP).
- The ACT no-touch collapse is stated before the results (`README.md:5`, "Read this first", and the "Key finding" section), is called a training failure rather than evidence that touch is necessary, names Diffusion Policy as the clean comparison, and every ACT row of the paired table and of "What touch changed" carries the caveat. The pre-set reading rule is still applied to ACT ("supported") rather than changed after the results; with the caveat attached, this is the honest choice. The Key finding's closed-loop description is consistent with the records: median final xy error to the true hole is 7.9 to 8.0 mm for the three ACT no-touch runs, against 0.74 mm for `act_touch_s0`.
- The diagnostics are labelled as added after the results, their collapse thresholds as set after seeing the results, and nothing was retrained.

### Check 3: scope labels

`README.md:3`, `:45`, `:152-155` state simulation only, scripted expert, and that touch is 18 simulated normal-force taxels plus a 6-axis wrist force/torque sensor, not vision-based or camera-based tactile images. A search of `README.md` and `docs/` for real-robot, VLA, vision, camera, hardware and sim-to-real claims finds only these disclaimers. No company or product name of any tactile-sensor maker appears in the published files.

### Check 4: deviations

Present in `README.md` "Deviations from plan" with a `docs/PROTOCOL.md` reference: Colab GPU training (§10.22) with the CPU pilot excluded; PyTorch version difference between training and evaluation; clean (DART-style) labels (§10.25); grasp spikes kept after the failed time-boxed fix, with 42 / 23 / 5 of 50 (§10.23); two force metrics including the warm-up of the rolling median (§10.24); in-memory training data with its proof (§10.27; `results/proofs/fastdata_proof.json` shows identical items for all 17,014 training rows of both datasets and both policies, and bit-identical losses and final weights); `dome3` pads (§10.15); saturation (§10.16); tared signals; masked channels (§10.10); DP mean/std environment normalisation (§10.17); 8 DDIM steps (§10.12); smaller models (§10.21); no EMA; force limiter (§10.20); expert details; platform. Single-session training (0 resumes for all 12 runs) is stated in the Compute section. No schedule cut (§10.18) was needed, consistent with 150 episodes per condition. Missing: the post-hoc diagnostics item (finding 4) and the σ pairing note (finding 3); the false "no demo video" line must go (finding 1).

### Check 5: leakage

- `policies/infer.py:40-57` builds `observation.state` from `obs["state"]` and `observation.environment_state` from `hole_estimate` (plus `touch_taxels` and `wrist_ft` for touch) only.
- `data/schema.py:90-96` maps raw arrays to the three dataset features from `state`, `hole_estimate`, `touch_taxels`, `wrist_ft` and `action_clean`; `data/build_datasets.py` reads `true_hole_xy` only into an audit attribute used by the leak check. `data/manifest.json`: `checks.no_leak` and `no_leak_numeric_check_done` true, `leak_audit.episodes_truth_recovered` 239, 239 of 239 episodes replayed exactly.
- `eval/rollout.py:175` passes only `obs` to `policy_runner.act`; `info["true_hole_xy"]` is read after the episode loop (`:213-217`) to compute `estimate_error_mm` and `final_xy_error_mm` for the record.
- The expert (`expert/scripted.py`) reads no `info` field; `expert/rollout.py:63` reads only `info["success"]`. Other reads of `true_hole_xy` are in plotting, simulator acceptance tests and development scripts, none of which feeds a policy.

### Check 6: reproduction commands

Each module in `README.md:224-231` exists and accepts the arguments shown: `expert.generate` (`--n_episodes --sigma_mm --workers --out`), `data.build_datasets` (`--sigma_mm --audit_env --overwrite`), `scripts/train_all.sh` (`S_ACT S_DP THREADS`), `eval.run_all`, `eval.recompute_check --require_full`, `eval.offline_diagnostics`, `analysis.demo_video`, `analysis.make_report`. Gaps are listed in finding 2.

### Check 7: tests

See the commands table.

### Check 8: publication hygiene

Case-insensitive searches over the 311 files found no internal working notes or names of internal documents other than the `CONTRACTS.md` citations of finding 5, no local user name or home-directory path, no e-mail address, and no token, key or password pattern. Colab scripts use a generic Drive folder (`/content/drive/MyDrive/tactile-il/`).

### Check 9: media

`media/demo.gif` (2.6 MB), `media/demo.mp4`, and the five figures (`success_by_condition`, `time_to_insert_cdf`, `peak_force`, `failure_modes`, `search_paths`) exist and are referenced from the README. `media/demo_meta.json` shows the three replays (`diffusion_touch_s0` success in 64 steps; `diffusion_notouch_s0` failure, stuck on surface, 300 steps; `act_notouch_s0` failure, timeout while searching, 300 steps) matching their records in `results/eval/*_sigma2.jsonl` at evaluation seed 10000. The selection rule is fixed in code, but the README does not state it until finding 1 is fixed. The search-path figure states its rule (first evaluation seeds, training seed 0, not selected by outcome).

---

## Gate 1: design review

**First-pass verdict: BLOCKED** (1 BLOCKER open, 1 BLOCKER closed during the review). **Superseded by the second pass below ("Gate 1 ledger"): PASS WITH NOTES, with phase-gate blockers.** First pass reviewed on 2026-12-09 against `docs/PROTOCOL.md` v1 including §10.10 to §10.14. Line numbers in the first-pass table refer to the code as it stood near the end of the first pass.

This gate reviews code, development runs and a 50-episode check set of demonstrations. No real dataset, training run or evaluation result existed at review time, so nothing below is a statement about results. The numbers quoted are development checks from the probes described at the end.

Note added for publication: values quoted from `sim/acceptance_results.json` in this gate are from the file as it stood during the review. The file was regenerated later the same day as the simulator changed, last after the wind-up fix to the force limiter (`docs/PROTOCOL.md §10.20`). Earlier versions, by their `generated_at` times, are published as `sim/acceptance_results_flat.json` (flat pads), `sim/acceptance_results_dome3_pre_saturation.json` and `sim/acceptance_results_pre_physics_batch.json` (shaped pads, before the wind-up fix). In SIM-1 below, 12 taxels change by more than 0.5 N under a press, as in the two shaped-pad versions; the published file gives 17. Fairness row 8 quotes a standing force of 40 to 66 N after a blind descent, which matches the last-step forces of the flat-pad version (40 N to 66 N); the version from just before the wind-up fix gives 42 N to 66 N, and the published `contact_speed` block gives 25 N to 38 N (one step, not an average).

| # | check | status | evidence (file:line or command output) | required fix |
|---|---|---|---|---|
| 1 | Constant and near-constant input channels under normalisation | **BLOCKER** (open) | LeRobot 0.7.0 divides by `std + 1e-8` (`lerobot/processor/normalize_processor.py:362`) and replaces a zero min-max range by `1e-8` (`:380-381`), with no clamp. In the 50-episode check set, 12 of the 18 taxel channels are exactly 0.0 on all 3,863 frames (only the centre column of each pad touches the cylindrical peg), so a small reading at test time would reach the network scaled by about 1e8, in the touch condition only. An earlier check set showed this is not hypothetical: one successful demonstration had a 130 N taxel reading and non-zero values on 8 of the normally silent channels. The rule in `docs/PROTOCOL.md` §10.10 (mask inactive channels through the statistics, measured on training episodes, one code path for both variants) answers this and is implemented in `data/normalisation.py` and `data/build_datasets.py:578-602`; `policies/train.py` `find_degenerate_channels` refuses to train on exactly constant statistics. **Still open because:** (a) the build stops on the check set: `python -m data.build_datasets --raw_dir data/raw --out_root <scratch> --sigma_mm 2` ends with `ValueError: observation.state has inactive channel(s) [3] (std 2.75e-08)`. The gripper width is constant because the gripper stays closed (`docs/PROTOCOL.md` §2), and §10.10 forbids masking a state channel; (b) no built dataset or checkpoint has been inspected yet. | Before any training run: (a) decide the gripper-width case in `docs/PROTOCOL.md` (recommended: mask it like any other inactive channel in both variants; keep the hard error for end-effector x, y, z and the action); (b) in the real `data/manifest.json`, `normalisation.masked_channels` lists the masked channels and `n_active_taxels` is explained (6 expected from the geometry); (c) the statistics saved inside one touch and one no-touch checkpoint hold the mask values for those channels (the launcher's guard catches a std of exactly 0, not a near-constant channel, so the saved statistics must be read directly); (d) a test that a 1 N reading on a masked channel gives a bounded network input. Modules: `data/`, `policies/train.py`, `tests/`, `docs/PROTOCOL.md`. |
| 2 | True hole position recoverable from the recorded actions | PASS (was a BLOCKER, closed during the review) | The expert's action noise used `default_rng(seed)` with the same seed as the environment's scene generator, so its first draws repeated the hidden estimate-noise draws. On the first check set: correlation between `action[0, dz]` and the x estimate error 0.964, fitted slope 0.142 (0.15 expected for 0.3 mm noise at σ = 2 mm). Fixed in `expert/scripted.py:209` (separate `SeedSequence`). On the check set regenerated after the fix: correlation −0.26, slope −0.04, n = 50, which is within chance for that sample size. | Gate 2: repeat on the full demonstration set; both `action[0, dz]` against x error and `action[1, dx]` against y error must be near 0. Demonstrations written before this fix must not be used. |
| 3 | Policies cannot read the true hole position | PASS | `policies/infer.py:37-57` builds inputs from the four observation keys only; `eval/rollout.py` passes `obs` only to `act` and reads `info` for scoring after the step. | none |
| 4 | Expert cannot read the true hole position | PASS | `expert/scripted.py:236-240`: `act(obs)` reads the four observation keys; the module imports only `sim.constants`. `expert/rollout.py:47`: the only `info` field read is `success`. | none |
| 5 | Raw files and datasets hold no true hole position | PASS (code); real manifest not reviewed yet | Raw files hold exactly the `docs/PROTOCOL.md` §4 keys (check set: one key set across 50 files; `expert/rollout.py:94-100`). The dataset builder copies a fixed list of arrays (`data/schema.py:22-28`, `:78-84`). `data/audit.py` recovers the truth from the simulator for the leak check only, on an attribute the writers never read. The builder's leak check finds unscaled copies only; row 2 is the scaled case. | Gate 2: in the real manifest `leak_check.passed` and `numeric_check_done` are true and `episodes_first_frame_not_reproduced` is 0. The build should fail, not pass, when `--audit_env` is given and any episode could not be checked (`data/build_datasets.py:638` leaves that flag out of the required checks). |
| 6 | Hole estimate is drawn once per episode | PASS | `sim/env.py:186-201` draws the hole and the noise in `reset()` only. Probe: `hole_estimate` identical on all 61 steps. | none |
| 7 | Demonstration, tuning and evaluation seeds are disjoint | PASS | `expert/rollout.py:20-27` (evaluation 10000 to 10049, tuning from 20000); `expert/generate.py:60` and `expert/evaluate.py:29` refuse an overlapping range. Check set: seeds 0 to 49, σ = 2 only. | Gate 2: every `seed` in the real manifest is below 10000. |
| 8 | An evaluation seed fully determines the scene (pairing) | PASS | Probe, repeated after each environment change: the same seed in a reused environment after an unrelated episode, and in a fresh environment, gives a difference of 0.0 over 61 steps on every observation key; the true hole is identical at σ = 2 and σ = 4 and the estimate error scales by exactly 2. | Report: say that σ = 2 and σ = 4 episodes share scenes and noise direction, so the two noise levels are not independent samples. |
| 9 | Touch and no-touch datasets use the same episodes and split | PASS (design); real manifest not reviewed yet | One episode list and one split feed both writers (`data/build_datasets.py:578`); the manifest carries `episode_list_sha256`, `layout_sha256` and `shared_content_sha256` and compares them (`:617`). | Gate 2: the hashes match in the real manifest and against the dataset folders on disk. Nothing ties an old manifest to rebuilt folders: delete the manifest at the start of a build and let the launcher require that train and held-out ids cover every episode. |
| 10 | Same feature order in the dataset and at inference | PASS, NOTE | `data/schema.py:72` and `policies/infer.py:54` both use hole estimate, taxels, wrist F/T. The order is written twice. | Add a test that `policies.infer.build_observation` equals `data.schema.environment_state`, or import one from the other. |
| 11 | Training budget identical within a policy | PASS (design); real runs not reviewed yet | `policy_cli_args()` takes no observation argument in either config. `policies/train.py` uses `--obs` only for the dataset path and the run name. `scripts/train_all.sh:17-21` gives one step count per policy. Development runs: `config_hash` equal for touch and no-touch (`_smoke_act_*`: `2da72c53ddcd9f3a`; `_dp_bench200_*`: `44f8736208b5ebfc`). | Gate 2: `config_hash`, `steps`, `batch_size`, `framework` and `degenerate_stat_channels` equal within each policy in `results/train/*.json`; no run used `--allow_degenerate_stats`; one training per run. The step counts must be one number per policy. |
| 12 | Checkpoint choice | PASS | `policies/train.py` saves once, at the last step (`--save_freq={steps}`), with LeRobot's own evaluation off; `policies/infer.py:60-66` loads `checkpoints/last`. The held-out loss is computed after training and selects nothing. | none |
| 13 | Environment-state inputs are normalised | PASS | Both configs add `ENV` to the normalisation mapping (`policies/act/config.py:36`, `policies/diffusion/config.py:68`); without it LeRobot passes these inputs raw (`normalize_processor.py:332`). | none |
| 14 | Same evaluation seeds for every run | PASS | `eval/protocol.py:52-54`; `eval/run_all.py` builds the list once; `eval/metrics.py` `check_records` rejects duplicates and unequal seed lists; `eval/recompute_check.py:187-214` re-checks the list and that every run saw the same estimate error per seed. | Gate 2: run `python -m eval.recompute_check --require_full` (the Makefile target omits the flag). |
| 15 | Unequal training seeds between the two arms | PASS (code added during the review) | `eval/metrics.py:269-273` refuses a comparison when the touch and no-touch training-seed sets differ, `:291` writes the seeds into each comparison entry, and `:366-370` lists a skipped comparison with its reason. | Gate 2: no comparison is listed as skipped, or the README says which and why. |
| 16 | Schedule cuts | NOTE | `eval/run_all.py` allows `--runs`, `--sigmas` and `--n_episodes` cuts. A cut chosen after seeing results (for example "σ = 4 only for the best seed") would be selection on the outcome and would break the pairing. | Any cut is fixed before results exist, is the same for all four conditions and is listed under "Deviations from plan". A best-seed cut would be a BLOCKER at Gate 2. |
| 17 | Failed episodes are counted, not dropped | PASS, NOTE | A non-finite action or observation ends the episode as a failure labelled `diverged` (`eval/rollout.py:138-155`). Any other error fails the whole (run, σ) file, which is then absent and listed in `missing_from_protocol`. The non-finite case is recognised by the text of the error message (`eval/rollout.py:144`). | Use a dedicated exception type. Gate 2: `missing_from_protocol` is empty, or every absent run is reported. |
| 18 | Observation mode matches the checkpoint | PASS | `policies/infer.py:100-110` compares the checkpoint's input shapes with the mode; the mode comes from the run name (`eval/protocol.py:73-85`). | none |
| 19 | Success definition | PASS | `sim/env.py:356`: peg bottom at least 0.015 m below the hole top and inside the opening; latched; 300-step limit (`eval/protocol.py:18-21` asserts the constants). Evaluation uses `info["success"]`. | Gate 2: report how many successes have `peg_dropped` true. |
| 20 | Failure-mode labels | PASS | `eval/metrics.py` `classify_failure`: the six labels of `docs/PROTOCOL.md` §8, one per episode, fixed order; inputs are stored in each record and re-derived in `eval/recompute_check.py:63-77`. | none |
| 21 | Wilson interval, paired bootstrap, McNemar test | PASS | `eval/stats.py:21-40` is the Wilson score interval (hand check, 120 of 150: 0.729 to 0.856). Bootstrap: one difference per evaluation seed, both arms resampled together, 10,000 resamples, percentile interval (`eval/stats.py:53-81`). McNemar: exact binomial on discordant pairs (`:97-113`). `pytest tests/test_stats.py`: 24 passed, 2 skipped (need results). | none |
| 22 | Precision of pooled numbers | NOTE | The pooled n = 150 is 3 training seeds on the same 50 scenes, so the episodes are not independent: the Wilson interval and the McNemar p-value are narrower than the data justify. McNemar pairs touch seed k with no-touch seed k, which is a convention. The bootstrap covers scene variation, not variation between training runs. Four primary comparisons, no multiplicity correction. | Report: show `per_seed_success` next to every pooled rate, say what each interval covers, state the pairing rule, and make no claim that rests on one training seed or on one p < 0.05 out of four. |
| 23 | Time and force metrics | NOTE | `median_time_s_success` is over successful episodes only. `peak_wrist_force_n` and the 60 N flag use the 20 Hz filtered force (`sim/env.py:251`). Failed episodes run the full 300 steps, so mean peak force is tied to the success rate. The controller's 40 N limit acts for every policy, including no-touch (`sim/env.py:239`); under a constant 1 mm per step push the force still peaks at 61.9 N (`control/acceptance_results.json`, `force_limited_with_target_rule`). This is the same for every condition and can only shrink a force difference between the arms, so it does not favour touch. | Report: "among successful episodes"; say the force is the 20 Hz filtered signal, that the controller limits force for all policies, and that the limit can be exceeded briefly. Prefer a paired comparison on episodes both arms solved. |
| 24 | Dummy and mock outputs stay out of `results/` | PASS | `eval/run_all.py` refuses `--dummy` and `--mock_env` inside `results/`; the summary carries `dry_run`; `eval/recompute_check.py:216-221` checks. `policies/train.py` writes `results/train` only for non-scratch names. `results/` was empty at review time. | none |
| 25 | Resume cannot reuse results of a replaced checkpoint | PASS (code added during the review, not re-read in full) | `eval/run_all.py:166-209` fingerprints the checkpoint weights and the simulator sources and treats a difference as a mismatch; runs without `results/train/<run>.json` are refused. | Gate 2: every `results/eval` file is newer than its checkpoint (compare file modification times). |
| 26 | Deviations to disclose | NOTE | Diffusion inference uses 8 DDIM steps instead of 10 (`docs/PROTOCOL.md` §10.12, `policies/diffusion/config.py:34`). ACT VAE encoder has 2 layers, LeRobot default 4 (`policies/act/config.py:22`). Recorded actions include the 0.3 mm collection noise (`expert/generate.py:87`). Inactive channels are masked (row 1). | Each appears in the README. All apply equally to touch and no-touch. |
| 27 | What "touch" means in this study | NOTE | Only 6 of the 18 taxels respond with this peg and grasp (row 1). The no-touch system still has the force-limited controller (row 23). Contact is also visible without touch through the end-effector height. The expert uses touch for contact detection, vertical force regulation, the centre-of-pressure bias of the search (`expert/scripted.py:375-388`, active in 49 of the 50 check-set episodes) and insertion force caps. | README: state the number of active taxels from the manifest; describe the result as "touch helps (or does not help) imitate a touch-using expert", not "touch is necessary"; no statement that taxels, as opposed to the touch inputs as a group, cause an effect (the grid has no ablation separating them from the wrist sensor). |

### Not reviewed yet (not passed)

- The real demonstration set, `data/manifest.json` and the built datasets (rows 1, 2, 5, 7, 9).
- Real training runs, their configs and the chosen step counts (row 11).
- The evaluation code changed near the end of the first pass (`eval/rollout.py`, `eval/run_all.py`, `eval/metrics.py`, `eval/recompute_check.py`); rows 14 to 17 and 25 were checked by targeted search after that change, not by a full re-read.
- Everything in `results/`, `analysis/`, `README.md` and `docs/`: Gate 2.

### Probes

Run read-only from the repository root. They are development checks, not results of the study.

1. **Pairing (rows 6, 8).** `reset(seed=10000)` followed by 60 fixed actions in (a) an environment reused after an unrelated episode with random actions and (b) a fresh environment: maximum absolute difference over all observation keys 0.0. Same seed at σ = 2 and σ = 4: identical `true_hole_xy`; estimate error (−2.562, 2.048) mm and (−5.124, 4.096) mm.
2. **Check set (rows 1, 2, 5, 7).** For every `data/raw/ep_*.npz`: key set, seed, σ, per-channel standard deviation of `touch_taxels`, `wrist_ft` and `state[:, 3]`; then `reset(seed)` in the environment to read the true hole, and the correlation over episodes between `action[0, 2]` and `hole_estimate[0, 0] − true_hole_x`. Regenerated check set (50 episodes, 3,863 frames): taxel standard deviation non-zero only on channels 1, 4, 7, 10, 13, 16; gripper-width standard deviation 1.08e-07 m over all frames.
3. **Build (row 1).** `python -m data.build_datasets --raw_dir data/raw --out_root <directory outside the repository> --sigma_mm 2 --overwrite` stopped before writing anything, with the error quoted in row 1.

---

## Gate 1 ledger: second pass, fairness review and verdict (2026-12-09)

**Verdict: PASS WITH NOTES.** The design in `docs/PROTOCOL.md` §10.10 to §10.21 is fair between the touch and no-touch arms, and no path from `true_hole_xy` to an observation, dataset or policy input was found.

Status of the two first-pass blockers:
- The leak is closed in code and verified.
- The constant-channel problem is decided in design but only partly implemented, so its remaining parts become phase-gate blockers.

Entry conditions:
- **Phase 2** (240 demonstrations) starts only when P2-1 and P2-2 are closed.
- **Phase 3** (training) starts only when P3-1 to P3-5 are closed.
- **The README** is written only after R-1 is closed.

During this pass no study demonstration set, dataset, training run or evaluation result existed (`results/` is empty; `runs/` holds development runs only). Every decision reviewed here was therefore taken without outcome data.

### Open blockers, by the phase they gate

| id | must close before | what | evidence that it is open | module |
|---|---|---|---|---|
| P2-1 | Phase 2 | §10.16 saturation implemented in the environment | `sim/env.py:337-347` (`_obs`) returns `_touch_filtered` and `_ft_filtered` unclipped. The range constants exist (`sim/constants.py:62-64`) but nothing reads them. Clip inside `_obs()` only: `_peak_force` (`sim/env.py:250`) and the force limiter (`:238`) read `_ft_filtered`, so clipping that array in place would feed clipped values into `peak_wrist_force_n`, against §10.16. (The limiter's decision would not change, because 150 N per axis is above 40 N.) Close with a check: under the ±2 mm random-action test, every observed channel stays inside its range while `peak_wrist_force_raw_n` still shows the spike. | `sim/` |
| P2-2 | Phase 2 | expert re-validated on the final environment (dome3 pads plus saturation) | The expert was tuned and checked on flat pads; the scene changed after that. Re-run the tuning check (seeds from 20000, σ = 2 and 4 mm) and record the success rate. | `expert/` |
| P3-1 | Phase 3 | §10.10 amendment in code: gripper width masked; end-effector x, y, z and the action protected | `data/normalisation.py:26-29` still protects every state channel, so the build stops on `observation.state[3]`. Gripper-width std is at most 5.7e-07 m per episode in the check set. | `data/` |
| P3-2 | Phase 3 | the real build passes with `--sigma_mm 2 --audit_env --overwrite` | The manifest must show: `leak_check.passed`, `leak_audit_complete` and `numeric_check_done` true; `stats_scope` "train"; `masked_channels` and `n_active_taxels` listed; episode-list and shared-content hashes equal for both variants. Every raw file must be newer than the last `sim/` change. No real build exists yet. | `data/` |
| P3-3 | Phase 3 | saved statistics hold the mask, and inputs stay bounded | After a short run on the real datasets, one touch and one no-touch checkpoint must hold the mask values for every masked channel. A test must show that a 1 N reading on a masked channel and a 70 N reading on an active taxel both give bounded network inputs. Today the launcher guard catches only a std of exactly 0. | `policies/`, `tests/` |
| P3-4 | Phase 3 | leakage re-check on the 240-episode set, conditioned on the visible estimate (method under "Leakage re-check") | Pass criteria: no single early-action feature lowers the leave-one-out error by more than 10 %, and all 24 partial correlations are below 0.25. So far only the 50-episode check set has been tested. | `expert/`, `data/` |
| P3-5 | Phase 3 | §10.21 sizes in both configs | The resolved `config_hash` must be equal for touch and no-touch within each policy, with one step count per policy. During this pass `policies/act/config.py:15-17` still had 256 / 8 / 1024 and `policies/diffusion/config.py:25` still had (64, 128, 256). | `policies/` |
| R-1 | README and final report | the §10.19 reporting rule made two-sided | See fairness row 7. | `docs/PROTOCOL.md`, `analysis/` |

### Ledger of findings

Sources: the first-pass table above, development notes that are not part of this repository (IDs below), and this pass. Classes:
- **CLOSED:** fixed, and re-verified in this pass with the evidence given.
- **RISK-disclosed:** acceptable if the README states it.
- **NOTE:** wording, hygiene or a Gate 2 check.
- **BLOCKER:** see the open-blocker table above.

| id | finding | class | evidence (this pass unless stated) |
|---|---|---|---|
| G1-B1 = DATA-1, ACT-1, DP-1, TF-1 | Constant and near-constant channels, divided by LeRobot's 1e-8 epsilon | **BLOCKER** → P2-1, P3-1 to P3-3 | The rule is decided (§10.10, §10.16, §10.17). Implemented so far: masking (`data/normalisation.py`) and mean/std for the environment state in both policies (`policies/act/config.py:36`, `policies/diffusion/config.py:72`). Missing: the gripper-width amendment (P3-1) and saturation (P2-1). With dome3 pads, all 18 taxels carry load at rest (`sim/acceptance_results.json`, `n_taxels_loaded_at_rest` = 18), so the 12 silent channels of the flat pads are gone; the rule still guards the rest. |
| G1-B2 = EXP-1, TF-2 | True hole recoverable from the recorded actions (shared random stream) | **CLOSED** | `expert/scripted.py:209` seeds the action noise from `SeedSequence([seed, 0x5EED])`.<br>**Stream test, seeds 0 to 9,999:** no seed shares any of its first 64 raw generator words with the scene generator. The correlation of the first noise draws with the standardised estimate error is −0.003 (dz against x) and 0.004 (dx against y).<br>**Positive control** (the pre-fix `default_rng(seed)`): all 10,000 seeds share words, correlation 0.967, 9,704 exact equalities.<br>**Check set** (50 files): `action[0, dz]` against the x error −0.26; `action[1, dx]` against the y error +0.08. Given the visible estimate, the 12 early-action features raise the leave-one-out error (ratios 1.45 and 1.48), while the pre-fix leak, planted into the same data, lowers it to 0.68. |
| DATA-2 | `--audit_env` passed with zero episodes checked | CLOSED (code) | When `audit_env` is set, `leak_audit_complete` is added to `checks` and is in `required` (`data/build_datasets.py`, read in this pass). It is exercised only by the real build (P3-2). |
| DATA-3 | An old manifest can sit next to rebuilt folders | CLOSED (a); NOTE (c) | (a) The manifest is deleted at the start of a build (read in this pass). (c) The launcher check that train plus held-out ids cover every episode was not found in `policies/train.py`; checked at Gate 2. |
| DATA-4 | Gripper-width hard stop | **BLOCKER** → P3-1 | Decided between the two passes; code still pending. |
| DATA-5 | Leak check finds unscaled copies only | CLOSED (code); NOTE | Single-column and early-frame regression checks were added (`data/build_datasets.py:626-662`). Their stated scope excludes non-linear functions and copies after frame 3, which is why P3-4 stays. |
| DATA-6, DATA-8 | Variant parity, subset loading, short episodes | CLOSED (verified, no defect) | First-pass rows 9 and 10. |
| DATA-7 | Validation-loss definitions | NOTE | ACT `val_loss` is L1 without the KL term, so compare `val_loss` across arms, never with the training loss. |
| CTL-OK-1 to 7 | Controller mathematics | CLOSED (no defect) | The controller notes have no open finding. |
| EVAL-1 | A finished file is not tied to its checkpoint | CLOSED (code) | Each record carries `policy_fingerprint` and `env_fingerprint` (`eval/run_all.py:132-212`). |
| EVAL-2 | Unbalanced training seeds are compared | CLOSED (code) | An unbalanced comparison is skipped and listed (`eval/metrics.py:280-284, 389-390`). `Makefile:28-32` runs `recompute_check --require_full`. |
| EVAL-3 | A "best seed" cut would select on results | CLOSED (contract) | §10.18 forbids result-based selection; see fairness row 6. |
| EVAL-4 | Pairing | CLOSED; RISK-disclosed | Pre-contact observations are bit-identical across 10 seeds (leakage check 3). σ = 2 and σ = 4 share the scene and the noise direction (first-pass row 8), and the README must say so. |
| STAT-1 | McNemar pairing is a convention, and pairs are clustered | RISK-disclosed | `signflip_p` over evaluation seeds was added (`eval/metrics.py:307`). The README states the McNemar pairing rule. |
| STAT-2 | Pooled Wilson interval too narrow | RISK-disclosed | `success_ci95_clustered`, `design_effect` and `n_effective` were added (`eval/metrics.py:218-235`). |
| STAT-3 | No interval includes training-seed variance | RISK-disclosed | `per_seed_touch`, `per_seed_notouch` and `seed_ranges_overlap` were added (`eval/metrics.py:308-310`). With 3 runs against 3, no run-level test can reach p < 0.05; the README says intervals are conditional on the trained networks. |
| STAT-4 | Median time is conditional on success | RISK-disclosed | `median_time_s_capped` was added (`eval/metrics.py:236`). README wording: "among successful episodes, k of n". |
| STAT-5 | Force metrics depend on exposure | NOTE | Wording only; no between-arm test on the violation rate. |
| EXP-2 | A false "drop" ends episodes in DONE | NOTE | Expert quality, not fairness: the same demonstrations feed both arms. P2-2 re-measures success. |
| EXP-3 | Search centre not set on a shortcut | CLOSED | `_centre` is set at `expert/scripted.py:330` and `:341`. |
| EXP-4 | Budget of the blind spiral | NOTE | At σ = 4 mm the expert's success comes from its touch-biased search. README interpretation as in first-pass row 27. |
| INT-1 | Split lookup fails for other dataset roots | CLOSED (code) | `policies/train.py:206-232` now looks next to the dataset. |
| INT-2 | Pipeline targets not re-runnable | CLOSED; NOTE | `Makefile:22` passes `--overwrite`, and `scripts/train_all.sh:23-28` skips finished runs. NOTE: the `>` redirect overwrites a crashed run's log, so restarts cannot be counted at Gate 2; keep the old log. |
| SIM-1 | 12 of 18 taxels are identically zero | CLOSED by §10.15; NOTE | With dome3 pads, 18 of 18 taxels are loaded at rest, but only 12 change by more than 0.5 N under a press (`sim/acceptance_results.json`, `n_taxels_changed_over_0p5n_when_pressed`). The masking rule may still mask weak channels, so the README quotes `n_active_taxels`. The acceptance criterion for dome3 pads asks for only 6 loaded taxels (`sim/acceptance.py:141`). |
| SIM-2 | Friction creep under axial load | NOTE | `peg_slip_m` is logged; the same for both arms. |
| SIM-3 | High torsional friction | NOTE | Scope statement. |
| INS-1, INS-4, INS-5, INS-6 | Friction mixing, flat-end contact, entry window, tilt tolerance | CLOSED (verified) or NOTE (information) | No defect. |
| INS-2 | Peg rim catches on wall edges (no chamfer) | RISK-disclosed | README: the hole has sharp, unchamfered edges. The same for both arms. |
| INS-3 | Pushing down moves the peg sideways (arm compliance) | NOTE | The same for both arms. |
| TC-1 | Centre-of-pressure formula | CLOSED (verified) | No defect. |
| TC-2, TC-3, TC-4 | Raw torque direction misleads; contact-point error; offsets below the clearance | NOTE | README wording: "centre of pressure from the full wrench". |
| TF-3 | Sensor-distribution probe | NOTE | No result was recorded. Superseded by the statistics of the real datasets (P3-2). |
| THR-1, THR-2 | Data loading; `nproc` | CLOSED | No pipeline script uses `nproc`. |
| THR-3 | Hybrid cores | NOTE | One step count per policy, chosen from the slowest run; touch and no-touch are equal. |
| THR-4, THR-5 | Memory sharing; launcher proposal | NOTE | Any launcher change must keep the arguments identical for touch and no-touch (`config_hash` check at Gate 2). |
| A-1 (this pass) | `data/raw` holds the regenerated check set, recorded on flat pads before saturation | NOTE | All 50 files show the flat-pad signature (non-zero variance on only 6 of the 18 taxel channels), so this is not study data. `expert/generate.py:67-69` deletes it before Phase 2, and P3-2 requires every raw file to be newer than the last `sim/` change. Recommended: write a `sim/` fingerprint into each raw file and the manifest, as evaluation already does. |
| First-pass rows 3 to 27 | (see first-pass table) | unchanged | Still valid; rows 1 and 2 are replaced by G1-B1 and G1-B2. The row 17 request (an exception type instead of a text match, `eval/rollout.py:144`) is still open: NOTE. |

### Fairness review of the decisions of 2026-12-09

Three questions for each decision:
- Does it apply identically to the touch and no-touch arms?
- Was it taken without outcome data?
- Could it move the touch-minus-no-touch difference for a reason other than touch?

| # | decision | identical for both arms? | taken without outcome data? | could it bias the comparison for a reason other than touch? | verdict |
|---|---|---|---|---|---|
| 1 | §10.15 dome3 pads | Yes: one environment, one grasp, one set of demonstrations. | Yes: taken on the simulator acceptance results, with `results/` empty and no study demonstrations. | It changes what the sensor can report, which is the treatment itself. It also changes the grasp, equally for both arms (100 resets, 0 drops, worst slip 0.005 mm). The bumps are fitted to this peg, which flatters the taxels compared with a generic pad: that is an external-validity limit, not a bias between arms. It overrides the §10.14 layout freeze, which is acceptable because no study data existed. | FAIR; NOTE (the README says the bumps are fitted to the peg and that the layout changed before data collection) |
| 2 | §10.16 saturation | Yes: the expert, the datasets and every policy see one clipped observation; the metrics stay unclipped. | Yes. | Only touch inputs are clipped, by design. The limits sit above every physical load (70 N per taxel is the finger clamp force; 150 N is above the 60 N violation threshold). The clip removes simulator spikes (up to 6,551 N) that would otherwise reach the touch network and make touch look worse. It adds no information. | FAIR once P2-1 is closed |
| 3 | §10.10 masking, including the gripper width | Yes: one code path; the gripper width is masked in both arms; taxel masks exist only in the touch arm. | Yes: the rule was fixed before data. Its thresholds depend on the data, never on outcomes. | Masking can only remove input from the touch arm, never add it, so any effect runs against touch. Statistics come from training episodes only. | FAIR once P3-1 to P3-3 are closed |
| 4 | §10.17 mean/std for the Diffusion environment state | Yes: both Diffusion arms (ACT already used it). | Yes. | For no-touch it is an affine rescaling of the two estimate inputs, with no change in information. For touch it stops a single transient from setting a channel's scale. Residual risk: saturated readings reach about 15 to 25 standard deviations, in the touch arm only, so it can only make touch look worse. | FAIR |
| 5 | §10.12: 8 DDIM steps | Yes: every Diffusion run. | Yes: the rule was fixed before measuring, and latency was measured on both arms (54.6 and 57.5 ms). | No: both arms use the same sampler and the same schedule. | FAIR; NOTE (README lists it as a deviation from §6) |
| 6 | §10.18 order of schedule cuts | Yes: the same cut for every run and σ. | Yes. | Three gaps, none favouring an arm. (1) The trigger is undefined: a cut must be decided on elapsed time alone and logged before the affected results are read, otherwise it is optional stopping. (2) The text conflicts: cut 1 sets σ = 4 to 25 episodes, while cut 2 says never below 30. (3) Cut 3 (2 seeds) weakens `seed_ranges_overlap`, because 2 runs against 2 separate by chance with probability 1/3. | FAIR; NOTE |
| 7 | §10.19 extra statistics and README rule | Statistics: yes. | Yes. | **The reporting rule is one-sided.** Touch is "supported" if the CI excludes 0 and the seed ranges do not overlap; "otherwise" the README says "no detectable difference". A clear negative effect (CI below 0, every touch seed lower) falls under "otherwise" and would be reported as no difference. That wording favours touch, against the project rule that results where touch did not help are reported plainly. Fix: "a difference is detected (touch better, or touch worse) only if both conditions hold; otherwise no detectable difference". | **BLOCKER for reporting (R-1)**; does not gate Phase 2 or 3 |
| 8 | §10.20 force limiter left unchanged | Yes: the expert and every policy. | Yes. | It gives the no-touch arm force regulation from the wrist sensor, which shrinks any touch advantage in the force metrics (conservative). The standing 40 to 66 N after a blind descent means some violations come from the controller, in both arms. | FAIR; RISK-disclosed |
| 9 | §10.21 smaller models | Yes: one size per policy; only the input projection differs. | Yes: chosen from a 12-way throughput rehearsal of all 12 runs before any training run. The cited summary holds timing only; no loss or rollout was used. §6 allows a throughput-based change applied equally to all runs. | See the analysis below. | FAIR; NOTE plus the pre-registered diagnostic |

**§10.21 analysis: could a smaller model handicap the 26-input touch arm more than the 2-input no-touch arm?**

In principle yes, and in one direction only. Both arms get the same network, and the touch arm has more input to turn into actions. If capacity binds, it binds on touch first, which pushes the result towards "no detectable difference"; it cannot make touch look better. How tight the new sizes are:

- **ACT:** the environment state enters as one token through one linear layer (26 → 128 for touch, 2 → 128 for no-touch). With 128 ≥ 26, the input is not compressed. The VAE encoder never sees the environment state. After the input, both arms have the same processing budget (2 encoder layers and 1 decoder layer, width 128, feed-forward 512), which is large for a function of about 30 numbers.
- **Diffusion Policy:** the conditioning reaches every residual block through FiLM: 60 numbers for touch, 12 for no-touch, plus a 128-number step embedding. The tightest point is the 32-channel stage, where each block receives 64 modulation values. The deeper stages receive 128 and 256, and every block has its own FiLM layer. The touch content a policy needs (contact, centre-of-pressure direction, force level) is a handful of numbers.
- **Counter-effect:** at the contract sizes each run would have trained for about 690 (ACT) or 1,150 (Diffusion) steps. An under-trained network first fits the dominant approach and descent from the state and the estimate; touch-conditioned corrections act on a minority of frames and are learned later. Under-training is therefore the bigger handicap for the touch arm, and this change reduces it.

Judgement: fair. Any residual bias works against touch. Conditions:
- (a) The sizes are in both configs before any training, with `config_hash` equal within each policy (P3-5).
- (b) The README lists the sizes as a deviation and gives the throughput reason.
- (c) **Pre-registered diagnostic, fixed now.** The README reports each run's held-out `val_loss` for touch and no-touch. If touch is not lower, the README says the networks may not have extracted the touch signal within this budget, and does not call touch uninformative.
- (d) No re-sizing once any training or evaluation output exists.

### Leakage re-check (this pass)

The probes were read-only scripts that are not part of this repository. Their numbers are development checks, not study results.

1. **Raw files.** `data/raw` holds the 50 files of the regenerated check set (seeds 0 to 49, σ = 2, 50 of 50 successful). The keys are exactly the `docs/PROTOCOL.md` §4 set, and the scene is reproduced exactly: the re-derived estimate equals the stored one (difference 0.0). The estimate is constant within every episode; correlations are in G1-B2.
   - The early y actions correlate with the y error by up to 0.41. The visible estimate explains this: the expert moves towards the estimate, and the estimate contains the error.
   - Conditioned on the estimate, these correlations vanish. The largest partial correlation is 0.31 (`action[0, dz]` against the x error), within chance for 24 tests at n = 50. Method, kept for P3-4: leave-one-out error of a regression of the estimate error on [1, estimate] against [1, estimate, early actions], plus partial correlations, with the pre-fix leak planted as a positive control.
2. **Random streams.** See G1-B2: no shared generator words in 10,000 seeds; the positive control shares them in all 10,000.
3. **Current environment (dome3 pads).** The observation keys are exactly the four contract keys. Over 30 scripted steps without contact (hold, lateral move, partial descent), the observations are bit-identical across 10 seeds (0, 1, 2, 3, 4, 49, 239, 10000, 10049 and 20000), so the true hole reaches no observation before contact. The re-derived true hole equals `info["true_hole_xy"]` (difference 0.0).
4. **Code paths added since the first pass.**
   - The dome3 change is finger geometry only.
   - Saturation acts on the tared sensor arrays (P2-1 specifies where).
   - Masking reads dataset statistics only (`data/normalisation.py`).
   - The new leak checks get the truth from the audit helper and write only counts, gaps and standard deviations to the manifest (`data/build_datasets.py:663-681`).
   - The policy runner still builds its inputs from the four observation keys only (`policies/infer.py:37-54`).
   - Evaluation records `estimate_error_mm` and `final_xy_error_mm` from `info` for analysis only (`eval/rollout.py:169-176`), and nothing in `policies/` reads evaluation output.

   No new path from `true_hole_xy` to an observation, a dataset or a policy input.
