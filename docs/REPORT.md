# Claims table

Each row is a number that appears in `README.md`, with the file it was read from. The table is written by `python -m analysis.make_report`; no value is typed by hand.

- Summary file: `results/summary.json` (generated_at: `2026-12-14T13:25:45+00:00`, protocol: `CONTRACTS v1`)
- Per-episode records: `results/eval/*.jsonl` (1200 policy episodes, 100 expert episodes)
- Training metrics: `results/train/*.json` (12 runs)

## Measured values

| claim | value | source file | how computed |
|---|---|---|---|
| deviation note: manifest `normalisation.n_taxels` | 18 (raw: `18`) | `data/manifest.json` | read when the report is built |
| deviation note: manifest `normalisation.stats_scope` (scope) | the training-split episodes | `data/manifest.json` | read when the report is built |
| deviation note: manifest `normalisation.n_active_taxels` | 18 (raw: `18`) | `data/manifest.json` | read when the report is built |
| deviation note: manifest `normalisation.masked_channel_names` (names) | `gripper_width` | `data/manifest.json` | read when the report is built |
| deviation note: train `act.dim_model` | 128 | `results/train/*.json` | read when the report is built |
| deviation note: train `act.n_heads` | 4 | `results/train/*.json` | read when the report is built |
| deviation note: train `act.dim_feedforward` | 512 | `results/train/*.json` | read when the report is built |
| deviation note: train `diffusion.down_dims` | [32, 64, 128] | `results/train/*.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.descent_mm_per_step` (min_g) | 0.25 | `sim/acceptance_results.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.descent_mm_per_step` (max_g) | 2 | `sim/acceptance_results.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.peak_wrist_force_n` (min_n) | 44 N | `sim/acceptance_results.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.peak_wrist_force_n` (max_n) | 74 N | `sim/acceptance_results.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.final_force_n` (min_n) | 25 N | `sim/acceptance_results.json` | read when the report is built |
| deviation note: acceptance `contact_speed.*.final_force_n` (max_n) | 38 N | `sim/acceptance_results.json` | read when the report is built |
| deviation note: raw `expert_params.contact_fz_n` (n) | 3 N (raw: `3.0`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.search_force_target_n` (n) | 4 N (raw: `4.0`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.ft_lever_m` (mm) | 152.9 mm (raw: `0.1529`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.search_force_free_n` (n) | 0.8 N (raw: `0.8`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.insert_force_soft_n` (n) | 10 N (raw: `10.0`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.insert_force_hard_n` (n) | 20 N (raw: `20.0`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `expert_params.peg_lost_pad_drop_n` (n) | 30 N (raw: `30.0`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `n` | 240 (raw: `240`) | `data/raw/summary.json` | read when the report is built |
| deviation note: raw `action_noise_mm` | 0.3 (raw: `0.3`) | `data/raw/summary.json` | read when the report is built |
| training runs on a Colab GPU | 12 (raw: `12`) | `results/train/*.json` | count of runs with device = cuda |
| training runs | 12 (raw: `12`) | `results/train/*.json` | number of files |
| training steps: act_notouch_s0 | 100,000 (raw: `100000`) | `results/train/act_notouch_s0.json` | steps |
| resumes: act_notouch_s0 | 0 (raw: `0`) | `results/train/act_notouch_s0.json` | n_resumes |
| training steps per second: act_notouch_s0 | 22.39 (raw: `22.39254970045082`) | `results/train/act_notouch_s0.json` | steps_per_s |
| training wall time: act_notouch_s0 | 4470 s (raw: `4470.414748752`) | `results/train/act_notouch_s0.json` | train_wall_s_all_sessions |
| training steps: act_notouch_s1 | 100,000 (raw: `100000`) | `results/train/act_notouch_s1.json` | steps |
| resumes: act_notouch_s1 | 0 (raw: `0`) | `results/train/act_notouch_s1.json` | n_resumes |
| training steps per second: act_notouch_s1 | 22.39 (raw: `22.39234033569805`) | `results/train/act_notouch_s1.json` | steps_per_s |
| training wall time: act_notouch_s1 | 4470 s (raw: `4470.412708384`) | `results/train/act_notouch_s1.json` | train_wall_s_all_sessions |
| training steps: act_notouch_s2 | 100,000 (raw: `100000`) | `results/train/act_notouch_s2.json` | steps |
| resumes: act_notouch_s2 | 0 (raw: `0`) | `results/train/act_notouch_s2.json` | n_resumes |
| training steps per second: act_notouch_s2 | 19.77 (raw: `19.76972457942763`) | `results/train/act_notouch_s2.json` | steps_per_s |
| training wall time: act_notouch_s2 | 5063 s (raw: `5063.247403838999`) | `results/train/act_notouch_s2.json` | train_wall_s_all_sessions |
| training steps: act_touch_s0 | 100,000 (raw: `100000`) | `results/train/act_touch_s0.json` | steps |
| resumes: act_touch_s0 | 0 (raw: `0`) | `results/train/act_touch_s0.json` | n_resumes |
| training steps per second: act_touch_s0 | 22.42 (raw: `22.417044977213266`) | `results/train/act_touch_s0.json` | steps_per_s |
| training wall time: act_touch_s0 | 4465 s (raw: `4465.247535434`) | `results/train/act_touch_s0.json` | train_wall_s_all_sessions |
| training steps: act_touch_s1 | 100,000 (raw: `100000`) | `results/train/act_touch_s1.json` | steps |
| resumes: act_touch_s1 | 0 (raw: `0`) | `results/train/act_touch_s1.json` | n_resumes |
| training steps per second: act_touch_s1 | 22.26 (raw: `22.262183201044017`) | `results/train/act_touch_s1.json` | steps_per_s |
| training wall time: act_touch_s1 | 4496 s (raw: `4496.393286438`) | `results/train/act_touch_s1.json` | train_wall_s_all_sessions |
| training steps: act_touch_s2 | 100,000 (raw: `100000`) | `results/train/act_touch_s2.json` | steps |
| resumes: act_touch_s2 | 0 (raw: `0`) | `results/train/act_touch_s2.json` | n_resumes |
| training steps per second: act_touch_s2 | 19.76 (raw: `19.762874963651203`) | `results/train/act_touch_s2.json` | steps_per_s |
| training wall time: act_touch_s2 | 5065 s (raw: `5064.742852408`) | `results/train/act_touch_s2.json` | train_wall_s_all_sessions |
| training steps: diffusion_notouch_s0 | 100,000 (raw: `100000`) | `results/train/diffusion_notouch_s0.json` | steps |
| resumes: diffusion_notouch_s0 | 0 (raw: `0`) | `results/train/diffusion_notouch_s0.json` | n_resumes |
| training steps per second: diffusion_notouch_s0 | 16.95 (raw: `16.946740357329716`) | `results/train/diffusion_notouch_s0.json` | steps_per_s |
| training wall time: diffusion_notouch_s0 | 5906 s (raw: `5905.977730482001`) | `results/train/diffusion_notouch_s0.json` | train_wall_s_all_sessions |
| training steps: diffusion_notouch_s1 | 100,000 (raw: `100000`) | `results/train/diffusion_notouch_s1.json` | steps |
| resumes: diffusion_notouch_s1 | 0 (raw: `0`) | `results/train/diffusion_notouch_s1.json` | n_resumes |
| training steps per second: diffusion_notouch_s1 | 17.64 (raw: `17.63763708665018`) | `results/train/diffusion_notouch_s1.json` | steps_per_s |
| training wall time: diffusion_notouch_s1 | 5675 s (raw: `5675.259413161999`) | `results/train/diffusion_notouch_s1.json` | train_wall_s_all_sessions |
| training steps: diffusion_notouch_s2 | 100,000 (raw: `100000`) | `results/train/diffusion_notouch_s2.json` | steps |
| resumes: diffusion_notouch_s2 | 0 (raw: `0`) | `results/train/diffusion_notouch_s2.json` | n_resumes |
| training steps per second: diffusion_notouch_s2 | 18.86 (raw: `18.863748814846286`) | `results/train/diffusion_notouch_s2.json` | steps_per_s |
| training wall time: diffusion_notouch_s2 | 5307 s (raw: `5306.59891334`) | `results/train/diffusion_notouch_s2.json` | train_wall_s_all_sessions |
| training steps: diffusion_touch_s0 | 100,000 (raw: `100000`) | `results/train/diffusion_touch_s0.json` | steps |
| resumes: diffusion_touch_s0 | 0 (raw: `0`) | `results/train/diffusion_touch_s0.json` | n_resumes |
| training steps per second: diffusion_touch_s0 | 17.31 (raw: `17.305795520826102`) | `results/train/diffusion_touch_s0.json` | steps_per_s |
| training wall time: diffusion_touch_s0 | 5783 s (raw: `5783.357038149001`) | `results/train/diffusion_touch_s0.json` | train_wall_s_all_sessions |
| training steps: diffusion_touch_s1 | 100,000 (raw: `100000`) | `results/train/diffusion_touch_s1.json` | steps |
| resumes: diffusion_touch_s1 | 0 (raw: `0`) | `results/train/diffusion_touch_s1.json` | n_resumes |
| training steps per second: diffusion_touch_s1 | 17.34 (raw: `17.342745903008513`) | `results/train/diffusion_touch_s1.json` | steps_per_s |
| training wall time: diffusion_touch_s1 | 5772 s (raw: `5771.583191263`) | `results/train/diffusion_touch_s1.json` | train_wall_s_all_sessions |
| training steps: diffusion_touch_s2 | 100,000 (raw: `100000`) | `results/train/diffusion_touch_s2.json` | steps |
| resumes: diffusion_touch_s2 | 0 (raw: `0`) | `results/train/diffusion_touch_s2.json` | n_resumes |
| training steps per second: diffusion_touch_s2 | 18.80 (raw: `18.796826806271724`) | `results/train/diffusion_touch_s2.json` | steps_per_s |
| training wall time: diffusion_touch_s2 | 5326 s (raw: `5325.619286194`) | `results/train/diffusion_touch_s2.json` | train_wall_s_all_sessions |
| resumes per run (all runs) | 0 (raw: `0`) | `results/train/*.json` | n_resumes |
| training runs imported from Colab | 12 (raw: `12`) | `results/train/colab_import.json` | length of runs |
| rim-press protocol episodes | 50 (raw: `50`) | `results/sim/gripper_decision.json` | protocol.seeds |
| rim-press jitter | 2 mm (raw: `2`) | `results/sim/gripper_decision.json` | protocol.description |
| spike episodes before the grasp fix attempt | 42 (raw: `42`) | `results/sim/gripper_decision.json` | spike_rates_before.n_spike_episodes |
| spike episodes with the best rejected candidate | 23 (raw: `23`) | `results/sim/gripper_decision.json` | spike_rates_after_best_candidate.n_spike_episodes |
| training runs using the fast data path | 12 (raw: `12`) | `results/train/*.json` | count of fast_data_path = used |
| evaluation noise level σ (2 mm) | 2 mm (raw: `2.0`) | `results/summary.json` | distinct sigma_mm values in conditions |
| evaluation noise level σ (4 mm) | 4 mm (raw: `4.0`) | `results/summary.json` | distinct sigma_mm values in conditions |
| demonstration noise level σ | 2 mm (raw: `2.0`) | `data/raw/summary.json` | sigma_mm |
| episodes per condition | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| policy evaluation episodes in total | 1,200 (raw: `1200`) | `results/summary.json` | sum of n_episodes over conditions |
| number of touch-vs-no-touch comparisons | 4 (raw: `4`) | `results/summary.json` | length of comparisons |
| training seeds per arm | 3 (raw: `3`) | `results/summary.json` | length of per_seed_success |
| evaluation seeds per noise level | 50 (raw: `50`) | `results/summary.json` | length of eval_seeds_by_sigma at every σ |
| median distance between the hole estimate and the true hole, σ = 2 mm | 3.17 mm (raw: `3.173894766253581`) | `results/eval/*_sigma2.jsonl` | estimate_error_mm, median over the evaluation seeds (one value per seed, the same in every file) |
| median distance between the hole estimate and the true hole, σ = 4 mm | 6.35 mm (raw: `6.347808834708006`) | `results/eval/*_sigma4.jsonl` | estimate_error_mm, median over the evaluation seeds (one value per seed, the same in every file) |
| demo episode time: diffusion_touch_s0 | 3.20 s (raw: `3.2`) | `results/eval/diffusion_touch_s0_sigma2.jsonl` | steps / 20 of this eval seed |
| success rate: Diffusion Policy, touch, σ = 2 mm | 78.0% (raw: `0.78`) | `results/summary.json` | success_rate |
| success rate: Diffusion Policy, no touch, σ = 2 mm | 44.0% (raw: `0.44`) | `results/summary.json` | success_rate |
| touch minus no touch, success: Diffusion Policy, σ = 2 mm | +34.0 pp (raw: `0.34`) | `results/summary.json` | touch_minus_notouch |
| paired bootstrap 95% CI: Diffusion Policy, σ = 2 mm | [+21.3, +46.7] pp (raw: `[0.21333333333333335, 0.4666666666666666]`) | `results/summary.json` | paired_bootstrap_ci95 |
| success rate: Diffusion Policy, touch, σ = 4 mm | 60.0% (raw: `0.6`) | `results/summary.json` | success_rate |
| success rate: Diffusion Policy, no touch, σ = 4 mm | 14.7% (raw: `0.14666666666666667`) | `results/summary.json` | success_rate |
| touch minus no touch, success: Diffusion Policy, σ = 4 mm | +45.3 pp (raw: `0.45333333333333337`) | `results/summary.json` | touch_minus_notouch |
| paired bootstrap 95% CI: Diffusion Policy, σ = 4 mm | [+34.0, +56.7] pp (raw: `[0.34, 0.5666666666666667]`) | `results/summary.json` | paired_bootstrap_ci95 |
| success rate: ACT, touch, σ = 2 mm | 63.3% (raw: `0.6333333333333333`) | `results/summary.json` | success_rate |
| success rate: ACT, no touch, σ = 2 mm | 0.0% (raw: `0.0`) | `results/summary.json` | success_rate |
| touch minus no touch, success: ACT, σ = 2 mm | +63.3 pp (raw: `0.6333333333333333`) | `results/summary.json` | touch_minus_notouch |
| paired bootstrap 95% CI: ACT, σ = 2 mm | [+55.3, +71.3] pp (raw: `[0.5533333333333333, 0.7133333333333333]`) | `results/summary.json` | paired_bootstrap_ci95 |
| success rate: ACT, touch, σ = 4 mm | 46.0% (raw: `0.46`) | `results/summary.json` | success_rate |
| success rate: ACT, no touch, σ = 4 mm | 1.3% (raw: `0.013333333333333334`) | `results/summary.json` | success_rate |
| touch minus no touch, success: ACT, σ = 4 mm | +44.7 pp (raw: `0.44666666666666666`) | `results/summary.json` | touch_minus_notouch |
| paired bootstrap 95% CI: ACT, σ = 4 mm | [+34.0, +55.3] pp (raw: `[0.34, 0.5533333333333333]`) | `results/summary.json` | paired_bootstrap_ci95 |
| expert success rate, σ = 2 mm | 98.0% (raw: `0.98`) | `results/summary.json` | expert.success_rate |
| expert success rate, σ = 4 mm | 72.0% (raw: `0.72`) | `results/summary.json` | expert.success_rate |
| failures labelled stuck on surface: Diffusion Policy, no touch, σ = 2 mm | 82 (raw: `82`) | `results/summary.json` | failure_modes.stuck_on_surface |
| episodes: Diffusion Policy, no touch, σ = 2 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| failures labelled stuck on surface: Diffusion Policy, touch, σ = 2 mm | 26 (raw: `26`) | `results/summary.json` | failure_modes.stuck_on_surface |
| validation loss: ACT, no touch (lowest run) | 0.327 (raw: `0.32719316913021934`) | `results/diagnostics/offline_diagnostics.json` | val_loss, minimum over runs |
| validation loss: ACT, no touch (highest run) | 0.330 (raw: `0.3298645291536573`) | `results/diagnostics/offline_diagnostics.json` | val_loss, maximum over runs |
| validation loss: ACT, touch (lowest run) | 0.324 (raw: `0.3240959433809159`) | `results/diagnostics/offline_diagnostics.json` | val_loss, minimum over runs |
| validation loss: ACT, touch (highest run) | 0.330 (raw: `0.32964166289284114`) | `results/diagnostics/offline_diagnostics.json` | val_loss, maximum over runs |
| observation.state size | 4 (raw: `4`) | `data/manifest.json` | feature_shapes.touch and .notouch: observation.state |
| observation.environment_state size with touch | 26 (raw: `26`) | `data/manifest.json` | feature_shapes.touch: observation.environment_state |
| observation.environment_state size without touch | 2 (raw: `2`) | `data/manifest.json` | feature_shapes.notouch: observation.environment_state |
| action size | 3 (raw: `3`) | `data/manifest.json` | feature_shapes.touch and .notouch: action |
| demonstration episodes generated | 240 (raw: `240`) | `data/manifest.json` | manifest count |
| demonstration episodes that succeeded | 239 (raw: `239`) | `data/manifest.json` | manifest count |
| demonstration episodes used for training data | 239 (raw: `239`) | `data/manifest.json` | manifest count |
| first demonstration seed | 0 (raw: `0`) | `data/manifest.json` | episodes[*].seed, minimum |
| last demonstration seed | 239 (raw: `239`) | `data/manifest.json` | episodes[*].seed, maximum |
| training frames | 17,014 (raw: `17014`) | `data/manifest.json` | split.train_frames |
| held-out frames | 2,016 (raw: `2016`) | `data/manifest.json` | split.val_frames |
| training episodes | 215 (raw: `215`) | `results/train/*.json` | n_train_episodes |
| held-out episodes | 24 (raw: `24`) | `results/train/*.json` | n_held_out_episodes |
| ACT training steps per run | 100,000 (raw: `100000`) | `results/train/*.json` | steps |
| ACT batch size | 64 (raw: `64`) | `results/train/*.json` | batch_size, the same in every run of the policy |
| ACT mean training wall time | 4672 s (raw: `4671.743089209166`) | `results/train/*.json` | mean of train_wall_s_all_sessions (all sessions of a resumed run) |
| ACT training runs | 6 (raw: `6`) | `results/train/*.json` | number of files |
| ACT training seeds | 0, 1, 2 (raw: `[0, 1, 2]`) | `results/train/*.json` | seed |
| Diffusion Policy training steps per run | 100,000 (raw: `100000`) | `results/train/*.json` | steps |
| Diffusion Policy batch size | 64 (raw: `64`) | `results/train/*.json` | batch_size, the same in every run of the policy |
| Diffusion Policy mean training wall time | 5628 s (raw: `5628.0659287650005`) | `results/train/*.json` | mean of train_wall_s_all_sessions (all sessions of a resumed run) |
| Diffusion Policy training runs | 6 (raw: `6`) | `results/train/*.json` | number of files |
| Diffusion Policy training seeds | 0, 1, 2 (raw: `[0, 1, 2]`) | `results/train/*.json` | seed |
| first evaluation seed | 10000 (raw: `10000`) | `results/summary.json` | eval_seeds_by_sigma, minimum (the same list at every σ) |
| last evaluation seed | 10049 (raw: `10049`) | `results/summary.json` | eval_seeds_by_sigma, maximum (the same list at every σ) |
| paired bootstrap resamples | 10,000 (raw: `10000`) | `results/summary.json` | bootstrap.n_resamples |
| episodes: Diffusion Policy, touch, σ = 2 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: Diffusion Policy, touch, σ = 2 mm | 117 (raw: `117`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: Diffusion Policy, touch, σ = 2 mm | [68.8%, 85.1%] (raw: `[0.6875095970527567, 0.8510462621897661]`) | `results/summary.json` | success_ci95_clustered |
| design effect: Diffusion Policy, touch, σ = 2 mm | 1.55 (raw: `1.5547944119372692`) | `results/summary.json` | design_effect |
| effective sample size: Diffusion Policy, touch, σ = 2 mm | 96 (raw: `96.4757776644569`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: Diffusion Policy, touch, σ = 2 mm | [70.7%, 83.9%] (raw: `[0.7071769001714163, 0.8388397629824609]`) | `results/summary.json` | success_ci95 |
| per-seed success: Diffusion Policy, touch, σ = 2 mm | 80.0% / 78.0% / 76.0% (raw: `[0.8, 0.78, 0.76]`) | `results/summary.json` | per_seed_success |
| successful episodes: Diffusion Policy, no touch, σ = 2 mm | 66 (raw: `66`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: Diffusion Policy, no touch, σ = 2 mm | [33.0%, 55.6%] (raw: `[0.3303424107087295, 0.5558442111730492]`) | `results/summary.json` | success_ci95_clustered |
| design effect: Diffusion Policy, no touch, σ = 2 mm | 2.12 (raw: `2.122537326618959`) | `results/summary.json` | design_effect |
| effective sample size: Diffusion Policy, no touch, σ = 2 mm | 71 (raw: `70.67013527575443`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: Diffusion Policy, no touch, σ = 2 mm | [36.3%, 52.0%] (raw: `[0.3630449619604422, 0.519951467363727]`) | `results/summary.json` | success_ci95 |
| per-seed success: Diffusion Policy, no touch, σ = 2 mm | 48.0% / 44.0% / 40.0% (raw: `[0.48, 0.44, 0.4]`) | `results/summary.json` | per_seed_success |
| episodes: ACT, touch, σ = 2 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: ACT, touch, σ = 2 mm | 95 (raw: `95`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: ACT, touch, σ = 2 mm | [55.1%, 70.9%] (raw: `[0.5510266847263684, 0.7085325428093535]`) | `results/summary.json` | success_ci95_clustered |
| design effect: ACT, touch, σ = 2 mm | 1.07 (raw: `1.06923152035934`) | `results/summary.json` | design_effect |
| effective sample size: ACT, touch, σ = 2 mm | 140 (raw: `140.28767123287668`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: ACT, touch, σ = 2 mm | [55.4%, 70.6%] (raw: `[0.5537823804885079, 0.7062255543466717]`) | `results/summary.json` | success_ci95 |
| per-seed success: ACT, touch, σ = 2 mm | 58.0% / 50.0% / 82.0% (raw: `[0.58, 0.5, 0.82]`) | `results/summary.json` | per_seed_success |
| episodes: ACT, no touch, σ = 2 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: ACT, no touch, σ = 2 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: ACT, no touch, σ = 2 mm | [0.0%, 7.1%] (raw: `[0.0, 0.07134759913335872]`) | `results/summary.json` | success_ci95_clustered |
| effective sample size: ACT, no touch, σ = 2 mm | 50 (raw: `50.0`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: ACT, no touch, σ = 2 mm | [0.0%, 2.5%] (raw: `[0.0, 0.0249702443680766]`) | `results/summary.json` | success_ci95 |
| per-seed success: ACT, no touch, σ = 2 mm | 0.0% / 0.0% / 0.0% (raw: `[0.0, 0.0, 0.0]`) | `results/summary.json` | per_seed_success |
| episodes: Diffusion Policy, touch, σ = 4 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: Diffusion Policy, touch, σ = 4 mm | 90 (raw: `90`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: Diffusion Policy, touch, σ = 4 mm | [50.3%, 69.0%] (raw: `[0.5028589597758328, 0.6898662864362501]`) | `results/summary.json` | success_ci95_clustered |
| design effect: Diffusion Policy, touch, σ = 4 mm | 1.47 (raw: `1.4739229024943312`) | `results/summary.json` | design_effect |
| effective sample size: Diffusion Policy, touch, σ = 4 mm | 102 (raw: `101.76923076923076`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: Diffusion Policy, touch, σ = 4 mm | [52.0%, 67.5%] (raw: `[0.52004915848891, 0.6749567926374747]`) | `results/summary.json` | success_ci95 |
| per-seed success: Diffusion Policy, touch, σ = 4 mm | 56.0% / 58.0% / 66.0% (raw: `[0.56, 0.58, 0.66]`) | `results/summary.json` | per_seed_success |
| episodes: Diffusion Policy, no touch, σ = 4 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: Diffusion Policy, no touch, σ = 4 mm | 22 (raw: `22`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: Diffusion Policy, no touch, σ = 4 mm | [8.4%, 24.3%] (raw: `[0.08422155094479399, 0.2431195547409391]`) | `results/summary.json` | success_ci95_clustered |
| design effect: Diffusion Policy, no touch, σ = 4 mm | 1.97 (raw: `1.9741419294990727`) | `results/summary.json` | design_effect |
| effective sample size: Diffusion Policy, no touch, σ = 4 mm | 76 (raw: `75.98237885462554`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: Diffusion Policy, no touch, σ = 4 mm | [9.9%, 21.2%] (raw: `[0.0988943721258812, 0.2120846005608929]`) | `results/summary.json` | success_ci95 |
| per-seed success: Diffusion Policy, no touch, σ = 4 mm | 18.0% / 14.0% / 12.0% (raw: `[0.18, 0.14, 0.12]`) | `results/summary.json` | per_seed_success |
| episodes: ACT, touch, σ = 4 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: ACT, touch, σ = 4 mm | 69 (raw: `69`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: ACT, touch, σ = 4 mm | [36.2%, 56.2%] (raw: `[0.36161893200536577, 0.5616002436729133]`) | `results/summary.json` | success_ci95_clustered |
| design effect: ACT, touch, σ = 4 mm | 1.64 (raw: `1.637144390767579`) | `results/summary.json` | design_effect |
| effective sample size: ACT, touch, σ = 4 mm | 92 (raw: `91.62295081967214`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: ACT, touch, σ = 4 mm | [38.2%, 54.0%] (raw: `[0.3822358341961156, 0.5397617853533305]`) | `results/summary.json` | success_ci95 |
| per-seed success: ACT, touch, σ = 4 mm | 58.0% / 32.0% / 48.0% (raw: `[0.58, 0.32, 0.48]`) | `results/summary.json` | per_seed_success |
| episodes: ACT, no touch, σ = 4 mm | 150 (raw: `150`) | `results/summary.json` | n_episodes |
| successful episodes: ACT, no touch, σ = 4 mm | 2 (raw: `2`) | `results/eval/*.jsonl` | count of success = true |
| success Wilson 95% CI, clustered: ACT, no touch, σ = 4 mm | [0.2%, 7.2%] (raw: `[0.0023354448574358297, 0.07236500708837992]`) | `results/summary.json` | success_ci95_clustered |
| design effect: ACT, no touch, σ = 4 mm | 2.03 (raw: `2.0270270270270263`) | `results/summary.json` | design_effect |
| effective sample size: ACT, no touch, σ = 4 mm | 74 (raw: `74.00000000000003`) | `results/summary.json` | n_effective |
| success Wilson 95% CI: ACT, no touch, σ = 4 mm | [0.4%, 4.7%] (raw: `[0.0036641291512270503, 0.04730690870036751]`) | `results/summary.json` | success_ci95 |
| per-seed success: ACT, no touch, σ = 4 mm | 2.0% / 0.0% / 2.0% (raw: `[0.02, 0.0, 0.02]`) | `results/summary.json` | per_seed_success |
| training seeds, in the order of the per-seed success values | 0, 1 and 2 (raw: `[0, 1, 2]`) | `results/summary.json` | seeds |
| expert successful episodes, σ = 2 mm | 49 (raw: `49`) | `results/summary.json` | expert.n_success |
| expert episodes, σ = 2 mm | 50 (raw: `50`) | `results/summary.json` | expert.n_episodes |
| expert successful episodes, σ = 4 mm | 36 (raw: `36`) | `results/summary.json` | expert.n_success |
| expert episodes, σ = 4 mm | 50 (raw: `50`) | `results/summary.json` | expert.n_episodes |
| McNemar p: Diffusion Policy, σ = 2 mm | < 0.001 (raw: `4.6446053760977124e-10`) | `results/summary.json` | mcnemar_p |
| sign-flip p: Diffusion Policy, σ = 2 mm | < 0.001 (raw: `5.66045127925463e-06`) | `results/summary.json` | signflip_p |
| sign-flip p, Holm-adjusted: Diffusion Policy, σ = 2 mm | < 0.001 (raw: `5.66045127925463e-06`) | `results/summary.json` | signflip_p_holm |
| McNemar p: Diffusion Policy, σ = 4 mm | < 0.001 (raw: `1.341059362753585e-14`) | `results/summary.json` | mcnemar_p |
| sign-flip p: Diffusion Policy, σ = 4 mm | < 0.001 (raw: `4.016328603029251e-09`) | `results/summary.json` | signflip_p |
| sign-flip p, Holm-adjusted: Diffusion Policy, σ = 4 mm | < 0.001 (raw: `8.032657206058502e-09`) | `results/summary.json` | signflip_p_holm |
| McNemar p: ACT, σ = 2 mm | < 0.001 (raw: `5.048709793414476e-29`) | `results/summary.json` | mcnemar_p |
| sign-flip p: ACT, σ = 2 mm | < 0.001 (raw: `1.4210854715202004e-14`) | `results/summary.json` | signflip_p |
| sign-flip p, Holm-adjusted: ACT, σ = 2 mm | < 0.001 (raw: `5.684341886080802e-14`) | `results/summary.json` | signflip_p_holm |
| McNemar p: ACT, σ = 4 mm | < 0.001 (raw: `2.371692252312041e-19`) | `results/summary.json` | mcnemar_p |
| sign-flip p: ACT, σ = 4 mm | < 0.001 (raw: `4.0745362639427185e-10`) | `results/summary.json` | signflip_p |
| sign-flip p, Holm-adjusted: ACT, σ = 4 mm | < 0.001 (raw: `1.2223608791828156e-09`) | `results/summary.json` | signflip_p_holm |
| pairs where only the touch policy succeeded: Diffusion Policy, σ = 2 mm | 61 (raw: `61`) | `results/summary.json` | touch_only_success |
| pairs where only the no-touch policy succeeded: Diffusion Policy, σ = 2 mm | 10 (raw: `10`) | `results/summary.json` | notouch_only_success |
| pairs where only the touch policy succeeded: Diffusion Policy, σ = 4 mm | 77 (raw: `77`) | `results/summary.json` | touch_only_success |
| pairs where only the no-touch policy succeeded: Diffusion Policy, σ = 4 mm | 9 (raw: `9`) | `results/summary.json` | notouch_only_success |
| pairs where only the touch policy succeeded: ACT, σ = 2 mm | 95 (raw: `95`) | `results/summary.json` | touch_only_success |
| pairs where only the no-touch policy succeeded: ACT, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | notouch_only_success |
| pairs where only the touch policy succeeded: ACT, σ = 4 mm | 68 (raw: `68`) | `results/summary.json` | touch_only_success |
| pairs where only the no-touch policy succeeded: ACT, σ = 4 mm | 1 (raw: `1`) | `results/summary.json` | notouch_only_success |
| episode pairs per comparison | 150 (raw: `150`) | `results/summary.json` | n_pairs |
| slowest descent in the simulator contact-speed test | 0.25 (raw: `0.25`) | `sim/acceptance_results.json` | contact_speed[*].descent_mm_per_step, minimum |
| fastest descent in the simulator contact-speed test | 2 mm (raw: `2.0`) | `sim/acceptance_results.json` | contact_speed[*].descent_mm_per_step, maximum |
| lowest peak wrist force in the simulator contact-speed test | 44 N (raw: `43.82921389094541`) | `sim/acceptance_results.json` | contact_speed[*].peak_wrist_force_n, minimum |
| highest peak wrist force in the simulator contact-speed test | 74 N (raw: `73.88042935131435`) | `sim/acceptance_results.json` | contact_speed[*].peak_wrist_force_n, maximum |
| median time of successful episodes: Diffusion Policy, touch, σ = 2 mm | 5.90 s (raw: `5.9`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: Diffusion Policy, touch, σ = 2 mm | 7.75 s (raw: `7.75`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: Diffusion Policy, no touch, σ = 2 mm | 7.18 s (raw: `7.175000000000001`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: Diffusion Policy, no touch, σ = 2 mm | 15.00 s (raw: `15.0`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: ACT, touch, σ = 2 mm | 5.65 s (raw: `5.65`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: ACT, touch, σ = 2 mm | 8.88 s (raw: `8.875`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: ACT, no touch, σ = 2 mm | n/a | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: ACT, no touch, σ = 2 mm | 15.00 s (raw: `15.0`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: Diffusion Policy, touch, σ = 4 mm | 7.72 s (raw: `7.725`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: Diffusion Policy, touch, σ = 4 mm | 12.97 s (raw: `12.975`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: Diffusion Policy, no touch, σ = 4 mm | 7.62 s (raw: `7.625`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: Diffusion Policy, no touch, σ = 4 mm | 15.00 s (raw: `15.0`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: ACT, touch, σ = 4 mm | 8.20 s (raw: `8.2`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: ACT, touch, σ = 4 mm | 15.00 s (raw: `15.0`) | `results/summary.json` | median_time_s_capped |
| median time of successful episodes: ACT, no touch, σ = 4 mm | 6.68 s (raw: `6.675000000000001`) | `results/summary.json` | median_time_s_success |
| median time, failures counted at the limit: ACT, no touch, σ = 4 mm | 15.00 s (raw: `15.0`) | `results/summary.json` | median_time_s_capped |
| mean peak wrist force: Diffusion Policy, touch, σ = 2 mm | 38.2 N (raw: `38.20420004803834`) | `results/summary.json` | mean_peak_force_n |
| force violations: Diffusion Policy, touch, σ = 2 mm | 2 (raw: `2`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: Diffusion Policy, touch, σ = 2 mm | 27.1 N (raw: `27.06582338724991`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: Diffusion Policy, touch, σ = 2 mm | 2 (raw: `2`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: Diffusion Policy, no touch, σ = 2 mm | 47.1 N (raw: `47.1227892048494`) | `results/summary.json` | mean_peak_force_n |
| force violations: Diffusion Policy, no touch, σ = 2 mm | 3 (raw: `3`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: Diffusion Policy, no touch, σ = 2 mm | 35.2 N (raw: `35.220463733185326`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: Diffusion Policy, no touch, σ = 2 mm | 2 (raw: `2`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: ACT, touch, σ = 2 mm | 33.2 N (raw: `33.19948674100207`) | `results/summary.json` | mean_peak_force_n |
| force violations: ACT, touch, σ = 2 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: ACT, touch, σ = 2 mm | 23.4 N (raw: `23.409991709000927`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: ACT, touch, σ = 2 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: ACT, no touch, σ = 2 mm | 36.3 N (raw: `36.28311760610556`) | `results/summary.json` | mean_peak_force_n |
| force violations: ACT, no touch, σ = 2 mm | 1 (raw: `1`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: ACT, no touch, σ = 2 mm | 28.1 N (raw: `28.080753679903435`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: ACT, no touch, σ = 2 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: Diffusion Policy, touch, σ = 4 mm | 40.4 N (raw: `40.380248962916156`) | `results/summary.json` | mean_peak_force_n |
| force violations: Diffusion Policy, touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: Diffusion Policy, touch, σ = 4 mm | 28.1 N (raw: `28.140186795177204`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: Diffusion Policy, touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: Diffusion Policy, no touch, σ = 4 mm | 50.8 N (raw: `50.750045645014424`) | `results/summary.json` | mean_peak_force_n |
| force violations: Diffusion Policy, no touch, σ = 4 mm | 2 (raw: `2`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: Diffusion Policy, no touch, σ = 4 mm | 37.6 N (raw: `37.59721069459519`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: Diffusion Policy, no touch, σ = 4 mm | 1 (raw: `1`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: ACT, touch, σ = 4 mm | 35.0 N (raw: `35.036747700558585`) | `results/summary.json` | mean_peak_force_n |
| force violations: ACT, touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: ACT, touch, σ = 4 mm | 24.9 N (raw: `24.941489068201378`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: ACT, touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak wrist force: ACT, no touch, σ = 4 mm | 36.4 N (raw: `36.43503508497117`) | `results/summary.json` | mean_peak_force_n |
| force violations: ACT, no touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation = true |
| mean sustained peak wrist force: ACT, no touch, σ = 4 mm | 28.4 N (raw: `28.363114477714273`) | `results/summary.json` | mean_sustained_peak_force_n |
| sustained force violations: ACT, no touch, σ = 4 mm | 0 (raw: `0`) | `results/eval/*.jsonl` | count of force_violation_sustained = true |
| mean peak force difference, touch minus no touch: Diffusion Policy, σ = 2 mm | -8.9 N (raw: `-8.91858915681106`) | `results/summary.json` | difference of two mean_peak_force_n values |
| mean peak force difference, touch minus no touch: Diffusion Policy, σ = 4 mm | -10.4 N (raw: `-10.369796682098269`) | `results/summary.json` | difference of two mean_peak_force_n values |
| mean peak force difference, touch minus no touch: ACT, σ = 2 mm | -3.1 N (raw: `-3.083630865103494`) | `results/summary.json` | difference of two mean_peak_force_n values |
| mean peak force difference, touch minus no touch: ACT, σ = 4 mm | -1.4 N (raw: `-1.3982873844125834`) | `results/summary.json` | difference of two mean_peak_force_n values |
| failures labelled no contact: Diffusion Policy, touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled jammed: Diffusion Policy, touch, σ = 2 mm | 2 (raw: `2`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: Diffusion Policy, touch, σ = 2 mm | 5 (raw: `5`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: Diffusion Policy, touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: Diffusion Policy, no touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled jammed: Diffusion Policy, no touch, σ = 2 mm | 1 (raw: `1`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: Diffusion Policy, no touch, σ = 2 mm | 1 (raw: `1`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: Diffusion Policy, no touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: ACT, touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: ACT, touch, σ = 2 mm | 11 (raw: `11`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: ACT, touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: ACT, touch, σ = 2 mm | 44 (raw: `44`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: ACT, touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: ACT, no touch, σ = 2 mm | 8 (raw: `8`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: ACT, no touch, σ = 2 mm | 97 (raw: `97`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: ACT, no touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: ACT, no touch, σ = 2 mm | 45 (raw: `45`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: ACT, no touch, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: Scripted expert, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact of the expert entry |
| failures labelled stuck on surface: Scripted expert, σ = 2 mm | 1 (raw: `1`) | `results/summary.json` | failure_modes.stuck_on_surface of the expert entry |
| failures labelled jammed: Scripted expert, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed of the expert entry |
| failures labelled timeout while searching: Scripted expert, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.timeout_searching of the expert entry |
| failures labelled diverged: Scripted expert, σ = 2 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged of the expert entry |
| failures labelled no contact: Diffusion Policy, touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: Diffusion Policy, touch, σ = 4 mm | 46 (raw: `46`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: Diffusion Policy, touch, σ = 4 mm | 3 (raw: `3`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: Diffusion Policy, touch, σ = 4 mm | 11 (raw: `11`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: Diffusion Policy, touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: Diffusion Policy, no touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: Diffusion Policy, no touch, σ = 4 mm | 124 (raw: `124`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: Diffusion Policy, no touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: Diffusion Policy, no touch, σ = 4 mm | 4 (raw: `4`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: Diffusion Policy, no touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: ACT, touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: ACT, touch, σ = 4 mm | 24 (raw: `24`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: ACT, touch, σ = 4 mm | 3 (raw: `3`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: ACT, touch, σ = 4 mm | 54 (raw: `54`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: ACT, touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: ACT, no touch, σ = 4 mm | 9 (raw: `9`) | `results/summary.json` | failure_modes.no_contact |
| failures labelled stuck on surface: ACT, no touch, σ = 4 mm | 101 (raw: `101`) | `results/summary.json` | failure_modes.stuck_on_surface |
| failures labelled jammed: ACT, no touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed |
| failures labelled timeout while searching: ACT, no touch, σ = 4 mm | 38 (raw: `38`) | `results/summary.json` | failure_modes.timeout_searching |
| failures labelled diverged: ACT, no touch, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged |
| failures labelled no contact: Scripted expert, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact of the expert entry |
| failures labelled stuck on surface: Scripted expert, σ = 4 mm | 14 (raw: `14`) | `results/summary.json` | failure_modes.stuck_on_surface of the expert entry |
| failures labelled jammed: Scripted expert, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.jammed of the expert entry |
| failures labelled timeout while searching: Scripted expert, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.timeout_searching of the expert entry |
| failures labelled diverged: Scripted expert, σ = 4 mm | 0 (raw: `0`) | `results/summary.json` | failure_modes.diverged of the expert entry |
| expert episodes per noise level | 50 (raw: `50`) | `results/summary.json` | expert.n_episodes |
| demo video panels | 3 (raw: `3`) | `media/demo_meta.json` | number of panels |
| demo video evaluation seed | 10000 (raw: `10000`) | `media/demo_meta.json` | eval_seed |
| hole-estimate shift in the offline diagnostic | +5 mm (raw: `5.0`) | `results/diagnostics/offline_diagnostics.json` | hole_x_shift_mm |
| approach frames summed in the offline diagnostic | 40 (raw: `40`) | `results/diagnostics/offline_diagnostics.json` | sens_steps |
| held-out episodes used by the offline diagnostic | 24 (raw: `24`) | `results/diagnostics/offline_diagnostics.json` | held_out_episodes |
| training runs: ACT, no touch | 3 (raw: `3`) | `results/diagnostics/offline_diagnostics.json` | number of runs |
| offline R² of x actions: ACT, no touch (lowest run) | -0.002 (raw: `-0.0020805940495407516`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], minimum over runs |
| offline R² of x actions: ACT, no touch (highest run) | 0.007 (raw: `0.006619159638745042`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], maximum over runs |
| offline R² of y actions: ACT, no touch (lowest run) | 0.000 (raw: `0.0002127794319307652`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], minimum over runs |
| offline R² of y actions: ACT, no touch (highest run) | 0.008 (raw: `0.008054878675758381`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], maximum over runs |
| offline R² of z actions: ACT, no touch (lowest run) | 0.811 (raw: `0.8110509925102555`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2], minimum over runs |
| offline R² of z actions: ACT, no touch (highest run) | 0.834 (raw: `0.8341406581858238`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2], maximum over runs |
| dx response to the hole shift: ACT, no touch (lowest run) | -0.075 mm (raw: `-0.07537821524768636`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, minimum over runs |
| dx response to the hole shift: ACT, no touch (highest run) | -0.005 mm (raw: `-0.005280405218854867`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, maximum over runs |
| dx response to the hole shift: ACT, touch (lowest run) | +4.991 mm (raw: `4.991025927855238`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, minimum over runs |
| dx response to the hole shift: ACT, touch (highest run) | +5.556 mm (raw: `5.556222283833752`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, maximum over runs |
| dx response to the hole shift: Diffusion Policy, no touch (lowest run) | +6.502 mm (raw: `6.501528191923474`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, minimum over runs |
| dx response to the hole shift: Diffusion Policy, no touch (highest run) | +7.216 mm (raw: `7.215588683417688`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, maximum over runs |
| median final distance to the hole per run: ACT, no touch, σ = 2 mm (lowest run) | 7.86 mm (raw: `7.8630504046183765`) | `results/eval/act_notouch_s*_sigma2.jsonl` | final_xy_error_mm, median over the evaluation seeds of each run, minimum over runs |
| median final distance to the hole per run: ACT, no touch, σ = 2 mm (highest run) | 8.01 mm (raw: `8.00840916346727`) | `results/eval/act_notouch_s*_sigma2.jsonl` | final_xy_error_mm, median over the evaluation seeds of each run, maximum over runs |
| median final distance to the hole per run: ACT, touch, σ = 2 mm (lowest run) | 0.70 mm (raw: `0.6996825486828899`) | `results/eval/act_touch_s*_sigma2.jsonl` | final_xy_error_mm, median over the evaluation seeds of each run, minimum over runs |
| median final distance to the hole per run: ACT, touch, σ = 2 mm (highest run) | 0.83 mm (raw: `0.8294841297195404`) | `results/eval/act_touch_s*_sigma2.jsonl` | final_xy_error_mm, median over the evaluation seeds of each run, maximum over runs |
| final train L1: ACT, no touch (lowest run) | 0.302 (raw: `0.3018876212835312`) | `results/diagnostics/offline_diagnostics.json` | final_train_l1, minimum over runs |
| final train L1: ACT, no touch (highest run) | 0.307 (raw: `0.30653728902339933`) | `results/diagnostics/offline_diagnostics.json` | final_train_l1, maximum over runs |
| final train L1: ACT, touch (lowest run) | 0.270 (raw: `0.2699043071269989`) | `results/diagnostics/offline_diagnostics.json` | final_train_l1, minimum over runs |
| final train L1: ACT, touch (highest run) | 0.276 (raw: `0.27614999413490293`) | `results/diagnostics/offline_diagnostics.json` | final_train_l1, maximum over runs |
| runs in the offline diagnostics | 12 (raw: `12`) | `results/diagnostics/offline_diagnostics.json` | length of runs |
| success rate of diffusion_touch_s0, σ = 2 mm | 80.0% (raw: `0.8`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_touch_s0 | 0.547 (raw: `0.54712456410608`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_touch_s0 | 0.577 (raw: `0.5774616559055397`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_touch_s0 | 0.843 (raw: `0.8434368418078382`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_touch_s0 | +6.948 mm (raw: `6.948093447135761`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_touch_s0 | 0.0385 (raw: `0.038478288538753985`) | `results/train/diffusion_touch_s0.json` | final_train_loss |
| held-out validation loss: diffusion_touch_s0 | 0.0466 (raw: `0.04658971217287567`) | `results/train/diffusion_touch_s0.json` | val_loss |
| success rate of diffusion_touch_s1, σ = 2 mm | 78.0% (raw: `0.78`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_touch_s1 | 0.558 (raw: `0.5584293861327103`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_touch_s1 | 0.586 (raw: `0.5862787451794689`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_touch_s1 | 0.837 (raw: `0.8374795074559248`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_touch_s1 | +6.111 mm (raw: `6.110716514134158`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_touch_s1 | 0.0380 (raw: `0.038047437444329264`) | `results/train/diffusion_touch_s1.json` | final_train_loss |
| held-out validation loss: diffusion_touch_s1 | 0.0479 (raw: `0.047858822703748555`) | `results/train/diffusion_touch_s1.json` | val_loss |
| success rate of diffusion_touch_s2, σ = 2 mm | 76.0% (raw: `0.76`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_touch_s2 | 0.559 (raw: `0.55863945550179`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_touch_s2 | 0.592 (raw: `0.5921181479381288`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_touch_s2 | 0.843 (raw: `0.8430666848201667`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_touch_s2 | +7.170 mm (raw: `7.169940217863768`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_touch_s2 | 0.0398 (raw: `0.03982199978083372`) | `results/train/diffusion_touch_s2.json` | final_train_loss |
| held-out validation loss: diffusion_touch_s2 | 0.0465 (raw: `0.046483922798138164`) | `results/train/diffusion_touch_s2.json` | val_loss |
| success rate of diffusion_notouch_s0, σ = 2 mm | 48.0% (raw: `0.48`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_notouch_s0 | 0.480 (raw: `0.47967487732874126`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_notouch_s0 | 0.507 (raw: `0.5070890187457493`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_notouch_s0 | 0.826 (raw: `0.8257696307742245`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_notouch_s0 | +7.216 mm (raw: `7.215588683417688`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_notouch_s0 | 0.0435 (raw: `0.0435326224938035`) | `results/train/diffusion_notouch_s0.json` | final_train_loss |
| held-out validation loss: diffusion_notouch_s0 | 0.0473 (raw: `0.04732917962007192`) | `results/train/diffusion_notouch_s0.json` | val_loss |
| success rate of diffusion_notouch_s1, σ = 2 mm | 44.0% (raw: `0.44`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_notouch_s1 | 0.494 (raw: `0.4936348617429399`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_notouch_s1 | 0.509 (raw: `0.5090969480663796`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_notouch_s1 | 0.824 (raw: `0.824329201447317`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_notouch_s1 | +6.502 mm (raw: `6.501528191923474`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_notouch_s1 | 0.0432 (raw: `0.043173565194010735`) | `results/train/diffusion_notouch_s1.json` | final_train_loss |
| held-out validation loss: diffusion_notouch_s1 | 0.0484 (raw: `0.04841601135797831`) | `results/train/diffusion_notouch_s1.json` | val_loss |
| success rate of diffusion_notouch_s2, σ = 2 mm | 40.0% (raw: `0.4`) | `results/summary.json` | per_seed_success |
| offline R² x: diffusion_notouch_s2 | 0.494 (raw: `0.4941775263652568`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: diffusion_notouch_s2 | 0.502 (raw: `0.5018300126924293`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: diffusion_notouch_s2 | 0.826 (raw: `0.8263328177742344`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: diffusion_notouch_s2 | +6.610 mm (raw: `6.610032141907141`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: diffusion_notouch_s2 | 0.0450 (raw: `0.044999519884586336`) | `results/train/diffusion_notouch_s2.json` | final_train_loss |
| held-out validation loss: diffusion_notouch_s2 | 0.0478 (raw: `0.04782076204171429`) | `results/train/diffusion_notouch_s2.json` | val_loss |
| success rate of act_touch_s0, σ = 2 mm | 58.0% (raw: `0.58`) | `results/summary.json` | per_seed_success |
| offline R² x: act_touch_s0 | 0.718 (raw: `0.7181615883167076`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_touch_s0 | 0.733 (raw: `0.7332234551384917`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_touch_s0 | 0.836 (raw: `0.8362071872729078`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_touch_s0 | +5.108 mm (raw: `5.108308195891216`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_touch_s0 | 0.2699 (raw: `0.2699215319752693`) | `results/train/act_touch_s0.json` | final_train_loss |
| held-out validation loss: act_touch_s0 | 0.3241 (raw: `0.3240959433809159`) | `results/train/act_touch_s0.json` | val_loss |
| success rate of act_touch_s1, σ = 2 mm | 50.0% (raw: `0.5`) | `results/summary.json` | per_seed_success |
| offline R² x: act_touch_s1 | 0.720 (raw: `0.7202642351064834`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_touch_s1 | 0.720 (raw: `0.7198673777475072`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_touch_s1 | 0.835 (raw: `0.8354670149341074`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_touch_s1 | +5.556 mm (raw: `5.556222283833752`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_touch_s1 | 0.2745 (raw: `0.2744815105199814`) | `results/train/act_touch_s1.json` | final_train_loss |
| held-out validation loss: act_touch_s1 | 0.3296 (raw: `0.32964166289284114`) | `results/train/act_touch_s1.json` | val_loss |
| success rate of act_touch_s2, σ = 2 mm | 82.0% (raw: `0.82`) | `results/summary.json` | per_seed_success |
| offline R² x: act_touch_s2 | 0.716 (raw: `0.7163619599562605`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_touch_s2 | 0.732 (raw: `0.731734675135095`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_touch_s2 | 0.840 (raw: `0.8395122614131858`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_touch_s2 | +4.991 mm (raw: `4.991025927855238`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_touch_s2 | 0.2762 (raw: `0.2761699250340462`) | `results/train/act_touch_s2.json` | final_train_loss |
| held-out validation loss: act_touch_s2 | 0.3285 (raw: `0.32845706599099295`) | `results/train/act_touch_s2.json` | val_loss |
| success rate of act_notouch_s0, σ = 2 mm | 0.0% (raw: `0.0`) | `results/summary.json` | per_seed_success |
| offline R² x: act_notouch_s0 | -0.002 (raw: `-0.002009350145210753`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_notouch_s0 | 0.000 (raw: `0.0002127794319307652`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_notouch_s0 | 0.834 (raw: `0.8341406581858238`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_notouch_s0 | -0.005 mm (raw: `-0.005280405218854867`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_notouch_s0 | 0.3019 (raw: `0.3019073075056076`) | `results/train/act_notouch_s0.json` | final_train_loss |
| held-out validation loss: act_notouch_s0 | 0.3285 (raw: `0.3284608168261392`) | `results/train/act_notouch_s0.json` | val_loss |
| success rate of act_notouch_s1, σ = 2 mm | 0.0% (raw: `0.0`) | `results/summary.json` | per_seed_success |
| offline R² x: act_notouch_s1 | -0.002 (raw: `-0.0020805940495407516`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_notouch_s1 | 0.000 (raw: `0.00042894047026786897`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_notouch_s1 | 0.819 (raw: `0.8185858678841439`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_notouch_s1 | -0.007 mm (raw: `-0.007234119550503237`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_notouch_s1 | 0.3046 (raw: `0.3045611214637756`) | `results/train/act_notouch_s1.json` | final_train_loss |
| held-out validation loss: act_notouch_s1 | 0.3272 (raw: `0.32719316913021934`) | `results/train/act_notouch_s1.json` | val_loss |
| success rate of act_notouch_s2, σ = 2 mm | 0.0% (raw: `0.0`) | `results/summary.json` | per_seed_success |
| offline R² x: act_notouch_s2 | 0.007 (raw: `0.006619159638745042`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0] |
| offline R² y: act_notouch_s2 | 0.008 (raw: `0.008054878675758381`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1] |
| offline R² z: act_notouch_s2 | 0.811 (raw: `0.8110509925102555`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[2] |
| response to the hole shift: act_notouch_s2 | -0.075 mm (raw: `-0.07537821524768636`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm |
| final training loss: act_notouch_s2 | 0.3065 (raw: `0.3065461266040802`) | `results/train/act_notouch_s2.json` | final_train_loss |
| held-out validation loss: act_notouch_s2 | 0.3299 (raw: `0.3298645291536573`) | `results/train/act_notouch_s2.json` | val_loss |
| KL term of the final ACT training loss (lowest run) | 8.8 × 10⁻⁷ (raw: `8.837692439556122e-07`) | `results/train/*.json` | final_train_loss_terms.kld_loss, minimum over the ACT runs |
| KL term of the final ACT training loss (highest run) | 2.6 × 10⁻⁶ (raw: `2.5623757392168044e-06`) | `results/train/*.json` | final_train_loss_terms.kld_loss, maximum over the ACT runs |
| evaluation scenes with an estimate error above 0.71 mm, σ = 2 mm | 48 (raw: `48`) | `results/eval/*_sigma2.jsonl` | count of evaluation seeds with estimate_error_mm above 1000 × CLEARANCE_M × sqrt(2) |
| dx response to the hole shift: Diffusion Policy, touch (lowest run) | +6.111 mm (raw: `6.110716514134158`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, minimum over runs |
| dx response to the hole shift: Diffusion Policy, touch (highest run) | +7.170 mm (raw: `7.169940217863768`) | `results/diagnostics/offline_diagnostics.json` | dx_change_sum_mm, maximum over runs |
| episodes labelled no contact: Diffusion Policy, every condition | 0 (raw: `0`) | `results/summary.json` | failure_modes.no_contact summed over the touch and no-touch conditions at every σ |
| offline R² of x actions: Diffusion Policy, touch (lowest run) | 0.547 (raw: `0.54712456410608`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], minimum over runs |
| offline R² of x actions: Diffusion Policy, touch (highest run) | 0.559 (raw: `0.55863945550179`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], maximum over runs |
| offline R² of y actions: Diffusion Policy, touch (lowest run) | 0.577 (raw: `0.5774616559055397`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], minimum over runs |
| offline R² of y actions: Diffusion Policy, touch (highest run) | 0.592 (raw: `0.5921181479381288`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], maximum over runs |
| offline R² of x actions: Diffusion Policy, no touch (lowest run) | 0.480 (raw: `0.47967487732874126`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], minimum over runs |
| offline R² of x actions: Diffusion Policy, no touch (highest run) | 0.494 (raw: `0.4941775263652568`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[0], maximum over runs |
| offline R² of y actions: Diffusion Policy, no touch (lowest run) | 0.502 (raw: `0.5018300126924293`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], minimum over runs |
| offline R² of y actions: Diffusion Policy, no touch (highest run) | 0.509 (raw: `0.5090969480663796`) | `results/diagnostics/offline_diagnostics.json` | r2_per_axis[1], maximum over runs |
| episodes with a taxel at its clipping limit: Diffusion Policy, no touch, σ = 2 mm | 24.0% (raw: `0.24`) | `results/summary.json` | taxel_saturation_episode_rate |
| episodes with a taxel at its clipping limit: Diffusion Policy, touch, σ = 2 mm | 4.7% (raw: `0.04666666666666667`) | `results/summary.json` | taxel_saturation_episode_rate |
| expert search force target | 4 N (raw: `4.0`) | `data/raw/summary.json` | expert_params.search_force_target_n |
| training seed with a touch validation loss not lower than without touch: ACT | 1 (raw: `1`) | `results/train/*.json` | val_loss of the touch run against the no-touch run of the same seed |
| held-out validation loss: ACT, with touch (lowest run) | 0.3241 (raw: `0.3240959433809159`) | `results/train/*.json` | val_loss, minimum over runs |
| held-out validation loss: ACT, with touch (highest run) | 0.3296 (raw: `0.32964166289284114`) | `results/train/*.json` | val_loss, maximum over runs |
| held-out validation loss: ACT, without touch (lowest run) | 0.3272 (raw: `0.32719316913021934`) | `results/train/*.json` | val_loss, minimum over runs |
| held-out validation loss: ACT, without touch (highest run) | 0.3299 (raw: `0.3298645291536573`) | `results/train/*.json` | val_loss, maximum over runs |
| mean held-out validation loss over training seeds: ACT, with touch | 0.3274 (raw: `0.32739822408825`) | `results/train/*.json` | mean of val_loss |
| mean held-out validation loss over training seeds: ACT, without touch | 0.3285 (raw: `0.3285061717033386`) | `results/train/*.json` | mean of val_loss |
| held-out validation loss: Diffusion Policy, with touch (lowest run) | 0.0465 (raw: `0.046483922798138164`) | `results/train/*.json` | val_loss, minimum over runs |
| held-out validation loss: Diffusion Policy, with touch (highest run) | 0.0479 (raw: `0.047858822703748555`) | `results/train/*.json` | val_loss, maximum over runs |
| held-out validation loss: Diffusion Policy, without touch (lowest run) | 0.0473 (raw: `0.04732917962007192`) | `results/train/*.json` | val_loss, minimum over runs |
| held-out validation loss: Diffusion Policy, without touch (highest run) | 0.0484 (raw: `0.04841601135797831`) | `results/train/*.json` | val_loss, maximum over runs |
| mean held-out validation loss over training seeds: Diffusion Policy, with touch | 0.0470 (raw: `0.046977485891587456`) | `results/train/*.json` | mean of val_loss |
| mean held-out validation loss over training seeds: Diffusion Policy, without touch | 0.0479 (raw: `0.04785531767325484`) | `results/train/*.json` | mean of val_loss |
| Diffusion Policy inference steps | 8 (raw: `8`) | `results/train/*.json` | policy_cli_args --policy.num_inference_steps |
| ACT actions executed per predicted chunk | 10 (raw: `10`) | `results/train/*.json` | policy_cli_args --policy.n_action_steps |
| Diffusion Policy actions executed per predicted chunk | 8 (raw: `8`) | `results/train/*.json` | policy_cli_args --policy.n_action_steps |
| episodes with a taxel at its clipping limit: ACT, touch, σ = 2 mm | 2.0% (raw: `0.02`) | `results/summary.json` | taxel_saturation_episode_rate |
| demonstration frames with a taxel at its clipping limit | 1 (raw: `1`) | `data/manifest.json` | sensor_saturation.groups.taxels.frames_at_limit |
| evaluation records, policies and expert | 1,300 (raw: `1300`) | `results/eval/*.jsonl` | number of records |
| evaluation episodes with a dropped peg | 0 (raw: `0`) | `results/eval/*.jsonl` | count of peg_dropped = true |
| demonstration episodes generated in the timed run | 240 (raw: `240`) | `data/raw/summary.json` | n |
| demonstration generation wall time | 36 s (raw: `35.65`) | `data/raw/summary.json` | wall_time_s |
| demonstration generation worker processes | 3 (raw: `3`) | `data/raw/summary.json` | workers |
| evaluation episodes in the timed run, policies and expert | 1,300 (raw: `1300`) | `results/eval/timing.json` | episodes of the entry that wrote every record file |
| evaluation wall time | 222 s (raw: `221.5208726819983`) | `results/eval/timing.json` | wall_s |
| evaluation worker processes | 8 (raw: `8`) | `results/eval/timing.json` | workers |
| simulator and controller hash (env_fingerprint) | 29943fb2f59e8771 | `results/summary.json` | env_fingerprints |
| scripted expert hash (policy_fingerprint) | 8e3a292e294e835e | `results/eval/expert_sigma2.jsonl` | policy_fingerprint of every record |

## Task constants

| claim | value | source file | how computed |
|---|---|---|---|
| deviation note: constants `PAD_LAYOUT` | dome3 | `sim/constants.py` | read when the report is built |
| deviation note: constants `TAXEL_RANGE_N` (pm_n) | ±70 N (raw: `70.0`) | `sim/constants.py` | read when the report is built |
| deviation note: constants `WRIST_FORCE_RANGE_N` (pm_n) | ±150 N (raw: `150.0`) | `sim/constants.py` | read when the report is built |
| deviation note: constants `WRIST_TORQUE_RANGE_NM` (pm_nm) | ±15 N·m (raw: `15.0`) | `sim/constants.py` | read when the report is built |
| deviation note: diffusion `NUM_INFERENCE_STEPS` | 8 (raw: `8`) | `policies/diffusion/config.py` | read when the report is built |
| deviation note: diffusion `CONTRACT_NUM_INFERENCE_STEPS` | 10 (raw: `10`) | `policies/diffusion/config.py` | read when the report is built |
| deviation note: contract `act.dim_model` | 256 | `docs/PROTOCOL.md §6` | read when the report is built |
| deviation note: contract `act.n_heads` | 8 | `docs/PROTOCOL.md §6` | read when the report is built |
| deviation note: contract `act.dim_feedforward` | 1024 | `docs/PROTOCOL.md §6` | read when the report is built |
| deviation note: contract `diffusion.down_dims` | [64, 128, 256] | `docs/PROTOCOL.md §6` | read when the report is built |
| deviation note: constants `CONTROLLER_FORCE_LIMIT_N` (n) | 40 N (raw: `40.0`) | `sim/constants.py` | read when the report is built |
| deviation note: constants `ACTION_LIMIT_M` (mm) | 5 mm (raw: `0.005`) | `sim/constants.py` | read when the report is built |
| adoption bar, spike episodes | 5 (raw: `5`) | `docs/PROTOCOL.md §10.23` | protocol rule |
| sustained-force window (control steps) | 5-step (raw: `5`) | `eval/protocol.py` | task constant, not a measurement |
| sustained-force window (seconds) | 0.25 s (raw: `0.25`) | `eval/protocol.py (window / CONTROL_HZ)` | task constant, not a measurement |
| radial clearance between peg and hole | 0.5 mm (raw: `0.0005`) | `sim/constants.py` | task constant, not a measurement |
| peg radius | 10 mm (raw: `0.01`) | `sim/constants.py` | task constant, not a measurement |
| peg length | 60 mm (raw: `0.06`) | `sim/constants.py` | task constant, not a measurement |
| hole position range per axis | ±10 mm (raw: `0.01`) | `sim/constants.py` | task constant, not a measurement |
| success depth | 15 mm (raw: `0.015`) | `sim/constants.py` | task constant, not a measurement |
| hole depth | 30 mm (raw: `0.03`) | `sim/constants.py` | task constant, not a measurement |
| episode step limit | 300 (raw: `300`) | `sim/constants.py` | task constant, not a measurement |
| control rate | 20 Hz (raw: `20`) | `sim/constants.py` | task constant, not a measurement |
| episode time limit | 15 s (raw: `15.0`) | `sim/constants.py` | MAX_STEPS / CONTROL_HZ |
| force violation threshold | 60 N (raw: `60.0`) | `sim/constants.py` | task constant, not a measurement |
| controller force limit | 40 N (raw: `40.0`) | `sim/constants.py` | task constant, not a measurement |
| action limit per step | 5 mm (raw: `0.005`) | `sim/constants.py` | task constant, not a measurement |
| physics substeps per control step | 25 (raw: `25`) | `sim/constants.py` | task constant, not a measurement |
| touch taxels | 18 (raw: `18`) | `docs/PROTOCOL.md §2` | task constant, not a measurement |
| taxel layout | 2 pads of 3 × 3 | `docs/PROTOCOL.md §2` | task constant, not a measurement |
| wrist force/torque axes | 6-axis (raw: `6`) | `docs/PROTOCOL.md §2` | task constant, not a measurement |
| confidence level of all intervals | 95% (raw: `0.95`) | `docs/PROTOCOL.md §8` | task constant, not a measurement |
| training seed shown in the path figure | 0 (raw: `0`) | `analysis/rollouts.py` | task constant, not a measurement |
| primary noise level | 2 mm (raw: `2.0`) | `docs/PROTOCOL.md §10.19` | task constant, not a measurement |
| median estimate error under the noise model, σ = 2 mm | 2.35 mm (raw: `2.3548200450309493`) | `docs/PROTOCOL.md §1` | σ·sqrt(2 ln 2): median distance of a 2-D Gaussian error with standard deviation σ per axis |
| sustained-force warm-up steps (window - 1) | 4 (raw: `4`) | `eval/protocol.py (SUSTAINED_FORCE_WINDOW_STEPS - 1)` | task constant, not a measurement |
| diverged: radius around the hole estimate | 80 mm (raw: `0.08`) | `eval/protocol.py` | task constant, not a measurement |
| jammed: minimum depth | 1 mm (raw: `0.001`) | `eval/protocol.py` | task constant, not a measurement |
| contact force threshold | 1 N (raw: `1.0`) | `eval/protocol.py` | task constant, not a measurement |
| stuck on surface: minimum share of control steps in contact | 60% (raw: `0.6`) | `eval/protocol.py` | task constant, not a measurement |
| stuck on surface: maximum depth | 1 mm (raw: `0.001`) | `eval/protocol.py` | task constant, not a measurement |
| radius over the opening within which depth counts | 11 mm (raw: `0.011000000000000001`) | `eval/protocol.py` | OVER_OPENING_RADIUS_M = HOLE_SIDE_M / 2 + CLEARANCE_M; task constant, not a measurement |
| collapse threshold on xy R² (set after the results, descriptive only) | 0.05 (raw: `0.05`) | `analysis/report.py` | task constant, not a measurement |
| collapse threshold on the response, share of the shift (set after the results) | 10% (raw: `0.1`) | `analysis/report.py` | task constant, not a measurement |
| estimate error above which the peg cannot fit at the estimate (clearance × √2) | 0.71 mm (raw: `0.7071067811865476`) | `sim/constants.py` | 1000 × CLEARANCE_M × sqrt(2) |
| planned Diffusion Policy inference steps | 10 (raw: `10`) | `docs/PROTOCOL.md §6` | protocol text |

## Cited works

Publication years printed under References in the README. They are citations, not results; the source column names the publication.

| claim | value | source file | how computed |
|---|---|---|---|
| publication year: ACT | 2023 (raw: `2023`) | `arXiv:2304.13705` | year of the cited publication; a reference, not a result |
| publication year: Diffusion Policy | 2023 (raw: `2023`) | `arXiv:2303.04137` | year of the cited publication; a reference, not a result |
| publication year: DART | 2017 (raw: `2017`) | `arXiv:1703.09327` | year of the cited publication; a reference, not a result |
| publication year: LeRobot | 2024 (raw: `2024`) | `citation given in github.com/huggingface/lerobot` | year of the cited publication; a reference, not a result |
| publication year: MuJoCo | 2012 (raw: `2012`) | `doi:10.1109/IROS.2012.6386109` | year of the cited publication; a reference, not a result |
| publication year: MuJoCo Menagerie | 2022 (raw: `2022`) | `citation given in github.com/google-deepmind/mujoco_menagerie` | year of the cited publication; a reference, not a result |

## Figures

| figure | source files | how computed |
|---|---|---|
| `media/success_by_condition.png` | `results/summary.json` | success_rate, success_ci95 and expert.success_rate |
| `media/time_to_insert_cdf.png` | `results/eval/*.jsonl` | empirical CDF of time_s over episodes with success = true |
| `media/peak_force.png` | `results/eval/*.jsonl` | peak_wrist_force_n of every episode; limit from the task constants |
| `media/failure_modes.png` | `results/summary.json` | failure_modes counts divided by n_episodes |
| `media/search_paths.png` | `runs/analysis_traces/*.npz (replays of evaluation episodes; not published, replaying needs the trained checkpoints)` | end-effector xy relative to the true hole; first evaluation seeds, training seed 0 |
| `media/demo.mp4, media/demo.gif` | `media/demo_meta.json` | mode: render; episode rule in analysis/demo_video.py, set after the evaluation |

## Consistency checks

`summary.json` is compared with the per-episode records (episode counts, pooled success rate, and that touch and no-touch runs cover the same evaluation seeds).

- No disagreement found.

The `docs/PROTOCOL.md §10.19` values that decide a reading (per-seed success rates, whether the per-seed ranges overlap, the capped median time) are recomputed from the per-episode records by `analysis/extra_stats.py` and compared with `summary.json`.

- Every `docs/PROTOCOL.md §10.19` field was read from `summary.json`.

## README number audit

Every numeric token in the README prose is matched against the values above.

- Every number in the README is traced to a row above.
