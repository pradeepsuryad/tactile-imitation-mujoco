"""Development check: masked normalisation statistics end to end (docs/PROTOCOL.md §10.10, §10.17).

``prepare --out DIR``: copies the synthetic touch dataset to ``DIR/_masked_touch``, makes four
taxel columns and the gripper width constant in the data, writes masked statistics with the
dataset rule (``data/normalisation.py``, gripper width not protected as amended in §10.10) and a
manifest next to the copy, and checks how the training launcher resolves episode splits.

``verify --out DIR --act RUN --dp RUN --dp_notouch RUN``: loads the trained checkpoints through
``PolicyRunner`` and checks, from the saved preprocessor, that masked channels normalise to
about 0 and give finite actions inside the clip for 1 N, 70 N and -70 N; that Diffusion
sampling is reproducible per seed (ACT deterministic); and times inference at one thread.
Everything is written under ``DIR``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

SOURCE = Path("data/lerobot/_synth_touch")
SOURCE_MANIFEST = Path("data/lerobot/_synth_manifest.json")
STATE = "observation.state"
ENV = "observation.environment_state"
ACTION = "action"
KEYS = (STATE, ENV, ACTION)
CONSTANT_ENV = [2, 4, 17, 19]  # taxel_left_00, taxel_left_02, taxel_right_20, taxel_right_22
GRIPPER = 3
GRIPPER_VALUE = 0.02
COPY_NAME = "_masked_touch"
TEST_FORCES_N = (1.0, 70.0, -70.0)
MASKED_INPUT_LIMIT = 1e-4


def _column(table, key: str) -> np.ndarray:
    col = table.column(key).combine_chunks()
    return col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1).astype(np.float64)


def _set_column(table, key: str, arr: np.ndarray):
    import pyarrow as pa

    idx = table.schema.get_field_index(key)
    field = table.schema.field(idx)
    values = pa.array(arr.astype(np.float32).reshape(-1), type=pa.float32())
    width = arr.shape[1]
    if pa.types.is_fixed_size_list(field.type):
        new = pa.FixedSizeListArray.from_arrays(values, width)
    else:
        new = pa.ListArray.from_arrays(pa.array(np.arange(0, arr.size + 1, width, dtype=np.int32)), values)
    return table.set_column(idx, field, new.cast(field.type))


def _retarget(obj, old: str, new: str):
    if isinstance(obj, str):
        if obj == old:
            return new
        if obj == f"local/{Path(old).name}":
            return f"local/{Path(new).name}"
        return obj
    if isinstance(obj, dict):
        return {k: _retarget(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_retarget(v, old, new) for v in obj]
    return obj


def prepare(out: Path) -> int:
    import pyarrow.parquet as pq

    import policies.train as train
    from data import normalisation

    out.mkdir(parents=True, exist_ok=True)
    dst = out / COPY_NAME
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(SOURCE, dst)
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    train_ids = [int(i) for i in manifest["split"]["train_episode_ids"]]

    files = sorted((dst / "data").rglob("*.parquet"))
    columns: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
    episodes: list[np.ndarray] = []
    for path in files:
        table = pq.read_table(path)
        env, state = _column(table, ENV), _column(table, STATE)
        env[:, CONSTANT_ENV] = 0.0
        state[:, GRIPPER] = GRIPPER_VALUE
        new = _set_column(_set_column(table, ENV, env), STATE, state).replace_schema_metadata(table.schema.metadata)
        pq.write_table(new, path)
        columns[ENV].append(env)
        columns[STATE].append(state)
        columns[ACTION].append(_column(table, ACTION))
        episodes.append(table.column("episode_index").to_numpy())
    in_train = np.isin(np.concatenate(episodes), train_ids)
    data = {k: np.concatenate(v)[in_train] for k, v in columns.items()}
    measured = normalisation.measure_stats(data, keys=KEYS)
    masked, report = normalisation.mask_inactive_stats(
        measured, taxels=normalisation.taxel_indices("touch"), protected={STATE: (0, 1, 2), ACTION: (0, 1, 2)}
    )
    stats_path = dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats.update(masked)
    stats_path.write_text(json.dumps(stats, indent=2))

    copy_manifest = _retarget(manifest, SOURCE.as_posix(), dst.as_posix())
    copy_manifest["normalisation"] = {
        "stats_scope": "train",
        "inactive_rule": normalisation.INACTIVE_RULE,
        "masked_channels": report["masked_channels"],
        "n_active_taxels": report["n_active_taxels"],
    }
    copy_manifest["note"] = "development copy with constant channels and masked statistics"
    (out / "_masked_manifest.json").write_text(json.dumps(copy_manifest, indent=2))
    (out / "masked_report.json").write_text(json.dumps(report, indent=2))

    checks: dict[str, bool] = {}
    mc = report["masked_channels"]
    checks["constant_taxels_masked"] = set(CONSTANT_ENV) <= set(mc[ENV])
    checks["gripper_width_masked"] = GRIPPER in mc[STATE]
    checks["masked_values_written"] = all(
        stats[ENV]["std"][j] == 1e6 and stats[ENV]["min"][j] == -1e6 and stats[ENV]["max"][j] == 1e6
        and stats[ENV]["mean"][j] == 0.0 for j in mc[ENV]
    )
    checks["guard_accepts_masked_stats"] = train.find_degenerate_channels(stats) == []
    checks["masked_channels_listed"] = train.find_masked_channels(stats) == {
        k: v for k, v in mc.items() if v
    }

    # Episode split resolution (integration finding INT-1).
    project = (train.REPO_ROOT / train.MANIFEST_PATH).resolve()
    default_sources = train.split_sources(Path("data/lerobot/tactile_touch"))
    checks["default_root_reads_project_manifest"] = default_sources[-1][0].resolve() == project
    # A dataset's own meta/split.json (written by the dataset builder) comes first; otherwise the
    # manifest next to the dataset that names it.
    split = train.load_episode_split(dst)
    checks["copy_split_is_its_own"] = split.source in (
        (dst / "meta" / "split.json").as_posix(), (out / "_masked_manifest.json").as_posix()
    ) and list(split.train) == sorted(train_ids)
    synth = train.load_episode_split(Path("data/lerobot/_synth_touch"))
    checks["synth_split_is_its_own"] = synth.source in (
        "data/lerobot/_synth_touch/meta/split.json", "data/lerobot/_synth_manifest.json"
    ) and list(synth.train) == sorted(train_ids)
    silent = Path("data/lerobot/_synth_silent_touch")
    if silent.is_dir():
        silent_manifest = json.loads(Path("data/lerobot/_synth_silent_manifest.json").read_text())
        silent_split = train.load_episode_split(silent)
        checks["synth_silent_split_is_its_own"] = silent_split.source in (
            "data/lerobot/_synth_silent_touch/meta/split.json", "data/lerobot/_synth_silent_manifest.json"
        ) and list(silent_split.train) == sorted(silent_manifest["split"]["train_episode_ids"])
    nosplit = out / "_masked_nosplit_touch"
    shutil.rmtree(nosplit, ignore_errors=True)
    (nosplit / "meta").mkdir(parents=True)
    shutil.copy(dst / "meta" / "info.json", nosplit / "meta" / "info.json")
    (out / "_masked_nosplit_manifest.json").write_text(json.dumps(_retarget(manifest, SOURCE.as_posix(), nosplit.as_posix())))
    checks["dataset_without_split_json_reads_manifest_next_to_it"] = train.load_episode_split(nosplit).source == (
        (out / "_masked_nosplit_manifest.json").as_posix()
    )
    foreign_parent = out / "foreign"
    shutil.rmtree(foreign_parent, ignore_errors=True)
    foreign = foreign_parent / "qa_touch"
    (foreign / "meta").mkdir(parents=True)
    (foreign / "meta" / "info.json").write_text(json.dumps({"total_episodes": 1000}))
    other = {"datasets": {"touch": {"root": "elsewhere/other_touch"}}, "split": {"train_episode_ids": [0, 1], "val_episode_ids": [2]}}
    (foreign_parent / "manifest.json").write_text(json.dumps(other))
    try:
        train.load_episode_split(foreign)
        checks["foreign_without_its_manifest_raises"] = False
    except FileNotFoundError:
        checks["foreign_without_its_manifest_raises"] = True
    checks["explicit_manifest_is_used"] = train.load_episode_split(foreign, foreign_parent / "manifest.json").train == (0, 1)
    named = {"datasets": {"touch": {"root": foreign.as_posix()}}, "split": {"train_episode_ids": [3, 4], "val_episode_ids": [5]}}
    (foreign_parent / "qa_manifest.json").write_text(json.dumps(named))
    checks["foreign_reads_manifest_that_names_it"] = train.load_episode_split(foreign).train == (3, 4)
    checks["project_manifest_never_offered_to_other_roots"] = all(
        p.resolve() != project for p, _ in train.split_sources(Path("data/other_touch"))
    ) and all(p.resolve() != project for p, _ in train.split_sources(foreign))

    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} prepare.{name}")
    print("masked channels:", json.dumps(mc), "n_active_taxels:", report["n_active_taxels"])
    (out / "prepare_checks.json").write_text(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


def _loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return "n/a"


def _frames(dataset: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(sorted((dataset / "data").rglob("*.parquet"))[0])
    return _column(table, STATE)[:n], _column(table, ENV)[:n]


def _obs(state: np.ndarray, env: np.ndarray) -> dict:
    env = env.astype(np.float32)
    return {
        "state": state.astype(np.float32),
        "hole_estimate": env[0:2],
        "touch_taxels": env[2:20],
        "wrist_ft": env[20:26],
    }


def verify(out: Path, act_run: Path, dp_run: Path, dp_notouch_run: Path, act_notouch_run: Path) -> int:
    import torch
    from safetensors.torch import load_file

    from policies.infer import PolicyRunner, build_observation
    from sim.constants import ACTION_LIMIT_M

    report = json.loads((out / "masked_report.json").read_text())
    env_idx, st_idx = report["masked_channels"][ENV], report["masked_channels"][STATE]
    states, envs = _frames(out / COPY_NAME, 40)
    obs_seq = [_obs(s, e) for s, e in zip(states, envs)]
    checks: dict[str, bool] = {}
    result: dict = {"loadavg_start": _loadavg(), "masked_env": env_idx, "masked_state": st_idx, "runs": {}}

    runners = {"act": PolicyRunner(str(act_run), "touch"), "diffusion": PolicyRunner(str(dp_run), "touch")}
    for name, runner in runners.items():
        entry: dict = {"run": act_run.as_posix() if name == "act" else dp_run.as_posix()}
        cfg = json.loads((runner.pretrained_dir / "config.json").read_text())
        entry["normalization_mapping"] = cfg.get("normalization_mapping")
        saved: dict = {}
        for path in sorted(runner.pretrained_dir.glob("*preprocessor*normalizer*.safetensors")):
            saved.update(load_file(str(path)))
        entry["saved_stats_files"] = [p.name for p in runner.pretrained_dir.glob("*preprocessor*normalizer*.safetensors")]
        stat = {f: saved[f"{ENV}.{f}"].numpy()[env_idx].tolist() for f in ("mean", "std", "min", "max")}
        stat_state = {f: saved[f"{STATE}.{f}"].numpy()[st_idx].tolist() for f in ("mean", "std", "min", "max")}
        entry["checkpoint_stats_masked_env"], entry["checkpoint_stats_masked_state"] = stat, stat_state
        checks[f"{name}.checkpoint_holds_masked_stats"] = all(v == 1e6 for v in stat["std"] + stat_state["std"]) and all(
            v == -1e6 for v in stat["min"] + stat_state["min"]
        )
        base = obs_seq[0]
        runner.reset(seed=0)
        a_base = runner.act(base)
        cases = []
        for force in TEST_FORCES_N:
            obs = {k: v.copy() for k, v in base.items()}
            taxels = obs["touch_taxels"]
            taxels[[j - 2 for j in env_idx if 2 <= j < 20]] = force
            obs["state"][st_idx] = 0.04
            batch = {k: torch.from_numpy(v) for k, v in build_observation(obs, "touch").items()}
            with torch.inference_mode():
                pre = runner._preprocessor(batch)
                z_env = pre[ENV].reshape(-1).numpy()[env_idx]
                z_state = pre[STATE].reshape(-1).numpy()[st_idx]
                runner.reset(seed=0)
                raw = runner._postprocessor(runner.policy.select_action(runner._preprocessor(batch)))
            raw = raw.reshape(-1).numpy().astype(np.float64)
            runner.reset(seed=0)
            act = runner.act(obs)
            max_z = float(max(np.abs(z_env).max(), np.abs(z_state).max()))
            ok = bool(np.all(np.isfinite(raw)) and np.all(np.abs(act) <= ACTION_LIMIT_M) and max_z < MASKED_INPUT_LIMIT)
            checks[f"{name}.masked_{force:g}N"] = ok
            cases.append({
                "force_n": force, "gripper_width_m": 0.04, "max_abs_normalised_masked_input": max_z,
                "unclipped_action": raw.tolist(), "action": act.tolist(),
                "max_abs_action_change_vs_base": float(np.abs(act - a_base).max()),
            })
        entry["cases"] = cases
        result["runs"][name] = entry

    def rollout(runner, seed: int, n: int = 24) -> np.ndarray:
        runner.reset(seed=seed)
        return np.stack([runner.act(obs_seq[i]) for i in range(n)])

    dp, act = runners["diffusion"], runners["act"]
    a1, a2, a3 = rollout(dp, 10000), rollout(dp, 10000), rollout(dp, 10001)
    checks["diffusion.same_seed_same_actions"] = bool(np.array_equal(a1, a2))
    checks["diffusion.other_seed_other_actions"] = bool(np.abs(a1 - a3).max() > 0)
    b1, b3 = rollout(act, 10000), rollout(act, 10001)
    checks["act.deterministic_across_seeds"] = bool(np.array_equal(b1, b3))
    result["seeding"] = {
        "diffusion_max_abs_diff_same_seed": float(np.abs(a1 - a2).max()),
        "diffusion_max_abs_diff_other_seed": float(np.abs(a1 - a3).max()),
        "act_max_abs_diff_other_seed": float(np.abs(b1 - b3).max()),
        "steps": 24,
    }

    timing: dict = {"torch_threads": torch.get_num_threads(), "loadavg_before": _loadavg()}
    for name, runner, period in (("diffusion", dp, dp.policy.config.n_action_steps), ("act", act, act.policy.config.n_action_steps)):
        runner.reset(seed=1)
        times = []
        for i in range(period * 25):
            t0 = time.perf_counter()
            runner.act(obs_seq[i % len(obs_seq)])
            times.append((time.perf_counter() - t0) * 1e3)
        chunk = np.array(times[0::period])
        queued = np.array([t for i, t in enumerate(times) if i % period])
        timing[name] = {
            "chunk_calls": int(chunk.size), "chunk_ms_median": float(np.median(chunk)),
            "chunk_ms_p95": float(np.percentile(chunk, 95)), "queued_ms_median": float(np.median(queued)),
            "n_action_steps": int(period),
        }
    timing["diffusion"]["num_inference_steps"] = int(dp.policy.config.num_inference_steps)
    timing["diffusion"]["noise_scheduler_type"] = str(dp.policy.config.noise_scheduler_type)
    timing["loadavg_after"] = _loadavg()
    result["inference_timing"] = timing
    checks["diffusion.uses_8_ddim_steps"] = timing["diffusion"]["num_inference_steps"] == 8

    dp_cfg = result["runs"]["diffusion"]["normalization_mapping"] or {}
    checks["diffusion.env_mean_std_state_action_min_max"] = (
        dp_cfg.get("ENV") == "MEAN_STD" and dp_cfg.get("STATE") == "MIN_MAX" and dp_cfg.get("ACTION") == "MIN_MAX"
    )
    checks["act.env_mean_std"] = (result["runs"]["act"]["normalization_mapping"] or {}).get("ENV") == "MEAN_STD"
    groupnorm = sorted({(m.num_groups, m.num_channels) for m in dp.policy.modules() if isinstance(m, torch.nn.GroupNorm)})
    result["diffusion_groupnorm_groups_channels"] = groupnorm
    checks["diffusion.groupnorm_divides"] = bool(groupnorm) and all(c % g == 0 for g, c in groupnorm)
    result["n_params"] = {k: int(sum(p.numel() for p in r.policy.parameters())) for k, r in runners.items()}
    act_notouch = PolicyRunner(str(act_notouch_run), "notouch")
    dp_notouch = PolicyRunner(str(dp_notouch_run), "notouch")
    for name, runner in (("act_notouch", act_notouch), ("diffusion_notouch", dp_notouch)):
        runner.reset(seed=0)
        a = runner.act({"state": obs_seq[0]["state"], "hole_estimate": obs_seq[0]["hole_estimate"]})
        checks[f"{name}.loads_and_acts"] = bool(np.all(np.isfinite(a)) and np.all(np.abs(a) <= ACTION_LIMIT_M))
    metrics = {k: json.loads((p / "train_metrics.json").read_text()) for k, p in (
        ("act", act_run), ("act_notouch", act_notouch_run), ("diffusion_touch", dp_run),
        ("diffusion_notouch", dp_notouch_run))}
    checks["act.touch_notouch_same_config_hash"] = metrics["act"]["config_hash"] == metrics["act_notouch"]["config_hash"]
    result["train"] = {
        k: {f: m.get(f) for f in ("steps", "steps_per_s", "threads", "config_hash", "degenerate_stat_channels",
                                   "masked_stat_channels", "split_source", "final_train_loss", "val_loss")}
        for k, m in metrics.items()
    }
    checks["diffusion.touch_notouch_same_config_hash"] = (
        metrics["diffusion_touch"]["config_hash"] == metrics["diffusion_notouch"]["config_hash"]
    )
    checks["train.masked_runs_not_flagged_degenerate"] = all(
        metrics[k]["degenerate_stat_channels"] == [] for k in ("act", "diffusion_touch")
    )
    result["checks"] = checks
    (out / "verify_result.json").write_text(json.dumps(result, indent=2))
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} verify.{name}")
    print("timing", json.dumps(timing))
    print("seeding", json.dumps(result["seeding"]))
    print("RESULT", "PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("prepare", "verify"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--act")
    parser.add_argument("--dp")
    parser.add_argument("--dp_notouch")
    parser.add_argument("--act_notouch")
    args = parser.parse_args()
    out = Path(args.out)
    if args.phase == "prepare":
        return prepare(out)
    return verify(out, Path(args.act), Path(args.dp), Path(args.dp_notouch), Path(args.act_notouch))


if __name__ == "__main__":
    raise SystemExit(main())
