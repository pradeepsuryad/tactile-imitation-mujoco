#!/usr/bin/env bash
# Development probe: save the LeRobot training CLI help for reference.
mkdir -p runs/_scratch/act_dev
lerobot-train --help > runs/_scratch/act_dev/lerobot_train_help.txt 2>&1
echo "rc=$?"
wc -l runs/_scratch/act_dev/lerobot_train_help.txt
grep -n -E "^\s+--(steps|batch_size|seed|output_dir|num_workers|save_freq|log_freq|eval_steps|env_eval_freq|dataset\.(root|repo_id|episodes|eval_split)|policy\.type|policy\.device|trackio\.enable)" runs/_scratch/act_dev/lerobot_train_help.txt | head -40
