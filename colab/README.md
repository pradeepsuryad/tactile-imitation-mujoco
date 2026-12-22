# Training on Colab

The reported training runs were made on a Colab GPU. Everything else (demonstrations, datasets,
evaluation, report) runs on a local Linux machine. These are the steps, in order.

## 1. Build the bundle (local)

On a clone of this repository, first move the published results away, as in the main README:
`mkdir published && mv results/train results/eval results/summary.json published/`. The import
does not replace `results/train/<run>.json`, and the evaluation refuses records made with other
checkpoints.

Then, from the repository root, after `make demos` and `make datasets`:

```
make colab-bundle
```

This writes `dist/colab_bundle.tar.gz` and `dist/colab_bundle.sha256`, then unpacks the bundle
into `dist/_verify` and checks it. The bundle holds the code that training imports (files git
tracks only), `data/manifest.json` and the two datasets.

## 2. Upload it to Google Drive

In Google Drive, make the folder `MyDrive/tactile-il/` and upload both files into it:

- `colab_bundle.tar.gz`
- `colab_bundle.sha256`

## 3. Open a Colab notebook on an L4 GPU

1. Open a new notebook in Colab and choose **Runtime > Change runtime type > L4 GPU**.
2. Mount Drive in a Python cell and allow access when asked:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

3. Keep the tab open and the computer awake until training has finished.

## 4. Set up the runtime

Run this in a cell that starts with `%%bash`:

```
(cd /content/drive/MyDrive/tactile-il && sha256sum -c colab_bundle.sha256)
mkdir -p /content/til && cd /content/til
tar xzf /content/drive/MyDrive/tactile-il/colab_bundle.tar.gz
python scripts/colab/verify_bundle.py --root .
python scripts/colab/colab_setup.py --out /content/drive/MyDrive/tactile-il/out --smoke
```

The first line checks the upload against its hash. `verify_bundle.py` checks every file and both
dataset folders against the hashes in `BUNDLE_MANIFEST.json`. `colab_setup.py` installs
`colab/requirements-colab.txt` without replacing Colab's own CUDA build of PyTorch, records the
installed versions and the GPU in `out/colab_env.json`, and, with `--smoke`, trains ACT for a few
steps to show that the training path runs; it prints `smoke exit 0` when it does.

## 5. Measure the throughput

In a new `%%bash` cell:

```
cd /content/til && python scripts/colab/bench.py --out /content/drive/MyDrive/tactile-il/out/bench.json
```

The benchmark trains short scratch runs side by side and prints `recommended_concurrency`, the
number of runs to train at once. It writes nothing to `results/`.

## 6. Start the training queue

Replace `K` with that number:

```
cd /content/til && python scripts/colab/run_queue.py --out /content/drive/MyDrive/tactile-il/out --concurrency K --detach
```

The queue trains every run of the study (both policies, with and without touch, every training
seed), `K` at a time, in the background, with the study's step counts (the defaults of
`run_queue.py`). The in-memory data path (`--fast_data`, with `--num_workers 0`) is on for every
run. Training writes to the Colab disk (`/content/til/runs`), and the queue copies each run to
`out/runs/` on Drive; LeRobot's `checkpoints/last` link is stored there as
`checkpoints/last.txt`, because Drive cannot hold links.

Progress is in `out/queue_status.json`, rewritten every 10 seconds: `counts` gives the number of
runs pending, running, finished and failed. The queue's log is `out/queue.log`.

## 7. If the runtime disconnects

A checkpoint is saved every 10% of each run and copied to Drive, so only the steps since the last
checkpoint are lost. Mount Drive again (step 3), run the set-up cell again (step 4) and start the
queue again (step 6). The queue skips finished runs (those with `out/runs/<run>/SHA256SUMS`) and
continues the others from their last checkpoint, with the same optimiser, scheduler, step and
random state. Each run's number of resumes (`n_resumes`) is recorded in its metrics and listed in
the main README.

## 8. Pack the outputs

When `counts` in `out/queue_status.json` shows every run as finished:

```
cd /content/til && python scripts/colab/pack_outputs.py --out /content/drive/MyDrive/tactile-il/out
```

This checks every finished run against its `SHA256SUMS` and writes `colab_out.tar.gz` and
`colab_out.sha256` into `out/`. A run that is not finished is left out and listed in the
archive's `PACK_MANIFEST.json`.

## 9. Import the results (local)

Download `colab_out.tar.gz` and `colab_out.sha256` from `MyDrive/tactile-il/out/` into a
`colab_returns/` folder at the repository root, then run:

```
make colab-import
```

This runs `scripts/colab/import_results.py --tar colab_returns/colab_out.tar.gz`. It checks the
archive against its hash, every file against the hashes written on Colab, that each touch and
no-touch pair trained with the same steps, batch size, configuration, GPU type and software, and
that the dataset hashes match `data/manifest.json`. It refuses to import if anything differs. It
then copies the runs into `runs/` and their metrics into `results/train/`, and records the checks
in `results/train/colab_import.json`. It does not replace existing files unless
`scripts/colab/import_results.py` is run with `--overwrite`.

Then continue locally with `make eval`, `python -m eval.offline_diagnostics`,
`MUJOCO_GL=egl python -m analysis.demo_video` and `make report`, as described under
"How to reproduce" in the main [README](../README.md).
