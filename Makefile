# Tactile imitation learning study: one target per pipeline stage.
# Run from the repo root inside the project Python environment.
.RECIPEPREFIX = >

PY       ?= python
N_DEMOS  ?= 240
WORKERS  ?= 10
THREADS  ?= 1
# Training steps per policy. Fixed from the throughput benchmark and identical for every run of a policy.
S_ACT    ?= 0
S_DP     ?= 0

.PHONY: test demos datasets train eval report all colab-bundle colab-import

test:
> $(PY) -m pytest -m "not slow" -q

demos:
> $(PY) -m expert.generate --n_episodes $(N_DEMOS) --sigma_mm 2 --workers $(WORKERS) --out data/raw/

datasets:
> $(PY) -m data.build_datasets --sigma_mm 2 --audit_env --overwrite

train:
> bash scripts/train_all.sh $(S_ACT) $(S_DP) $(THREADS)

# Drop REQUIRE_FULL (make eval REQUIRE_FULL=) only when a documented schedule cut (docs/PROTOCOL.md §10.18) applies.
REQUIRE_FULL ?= --require_full

eval:
> $(PY) -m eval.run_all
> $(PY) -m eval.recompute_check $(REQUIRE_FULL)

report:
> $(PY) -m analysis.make_report --strict --video keep

all: test demos datasets train eval report

# Colab training (docs/PROTOCOL.md §10.22): bundle for upload, and import of the returned outputs.
colab-bundle:
> $(PY) scripts/colab/make_bundle.py
> rm -rf dist/_verify && mkdir -p dist/_verify && tar xzf dist/colab_bundle.tar.gz -C dist/_verify
> $(PY) dist/_verify/scripts/colab/verify_bundle.py --root dist/_verify --tar dist/colab_bundle.tar.gz --tar_sha256 dist/colab_bundle.sha256 --report dist/bundle_verify_local.json

COLAB_TAR ?= colab_returns/colab_out.tar.gz
colab-import:
> $(PY) scripts/colab/import_results.py --tar $(COLAB_TAR)
