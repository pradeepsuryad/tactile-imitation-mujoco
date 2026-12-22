"""Training throughput at the docs/PROTOCOL.md §6 model size and at the current size (§10.21).

Runs one short training through the project launcher (``policies.train.main``) in this
process. ``contract`` temporarily sets the §6 widths in the policy's config module before the
launcher reads ``policy_cli_args()``; ``current`` uses the module as it is. Everything else
(data, batch, steps, threads, seed) comes from the launcher arguments, so the two sizes are
measured with the same settings. Use a run name starting with ``_`` (scratch output).

usage: python policies/dev/bench_model_size.py {contract,current} {act,diffusion} [launcher args...]
"""

from __future__ import annotations

import sys

import policies.train as train


def main(argv: list[str]) -> int:
    size, policy, rest = argv[0], argv[1], argv[2:]
    if size not in ("contract", "current") or policy not in train.POLICIES:
        raise SystemExit(__doc__)
    module = train.load_policy_config_module(policy)
    if size == "contract":
        if policy == "act":
            module.DIM_MODEL = module.CONTRACT_DIM_MODEL
            module.N_HEADS = module.CONTRACT_N_HEADS
            module.DIM_FEEDFORWARD = module.CONTRACT_DIM_FEEDFORWARD
        else:
            module.DOWN_DIMS = module.CONTRACT_DOWN_DIMS
    print(f"[bench] size={size} policy={policy} args={[a for a in module.policy_cli_args() if 'dim' in a or 'heads' in a]}")
    return train.main(["--policy", policy, *rest])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
