#!/usr/bin/env bash
# Development probe: locate the installed LeRobot package and its training entry point.
set -u
python - <<'EOF'
import lerobot, os, sys
print("lerobot", getattr(lerobot, "__version__", "?"), os.path.dirname(lerobot.__file__))
EOF
which lerobot-train || echo "no lerobot-train on PATH"
LR=$(python -c "import lerobot, os; print(os.path.dirname(lerobot.__file__))")
ls "$LR"
echo ---
ls "$LR/scripts" 2>/dev/null
echo ---
ls "$LR/policies" "$LR/policies/act" "$LR/policies/diffusion" 2>/dev/null
echo ---
ls "$LR/configs" 2>/dev/null
nproc
lscpu | grep -E "Core|Thread|Socket|Model name"
free -g | head -2
