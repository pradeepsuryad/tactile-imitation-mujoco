"""Print the hand axes in the base frame at the start pose (which world axis the fingers close along)."""
from __future__ import annotations

import numpy as np

from sim.env import TactileInsertionEnv

if __name__ == "__main__":
    env = TactileInsertionEnv(seed=0)
    env.reset(seed=0)
    rot = env.data.xmat[env._hand_body].reshape(3, 3)
    np.set_printoptions(precision=4, suppress=True)
    print("hand x in base:", rot[:, 0])
    print("hand y (finger slide axis) in base:", rot[:, 1])
    print("hand z in base:", rot[:, 2])
    m, d = env.model, env.data
    for name in ("pad_L_4", "pad_R_4"):
        print(name, "world pos:", d.geom_xpos[m.geom(name).id], "ee:", d.site_xpos[env._ee_site])
