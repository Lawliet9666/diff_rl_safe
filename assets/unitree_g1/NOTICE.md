# Unitree G1 assets

| File | What it is | Source | Licence |
| --- | --- | --- | --- |
| `g1_mjx_feetonly.xml` | Unitree G1 (29 joints) for MuJoCo MJX with foot-floor contacts: the physics of the walking G1 | DODGER, `training/training/_src/locomotion/g1/xmls/g1_mjx_feetonly.xml`, adapted by MuJoCo Playground from MuJoCo Menagerie's Unitree G1 | Apache-2.0 (DODGER, Playground); Unitree G1 model BSD-3-Clause |
| `velocity_tracker.npz` | Weights of the frozen velocity-tracking policy (MLP 98 -> 512 -> 256 -> 128 -> 29, ELU) | DODGER, `training/training/_src/locomotion/g1/multi_obstacle_navigation/assets/low_level_policy.npz`; DODGER describes it as the Unitree RL MjLab G1 velocity policy converted from ONNX | DODGER is Apache-2.0; the licence of the original Unitree policy file was not checked |
| `g1.xml` | G1 display model (meshes): drawn in videos | mjlab, https://github.com/mujocolab/mjlab `src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`, byte-identical at commit `6fc2a60264383732d926923a9fff30e0a3899157`; derived from MuJoCo Menagerie | Apache-2.0 (mjlab); Unitree G1 model BSD-3-Clause |
| `assets/*.STL` | The 35 G1 link meshes, byte-identical to MuJoCo Menagerie's `unitree_g1/assets` | Unitree Robotics via MuJoCo Menagerie | BSD-3-Clause, see `LICENSE` |

DODGER: https://github.com/psh0823/dodger at commit `02dd5a965bdaa2e9ab60da3f3255b9acf5d45feb`
(arXiv 2609.38873). MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie.
`LICENSE` is Menagerie's `unitree_g1/LICENSE` (Unitree Robotics, BSD-3-Clause).

The PD gains, default joint pose, action scale, observation layout and rates in
`env/mjx_env/g1_walking.py` follow DODGER's `low_level_policy.py` and `navigation.py`. The physics
leaves the display meshes out; videos read them from the folder of `env.render.humanoid_model`.
